import asyncio
import hashlib
import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import numpy as np
import pytest
import requests

from inference.core import roboflow_api
from inference.core.env import API_BASE_URL, LAMBDA
from inference.core.exceptions import (
    RoboflowAPIForbiddenError,
    RoboflowAPINotAuthorizedError,
)
from inference.core.roboflow_api import assume_identity_authorised_workspace_db_id
from inference.core.version import __version__ as inference_version
from inference.core.workflows.errors import (
    ClientCausedStepExecutionError,
    StepExecutionError,
)
from inference.models.vllm_proxy.errors import VLLMConnectionError, VLLMHTTPError
from inference.models.vllm_proxy.vllm_client import VLLMClient
from inference.usage_tracking import payload_helpers
from inference.usage_tracking.collector import UsageCollector
from inference.usage_tracking.decorator_helpers import (
    record_fixed_model_input_for_request,
    usage_billing_suppressed,
    usage_failure_status,
)
from inference.usage_tracking.megapixel_buckets import (
    clear_measured_model_input,
    record_measured_model_input,
)
from inference.usage_tracking.payload_helpers import (
    get_api_key_usage_containing_resource,
    merge_usage_dicts,
    send_usage_payload,
    sha256_hash,
    zip_usage_payloads,
)
from inference.usage_tracking.plan_details import PlanDetails
from inference.usage_tracking.redis_queue import RedisQueue
from inference.usage_tracking.sqlite_queue import SQLiteQueue
from inference_sdk.config import outbound_service_secret
from inference_sdk.http.errors import HTTPCallErrorError


def usage_key(
    category: str,
    resource_id: str,
    *,
    billable: bool = True,
    outcome: str = "success",
    error_type: Optional[str] = None,
    error_status_code: Optional[int] = None,
    stream_session_id: Optional[str] = None,
    source: Optional[str] = None,
    source_info: Optional[str] = None,
) -> str:
    key = f"{category}:{resource_id}:billable={str(billable).lower()}:outcome={outcome}"
    if outcome == "error":
        key = f"{key}:error_type={error_type or 'unknown'}"
        if error_status_code is not None:
            key = f"{key}:error_status_code={error_status_code}"
    if source is not None or source_info is not None:
        key = f"{key}:source_tags={sha256_hash(json.dumps([source, source_info]), length=64)}"
    if stream_session_id:
        key = f"{key}:{stream_session_id}"
    return key


@contextmanager
def inherited_suppression():
    """Stand in for an enclosing decorated call that already suppressed billing."""
    token = usage_billing_suppressed.set(True)
    try:
        yield
    finally:
        usage_billing_suppressed.reset(token)


@pytest.fixture
def memory_collector(usage_collector_with_mocked_threads):
    collector = usage_collector_with_mocked_threads
    collector._queue = Queue()
    collector._api_keys_hashing_enabled = False
    collector._system_info = {
        "hostname": "host",
        "ip_address_hash": "ip",
        "is_gpu_available": False,
    }
    collector._plan_details = PlanDetails(
        api_plan_endpoint_url="https://example.com/plan",
        webrtc_plans_endpoint_url="https://example.com/webrtc_plans",
        sqlite_cache_enabled=False,
    )
    return collector


@pytest.mark.parametrize(
    "capacity", [10, 1, None], ids=["flush", "queue-full", "sqlite"]
)
def test_workflow_grants_keep_retry_rows_separate_until_accepted(
    memory_collector, capacity, tmp_path, monkeypatch
):
    collector = memory_collector
    # The global fixture disables real telemetry via an HTTP discard endpoint.
    # These patched requests exercise the direct HTTPS path.
    monkeypatch.setattr(
        collector._settings, "api_usage_endpoint_url", f"{API_BASE_URL}/usage/inference"
    )
    collector._plan_details._api_plan_endpoint_url = f"{API_BASE_URL}/usage/plan"
    db_file = tmp_path / "usage.db"
    if capacity is None:
        collector._queue = SQLiteQueue(db_file_path=str(db_file))
        collector._api_keys_hashing_enabled = True
    else:
        collector._queue.maxsize = capacity
    attempts = []
    delegated = []

    def record(key, frames):
        collector.record_usage(
            source="",
            category="workflows",
            resource_id="test-workflow",
            resource_details={"billable": True},
            api_key=key,
            frames=frames,
            execution_duration=frames / 8,
        )

    def post(url, **kwargs):
        (row,) = kwargs["json"]
        key = row["api_key"]
        attempts.append(
            (
                kwargs["headers"]["Authorization"],
                row["processed_frames"],
                row["enterprise"],
            )
        )
        if key == "wfgr_pending" and row["processed_frames"] == 2:
            record(key, 3)  # The next window starts before this one is accepted.
        if key == "wfgr_retry":
            delegated.append(row)
            if len(delegated) == 1:
                raise requests.Timeout()
        if key == "ordinary-key" and row["processed_frames"] == 1:
            return mock.Mock(status_code=500)
        return mock.Mock(status_code=200)

    record("ordinary-key", 1)
    record("wfgr_pending", 2)
    record("wfgr_retry", 7)
    with mock.patch.object(requests, "get") as plan, mock.patch.object(
        requests, "post", side_effect=post
    ):
        plan.return_value.status_code = 200
        plan.return_value.json.return_value = {"is_enterprise": False}
        collector.push_usage_payloads()
        if capacity is None:
            stored = db_file.read_bytes()
            assert b"wfgr_" not in stored
            assert sha256_hash("wfgr_retry", length=-1).encode() in stored
        record("wfgr_retry", 4)
        record("ordinary-key", 5)
        collector.push_usage_payloads()

    # A backlog of grant retries must not jump ahead of the ordinary report.
    assert attempts[0][0] == "Bearer ordinary-key"
    assert sorted(attempts) == [
        ("Bearer ordinary-key", 1, False),
        ("Bearer ordinary-key", 6, False),
        ("Bearer wfgr_pending", 2, False),
        ("Bearer wfgr_pending", 3, False),
        ("Bearer wfgr_retry", 4, False),
        ("Bearer wfgr_retry", 7, False),
        ("Bearer wfgr_retry", 7, False),
    ]
    first, retry, fresh = delegated
    assert retry == first
    assert fresh["exec_session_id"] == first["exec_session_id"]
    assert fresh["execution_duration"] == 0.5
    assert collector._queue.empty()
    assert not collector._usage
    if capacity is not None:
        assert not collector._hashed_api_keys
    assert set(collector._resource_details) == {"ordinary-key"}
    assert set(collector._plan_details.api_keys_plans) == {
        sha256_hash("ordinary-key", length=-1)
    }


def test_redis_handoff_does_not_retain_workflow_grants(memory_collector):
    redis_cache = mock.Mock()
    pipeline = redis_cache.client.pipeline.return_value
    pipeline.execute.return_value = [True, True]
    memory_collector._queue = RedisQueue(redis_cache=redis_cache)
    memory_collector.record_usage(
        source="", category="workflows", resource_id="test", api_key="wfgr_redis"
    )
    memory_collector.push_usage_payloads()

    payload = json.loads(pipeline.set.call_args.kwargs["value"])
    assert set(payload) == {"wfgr_redis"}
    assert not memory_collector._hashed_api_keys


def test_redis_errors_do_not_log_workflow_grants():
    redis_cache = mock.Mock()
    redis_cache.client.pipeline.side_effect = RuntimeError("wfgr_test")
    queue = RedisQueue(redis_cache=redis_cache)
    with mock.patch("inference.usage_tracking.redis_queue.logger.error") as error:
        queue.put({"wfgr_test": object()})
        queue.put({"wfgr_test": {}})
    assert error.call_count == 2
    assert "wfgr_test" not in str(error.call_args_list)


def test_create_empty_usage_dict(usage_collector_with_mocked_threads):
    # given
    usage_default_dict = usage_collector_with_mocked_threads.empty_usage_dict(
        exec_session_id="exec_session_id"
    )

    # when
    fake_api_key_hash = sha256_hash("fake_api_key", length=-1)
    usage_default_dict[fake_api_key_hash]["category:fake_id"]

    # then
    assert json.dumps(usage_default_dict) == json.dumps(
        {
            fake_api_key_hash: {
                "category:fake_id": {
                    "timestamp_start": None,
                    "timestamp_stop": None,
                    "exec_session_id": "exec_session_id",
                    "hostname": "",
                    "ip_address_hash": "",
                    "processed_frames": 0,
                    "fps": 0,
                    "source_duration": 0,
                    "category": "",
                    "resource_id": "",
                    "resource_details": "{}",
                    "hosted": LAMBDA,
                    "api_key_hash": "",
                    "is_gpu_available": False,
                    "api_key_hash": "",
                    "python_version": sys.version.split()[0],
                    "inference_version": inference_version,
                    "enterprise": False,
                    "execution_duration": 0,
                    "megapixel_buckets": {},
                }
            }
        }
    )


def test_merge_usage_dicts_raises_on_mismatched_resource_id():
    # given
    usage_payload_1 = {"resource_id": "some"}
    usage_payload_2 = {"resource_id": "other"}

    with pytest.raises(ValueError):
        merge_usage_dicts(d1=usage_payload_1, d2=usage_payload_2)


@pytest.mark.parametrize("queue_size", [1, 2, 10])
def test_full_usage_queue_preserves_batches_across_repeated_saturation(
    usage_collector_with_mocked_threads, monkeypatch, queue_size
):
    class NonBlockingQueue(Queue):
        def put(self, item, block=True, timeout=None):
            # Turn a would-be deadlock into a deterministic test failure.
            super().put(item, block=False)

    collector = usage_collector_with_mocked_threads
    monkeypatch.setattr(collector, "_queue", NonBlockingQueue(maxsize=queue_size))

    for cycle in range(2):
        expected = {}
        for index in range(4 * queue_size + 1):
            # Revisit identities to check aggregation, while keeping more
            # distinct sessions and outcomes than the queue can hold.
            session = f"cycle-{cycle}-session-{index % (queue_size + 1)}"
            api_key = f"test-key-{index % 2}"
            fps = index % 2
            key = usage_key(
                "model", "test-model", outcome="error" if index % 3 else "success"
            )
            row = {
                "resource_id": "test-model",
                "api_key_hash": api_key,
                "exec_session_id": session,
                "fps": fps,
                "processed_frames": 1,
                "source_duration": 1,
                "execution_duration": 2,
            }
            identity = (api_key, key, session, bool(fps))
            expected[identity] = expected.get(identity, 0) + 1
            collector._enqueue_payload({api_key: {key: row}})

        payloads = collector._dump_usage_queue_with_lock()
        assert collector._queue.empty()
        actual = {}
        for payload in payloads:
            for api_key, rows in payload.items():
                for key, row in rows.items():
                    identity = (api_key, key, row["exec_session_id"], bool(row["fps"]))
                    frames = row["processed_frames"]
                    assert row["source_duration"] == frames
                    assert row["execution_duration"] == 2 * frames
                    actual[identity] = actual.get(identity, 0) + frames
        assert actual == expected


def test_merge_usage_dicts_merge_with_empty():
    # given
    usage_payload_1 = {
        "resource_id": "some",
        "api_key_hash": "some",
        "timestamp_start": 1721032989934855000,
        "timestamp_stop": 1721032989934855001,
        "processed_frames": 1,
        "source_duration": 1,
        "execution_duration": 0,
    }
    usage_payload_2 = {"resource_id": "some", "api_key_hash": "some"}

    assert merge_usage_dicts(d1=usage_payload_1, d2=usage_payload_2) == usage_payload_1
    assert merge_usage_dicts(d1=usage_payload_2, d2=usage_payload_1) == usage_payload_1


def test_merge_usage_dicts():
    # given
    usage_payload_1 = {
        "resource_id": "some",
        "api_key_hash": "some",
        "timestamp_start": 1721032989934855000,
        "timestamp_stop": 1721032989934855001,
        "processed_frames": 1,
        "source_duration": 1,
    }
    usage_payload_2 = {
        "resource_id": "some",
        "api_key_hash": "some",
        "timestamp_start": 1721032989934855002,
        "timestamp_stop": 1721032989934855003,
        "processed_frames": 1,
        "source_duration": 1,
    }

    assert merge_usage_dicts(d1=usage_payload_1, d2=usage_payload_2) == {
        "resource_id": "some",
        "api_key_hash": "some",
        "timestamp_start": 1721032989934855000,
        "timestamp_stop": 1721032989934855003,
        "processed_frames": 2,
        "source_duration": 2,
        "execution_duration": 0,
    }


def test_get_api_key_usage_containing_resource_with_no_payload_containing_api_key():
    # given
    usage_payloads = [
        {
            "": {
                "": {
                    "api_key_hash": "",
                    "resource_id": None,
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
    ]

    # when
    api_key_usage_with_resource = get_api_key_usage_containing_resource(
        api_key_hash="fake", usage_payloads=usage_payloads
    )

    # then
    assert api_key_usage_with_resource is None


def test_get_api_key_usage_containing_resource_with_no_payload_containing_resource_for_given_api_key():
    # given
    usage_payloads = [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
            "": {
                "": {
                    "api_key_hash": "",
                    "resource_id": None,
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
    ]

    # when
    api_key_usage_with_resource = get_api_key_usage_containing_resource(
        api_key_hash="fake_api2_hash", usage_payloads=usage_payloads
    )

    # then
    assert api_key_usage_with_resource is None


def test_get_api_key_usage_containing_resource():
    # given
    usage_payloads = [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
        {
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
    ]

    # when
    api_key_usage_with_resource = get_api_key_usage_containing_resource(
        api_key_hash="fake_api2_hash", usage_payloads=usage_payloads
    )

    # then
    assert api_key_usage_with_resource == {
        "api_key_hash": "fake_api2_hash",
        "resource_id": "resource1",
        "timestamp_start": 1721032989934855002,
        "timestamp_stop": 1721032989934855003,
        "processed_frames": 1,
        "source_duration": 1,
    }


def test_zip_usage_payloads():
    dumped_usage_payloads = [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 2,
                },
                "resource3": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
            },
        },
        {
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 3,
                },
                "resource3": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 4,
                },
            },
        },
    ]

    # when
    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    # then
    assert zipped_usage_payloads == [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 2,
                    "source_duration": 2,
                    "execution_duration": 3,
                },
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
                "resource3": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 2,
                    "source_duration": 2,
                    "execution_duration": 4,
                },
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 1,
                },
                "resource3": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 4,
                },
            },
        },
    ]


def test_zip_usage_payloads_keeps_billing_and_outcome_buckets_separate():
    def make_payload(key, billable, error=None):
        resource_details = {"billable": billable}
        if error is not None:
            resource_details["error"] = error
        return {
            "fake_api_hash": {
                key: {
                    "api_key_hash": "fake_api_hash",
                    "resource_id": "workspace/model",
                    "category": "request",
                    "resource_details": json.dumps(resource_details),
                    "exec_session_id": "session-1",
                    "timestamp_start": 1,
                    "timestamp_stop": 2,
                    "processed_frames": 1,
                    "source_duration": 0,
                    "execution_duration": 0.5,
                }
            }
        }

    billable_key = usage_key("request", "workspace/model")
    non_billable_key = usage_key("request", "workspace/model", billable=False)
    error_key = usage_key("request", "workspace/model", billable=False, outcome="error")
    payloads = zip_usage_payloads(
        usage_payloads=[
            make_payload(billable_key, True),
            make_payload(non_billable_key, False),
            make_payload(error_key, False, error="request failed"),
        ]
    )

    assert len(payloads) == 1
    merged = payloads[0]["fake_api_hash"]
    assert set(merged) == {billable_key, non_billable_key, error_key}
    assert all(row["processed_frames"] == 1 for row in merged.values())
    assert all(row["execution_duration"] == 0.5 for row in merged.values())


def test_zip_usage_payloads_with_system_info_missing_resource_id_and_no_resource_id_was_collected():
    dumped_usage_payloads = [
        {
            "api1": {
                "": {
                    "api_key_hash": "api1",
                    "resource_id": "",
                    "timestamp_start": 1721032989934855000,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                    "execution_duration": 0,
                },
            },
        },
        {
            "api2": {
                "resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 0,
                },
            },
        },
    ]

    # when
    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    # then
    assert zipped_usage_payloads == [
        {
            "api2": {
                "resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "execution_duration": 0,
                },
            },
        },
        {
            "api1": {
                "": {
                    "api_key_hash": "api1",
                    "resource_id": "",
                    "timestamp_start": 1721032989934855000,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                    "execution_duration": 0,
                },
            },
        },
    ]


def test_zip_usage_payloads_with_system_info_missing_resource_id():
    dumped_usage_payloads = [
        {
            "api2": {
                "": {
                    "api_key_hash": "api2",
                    "resource_id": "",
                    "timestamp_start": 1721032989934855000,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                },
            },
        },
        {
            "api2": {
                "fake:resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "category": "fake",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
    ]

    # when
    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    # then
    assert zipped_usage_payloads == [
        {
            "api2": {
                "fake:resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "category": "fake",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                    "execution_duration": 0,
                },
            },
        },
    ]


def test_zip_usage_payloads_with_system_info_missing_resource_id_and_api_key():
    dumped_usage_payloads = [
        {
            "api2": {
                "": {
                    "api_key_hash": "api2",
                    "resource_id": "",
                    "timestamp_start": 1721032989934855000,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                },
            },
        },
        {
            "api2": {
                "fake:resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "category": "fake",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                },
            },
        },
    ]

    # when
    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    # then
    assert zipped_usage_payloads == [
        {
            "api2": {
                "fake:resource1": {
                    "api_key_hash": "api2",
                    "resource_id": "resource1",
                    "category": "fake",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "is_gpu_available": False,
                    "python_version": "3.10.0",
                    "inference_version": "10.10.10",
                    "execution_duration": 0,
                },
            },
        },
    ]


def test_zip_usage_payloads_with_different_exec_session_ids():
    dumped_usage_payloads = [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855003,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855003,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 1,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934855003,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856003,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856003,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 1,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934856003,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
            "fake_api3_hash": {
                "resource1": {
                    "api_key_hash": "fake_api3_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934857003,
                    "timestamp_stop": 1721032989934857004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
    ]

    # when
    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    # then
    assert zipped_usage_payloads == [
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855003,
                    "processed_frames": 2,
                    "source_duration": 2,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856003,
                    "processed_frames": 2,
                    "source_duration": 2,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
            "fake_api3_hash": {
                "resource1": {
                    "api_key_hash": "fake_api3_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934857003,
                    "timestamp_stop": 1721032989934857004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource1": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934855003,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
            },
            "fake_api2_hash": {
                "resource1": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource1",
                    "timestamp_start": 1721032989934856003,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 1,
                    "source_duration": 1,
                    "fps": 10,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855000,
                    "timestamp_stop": 1721032989934855001,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934855002,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 2,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
            "fake_api2_hash": {
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856000,
                    "timestamp_stop": 1721032989934856001,
                    "processed_frames": 1,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
                "resource3": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource3",
                    "timestamp_start": 1721032989934856002,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 2,
                    "exec_session_id": "session_1",
                    "execution_duration": 0,
                },
            },
        },
        {
            "fake_api1_hash": {
                "resource2": {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934855003,
                    "timestamp_stop": 1721032989934855004,
                    "processed_frames": 1,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
            },
            "fake_api2_hash": {
                "resource2": {
                    "api_key_hash": "fake_api2_hash",
                    "resource_id": "resource2",
                    "timestamp_start": 1721032989934856003,
                    "timestamp_stop": 1721032989934856004,
                    "processed_frames": 1,
                    "exec_session_id": "session_2",
                    "execution_duration": 0,
                },
            },
        },
    ]


def test_system_info_with_dedicated_deployment_id(usage_collector_with_mocked_threads):
    # given
    system_info = usage_collector_with_mocked_threads.system_info(
        ip_address="w.x.y.z",
        hostname="hostname01",
        dedicated_deployment_id="deployment01",
    )

    # then
    expected_system_info = {
        "hostname": f"deployment01:hostname01",
        "ip_address_hash": hashlib.sha256("w.x.y.z".encode()).hexdigest()[:5],
        "is_gpu_available": False,
    }
    for k, v in expected_system_info.items():
        assert system_info[k] == v


def test_system_info_with_no_dedicated_deployment_id(
    usage_collector_with_mocked_threads,
):
    # given
    system_info = usage_collector_with_mocked_threads.system_info(
        ip_address="w.x.y.z", hostname="hostname01"
    )

    # then
    expected_system_info = {
        "hostname": "5aacc",
        "ip_address_hash": hashlib.sha256("w.x.y.z".encode()).hexdigest()[:5],
        "is_gpu_available": False,
    }
    for k, v in expected_system_info.items():
        assert system_info[k] == v


def test_system_info_does_not_probe_network_in_offline_mode(
    usage_collector_with_mocked_threads,
):
    with mock.patch(
        "inference.usage_tracking.collector.OFFLINE_MODE", True
    ), mock.patch(
        "inference.usage_tracking.collector.socket.gethostbyname"
    ) as gethostbyname_mock, mock.patch(
        "inference.usage_tracking.collector.socket.socket"
    ) as socket_mock:
        system_info = usage_collector_with_mocked_threads.system_info(
            hostname="hostname01"
        )

    assert (
        system_info["ip_address_hash"]
        == hashlib.sha256("127.0.0.1".encode()).hexdigest()[:5]
    )
    gethostbyname_mock.assert_not_called()
    socket_mock.assert_not_called()


def test_record_malformed_usage(usage_collector_with_mocked_threads):
    # given
    collector = usage_collector_with_mocked_threads

    # when
    collector.record_usage(
        source=None,
        category="model",
        frames=None,
        api_key="fake",
        resource_details=None,
        resource_id=None,
        inference_test_run=None,
        fps=None,
    )

    # then
    api_key = "fake"
    assert api_key in collector._usage
    key = usage_key("model", "None")
    assert key in collector._usage[api_key]
    assert collector._usage[api_key][key]["processed_frames"] == 0
    assert collector._usage[api_key][key]["fps"] == 0
    assert collector._usage[api_key][key]["source_duration"] == 0
    assert collector._usage[api_key][key]["category"] == "model"
    assert collector._usage[api_key][key]["resource_id"] == None
    assert collector._usage[api_key][key]["resource_details"] == "{}"
    assert collector._usage[api_key][key]["api_key_hash"] == api_key


def test_record_usage_is_noop_in_offline_mode(usage_collector_with_mocked_threads):
    collector = usage_collector_with_mocked_threads

    with mock.patch(
        "inference.usage_tracking.collector.OFFLINE_MODE", True
    ), mock.patch.object(collector, "record_system_info") as record_system_info:
        collector.record_usage(
            source="test",
            category="model",
            api_key="fake",
        )

    record_system_info.assert_not_called()
    assert not collector._usage


def test_flush_queue_preserves_preexisting_records_in_offline_mode(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    persisted_payload = {"preexisting": {"resource": {"processed_frames": 1}}}
    collector._queue = Queue()
    collector._queue.put(persisted_payload)

    with mock.patch(
        "inference.usage_tracking.collector.OFFLINE_MODE", True
    ), mock.patch.object(collector, "_offload_to_api") as offload_to_api:
        collector._flush_queue()

    assert collector._queue.qsize() == 1
    assert collector._queue.get_nowait() is persisted_payload
    offload_to_api.assert_not_called()


def test_update_usage_payload_preserves_billable_on_cache_miss(
    usage_collector_with_mocked_threads,
):
    """Regression: _update_usage_payload used to overwrite the passed-in
    resource_details with {} when the (api_key, category, resource_id) slot
    was empty, dropping billable=True off outbound payloads. Downstream
    parsers then coerced the missing flag into billable=false.
    """
    # given
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "sam3/sam3_final"
    resource_details = {"billable": True, "source": "workflow-execution"}

    collector.record_system_info()

    # when — _update_usage_payload called without prior record_resource_details
    # (cache miss path)
    collector._update_usage_payload(
        source="test",
        category="model",
        frames=1,
        api_key=api_key,
        resource_details=resource_details,
        resource_id=resource_id,
    )

    # then — billable must still be in the serialized resource_details
    api_key_hash = collector._calculate_api_key_hash(api_key=api_key)
    recorded = collector._usage[api_key_hash][
        usage_key("model", resource_id, source="workflow-execution")
    ]
    parsed = json.loads(recorded["resource_details"])
    assert parsed.get("billable") is True
    assert parsed.get("source") == "workflow-execution"


@pytest.mark.parametrize(
    "billable_order",
    [
        (True, False),
        (False, True),
    ],
)
def test_record_usage_separates_billable_and_non_billable_buckets(
    usage_collector_with_mocked_threads,
    billable_order,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"

    for billable in billable_order:
        collector.record_usage(
            source="test",
            category="request",
            frames=1,
            api_key=api_key,
            resource_details={"billable": billable},
            resource_id=resource_id,
            execution_duration=0.5,
        )

    usage = collector._usage[api_key]
    billable_key = usage_key("request", resource_id, billable=True)
    non_billable_key = usage_key("request", resource_id, billable=False)

    assert set(usage) == {billable_key, non_billable_key}
    assert usage[billable_key]["processed_frames"] == 1
    assert usage[billable_key]["execution_duration"] == 0.5
    assert json.loads(usage[billable_key]["resource_details"])["billable"] is True
    assert usage[non_billable_key]["processed_frames"] == 1
    assert usage[non_billable_key]["execution_duration"] == 0.5
    assert json.loads(usage[non_billable_key]["resource_details"])["billable"] is False


def test_record_usage_separates_success_and_error_buckets(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"

    collector.record_usage(
        source="test",
        category="request",
        api_key=api_key,
        resource_details={"billable": False},
        resource_id=resource_id,
    )
    collector.record_usage(
        source="test",
        category="request",
        api_key=api_key,
        resource_details={"billable": False, "error": "request failed"},
        resource_id=resource_id,
    )

    usage = collector._usage[api_key]
    success_key = usage_key("request", resource_id, billable=False)
    error_key = usage_key("request", resource_id, billable=False, outcome="error")

    assert set(usage) == {success_key, error_key}
    assert "error" not in json.loads(usage[success_key]["resource_details"])
    assert json.loads(usage[error_key]["resource_details"])["error"] == (
        "request failed"
    )


def test_record_usage_bounds_unstructured_errors_to_generic_bucket(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"

    for error in ("WorkflowSyntaxError: bad step", "CudaOOMError: out of memory"):
        collector.record_usage(
            source="test",
            category="request",
            api_key=api_key,
            resource_details={"billable": True, "error": error},
            resource_id=resource_id,
        )

    usage = collector._usage[api_key]
    syntax_key = usage_key(
        "request",
        resource_id,
        billable=True,
        outcome="error",
        error_type="unknown",
    )

    assert set(usage) == {syntax_key}
    assert usage[syntax_key]["processed_frames"] == 2
    assert json.loads(usage[syntax_key]["resource_details"])["error"] in {
        "WorkflowSyntaxError: bad step",
        "CudaOOMError: out of memory",
    }


def test_record_usage_separates_structured_error_types_into_own_buckets(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"

    for error_type in ("WorkflowSyntaxError", "CudaOOMError"):
        collector.record_usage(
            source="test",
            category="request",
            api_key=api_key,
            resource_details={
                "billable": True,
                "error": f"{error_type}: request failed",
                "error_type": error_type,
            },
            resource_id=resource_id,
        )

    usage = collector._usage[api_key]
    syntax_key = usage_key(
        "request",
        resource_id,
        billable=True,
        outcome="error",
        error_type="WorkflowSyntaxError",
    )
    oom_key = usage_key(
        "request",
        resource_id,
        billable=True,
        outcome="error",
        error_type="CudaOOMError",
    )

    assert set(usage) == {syntax_key, oom_key}
    assert all(row["processed_frames"] == 1 for row in usage.values())


def test_record_usage_bounds_invalid_error_metadata_to_generic_bucket(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"
    collector.record_usage(
        source="test",
        category="request",
        api_key=api_key,
        resource_details={
            "billable": True,
            "error": "request failed",
            "error_type": "dynamic error message with spaces",
            "error_status_code": 999,
        },
        resource_id=resource_id,
    )

    key = usage_key(
        "request",
        resource_id,
        billable=True,
        outcome="error",
        error_type="unknown",
    )
    assert set(collector._usage[api_key]) == {key}
    details = json.loads(collector._usage[api_key][key]["resource_details"])
    assert details["error_type"] == "unknown"
    assert "error_status_code" not in details


def test_record_usage_normalizes_error_metadata_before_deriving_resource_id(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_details = {
        "billable": True,
        "error": "request failed",
        "error_type": "dynamic error message with spaces",
        "error_status_code": 999,
    }
    normalized_resource_details = {
        "billable": True,
        "error": "request failed",
        "error_type": "unknown",
    }
    expected_resource_id = collector._calculate_resource_hash(
        normalized_resource_details
    )

    collector.record_resource_details(
        category="request",
        resource_details=resource_details,
        api_key=api_key,
    )
    collector.record_usage(
        source="test",
        category="request",
        api_key=api_key,
        resource_details=resource_details,
    )

    key = usage_key(
        "request",
        expected_resource_id,
        billable=True,
        outcome="error",
        error_type="unknown",
    )
    assert set(collector._usage[api_key]) == {key}
    assert len(collector._resource_details[api_key]) == 1
    assert json.loads(collector._usage[api_key][key]["resource_details"]) == (
        normalized_resource_details
    )


def test_resource_details_cache_separates_billing_partitions(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"
    collector.record_system_info()

    collector.record_resource_details(
        category="request",
        resource_details={"billable": False, "source_info": "non-billable"},
        resource_id=resource_id,
        api_key=api_key,
    )
    collector.record_resource_details(
        category="request",
        resource_details={"billable": True, "source_info": "billable"},
        resource_id=resource_id,
        api_key=api_key,
    )

    # Simulate the non-billable request reading after the billable request wrote
    # its cache entry. It must still use its own partition and request metadata.
    collector._update_usage_payload(
        source="test",
        category="request",
        api_key=api_key,
        resource_details={"billable": False, "source_info": "non-billable"},
        resource_id=resource_id,
    )

    assert len(collector._resource_details[api_key]) == 2
    key = usage_key("request", resource_id, billable=False, source_info="non-billable")
    details = json.loads(collector._usage[api_key][key]["resource_details"])
    assert details == {"billable": False, "source_info": "non-billable"}


def test_current_request_details_override_cached_values(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "workspace/model"
    collector.record_system_info()
    collector.record_resource_details(
        category="request",
        resource_details={"billable": True, "source_info": "cached"},
        resource_id=resource_id,
        api_key=api_key,
    )

    collector._update_usage_payload(
        source="test",
        category="request",
        api_key=api_key,
        resource_details={"billable": True, "source_info": "current"},
        resource_id=resource_id,
    )

    key = usage_key("request", resource_id, source_info="current")
    details = json.loads(collector._usage[api_key][key]["resource_details"])
    assert details["source_info"] == "current"


def test_record_usage_with_exception(usage_collector_with_mocked_threads):
    # given
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="model")
    def test_func(api_key="test_key"):
        raise Exception("test exception")

    # when
    with pytest.raises(Exception, match="test exception"):
        test_func()

    # then
    assert len(usage_collector._usage) == 1
    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="Exception",
    )
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["billable"] is True
    assert details["error"] == "Exception: test exception"
    assert details["error_type"] == "Exception"
    assert "error_status_code" not in details


def _decorated_fake_model(usage_collector):
    """A model class whose ``infer`` records a usage row of its own."""

    class FakeModel:
        api_key = "test_key"
        model_id = "yolov11n-640"

        @usage_collector(category="model")
        def infer(self, image, **kwargs):
            return "ok"

    return FakeModel


class _FakeRequest:
    api_key = "test_key"
    model_id = "yolov11n-640"


def _billable_flag(usage_collector, key):
    return json.loads(usage_collector._usage["test_key"][key]["resource_details"])[
        "billable"
    ]


def test_authenticated_opt_out_marks_request_workflow_and_model_rows_non_billable(
    usage_collector_with_mocked_threads,
    configured_service_secret,
):
    """The route decorator is the only place billing intent is read.

    Neither nested decorator is told anything about billing - the workflow runs
    a model it built itself - so all three rows can only agree by inheriting the
    request's context. The nested workflow decorator must inherit the outbound
    forwarding authority the same way, for the remote model calls a real block
    would make from inside it.
    """
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)
    seen = {}

    @usage_collector(category="workflows")
    def run_workflow(workflow, api_key="test_key"):
        seen["outbound_in_workflow"] = outbound_service_secret.get()
        fake_model().infer("img")
        return "ok"

    @usage_collector(category="request")
    def handler(
        workflow_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        return run_workflow(None, usage_workflow_id="workflow-1")

    class FakeWorkflowRequest:
        api_key = "test_key"
        workflow_id = "workflow-1"

    handler(
        FakeWorkflowRequest(),
        countinference=False,
        service_secret=configured_service_secret,
    )

    assert (
        _billable_flag(
            usage_collector, usage_key("request", "workflow-1", billable=False)
        )
        is False
    )
    assert (
        _billable_flag(
            usage_collector, usage_key("workflows", "workflow-1", billable=False)
        )
        is False
    )
    assert (
        _billable_flag(
            usage_collector, usage_key("model", "yolov11n-640", billable=False)
        )
        is False
    )
    assert seen["outbound_in_workflow"] == configured_service_secret
    assert outbound_service_secret.get() is None


def test_opt_out_with_the_secondary_value_forwards_the_primary_value(
    usage_collector_with_mocked_threads,
    configured_service_secret,
    monkeypatch,
):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET_SECONDARY", "n3w")
    usage_collector = usage_collector_with_mocked_threads
    seen = {}

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        seen["outbound_inside"] = outbound_service_secret.get()
        return "ok"

    handler(_FakeRequest(), countinference=False, service_secret="n3w")

    assert seen["outbound_inside"] == configured_service_secret
    assert outbound_service_secret.get() is None


def test_async_authenticated_opt_out_marks_nested_call_non_billable_and_forwards_outbound_authority(
    usage_collector_with_mocked_threads,
    configured_service_secret,
):
    """Async mirror of the nesting guarantee above.

    The async wrapper binds local suppression and publishes outbound
    forwarding authority the same way the sync one does; a nested async
    decorated call with no billing arguments of its own has to inherit both.
    """
    usage_collector = usage_collector_with_mocked_threads
    usage_collector._async_lock = None
    seen = {}

    class FakeAsyncModel:
        api_key = "test_key"
        model_id = "yolov11n-640"

        @usage_collector(category="model")
        async def infer(self, image, **kwargs):
            seen["suppressed_in_model"] = usage_billing_suppressed.get()
            seen["outbound_in_model"] = outbound_service_secret.get()
            return "ok"

    @usage_collector(category="request")
    async def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        return await FakeAsyncModel().infer("img")

    asyncio.run(
        handler(
            _FakeRequest(),
            countinference=False,
            service_secret=configured_service_secret,
        )
    )

    assert seen["suppressed_in_model"] is True
    assert seen["outbound_in_model"] == configured_service_secret
    assert (
        _billable_flag(
            usage_collector, usage_key("model", "yolov11n-640", billable=False)
        )
        is False
    )
    assert usage_billing_suppressed.get() is False
    assert outbound_service_secret.get() is None


@pytest.mark.parametrize(
    "service_secret", [None, "not-the-secret"], ids=["missing", "invalid"]
)
def test_unauthenticated_opt_out_leaves_rows_billable(
    usage_collector_with_mocked_threads,
    configured_service_secret,
    service_secret,
):
    # An unprovable countinference=false is ignored rather than rejected: it
    # must not become a new way for an inference request to fail.
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        return fake_model().infer("img")

    result = handler(
        _FakeRequest(), countinference=False, service_secret=service_secret
    )

    assert result == "ok"
    assert _billable_flag(usage_collector, usage_key("request", "yolov11n-640")) is True
    assert _billable_flag(usage_collector, usage_key("model", "yolov11n-640")) is True
    # An unauthenticated opt-out must never gain remote forwarding authority.
    assert outbound_service_secret.get() is None


def test_rows_stay_billable_when_countinference_is_omitted(
    usage_collector_with_mocked_threads,
    configured_service_secret,
):
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        return fake_model().infer("img")

    handler(_FakeRequest())

    assert _billable_flag(usage_collector, usage_key("request", "yolov11n-640")) is True
    assert _billable_flag(usage_collector, usage_key("model", "yolov11n-640")) is True


@pytest.mark.parametrize("usage_billable", [True, False])
def test_workflow_row_honours_usage_billable(
    usage_collector_with_mocked_threads,
    usage_billable,
):
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="workflows")
    def run_workflow(workflow, api_key="test_key"):
        return "ok"

    run_workflow(None, usage_billable=usage_billable, usage_workflow_id="workflow-1")

    key = usage_key("workflows", "workflow-1", billable=usage_billable)
    assert _billable_flag(usage_collector, key) is usage_billable


def test_explicit_usage_billable_false_suppresses_nested_rows(
    usage_collector_with_mocked_threads,
):
    # Direct/native callers pass usage_billable=False instead of query
    # parameters; the row they suppress must take everything below it with it.
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)

    @usage_collector(category="workflows")
    def run_workflow(workflow, api_key="test_key"):
        fake_model().infer("img")
        return "ok"

    run_workflow(None, usage_workflow_id="workflow-1", usage_billable=False)

    assert (
        _billable_flag(
            usage_collector, usage_key("workflows", "workflow-1", billable=False)
        )
        is False
    )
    assert (
        _billable_flag(
            usage_collector, usage_key("model", "yolov11n-640", billable=False)
        )
        is False
    )
    # Explicit usage_billable=False suppresses locally but gains no remote
    # forwarding authority without a valid service secret alongside it.
    assert outbound_service_secret.get() is None


def test_explicit_usage_billable_true_cannot_lift_inherited_suppression(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="model")
    def infer(image, api_key="test_key"):
        return "ok"

    with inherited_suppression():
        infer("img", usage_billable=True)

    key = usage_key("model", "unknown", billable=False)
    assert _billable_flag(usage_collector, key) is False


def test_billing_scope_reaches_models_run_on_step_worker_threads():
    """Steps run on a ThreadPoolExecutor, which does not inherit ContextVars.

    `run_steps_in_parallel` snapshots the caller's context and re-enters it in
    each worker; this asserts the billing scope actually carries the decision
    across that boundary through the generic mechanism (not a billing-specific
    rebind).
    """
    from inference.core.workflows.execution_engine.v1.executor.utils import (
        run_steps_in_parallel,
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        seen_without_scope = executor.submit(usage_billing_suppressed.get).result()

        with inherited_suppression():
            seen_with_scope = run_steps_in_parallel(
                steps=[usage_billing_suppressed.get],
                max_workers=1,
                executor=executor,
            )[0]

        # A reused worker must not keep the previous request's decision.
        seen_after_reuse = run_steps_in_parallel(
            steps=[usage_billing_suppressed.get],
            max_workers=1,
            executor=executor,
        )[0]

    assert seen_without_scope is False
    assert seen_with_scope is True
    assert seen_after_reuse is False
    assert usage_billing_suppressed.get() is False


def test_standalone_model_infer_defaults_to_billable(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)

    fake_model().infer("img")

    assert _billable_flag(usage_collector, usage_key("model", "yolov11n-640")) is True


@pytest.mark.parametrize("fails", [False, True], ids=["success", "error"])
def test_sync_wrapper_resets_billing_context(
    usage_collector_with_mocked_threads,
    configured_service_secret,
    fails,
):
    usage_collector = usage_collector_with_mocked_threads
    seen = {}

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        seen["inside"] = usage_billing_suppressed.get()
        seen["outbound_inside"] = outbound_service_secret.get()
        if fails:
            raise RuntimeError("request failure")
        return "ok"

    def call():
        return handler(
            _FakeRequest(),
            countinference=False,
            service_secret=configured_service_secret,
        )

    if fails:
        with pytest.raises(RuntimeError, match="request failure"):
            call()
    else:
        call()

    assert seen["inside"] is True
    assert seen["outbound_inside"] == configured_service_secret
    assert usage_billing_suppressed.get() is False
    assert outbound_service_secret.get() is None


@pytest.mark.parametrize("fails", [False, True], ids=["success", "error"])
def test_async_wrapper_resets_billing_context(
    usage_collector_with_mocked_threads,
    configured_service_secret,
    fails,
):
    usage_collector = usage_collector_with_mocked_threads
    usage_collector._async_lock = None
    seen = {}

    @usage_collector(category="request")
    async def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        seen["inside"] = usage_billing_suppressed.get()
        seen["outbound_inside"] = outbound_service_secret.get()
        if fails:
            raise RuntimeError("request failure")
        return "ok"

    async def scenario():
        coroutine = handler(
            _FakeRequest(),
            countinference=False,
            service_secret=configured_service_secret,
        )
        if fails:
            with pytest.raises(RuntimeError, match="request failure"):
                await coroutine
        else:
            await coroutine
        return usage_billing_suppressed.get()

    assert asyncio.run(scenario()) is False
    assert seen["inside"] is True
    assert seen["outbound_inside"] == configured_service_secret
    assert outbound_service_secret.get() is None


def test_concurrent_requests_with_opposite_billing_intent_stay_isolated(
    usage_collector_with_mocked_threads,
    configured_service_secret,
):
    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)
    # Hold both requests inside their decorated scope at the same time, so an
    # unscoped (process-global) decision would have to leak between them.
    both_inside = threading.Barrier(2, timeout=5)

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        service_secret=None,
        api_key="test_key",
    ):
        both_inside.wait()
        fake_model().infer("img")
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                handler,
                _FakeRequest(),
                countinference=countinference,
                service_secret=configured_service_secret,
            )
            for countinference in (False, True)
        ]
        for future in futures:
            future.result()

    for category in ("request", "model"):
        assert (
            _billable_flag(usage_collector, usage_key(category, "yolov11n-640")) is True
        )
        assert (
            _billable_flag(
                usage_collector, usage_key(category, "yolov11n-640", billable=False)
            )
            is False
        )


@pytest.mark.parametrize("countinference", [True, False])
def test_request_exception_preserves_countinference_intent(
    usage_collector_with_mocked_threads,
    configured_service_secret,
    countinference,
):
    usage_collector = usage_collector_with_mocked_threads

    class FakeRequest:
        api_key = "test_key"
        model_id = "workspace/model"

    @usage_collector(category="request")
    def test_func(
        request, countinference=True, service_secret=None, api_key="test_key"
    ):
        raise RuntimeError("request failure")

    with pytest.raises(RuntimeError, match="request failure"):
        test_func(
            FakeRequest(),
            countinference=countinference,
            service_secret=configured_service_secret,
        )

    key = usage_key(
        "request",
        "workspace/model",
        billable=countinference,
        outcome="error",
        error_type="RuntimeError",
    )
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["billable"] is countinference
    assert details["error"] == "RuntimeError: request failure"
    assert details["error_type"] == "RuntimeError"


def test_returned_http_error_response_records_error_outcome(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    class ErrorResponse:
        status_code = 422

    @usage_collector(category="model")
    def test_func(api_key="test_key"):
        return ErrorResponse()

    response = test_func()

    assert response.status_code == 422
    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="HTTPResponseError",
        error_status_code=422,
    )
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["billable"] is True
    assert details["error"] == "HTTPResponseError422: response returned status 422"
    assert details["error_type"] == "HTTPResponseError"
    assert details["error_status_code"] == 422


def _platform_401(error_type, message):
    """RoboflowAPINotAuthorizedError as wrap_roboflow_api_errors raises it: from
    the HTTPError, whose response carries the platform's error body."""
    response = mock.MagicMock(status_code=401)
    response.json.return_value = {"error": {"message": message, "type": error_type}}
    try:
        raise requests.exceptions.HTTPError(response=response)
    except requests.exceptions.HTTPError as http_error:
        try:
            raise RoboflowAPINotAuthorizedError(
                "Unauthorized access to roboflow API"
            ) from http_error
        except RoboflowAPINotAuthorizedError as error:
            return error


def _refused_key():
    return _platform_401(
        "OAuthException", "This API key does not exist (or has been revoked)."
    )


def test_request_refused_for_its_credential_records_no_usage(
    usage_collector_with_mocked_threads,
):
    """Regression: a request whose API key the platform answered 401 for was
    recorded as error usage under that key, and the usage endpoint refuses
    rows under that same key, so the row could never be delivered.
    """
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="request")
    def direct(api_key="revoked-key"):
        raise _refused_key()

    @usage_collector(category="request")
    def wrapped_in_workflow_step(api_key="revoked-key"):
        raise ClientCausedStepExecutionError(
            block_id="model",
            status_code=401,
            public_message="model step failed",
            context="workflow_execution | step_execution",
            inner_error=_refused_key(),
        )

    @usage_collector(category="request")
    async def direct_async(api_key="revoked-key"):
        raise _refused_key()

    with pytest.raises(RoboflowAPINotAuthorizedError):
        direct()
    with pytest.raises(ClientCausedStepExecutionError):
        wrapped_in_workflow_step()
    with pytest.raises(RoboflowAPINotAuthorizedError):
        asyncio.run(direct_async())

    assert not usage_collector._usage.get("revoked-key")


def test_errors_that_do_not_refuse_the_credential_are_still_recorded(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="request")
    def forbidden(api_key="valid-key"):
        raise RoboflowAPIForbiddenError("missing scope")

    @usage_collector(category="request")
    def refused_under_assume_identity(api_key="valid-key"):
        raise _refused_key()

    @usage_collector(category="request")
    def workspace_billing_restricted(api_key="valid-key"):
        # validateWorkspaceAccess: the key is accepted, the workspace is not,
        # and /usage/inference does not run that check.
        raise _platform_401(
            "AccessException", "Access to this workspace has been restricted"
        )

    @usage_collector(category="request")
    def no_platform_body(api_key="valid-key"):
        raise RoboflowAPINotAuthorizedError("API key does not have access to model")

    @usage_collector(category="request")
    def unreadable_401_body(api_key="valid-key"):
        response = requests.Response()
        response.status_code = 401
        response._content = b"<html>401 Unauthorized</html>"
        try:
            raise requests.exceptions.HTTPError(response=response)
        except requests.exceptions.HTTPError as http_error:
            raise RoboflowAPINotAuthorizedError(
                "Unauthorized access to roboflow API"
            ) from http_error

    with pytest.raises(RoboflowAPIForbiddenError):
        forbidden()
    with pytest.raises(RoboflowAPINotAuthorizedError):
        workspace_billing_restricted()
    with pytest.raises(RoboflowAPINotAuthorizedError):
        no_platform_body()
    with pytest.raises(RoboflowAPINotAuthorizedError):
        unreadable_401_body()
    token = assume_identity_authorised_workspace_db_id.set("workspace-db-id")
    try:
        with pytest.raises(RoboflowAPINotAuthorizedError):
            refused_under_assume_identity()
    finally:
        assume_identity_authorised_workspace_db_id.reset(token)

    recorded_error_types = [
        json.loads(row["resource_details"])["error_type"]
        for row in usage_collector._usage["valid-key"].values()
    ]
    assert sorted(recorded_error_types) == [
        "RoboflowAPIForbiddenError",
        "RoboflowAPINotAuthorizedError",
    ]
    rows = list(usage_collector._usage["valid-key"].values())
    assert sum(row["processed_frames"] for row in rows) == 5


def test_wrapped_remote_http_errors_are_partitioned_by_status_code(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="request")
    def test_func(status_code, api_key="test_key"):
        inner_error = HTTPCallErrorError(
            description="remote request failed",
            status_code=status_code,
            api_message=None,
        )
        raise ClientCausedStepExecutionError(
            block_id="model",
            status_code=status_code,
            public_message="remote workflow step failed",
            context="workflow_execution | step_execution",
            inner_error=inner_error,
        )

    for status_code in (402, 403):
        with pytest.raises(ClientCausedStepExecutionError):
            test_func(status_code)

    usage = usage_collector._usage["test_key"]
    payment_required_key = usage_key(
        "request",
        "unknown",
        billable=True,
        outcome="error",
        error_type="HTTPCallErrorError",
        error_status_code=402,
    )
    forbidden_key = usage_key(
        "request",
        "unknown",
        billable=True,
        outcome="error",
        error_type="HTTPCallErrorError",
        error_status_code=403,
    )

    assert set(usage) == {payment_required_key, forbidden_key}
    assert (
        json.loads(usage[payment_required_key]["resource_details"])["error_status_code"]
        == 402
    )
    assert (
        json.loads(usage[forbidden_key]["resource_details"])["error_status_code"] == 403
    )


def _vllm_client_with_mocked_session() -> VLLMClient:
    client = VLLMClient(base_url="http://vllm-test:8000", request_timeout_s=5)
    client._session = mock.MagicMock()
    return client


@pytest.mark.parametrize(
    "transport_error, expected_status_code",
    [
        (requests.exceptions.ReadTimeout("read timed out"), 504),
        (requests.exceptions.ConnectTimeout("connect timed out"), 504),
        (requests.exceptions.ConnectionError("connection refused"), 503),
    ],
)
def test_vllm_sidecar_connectivity_failure_records_error_status_code(
    usage_collector_with_mocked_threads,
    transport_error,
    expected_status_code,
):
    usage_collector = usage_collector_with_mocked_threads
    client = _vllm_client_with_mocked_session()
    client._session.request.side_effect = transport_error

    @usage_collector(category="model")
    def test_func(api_key="test_key"):
        return client.chat_completion(model="served-model", messages=[])

    with pytest.raises(VLLMConnectionError):
        test_func()

    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="VLLMConnectionError",
        error_status_code=expected_status_code,
    )
    assert set(usage_collector._usage["test_key"]) == {key}
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["error_type"] == "VLLMConnectionError"
    assert details["error_status_code"] == expected_status_code
    assert details["error"].startswith(
        "VLLMConnectionError: Could not reach vLLM sidecar at "
    )


@pytest.mark.parametrize(
    "transport_error, expected_status_code",
    [
        (requests.exceptions.ReadTimeout("read timed out"), 504),
        (requests.exceptions.ConnectionError("connection refused"), 503),
    ],
)
def test_vllm_sidecar_connectivity_failure_in_workflow_step_records_error_status_code(
    usage_collector_with_mocked_threads,
    transport_error,
    expected_status_code,
):
    usage_collector = usage_collector_with_mocked_threads
    client = _vllm_client_with_mocked_session()
    client._session.request.side_effect = transport_error

    @usage_collector(category="workflows")
    def test_func(api_key="test_key"):
        try:
            return client.chat_completion(model="served-model", messages=[])
        except VLLMConnectionError as error:
            raise StepExecutionError(
                block_id="vlm",
                block_type="roboflow_core/qwen3_5vl@v1",
                public_message="Error during execution of step: vlm.",
                context="workflow_execution | step_execution",
                inner_error=error,
            ) from error

    with pytest.raises(StepExecutionError):
        test_func()

    key = usage_key(
        "workflows",
        "unknown",
        billable=True,
        outcome="error",
        error_type="VLLMConnectionError",
        error_status_code=expected_status_code,
    )
    assert set(usage_collector._usage["test_key"]) == {key}
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["error_type"] == "VLLMConnectionError"
    assert details["error_status_code"] == expected_status_code


def test_vllm_sidecar_http_error_keeps_recording_sidecar_status_code(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads
    client = _vllm_client_with_mocked_session()
    client._session.request.return_value = mock.MagicMock(
        status_code=500, text="engine failure"
    )

    @usage_collector(category="model")
    def test_func(api_key="test_key"):
        return client.chat_completion(model="served-model", messages=[])

    with pytest.raises(VLLMHTTPError):
        test_func()

    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="VLLMHTTPError",
        error_status_code=500,
    )
    assert set(usage_collector._usage["test_key"]) == {key}
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["error_type"] == "VLLMHTTPError"
    assert details["error_status_code"] == 500
    assert details["error"] == (
        "VLLMHTTPError: vLLM sidecar returned HTTP 500 for POST /v1/chat/completions"
    )


def test_async_exception_records_error_outcome(usage_collector_with_mocked_threads):
    usage_collector = usage_collector_with_mocked_threads
    usage_collector._async_lock = None

    @usage_collector(category="model")
    async def test_func(api_key="test_key"):
        raise RuntimeError("async failure")

    with pytest.raises(RuntimeError, match="async failure"):
        asyncio.run(test_func())

    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="RuntimeError",
    )
    details = json.loads(usage_collector._usage["test_key"][key]["resource_details"])
    assert details["billable"] is True
    assert details["error"] == "RuntimeError: async failure"
    assert details["error_type"] == "RuntimeError"


def test_record_usage_with_exception_on_GCP(usage_collector_with_mocked_threads):
    # given
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="model")
    def test_func(api_key="test_key"):
        raise Exception("test exception")

    # when
    with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", True):
        with pytest.raises(Exception, match="test exception"):
            test_func()

    # then
    assert len(usage_collector._usage) == 1
    assert "test_key" in usage_collector._usage
    key = usage_key(
        "model",
        "unknown",
        billable=True,
        outcome="error",
        error_type="Exception",
    )
    assert key in usage_collector._usage["test_key"]
    assert (
        json.loads(usage_collector._usage["test_key"][key]["resource_details"]).get(
            "error"
        )
        == "Exception: test exception"
    )


class TestComputeExecutionDuration:
    def test_no_gcp_serverless_returns_raw(self, usage_collector_with_mocked_threads):
        with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", False):
            result = usage_collector_with_mocked_threads._compute_execution_duration(
                0.0, 0.05
            )
        assert result == 0.05

    def test_gcp_serverless_applies_floor_by_default(
        self, usage_collector_with_mocked_threads
    ):
        """When GCP_SERVERLESS=True and apply_duration_minimum is None (SDK not installed),
        the 100ms floor should apply for backwards compatibility."""
        with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", True):
            with mock.patch(
                "inference.usage_tracking.collector.apply_duration_minimum", None
            ):
                result = (
                    usage_collector_with_mocked_threads._compute_execution_duration(
                        0.0, 0.05
                    )
                )
        assert result == 0.1

    def test_gcp_serverless_with_duration_minimum_true_applies_floor(
        self, usage_collector_with_mocked_threads
    ):
        """When GCP_SERVERLESS=True and apply_duration_minimum=True (direct request),
        the 100ms floor should apply."""
        import contextvars

        cv = contextvars.ContextVar("test_apply_duration_minimum", default=False)
        cv.set(True)
        with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", True):
            with mock.patch(
                "inference.usage_tracking.collector.apply_duration_minimum", cv
            ):
                result = (
                    usage_collector_with_mocked_threads._compute_execution_duration(
                        0.0, 0.05
                    )
                )
        assert result == 0.1

    def test_gcp_serverless_with_duration_minimum_false_skips_floor(
        self, usage_collector_with_mocked_threads
    ):
        """When GCP_SERVERLESS=True and apply_duration_minimum=False (remote execution),
        the 100ms floor should NOT apply."""
        import contextvars

        cv = contextvars.ContextVar("test_apply_duration_minimum", default=False)
        cv.set(False)
        with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", True):
            with mock.patch(
                "inference.usage_tracking.collector.apply_duration_minimum", cv
            ):
                result = (
                    usage_collector_with_mocked_threads._compute_execution_duration(
                        0.0, 0.05
                    )
                )
        assert result == 0.05

    def test_gcp_serverless_floor_does_not_reduce_large_values(
        self, usage_collector_with_mocked_threads
    ):
        """When execution takes longer than 100ms, the floor has no effect."""
        import contextvars

        cv = contextvars.ContextVar("test_apply_duration_minimum", default=False)
        cv.set(True)
        with mock.patch("inference.usage_tracking.collector.GCP_SERVERLESS", True):
            with mock.patch(
                "inference.usage_tracking.collector.apply_duration_minimum", cv
            ):
                result = (
                    usage_collector_with_mocked_threads._compute_execution_duration(
                        0.0, 0.25
                    )
                )
        assert result == 0.25


def test_source_info_from_request_object_persisted_into_resource_details(
    usage_collector_with_mocked_threads,
):
    # given - a model whose infer_from_request receives the request object, the way
    # core models (e.g. SAM3) are decorated. source_info lives on the request, not
    # as a top-level kwarg.
    usage_collector = usage_collector_with_mocked_threads

    class FakeRequest:
        api_key = "test_key"
        source = "app"
        source_info = "smartpolySegmentImage"

    @usage_collector(category="model")
    def infer_from_request(request, api_key="test_key"):
        return "ok"

    # when
    infer_from_request(FakeRequest())

    # then
    row = usage_collector._usage["test_key"][
        usage_key("model", "unknown", source="app", source_info="smartpolySegmentImage")
    ]
    resource_details = json.loads(row["resource_details"])
    assert resource_details.get("source_info") == "smartpolySegmentImage"
    # source_info on the request object must NOT leak into roboflow_service_name
    assert row.get("roboflow_service_name") != "smartpolySegmentImage"


def test_env_service_name_preserved_alongside_source_info(
    usage_collector_with_mocked_threads,
):
    # given - a serverless deployment that stamps roboflow_service_name via
    # ROBOFLOW_INTERNAL_SERVICE_NAME. The feature tag (source_info) must be captured
    # WITHOUT clobbering the deployment identity (WHERE the inference ran).
    usage_collector = usage_collector_with_mocked_threads

    class FakeRequest:
        api_key = "test_key"
        source = "app"
        source_info = "smartpolySegmentImage"

    @usage_collector(category="model")
    def infer_from_request(request, api_key="test_key"):
        return "ok"

    # when
    with mock.patch(
        "inference.usage_tracking.collector.ROBOFLOW_INTERNAL_SERVICE_NAME",
        "async-serverless-gpu",
    ):
        usage_collector._usage = usage_collector.empty_usage_dict(
            exec_session_id="test"
        )
        infer_from_request(FakeRequest())

    # then
    row = usage_collector._usage["test_key"][
        usage_key("model", "unknown", source="app", source_info="smartpolySegmentImage")
    ]
    assert row["roboflow_service_name"] == "async-serverless-gpu"
    assert (
        json.loads(row["resource_details"]).get("source_info")
        == "smartpolySegmentImage"
    )


def test_source_info_nested_in_kwargs_persisted_into_resource_details(
    usage_collector_with_mocked_threads,
):
    # given - a model whose infer(self, image, **kwargs) collapses request fields
    # into a nested kwargs dict.
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="model")
    def infer(image=None, api_key="test_key", **kwargs):
        return "ok"

    # when
    infer(image="img", api_key="test_key", source_info="autolabelPreview")

    # then
    resource_details = json.loads(
        usage_collector._usage["test_key"][
            usage_key("model", "unknown", source_info="autolabelPreview")
        ]["resource_details"]
    )
    assert resource_details.get("source_info") == "autolabelPreview"


def test_external_source_info_not_persisted_into_resource_details(
    usage_collector_with_mocked_threads,
):
    # given - the default Query value "external" must not pollute resource_details
    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="model")
    def infer(image=None, api_key="test_key", **kwargs):
        return "ok"

    # when
    infer(image="img", api_key="test_key", source_info="external")

    # then
    resource_details = json.loads(
        usage_collector._usage["test_key"][usage_key("model", "unknown")][
            "resource_details"
        ]
    )
    assert "source_info" not in resource_details


def test_record_usage_separates_concurrent_streams_by_stream_session_id(
    usage_collector_with_mocked_threads,
):
    """Two pipelines sharing an API key and a workflow must not aggregate into
    one usage entry: stream billing counts concurrent stream session ids, so
    collapsing them under-counts a device's cameras.
    """
    from inference.usage_tracking.stream_session import stream_session_id

    collector = usage_collector_with_mocked_threads
    api_key = "fake"
    resource_id = "workflow-1"

    token = stream_session_id.set("stream-a")
    try:
        collector.record_usage(
            source="rtsp://camera-1",
            category="workflows",
            frames=2,
            api_key=api_key,
            resource_id=resource_id,
            fps=10,
        )
        stream_session_id.set("stream-b")
        collector.record_usage(
            source="rtsp://camera-2",
            category="workflows",
            frames=3,
            api_key=api_key,
            resource_id=resource_id,
            fps=10,
        )
    finally:
        stream_session_id.reset(token)

    usage = collector._usage[api_key]
    key_a = usage_key("workflows", resource_id, stream_session_id="stream-a")
    key_b = usage_key("workflows", resource_id, stream_session_id="stream-b")
    assert key_a in usage
    assert key_b in usage
    assert usage_key("workflows", resource_id) not in usage
    entry_a = usage[key_a]
    entry_b = usage[key_b]
    assert entry_a["stream_session_id"] == "stream-a"
    assert entry_b["stream_session_id"] == "stream-b"
    assert entry_a["processed_frames"] == 2
    assert entry_b["processed_frames"] == 3


def test_record_usage_without_stream_session_id_keeps_legacy_key(
    usage_collector_with_mocked_threads,
):
    from inference.usage_tracking.stream_session import stream_session_id

    collector = usage_collector_with_mocked_threads
    assert stream_session_id.get() is None

    collector.record_usage(
        source="img.jpg",
        category="workflows",
        frames=1,
        api_key="fake",
        resource_id="workflow-1",
    )

    usage = collector._usage["fake"]
    key = usage_key("workflows", "workflow-1")
    assert key in usage
    assert "stream_session_id" not in usage[key]


def test_stream_session_id_does_not_leak_across_threads():
    from threading import Thread

    from inference.usage_tracking.stream_session import stream_session_id

    seen_in_thread = []

    def pipeline_thread():
        stream_session_id.set("thread-local-stream")
        seen_in_thread.append(stream_session_id.get())

    thread = Thread(target=pipeline_thread)
    thread.start()
    thread.join()

    assert seen_in_thread == ["thread-local-stream"]
    assert stream_session_id.get() is None


def test_zip_usage_payloads_keeps_stream_sessions_separate():
    def make_payload(key, ssid, frames, ts):
        return {
            "fake_api1_hash": {
                key: {
                    "api_key_hash": "fake_api1_hash",
                    "resource_id": "workflow-1",
                    "stream_session_id": ssid,
                    "exec_session_id": "session-1",
                    "timestamp_start": ts,
                    "timestamp_stop": ts + 1,
                    "processed_frames": frames,
                    "fps": 10,
                    "source_duration": frames / 10,
                    "execution_duration": 1,
                }
            }
        }

    dumped_usage_payloads = [
        make_payload(
            "workflows:workflow-1:stream-a", "stream-a", 2, 1721032989934855000
        ),
        make_payload(
            "workflows:workflow-1:stream-b", "stream-b", 3, 1721032989934856000
        ),
        make_payload(
            "workflows:workflow-1:stream-a", "stream-a", 5, 1721032989934857000
        ),
    ]

    zipped_usage_payloads = zip_usage_payloads(usage_payloads=dumped_usage_payloads)

    merged = {}
    for payload in zipped_usage_payloads:
        for resource_payloads in payload.values():
            for key, resource_usage in resource_payloads.items():
                assert key not in merged
                merged[key] = resource_usage
    assert merged["workflows:workflow-1:stream-a"]["processed_frames"] == 7
    assert merged["workflows:workflow-1:stream-a"]["stream_session_id"] == "stream-a"
    assert merged["workflows:workflow-1:stream-b"]["processed_frames"] == 3
    assert merged["workflows:workflow-1:stream-b"]["stream_session_id"] == "stream-b"


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_serializes_stream_sessions_as_exec_session_ids(
    post_mock,
):
    def make_payload(key, stream_id, frames):
        return {
            "fake_hash": {
                key: {
                    "api_key_hash": "fake_hash",
                    "resource_id": "workflow-1",
                    "stream_session_id": stream_id,
                    "exec_session_id": "process-session",
                    "processed_frames": frames,
                    "fps": 10,
                    "source_duration": frames / 10,
                    "execution_duration": 1,
                }
            }
        }

    payloads = zip_usage_payloads(
        usage_payloads=[
            make_payload("workflows:workflow-1:stream-a", "stream-a", 2),
            make_payload("workflows:workflow-1:stream-b", "stream-b", 3),
        ]
    )
    assert len(payloads) == 1
    post_mock.return_value.status_code = 200

    failed_hashes = send_usage_payload(
        payload=payloads[0],
        api_usage_endpoint_url="https://example.com/usage",
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
    )

    assert failed_hashes == set()
    post_mock.assert_called_once()
    outbound_rows = post_mock.call_args.kwargs["json"]
    assert {row["exec_session_id"] for row in outbound_rows} == {
        "stream-a",
        "stream-b",
    }
    assert all("stream_session_id" not in row for row in outbound_rows)


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
@mock.patch.object(payload_helpers, "OFFLINE_MODE", True)
def test_send_usage_payload_does_not_post_when_offline(post_mock) -> None:
    payload = {
        "fake_hash": {
            "workflows:workflow-1": {
                "api_key_hash": "fake_hash",
                "resource_id": "workflow-1",
                "processed_frames": 1,
            }
        }
    }

    failed_hashes = send_usage_payload(
        payload=payload,
        api_usage_endpoint_url="https://example.com/usage",
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
    )

    assert failed_hashes == {"fake_hash"}
    post_mock.assert_not_called()


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_leaves_legacy_exec_session_ids(
    post_mock,
):
    payload = {
        "fake_hash": {
            "workflows:legacy": {
                "api_key_hash": "fake_hash",
                "resource_id": "legacy",
                "exec_session_id": "process-session",
                "processed_frames": 3,
                "source_duration": 0.3,
            },
            "workflows:tagged:stream-a": {
                "api_key_hash": "fake_hash",
                "resource_id": "tagged",
                "stream_session_id": "stream-a",
                "exec_session_id": "process-session",
                "processed_frames": 2,
                "source_duration": 0.2,
            },
        }
    }
    post_mock.return_value.status_code = 200

    failed_hashes = send_usage_payload(
        payload=payload,
        api_usage_endpoint_url="https://example.com/usage",
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
    )

    assert failed_hashes == set()
    outbound_rows = post_mock.call_args.kwargs["json"]
    assert {row["resource_id"]: row["exec_session_id"] for row in outbound_rows} == {
        "legacy": "process-session",
        "tagged": "stream-a",
    }
    assert all("stream_session_id" not in row for row in outbound_rows)


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_retry_sends_identical_rows(post_mock):
    payload = {
        "fake_hash": {
            "workflows:workflow-1:stream-a": {
                "api_key_hash": "fake_hash",
                "resource_id": "workflow-1",
                "stream_session_id": "stream-a",
                "exec_session_id": "process-session",
                "processed_frames": 3,
                "source_duration": 0.3,
            }
        }
    }
    failed_response = mock.MagicMock(status_code=500)
    successful_response = mock.MagicMock(status_code=200)
    post_mock.side_effect = [failed_response, successful_response]

    first_result = send_usage_payload(
        payload=payload,
        api_usage_endpoint_url="https://example.com/usage",
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
    )
    second_result = send_usage_payload(
        payload=payload,
        api_usage_endpoint_url="https://example.com/usage",
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
    )

    assert first_result == {"fake_hash"}
    assert second_result == set()
    assert (
        post_mock.call_args_list[0].kwargs["json"]
        == post_mock.call_args_list[1].kwargs["json"]
    )


class _RecordList(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextmanager
def _payload_helpers_warnings():
    # Listen on the module logger itself: whether its records reach the root
    # logger depends on how the "inference" logger was configured.
    payload_logger = payload_helpers.logger
    handler = _RecordList()
    previous_level = payload_logger.level
    payload_logger.addHandler(handler)
    payload_logger.setLevel(logging.WARNING)
    try:
        yield handler
    finally:
        payload_logger.removeHandler(handler)
        payload_logger.setLevel(previous_level)


def _usage_endpoint_response(status_code, *, headers, body=None):
    """Response of the usage endpoint carrying the request as it was sent."""
    if body is None:
        body = {"error": {"message": "refused", "type": "OAuthException"}}
    response = requests.Response()
    response.status_code = status_code
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    response.request = requests.Request(
        "POST", "https://example.com/usage", headers=headers
    ).prepare()

    return response


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_settles_rows_whose_api_key_is_rejected(post_mock):
    def make_payload():
        return {
            hash_: {
                "model:model-1": {
                    "api_key_hash": hash_,
                    "resource_id": "model-1",
                    "processed_frames": 1,
                }
            }
            for hash_ in ("revoked_hash", "transient_hash")
        }

    statuses = {"revoked-api-key": 401, "transient-api-key": 503}
    post_mock.side_effect = lambda *args, headers, **kwargs: _usage_endpoint_response(
        statuses[headers["Authorization"].removeprefix("Bearer ")], headers=headers
    )

    with _payload_helpers_warnings() as warnings:
        failed_hashes = send_usage_payload(
            payload=make_payload(),
            api_usage_endpoint_url="https://example.com/usage",
            hashes_to_api_keys={
                "revoked_hash": "revoked-api-key",
                "transient_hash": "transient-api-key",
            },
        )

    assert failed_hashes == {"transient_hash"}
    assert post_mock.call_count == 2
    # One warning for the dropped batch: it names the endpoint and the row
    # count, and never an API key.
    assert len(warnings.records) == 1
    message = warnings.records[0].getMessage()
    assert "https://example.com/usage" in message
    assert "dropping 1 usage rows" in message
    assert "revoked-api-key" not in message
    assert "transient-api-key" not in message


@pytest.mark.parametrize(
    "extra_headers",
    [
        {"X-External-Usage-Reporter-Access-Token": "stale-token"},
        {"X-Assume-Identity-Access-Token": "stale-token"},
        {"Authorization": "Bearer gateway-token"},
        {"authorization": "Bearer gateway-token"},
    ],
)
@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_retries_401_when_another_credential_was_sent(
    post_mock,
    extra_headers,
):
    payload = {
        "fake_hash": {
            "model:model-1": {
                "api_key_hash": "fake_hash",
                "resource_id": "model-1",
                "processed_frames": 1,
            }
        }
    }
    post_mock.side_effect = lambda *args, headers, **kwargs: _usage_endpoint_response(
        401, headers=headers
    )

    with _payload_helpers_warnings() as warnings:
        failed_hashes = send_usage_payload(
            payload=payload,
            api_usage_endpoint_url="https://example.com/usage",
            hashes_to_api_keys={"fake_hash": "fake-api-key"},
            extra_headers=extra_headers,
        )

    assert failed_hashes == {"fake_hash"}
    # A retried batch is not dropped, so the drop warning must not appear.
    assert warnings.records == []


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_still_drops_401_with_internal_service_secret_header(
    post_mock,
):
    post_mock.side_effect = lambda *args, headers, **kwargs: _usage_endpoint_response(
        401, headers=headers
    )

    with _payload_helpers_warnings() as warnings:
        failed_hashes = send_usage_payload(
            payload={"revoked_hash": {"model:model-1": {"processed_frames": 1}}},
            api_usage_endpoint_url="https://example.com/usage",
            hashes_to_api_keys={"revoked_hash": "revoked-api-key"},
            extra_headers={
                payload_helpers.INTERNAL_SERVICE_SECRET_HEADER: "internal-s3cret"
            },
        )

    assert failed_hashes == set()
    assert post_mock.call_args.kwargs["allow_redirects"] is False
    assert len(warnings.records) == 1
    message = warnings.records[0].getMessage()
    assert "revoked-api-key" not in message
    assert "internal-s3cret" not in message


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_retries_401_when_response_has_no_request(post_mock):
    response = requests.Response()
    response.status_code = 401
    response._content = json.dumps(
        {"error": {"message": "refused", "type": "OAuthException"}}
    ).encode()
    post_mock.return_value = response

    with _payload_helpers_warnings() as warnings:
        failed_hashes = send_usage_payload(
            payload={"fake_hash": {"model:model-1": {"processed_frames": 1}}},
            api_usage_endpoint_url="https://example.com/usage",
            hashes_to_api_keys={"fake_hash": "fake-api-key"},
        )

    assert failed_hashes == {"fake_hash"}
    assert warnings.records == []


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "restricted", "type": "AccessException"}},
        {"error": "proxy authentication required"},
        ["unexpected"],
        b"<html>401 Unauthorized</html>",
        b"",
    ],
)
@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_retries_401_that_does_not_name_the_credential(
    post_mock,
    body,
):
    post_mock.side_effect = lambda *args, headers, **kwargs: _usage_endpoint_response(
        401, headers=headers, body=body
    )

    with _payload_helpers_warnings() as warnings:
        failed_hashes = send_usage_payload(
            payload={"fake_hash": {"model:model-1": {"processed_frames": 1}}},
            api_usage_endpoint_url="https://example.com/usage",
            hashes_to_api_keys={"fake_hash": "fake-api-key"},
        )

    assert failed_hashes == {"fake_hash"}
    assert warnings.records == []


@pytest.mark.parametrize("sqlite", [False, True], ids=["memory", "sqlite"])
@pytest.mark.parametrize(
    ("revoked", "transient"),
    [("revoked-api-key", "transient-api-key"), ("wfgr_revoked", "wfgr_transient")],
    ids=["ordinary", "workflow"],
)
def test_flush_drops_usage_rejected_for_its_api_key_and_keeps_transient_failures(
    memory_collector,
    tmp_path,
    monkeypatch,
    sqlite,
    revoked,
    transient,
):
    """Regression: a payload recorded under a revoked API key used to be
    re-enqueued after every 401, so the process POSTed it to the usage endpoint
    on every flush until it restarted. Only payloads that can still succeed may
    go back on the queue.
    """
    # given
    collector = memory_collector
    monkeypatch.setattr(
        collector._settings, "api_usage_endpoint_url", f"{API_BASE_URL}/usage/inference"
    )
    if sqlite:
        collector._queue = SQLiteQueue(db_file_path=str(tmp_path / "usage.db"))
        collector._api_keys_hashing_enabled = True
    for api_key in (revoked, transient):
        collector.record_usage(
            source="test",
            category="model",
            frames=1,
            api_key=api_key,
            resource_id="model-1",
        )
    statuses = {revoked: 401, transient: 503}

    def post(*args, headers, **kwargs):
        api_key = headers["Authorization"].removeprefix("Bearer ")
        return _usage_endpoint_response(statuses[api_key], headers=headers)

    # when
    with mock.patch(
        "inference.usage_tracking.payload_helpers.requests.post", side_effect=post
    ) as post_mock, mock.patch.object(
        collector._plan_details,
        "get_api_key_plan",
        return_value={collector._plan_details._is_enterprise_col_name: False},
    ):
        collector._enqueue_usage_payload()
        collector._flush_queue()
        first_flush_posts = post_mock.call_count
        collector._flush_queue()

    # then
    assert first_flush_posts == 2
    sent_keys = [
        call.kwargs["headers"]["Authorization"] for call in post_mock.call_args_list
    ]
    assert sent_keys.count(f"Bearer {revoked}") == 1
    assert sent_keys.count(f"Bearer {transient}") == 2
    requeued = collector._dump_usage_queue_with_lock()
    expected = sha256_hash(transient, length=-1) if sqlite else transient
    assert [set(payload) for payload in requeued] == [{expected}]
    if not sqlite:
        assert not collector._hashed_api_keys


def test_record_usage_accumulates_megapixel_buckets(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads

    collector.record_usage(
        source="img",
        category="model",
        frames=2,
        api_key="test_key",
        resource_id="st-inst-seg/9",
        resource_details={
            "billable": True,
            "task_type": "instance-segmentation",
            "model_architecture": "rfdetr",
            "model_variant": "rfdetr-seg-nano",
        },
        execution_duration=0.4,
        megapixel_buckets={
            "0.25-0.5": {"processed_frames": 2, "execution_duration": 0.4},
        },
    )
    collector.record_usage(
        source="img",
        category="model",
        frames=1,
        api_key="test_key",
        resource_id="st-inst-seg/9",
        resource_details={
            "billable": True,
            "task_type": "instance-segmentation",
            "model_architecture": "rfdetr",
            "model_variant": "rfdetr-seg-nano",
        },
        execution_duration=0.2,
        megapixel_buckets={
            "0.25-0.5": {"processed_frames": 1, "execution_duration": 0.2},
        },
    )

    key = usage_key("model", "st-inst-seg/9")
    row = collector._usage["test_key"][key]
    assert row["processed_frames"] == 3
    assert row["execution_duration"] == pytest.approx(0.6)
    assert row["megapixel_buckets"]["0.25-0.5"]["processed_frames"] == 3
    assert row["megapixel_buckets"]["0.25-0.5"]["execution_duration"] == pytest.approx(
        0.6
    )
    details = json.loads(row["resource_details"])
    assert details["model_architecture"] == "rfdetr"
    assert details["model_variant"] == "rfdetr-seg-nano"


def test_clip_shaped_infer_from_request_records_model_row(
    usage_collector_with_mocked_threads,
):
    """CLIP serves production traffic through infer_from_request, not infer().

    The request entrypoint must emit a model-category row. Canvas size is
    attributed via megapixel buckets when the model exposes a fixed size
    that ``get_fixed_model_input_hw`` already recognizes (``image_size``).
    """
    usage_collector = usage_collector_with_mocked_threads

    class ClipLike:
        api_key = "test_key"
        dataset_id = "clip"
        version_id = "ViT-B-32"
        task_type = "embedding"
        image_size = 224

        @usage_collector(category="model")
        def infer_from_request(self, request):
            return {"ok": True}

    request = SimpleNamespace(
        image=object(),
        model_id="clip/ViT-B-32",
        api_key="test_key",
    )

    ClipLike().infer_from_request(request)

    key = usage_key("model", "clip/ViT-B-32")
    row = usage_collector._usage["test_key"][key]
    details = json.loads(row["resource_details"])
    assert details["task_type"] == "embedding"
    assert row["processed_frames"] == 1
    assert row["megapixel_buckets"]["0-0.25"]["processed_frames"] == 1


def test_sam2_cache_hit_embed_keeps_published_canvas_bucket(
    usage_collector_with_mocked_threads,
):
    """SAM2 /sam2/embed_image reuses a cached embedding with image=None.

    record_fixed_model_input_for_request still publishes the encoder canvas;
    that size must land in a real megapixel bucket, not unknown.
    """
    usage_collector = usage_collector_with_mocked_threads

    class Sam2Like:
        api_key = "test_key"
        dataset_id = "sam2"
        version_id = "hiera-large"
        image_size = 1024

        @usage_collector(category="model")
        def infer_from_request(self, request):
            record_fixed_model_input_for_request(self, request)
            return {"ok": True}

    request = SimpleNamespace(
        image=None,
        image_id="cached-embed",
        model_id="sam2/hiera-large",
        api_key="test_key",
    )

    Sam2Like().infer_from_request(request)

    key = usage_key("model", "sam2/hiera-large")
    row = usage_collector._usage["test_key"][key]
    assert row["processed_frames"] == 1
    assert row["megapixel_buckets"]["1-2"]["processed_frames"] == 1


def test_model_decorator_records_fixed_input_megapixel_buckets(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    class FixedInputModel:
        api_key = "test_key"
        dataset_id = "st-inst-seg"
        version_id = "9"
        task_type = "instance-segmentation"
        model_architecture = "rfdetr"
        model_variant = "rfdetr-seg-nano"
        img_size_h = 640
        img_size_w = 640

        @usage_collector(category="model")
        def infer(self, image, **kwargs):
            return {"ok": True}

    FixedInputModel().infer([object(), object()])

    key = usage_key("model", "st-inst-seg/9")
    row = usage_collector._usage["test_key"][key]
    assert row["processed_frames"] == 2
    assert row["megapixel_buckets"]["0.25-0.5"]["processed_frames"] == 2
    details = json.loads(row["resource_details"])
    assert details["model_architecture"] == "rfdetr"
    assert details["model_variant"] == "rfdetr-seg-nano"
    assert details["model_input_height"] == 640
    assert details["model_input_width"] == 640
    assert details["task_type"] == "instance-segmentation"


def test_model_decorator_does_not_count_batch_padding(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    class PaddedBatchModel:
        api_key = "test_key"
        dataset_id = "padded"
        version_id = "1"
        task_type = "object-detection"
        model_architecture = "yolov8"
        model_variant = "yolov8-n"
        img_size_h = 640
        img_size_w = 640

        @usage_collector(category="model")
        def infer(self, image, **kwargs):
            # Preprocessing pads the batch up to MAX_BATCH_SIZE when
            # FIX_BATCH_SIZE is set; the padding is not part of the request.
            clear_measured_model_input()
            record_measured_model_input(np.zeros((8, 3, 640, 640), dtype=np.uint8))
            return {"ok": True}

    PaddedBatchModel().infer([object()])

    row = usage_collector._usage["test_key"][usage_key("model", "padded/1")]
    assert row["processed_frames"] == 1
    assert row["megapixel_buckets"]["0.25-0.5"]["processed_frames"] == 1


def test_model_decorator_records_unknown_bucket_when_size_unresolved(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    class UnresolvedSizeModel:
        api_key = "test_key"
        dataset_id = "unresolved"
        version_id = "1"
        task_type = "object-detection"

        @usage_collector(category="model")
        def infer(self, image, **kwargs):
            return {"ok": True}

    UnresolvedSizeModel().infer([object(), object()])

    row = usage_collector._usage["test_key"][usage_key("model", "unresolved/1")]
    assert row["processed_frames"] == 2
    assert row["megapixel_buckets"]["unknown"]["processed_frames"] == 2
    # Bucket frames must always reconcile with the row total so that every frame
    # is accounted for, including ones of unknown resolution.
    assert (
        sum(bucket["processed_frames"] for bucket in row["megapixel_buckets"].values())
        == row["processed_frames"]
    )


def test_model_decorator_isolates_measured_input_across_threads(
    usage_collector_with_mocked_threads,
):
    usage_collector = usage_collector_with_mocked_threads

    first_published = threading.Event()
    second_finished = threading.Event()

    class DynamicInputModel:
        api_key = "test_key"
        dataset_id = "dynamic"
        version_id = "1"
        task_type = "object-detection"
        model_architecture = "yolov8"
        model_variant = "yolov8-n"

        @usage_collector(category="model")
        def infer(self, image, tag=None, **kwargs):
            clear_measured_model_input()
            size = 640 if tag == "first" else 1600
            record_measured_model_input(
                np.zeros((len(image), 3, size, size), dtype=np.uint8)
            )
            if tag == "first":
                # Hand over to the concurrent call, which shares this instance.
                first_published.set()
                second_finished.wait(5)
            return {"ok": True}

    model = DynamicInputModel()

    def run_second_call():
        first_published.wait(5)
        model.infer([object()] * 4, tag="second")
        second_finished.set()

    thread = threading.Thread(target=run_second_call)
    thread.start()
    model.infer([object()], tag="first")
    thread.join()

    row = usage_collector._usage["test_key"][usage_key("model", "dynamic/1")]
    assert row["processed_frames"] == 5
    assert row["megapixel_buckets"]["0.25-0.5"]["processed_frames"] == 1
    assert row["megapixel_buckets"]["2-4"]["processed_frames"] == 4


def test_source_tags_reach_nested_model_rows(usage_collector_with_mocked_threads):
    """A tag arriving on the handler call is inherited by the nested model row."""
    from inference.usage_tracking.decorator_helpers import usage_source_tags

    usage_collector = usage_collector_with_mocked_threads
    fake_model = _decorated_fake_model(usage_collector)

    @usage_collector(category="request")
    def handler(
        inference_request,
        countinference=None,
        source=None,
        source_info=None,
        api_key="test_key",
    ):
        fake_model().infer("img")
        return "ok"

    handler(_FakeRequest(), source="app", source_info="smart-polygon")

    rows = usage_collector._usage["test_key"]
    request_details = json.loads(
        rows[
            usage_key(
                "request", "yolov11n-640", source="app", source_info="smart-polygon"
            )
        ]["resource_details"]
    )
    model_details = json.loads(
        rows[
            usage_key(
                "model", "yolov11n-640", source="app", source_info="smart-polygon"
            )
        ]["resource_details"]
    )
    assert request_details["source"] == "app"
    assert request_details["source_info"] == "smart-polygon"
    assert model_details["source"] == "app"
    assert usage_source_tags.get() == {}


def test_request_usage_falls_back_to_header_api_key(
    usage_collector_with_mocked_threads,
):
    """Header-authenticated requests carry no key in any bound parameter.

    Mirrors the legacy `/:dataset_id/:version_id` route: the `api_key` query
    parameter is None, the request model is built inside the handler, and the
    key lives only in the request-scoped `header_api_key` ContextVar set by the
    middleware. Without the fallback `record_usage` drops the row.
    """
    from inference.core.interfaces.http.api_key_resolution import header_api_key

    usage_collector = usage_collector_with_mocked_threads

    @usage_collector(category="request")
    def handler(dataset_id, version_id, api_key=None):
        return "ok"

    token = header_api_key.set("header-key")
    try:
        handler("project", "1")
    finally:
        header_api_key.reset(token)

    api_key_hash = usage_collector._calculate_api_key_hash("header-key")
    assert api_key_hash in usage_collector._usage
    assert usage_key("request", "project/1") in usage_collector._usage[api_key_hash]


@pytest.mark.parametrize(
    "category", ["request", "workflows", "model", "workflow_block"]
)
@pytest.mark.parametrize(
    "tags",
    [
        ({"source": "app"}, {"source": "external"}),
        (
            {"source": "app", "source_info": "workflow-evals"},
            {"source": "app", "source_info": "labelAssist"},
        ),
        ({"source": "app", "source_info": "workflow-evals"}, {}),
    ],
)
def test_usage_keeps_source_attribution_separate_before_flush(
    usage_collector_with_mocked_threads, category, tags
):
    collector = usage_collector_with_mocked_threads
    api_key = "fake-key"
    resource_id = "same-resource"

    # Seed the metadata cache as real decorated calls do. Untagged usage must
    # not inherit the origin of an earlier request for the same resource.
    collector.record_resource_details(
        category=category,
        api_key=api_key,
        resource_id=resource_id,
        resource_details={"billable": True, **tags[0]},
    )
    for tag, frames, duration in [
        (tags[0], 1, 0.5),
        (tags[1], 2, 1.0),
        (tags[0], 3, 1.5),
    ]:
        collector.record_usage(
            source="",
            category=category,
            api_key=api_key,
            resource_id=resource_id,
            resource_details={"billable": True, **tag},
            frames=frames,
            execution_duration=duration,
        )

    payloads = []
    with mock.patch.object(
        collector,
        "_enqueue_payload",
        side_effect=lambda payload: payloads.append(payload),
    ):
        collector._enqueue_usage_payload()
    merged = zip_usage_payloads(payloads)
    rows = [row for payload in merged for row in payload[api_key].values()]
    assert len(rows) == 2
    rows_by_tags = {
        (details.get("source"), details.get("source_info")): row
        for row in rows
        for details in [json.loads(row["resource_details"])]
    }
    for tag, frames, duration in [(tags[0], 4, 2.0), (tags[1], 2, 1.0)]:
        row = rows_by_tags[(tag.get("source"), tag.get("source_info"))]
        assert row["processed_frames"] == frames
        assert row["execution_duration"] == duration
        assert json.loads(row["resource_details"]) == {"billable": True, **tag}


@pytest.mark.parametrize("resource_id", ["same-resource", ""])
def test_source_tags_do_not_accumulate_in_resource_details_cache(
    usage_collector_with_mocked_threads, resource_id
):
    collector = usage_collector_with_mocked_threads
    for i in range(25):
        collector.record_usage(
            source="",
            category="model",
            api_key="fake-key",
            resource_id=resource_id,
            resource_details={
                "billable": True,
                "model_architecture": "rfdetr",
                "source": f"source-{i}",
                "source_info": f"feature-{i}",
            },
        )

    cached = collector._resource_details["fake-key"]
    assert len(cached) == 1
    assert list(cached.values()) == [{"billable": True, "model_architecture": "rfdetr"}]
    rows = list(collector._usage["fake-key"].values())
    assert len(rows) == 25
    assert all(
        json.loads(row["resource_details"])["model_architecture"] == "rfdetr"
        for row in rows
    )
    assert {json.loads(row["resource_details"])["source_info"] for row in rows} == {
        f"feature-{i}" for i in range(25)
    }


def test_source_tag_pairs_with_matching_short_hashes_stay_separate(
    usage_collector_with_mocked_threads,
):
    collector = usage_collector_with_mocked_threads
    tags = [("app", "feature-506"), ("app", "feature-1845")]
    assert sha256_hash(json.dumps(tags[0])) == sha256_hash(json.dumps(tags[1]))
    for frames, (source, source_info) in enumerate(tags, start=1):
        collector.record_usage(
            source="",
            category="workflows",
            api_key="fake-key",
            resource_id="same-resource",
            frames=frames,
            resource_details={
                "billable": True,
                "source": source,
                "source_info": source_info,
            },
        )
    rows = list(collector._usage["fake-key"].values())
    assert len(rows) == 2
    assert {
        json.loads(row["resource_details"])["source_info"]: row["processed_frames"]
        for row in rows
    } == {"feature-506": 1, "feature-1845": 2}


USAGE = dict(
    source="source",
    category="model",
    frames=1,
    api_key="fake",
    resource_details={},
    resource_id="model/1",
)


def start_paused_enqueue(collector):
    collector.record_usage(**USAGE)
    detached, release = threading.Event(), threading.Event()
    enqueue_payload = collector._enqueue_payload

    def paused_enqueue_payload(payload):
        detached.set()
        release.wait(timeout=10)
        enqueue_payload(payload=payload)

    collector._enqueue_payload = paused_enqueue_payload
    enqueuer = threading.Thread(target=collector._enqueue_usage_payload)
    enqueuer.start()
    assert detached.wait(timeout=5)
    collector._enqueue_payload = enqueue_payload
    return enqueuer, release


def test_record_usage_is_not_blocked_while_payload_is_persisted(
    usage_collector_with_mocked_threads,
):
    # given
    collector = usage_collector_with_mocked_threads
    enqueuer, release = start_paused_enqueue(collector)

    # when
    recorder = threading.Thread(target=collector.record_usage, kwargs=USAGE)
    recorder.start()
    recorder.join(timeout=2)
    blocked = recorder.is_alive()
    release.set()
    enqueuer.join(timeout=5)
    recorder.join(timeout=5)

    # then
    assert not blocked


def test_push_usage_payloads_waits_for_payload_being_persisted(
    usage_collector_with_mocked_threads,
):
    # given
    collector = usage_collector_with_mocked_threads
    collector._queue = Queue()
    enqueuer, release = start_paused_enqueue(collector)

    # when
    with mock.patch(
        "inference.usage_tracking.collector.OFFLINE_MODE", False
    ), mock.patch.object(collector, "_offload_to_api") as offload_to_api:
        pusher = threading.Thread(target=collector.push_usage_payloads)
        pusher.start()
        pusher.join(timeout=0.5)
        pushed_early = not pusher.is_alive()
        release.set()
        enqueuer.join(timeout=5)
        pusher.join(timeout=5)

    # then
    assert not pushed_early
    assert "fake" in offload_to_api.call_args.kwargs["payloads"][0]


class _UpstreamUnavailableError(Exception):
    status_code = 503


def _server_error_status(error):
    return None if isinstance(error, ValueError) else 500


@pytest.mark.parametrize(
    "error, expected_status_code",
    [
        (RuntimeError("out of memory"), 500),
        (ValueError("bad input"), None),
        (_UpstreamUnavailableError("down"), 503),
    ],
    ids=["server_error", "client_error", "own_status"],
)
def test_a_bound_failure_status_fills_in_only_a_missing_status(
    error, expected_status_code
):
    token = usage_failure_status.set(_server_error_status)
    try:
        details = UsageCollector._exception_error_details(error)
    finally:
        usage_failure_status.reset(token)

    assert details.get("error_status_code") == expected_status_code


def test_an_error_without_a_status_has_none_unless_a_route_binds_one():
    details = UsageCollector._exception_error_details(RuntimeError("out of memory"))

    assert "error_status_code" not in details


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_send_usage_payload_without_a_hash_map_posts_under_the_payload_key(post_mock):
    post_mock.return_value.status_code = 200

    failed_hashes = send_usage_payload(
        payload={"plain-api-key": {"model:model-1": {"processed_frames": 1}}},
        api_usage_endpoint_url="https://example.com/usage",
    )

    assert failed_hashes == set()
    post_mock.assert_called_once()
    sent_headers = post_mock.call_args.kwargs["headers"]
    assert sent_headers["Authorization"] == "Bearer plain-api-key"


def test_flush_keeps_persisted_usage_until_its_api_key_is_seen_again(
    usage_collector_with_mocked_threads,
):
    """Regression: after a restart the hash-to-key map is empty, and the hash
    itself was posted as the API key. The endpoint answers 401 for it, which
    dropped usage persisted under a valid key.
    """
    # given
    collector = usage_collector_with_mocked_threads
    collector._queue = Queue()

    def post(*args, headers, **kwargs):
        is_known_key = headers["Authorization"] == "Bearer valid-api-key"
        return _usage_endpoint_response(200 if is_known_key else 401, headers=headers)

    with mock.patch.object(
        collector, "_api_keys_hashing_enabled", True
    ), mock.patch.object(
        collector._plan_details,
        "get_api_key_plan",
        return_value={collector._plan_details._is_enterprise_col_name: False},
    ), mock.patch(
        "inference.usage_tracking.payload_helpers.requests.post", side_effect=post
    ) as post_mock:
        collector.record_usage(
            source="test",
            category="model",
            frames=6,
            api_key="valid-api-key",
            resource_id="model-1",
        )
        collector._enqueue_usage_payload()

        # when: a restarted process has not seen any API key yet
        collector._hashed_api_keys.clear()
        collector._flush_queue()

        # then
        post_mock.assert_not_called()

        # when: the key is used again
        collector._calculate_api_key_hash(api_key="valid-api-key")
        collector._flush_queue()

    # then
    post_mock.assert_called_once()
    delivered_rows = post_mock.call_args.kwargs["json"]
    assert sum(row["processed_frames"] for row in delivered_rows) == 6
    assert collector._queue.empty()
