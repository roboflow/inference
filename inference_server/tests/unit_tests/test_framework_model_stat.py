from __future__ import annotations

import asyncio
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
import requests_mock as rm

from inference_models.errors import (
    ForbiddenModelAccessError,
    ModelNotFoundError,
    ModelRetrievalError,
    PaymentRequiredModelAccessError,
    RetryError,
    UnauthorizedModelAccessError,
    UsagePausedModelAccessError,
)
from inference_models.weights_providers import roboflow as roboflow_provider
from inference_server.framework import model_stat
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_stat import (
    ModelStat,
    _reset_cache_for_tests,
    _TtlLruCache,
    registry_refusal_status,
    stat_model_details_while_checking_auth,
    stat_model_while_checking_auth,
)


def _meta(task_type: str = "object-detection", architecture: str = "yolov8"):
    return MagicMock(task_type=task_type, model_architecture=architecture)


@pytest.fixture(autouse=True)
def _reset():
    _reset_cache_for_tests()
    yield
    _reset_cache_for_tests()


@pytest.mark.asyncio
async def test_cache_hits_skip_upstream_after_first_call():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_meta(),
    ) as m:
        cp = CommonRequestParams(model_id="acme/1", api_key="k")
        r1 = await stat_model_while_checking_auth(cp)
        r2 = await stat_model_while_checking_auth(cp)
        assert r1 == ("object-detection", "infer")
        assert r2 == r1
        assert m.call_count == 1


@pytest.mark.asyncio
async def test_concurrent_first_load_dedupes_to_one_upstream_call():
    calls = 0

    def slow(**_):
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return _meta()

    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=slow,
    ):
        cp = CommonRequestParams(model_id="acme/2", api_key="k")
        results = await asyncio.gather(
            *(stat_model_while_checking_auth(cp) for _ in range(5))
        )
        assert all(r == ("object-detection", "infer") for r in results)
        assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised, expected",
    [
        (UnauthorizedModelAccessError(message="no", help_url=""), PermissionError),
        (ModelNotFoundError(message="nope", help_url=""), LookupError),
        (RetryError(message="down", help_url=""), RuntimeError),
        (ModelRetrievalError(message="boom", help_url=""), RuntimeError),
        (OSError("conn refused"), RuntimeError),
    ],
)
async def test_upstream_errors_map_to_dispatcher_codes(raised, expected):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=raised,
    ):
        cp = CommonRequestParams(model_id="m", api_key="k")
        with pytest.raises(expected):
            await stat_model_while_checking_auth(cp)


@pytest.mark.asyncio
async def test_empty_task_type_from_upstream_raises_runtime_error():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_meta(task_type=""),
    ):
        cp = CommonRequestParams(model_id="m", api_key="k")
        with pytest.raises(RuntimeError, match="empty taskType"):
            await stat_model_while_checking_auth(cp)


@pytest.mark.asyncio
async def test_failed_calls_are_not_cached():
    seq = iter([RetryError(message="1", help_url="")])
    calls = 0

    def side(**_):
        nonlocal calls
        calls += 1
        try:
            raise next(seq)
        except StopIteration:
            return _meta()

    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=side,
    ):
        cp = CommonRequestParams(model_id="m", api_key="k")
        with pytest.raises(RuntimeError):
            await stat_model_while_checking_auth(cp)
        r = await stat_model_while_checking_auth(cp)
        assert r == ("object-detection", "infer")
        assert calls == 2


@pytest.mark.asyncio
async def test_cache_key_includes_api_key():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_meta(),
    ) as m:
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k1")
        )
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k2")
        )
        assert m.call_count == 2


def test_ttl_lru_expires_entries_past_ttl():
    cache = _TtlLruCache(maxsize=4, ttl_s=0.01)
    cache.set(("a", ""), ("object-detection", "infer"))
    assert cache.get(("a", "")) == ("object-detection", "infer")
    time.sleep(0.02)
    assert cache.get(("a", "")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_type, expected_action",
    [
        ("object-detection", "infer"),
        ("classification", "infer"),
        ("vlm", "prompt"),
        ("embedding", "embed_images"),
        ("interactive-instance-segmentation", "embed"),
        ("structured-ocr", "infer"),
    ],
)
async def test_default_action_per_task_type(task_type, expected_action):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_meta(task_type=task_type),
    ):
        cp = CommonRequestParams(model_id="m", api_key="k")
        result = await stat_model_while_checking_auth(cp)
        assert result == (task_type, expected_action)


def test_ttl_lru_evicts_oldest_when_full():
    cache = _TtlLruCache(maxsize=2, ttl_s=60)
    cache.set(("a", ""), ("t", "infer"))
    cache.set(("b", ""), ("t", "infer"))
    cache.set(("c", ""), ("t", "infer"))
    assert cache.get(("a", "")) is None
    assert cache.get(("b", "")) is not None
    assert cache.get(("c", "")) is not None


_DET_SMALL = "pp-ocrv6-det/small"
_REC_SMALL = "pp-ocrv6-rec/small"
_REC_MEDIUM = "pp-ocrv6-rec/medium"


def _recording_registry(table: dict, calls: list):
    def _metadata(model_id: str, api_key=None, **_):
        calls.append((model_id, api_key))
        outcome = table.get(model_id)
        if outcome is None:
            raise ModelNotFoundError(message=model_id, help_url="")
        if isinstance(outcome, Exception):
            raise outcome
        return _meta(task_type=outcome)

    return patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    )


@pytest.mark.asyncio
async def test_pipeline_id_authorizes_every_enabled_stage_with_the_callers_key():
    calls: list = []
    table = {_DET_SMALL: "object-detection", _REC_MEDIUM: "text-only-ocr"}
    with _recording_registry(table, calls):
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="key-1")
        )
    assert result == ("structured-ocr", "infer")
    assert sorted(calls) == [(_DET_SMALL, "key-1"), (_REC_MEDIUM, "key-1")]


@pytest.mark.asyncio
async def test_pipeline_id_is_never_sent_to_the_registry():
    calls: list = []
    table = {_DET_SMALL: "object-detection", _REC_MEDIUM: "text-only-ocr"}
    with _recording_registry(table, calls):
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="key-1")
        )
    assert all(not model_id.startswith("pp_ocr") for model_id, _ in calls)


@pytest.mark.asyncio
async def test_pipeline_id_skips_a_disabled_stage():
    calls: list = []
    with _recording_registry({_DET_SMALL: "object-detection"}, calls):
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-none", api_key="k")
        )
    assert result == ("structured-ocr", "infer")
    assert calls == [(_DET_SMALL, "k")]


@pytest.mark.asyncio
async def test_pipeline_id_with_a_missing_stage_is_lookup_error():
    calls: list = []
    with _recording_registry({_DET_SMALL: "object-detection"}, calls):
        with pytest.raises(LookupError):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="pp_ocr/small-small", api_key="k")
            )
    assert (_REC_SMALL, "k") in calls


@pytest.mark.asyncio
async def test_pipeline_id_with_a_denied_stage_is_permission_error():
    calls: list = []
    table = {
        _DET_SMALL: "object-detection",
        _REC_SMALL: UnauthorizedModelAccessError(message="denied", help_url=""),
    }
    with _recording_registry(table, calls):
        with pytest.raises(PermissionError):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="pp_ocr/small-small", api_key="k")
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id", ["pp_ocr/bogus-bogus", "pp_ocr/small-medium-tiny", "pp_ocr/none-none"]
)
async def test_unusable_pipeline_id_is_lookup_error_without_touching_registry(model_id):
    calls: list = []
    with _recording_registry({}, calls):
        with pytest.raises(LookupError):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id=model_id, api_key="k")
            )
    assert calls == []


@pytest.mark.asyncio
async def test_non_pipeline_id_is_statted_as_itself():
    calls: list = []
    with _recording_registry({"acme/1": "object-detection"}, calls):
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )
    assert result == ("object-detection", "infer")
    assert calls == [("acme/1", "k")]


@pytest.mark.asyncio
async def test_pipeline_stage_authorization_is_cached_per_api_key():
    calls: list = []
    table = {_DET_SMALL: "object-detection", _REC_MEDIUM: "text-only-ocr"}
    with _recording_registry(table, calls):
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k1")
        )
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k1")
        )
        assert sorted(calls) == [(_DET_SMALL, "k1"), (_REC_MEDIUM, "k1")]
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k2")
        )
    assert sorted(calls) == [
        (_DET_SMALL, "k1"),
        (_DET_SMALL, "k2"),
        (_REC_MEDIUM, "k1"),
        (_REC_MEDIUM, "k2"),
    ]


def _key(model_id: str) -> tuple:
    return model_stat._lookup_key(model_id, "k", extra_headers={}, via_stat_route=False)


@pytest.mark.asyncio
async def test_pipeline_result_is_not_cached_under_the_synthetic_id():
    from inference_server.framework import model_stat

    calls: list = []
    table = {_DET_SMALL: "object-detection", _REC_MEDIUM: "text-only-ocr"}
    with _recording_registry(table, calls):
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k")
        )
        assert model_stat._cache.get(_key("pp_ocr/small-medium")) is None
        model_stat._cache._data.pop(_key(_DET_SMALL))
        model_stat._cache._data.pop(_key(_REC_MEDIUM))
        table[_REC_MEDIUM] = UnauthorizedModelAccessError(
            message=_REC_MEDIUM, help_url=""
        )
        with pytest.raises(PermissionError):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k")
            )


@pytest.mark.asyncio
async def test_broken_pipeline_defaults_are_not_a_client_lookup_error():
    calls: list = []
    with _recording_registry({}, calls):
        with patch(
            "inference_models.model_pipelines.auto_loaders.pipelines_registry"
            ".get_default_pipeline_parameters",
            return_value=None,
        ):
            with pytest.raises(ValueError) as exc_info:
                await stat_model_while_checking_auth(
                    CommonRequestParams(model_id="pp_ocr", api_key="k")
                )
    assert not isinstance(exc_info.value, LookupError)
    assert calls == []


_GATEWAY = "https://gateway.example.com"


def _registry_response() -> dict:
    return {
        "modelMetadata": {
            "type": "external-model-metadata-v1",
            "modelId": "acme/1",
            "modelArchitecture": "yolov8",
            "taskType": "object-detection",
            "modelPackages": [],
        }
    }


@pytest.mark.asyncio
async def test_registry_lookup_goes_through_secure_gateway_when_configured(
    monkeypatch,
):
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", _GATEWAY)
    with rm.Mocker() as m:
        m.get(rm.ANY, json=_registry_response())
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )
    assert result == ("object-detection", "infer")
    requested = m.request_history[0].url
    assert requested.startswith(f"{_GATEWAY}/proxy?url=")
    proxied = urllib.parse.unquote(requested.split("?url=", 1)[1])
    assert proxied == (
        f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/weights"
        "?modelId=acme%2F1"
    )


@pytest.mark.asyncio
async def test_registry_lookup_hits_the_api_directly_without_secure_gateway(
    monkeypatch,
):
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", None)
    with rm.Mocker() as m:
        m.get(rm.ANY, json=_registry_response())
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )
    assert m.request_history[0].url == (
        f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/weights"
        "?modelId=acme%2F1"
    )


@pytest.mark.asyncio
async def test_access_granted_to_one_key_is_not_shared_with_another_key():
    calls: list = []

    def _metadata(model_id, api_key=None, **_):
        calls.append((model_id, api_key))
        if api_key == "key-b":
            raise UnauthorizedModelAccessError(message=model_id, help_url="")
        return _meta()

    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ):
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="key-a")
        )
        for _ in range(2):
            with pytest.raises(PermissionError):
                await stat_model_while_checking_auth(
                    CommonRequestParams(model_id="acme/1", api_key="key-b")
                )
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="key-a")
        )

    assert calls == [("acme/1", "key-a"), ("acme/1", "key-b"), ("acme/1", "key-b")]


def _registry_meta(task_type="object-detection", architecture="rfdetr", variant="s"):
    return SimpleNamespace(
        task_type=task_type, model_architecture=architecture, model_variant=variant
    )


@pytest.mark.asyncio
async def test_v2_callers_still_receive_the_task_type_and_action_pair_only():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_registry_meta(),
    ):
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert type(result) is tuple
    assert result == ("object-detection", "infer")


@pytest.mark.asyncio
async def test_details_carry_architecture_and_variant_from_one_registry_call():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_registry_meta(),
    ) as registry:
        pair = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert pair == ("object-detection", "infer")
    assert details == ModelStat(
        task_type="object-detection",
        default_action="infer",
        model_architecture="rfdetr",
        model_variant="s",
    )
    assert registry.call_count == 1


@pytest.mark.asyncio
async def test_details_leave_out_an_architecture_or_variant_the_registry_omits():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=SimpleNamespace(task_type="object-detection"),
    ):
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert details.model_architecture is None
    assert details.model_variant is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registry_latency, expected",
    [
        (12.5, 12.5),
        (7, 7.0),
        (0, None),
        (-3.0, None),
        (float("inf"), None),
        (float("nan"), None),
        (True, None),
        ("12.5", None),
        (None, None),
    ],
)
async def test_details_carry_the_registry_latency_normalised_like_the_legacy_server(
    registry_latency, expected
):
    meta = _registry_meta()
    meta.model_latency_ms = registry_latency
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=meta,
    ):
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert details.model_latency_ms == expected
    assert expected is None or type(details.model_latency_ms) is float


@pytest.mark.asyncio
async def test_details_leave_out_a_latency_the_registry_omits():
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_registry_meta(),
    ):
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert details.model_latency_ms is None


@pytest.mark.asyncio
async def test_details_of_a_pipeline_id_name_its_family_and_stage_tokens():
    table = {_DET_SMALL: "object-detection", _REC_MEDIUM: "text-only-ocr"}
    with _recording_registry(table, []):
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k")
        )

    assert details == ModelStat(
        task_type="structured-ocr",
        default_action="infer",
        model_architecture="pp_ocr",
        model_variant="small-medium",
    )


@pytest.mark.asyncio
async def test_details_of_passthrough_carry_no_architecture():
    details = await stat_model_details_while_checking_auth(
        CommonRequestParams(model_id="passthrough/x", api_key="k")
    )

    assert details == ModelStat(task_type="passthrough", default_action="infer")


def _blocked_registry(started: threading.Event, release: threading.Event, calls: list):
    def _metadata(model_id, api_key=None, **_):
        calls.append((model_id, api_key))
        started.set()
        release.wait(10)
        return _meta()

    return patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    )


def _fake_clock(now: list):
    return patch(
        "inference_server.framework.model_stat.time",
        SimpleNamespace(monotonic=lambda: now[0]),
    )


@pytest.mark.asyncio
async def test_cancelling_one_waiter_does_not_fail_another_sharing_its_lookup():
    started, release, calls = threading.Event(), threading.Event(), []
    cp = CommonRequestParams(model_id="acme/1", api_key="k")
    with _blocked_registry(started, release, calls):
        first = asyncio.create_task(stat_model_while_checking_auth(cp))
        second = asyncio.create_task(stat_model_while_checking_auth(cp))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        finally:
            release.set()
        assert await second == ("object-detection", "infer")

    assert calls == [("acme/1", "k")]
    assert model_stat._inflight == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised, expected",
    [
        (ModelNotFoundError, LookupError),
        (PaymentRequiredModelAccessError, RuntimeError),
        (ForbiddenModelAccessError, RuntimeError),
        (UsagePausedModelAccessError, RuntimeError),
    ],
)
async def test_registry_refusals_are_cached_for_ten_seconds(raised, expected):
    now = [1000.0]
    calls: list = []

    def _metadata(model_id, api_key=None, **_):
        calls.append(model_id)
        raise raised(message="refused", help_url="")

    cp = CommonRequestParams(model_id="acme/1", api_key="k")
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ), _fake_clock(now):
        for _ in range(2):
            with pytest.raises(expected) as first_errors:
                await stat_model_while_checking_auth(cp)
            assert isinstance(first_errors.value.__cause__, raised)
        now[0] += 9.0
        with pytest.raises(expected):
            await stat_model_while_checking_auth(cp)
        assert calls == ["acme/1"]

        now[0] += 2.0
        with pytest.raises(expected):
            await stat_model_while_checking_auth(cp)

    assert calls == ["acme/1", "acme/1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised",
    [
        RetryError(message="timed out", help_url=""),
        ModelRetrievalError(message="registry answered 500", help_url=""),
        OSError("connection refused"),
    ],
)
async def test_transient_registry_failures_are_not_cached(raised):
    now = [1000.0]
    outcomes = iter([raised])
    calls: list = []

    def _metadata(model_id, api_key=None, **_):
        calls.append(model_id)
        outcome = next(outcomes, None)
        if outcome is not None:
            raise outcome
        return _meta()

    cp = CommonRequestParams(model_id="acme/1", api_key="k")
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ), _fake_clock(now):
        with pytest.raises(RuntimeError):
            await stat_model_while_checking_auth(cp)
        assert await stat_model_while_checking_auth(cp) == ("object-detection", "infer")

    assert calls == ["acme/1", "acme/1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised, status_code",
    [
        (PaymentRequiredModelAccessError, 402),
        (ForbiddenModelAccessError, 403),
        (UsagePausedModelAccessError, 423),
    ],
)
async def test_registry_refusals_carry_the_registry_status(raised, status_code):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=raised(message="refused", help_url=""),
    ):
        with pytest.raises(RuntimeError) as refused:
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="acme/1", api_key="k")
            )

    assert type(refused.value) is RuntimeError
    assert isinstance(refused.value.__cause__, raised)
    assert registry_refusal_status(refused.value) == status_code


@pytest.mark.asyncio
async def test_lookup_keys_never_hold_the_raw_api_key():
    secret = "raw-secret-api-key"
    started, release, calls = threading.Event(), threading.Event(), []
    with _blocked_registry(started, release, calls):
        lookup = asyncio.create_task(
            stat_model_while_checking_auth(
                CommonRequestParams(model_id="acme/1", api_key=secret)
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 5)
            in_flight_keys = repr(list(model_stat._inflight))
        finally:
            release.set()
        await lookup
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=ModelNotFoundError(message="nope", help_url=""),
    ):
        with pytest.raises(LookupError):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="acme/2", api_key=secret)
            )

    assert "acme/1" in in_flight_keys
    assert secret not in in_flight_keys
    assert len(model_stat._cache._data) == 1
    assert secret not in repr(list(model_stat._cache._data))
    assert secret not in repr(list(getattr(model_stat, "_negative_cache")._data))


@pytest.mark.asyncio
async def test_a_lookup_that_never_returns_is_released_at_the_deadline():
    started, release, calls = threading.Event(), threading.Event(), []

    def _metadata(model_id, api_key=None, **_):
        calls.append(model_id)
        if len(calls) == 1:
            started.set()
            release.wait(10)
        return _meta()

    cp = CommonRequestParams(model_id="acme/1", api_key="k")
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ), patch(
        "inference_server.framework.model_stat._LOOKUP_DEADLINE_S", 0.05, create=True
    ):
        try:
            with pytest.raises(RuntimeError) as timed_out:
                await stat_model_while_checking_auth(cp)
            assert started.is_set()
            assert model_stat._inflight == {}
            assert await stat_model_while_checking_auth(cp) == (
                "object-detection",
                "infer",
            )
        finally:
            release.set()

    assert isinstance(timed_out.value.__cause__, requests.exceptions.Timeout)
    assert calls == ["acme/1", "acme/1"]


def test_stat_route_tries_share_one_deadline(monkeypatch):
    from inference_server import configuration, platform_http

    now = [100.0]
    timeouts: list = []

    def _get(url, *, headers, timeout):
        timeouts.append(timeout)
        now[0] += 70.0
        response = requests.Response()
        response.status_code = 503
        return response

    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 3)
    monkeypatch.setattr(platform_http, "_sleep", lambda _s: None)
    monkeypatch.setattr(platform_http, "API_REQUEST_TIMEOUT_S", 120.0)
    monkeypatch.setattr(platform_http, "get_keeping_secrets_on_origin", _get)
    monkeypatch.setattr(model_stat, "_LOOKUP_DEADLINE_S", 120.0, raising=False)
    monkeypatch.setattr(model_stat, "time", SimpleNamespace(monotonic=lambda: now[0]))

    with pytest.raises(RetryError) as timed_out:
        model_stat._get_model_stat(
            "acme/1",
            api_key="k",
            proxy_url_builder=lambda url, query: url,
            deadline=220.0,
        )

    assert timeouts == [120.0, 50.0]
    assert isinstance(timed_out.value.__cause__, requests.exceptions.Timeout)


@pytest.mark.asyncio
async def test_a_queued_stat_route_lookup_tries_only_for_what_is_left_of_its_deadline(
    monkeypatch,
):
    from inference_server import platform_http

    class _CountingExecutor(ThreadPoolExecutor):
        submitted = 0

        def submit(self, *args, **kwargs):
            self.submitted += 1
            return super().submit(*args, **kwargs)

    now = [100.0]
    release = threading.Event()
    timeouts: list = []

    def _blocked(model_id, api_key=None, **_):
        release.wait(10)
        return _meta()

    def _get(url, *, headers, timeout):
        timeouts.append(timeout)
        response = requests.Response()
        response.status_code = 200
        response._content = (
            b'{"modelMetadata": {"taskType": "object-detection",'
            b' "modelArchitecture": "yolov8"}}'
        )
        return response

    executor = _CountingExecutor(max_workers=1)
    monkeypatch.setattr(model_stat, "_lookup_executor", executor)
    monkeypatch.setattr(model_stat, "_LOOKUP_DEADLINE_S", 5.0)
    monkeypatch.setattr(model_stat, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _blocked)
    monkeypatch.setattr(platform_http, "API_REQUEST_TIMEOUT_S", 120.0)
    monkeypatch.setattr(platform_http, "get_keeping_secrets_on_origin", _get)

    blocking = asyncio.ensure_future(
        stat_model_while_checking_auth(
            CommonRequestParams(model_id="blocking/1", api_key="k")
        )
    )
    queued = asyncio.ensure_future(
        model_stat.stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k"), via_stat_route=True
        )
    )
    try:
        for _ in range(500):
            if executor.submitted == 2:
                break
            await asyncio.sleep(0.01)
        now[0] = 103.0
        release.set()
        stat = await asyncio.wait_for(queued, 5)
        await asyncio.wait_for(blocking, 5)
    finally:
        release.set()
        executor.shutdown(wait=True)

    assert stat.task_type == "object-detection"
    assert timeouts == [2.0]


@pytest.mark.asyncio
async def test_cached_refusals_hold_no_traceback_and_no_raw_key():
    secret = "raw-secret-api-key"
    cp = CommonRequestParams(model_id="acme/1", api_key=secret)
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=ForbiddenModelAccessError(message="refused", help_url=""),
    ) as fetch:
        for _ in range(2):
            with pytest.raises(RuntimeError) as refused:
                await stat_model_while_checking_auth(cp)

    cached = [value for _, value in model_stat._negative_cache._data.values()]
    assert fetch.call_count == 1
    assert len(cached) == 1
    assert not isinstance(cached[0], BaseException)
    assert getattr(cached[0], "__traceback__", None) is None
    assert secret not in repr(cached)
    assert isinstance(refused.value.__cause__, ForbiddenModelAccessError)
    assert refused.value.__cause__.__traceback__ is None
    assert str(refused.value) == str(ForbiddenModelAccessError("refused", ""))


@pytest.mark.asyncio
async def test_lookup_keys_never_hold_platform_header_values():
    secret = "service-access-token"
    headers = iter(
        [
            {"X-Access-Token": secret, "X-Workspace": "ws-a"},
            {"X-Access-Token": secret, "X-Workspace": "ws-b"},
            {"X-Access-Token": secret, "X-Workspace": "ws-a"},
        ]
    )
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_meta(),
    ) as fetch, patch(
        "inference_server.framework.model_stat._platform_stat_headers",
        side_effect=lambda: next(headers),
    ):
        for _ in range(3):
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="acme/1", api_key="k")
            )

    assert fetch.call_count == 2
    assert secret not in repr(list(model_stat._cache._data))


@pytest.mark.asyncio
async def test_a_lookup_queued_behind_stuck_threads_fails_at_the_deadline_without_running():
    release = threading.Event()
    calls: list = []

    def _metadata(model_id, api_key=None, **_):
        calls.append(model_id)
        if model_id.startswith("stuck/"):
            release.wait(10)
        return _meta()

    executor = ThreadPoolExecutor(max_workers=2)
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ), patch("inference_server.framework.model_stat._lookup_executor", executor), patch(
        "inference_server.framework.model_stat._LOOKUP_DEADLINE_S", 0.2
    ):
        try:
            for index in range(2):
                with pytest.raises(RuntimeError):
                    await stat_model_while_checking_auth(
                        CommonRequestParams(model_id=f"stuck/{index}", api_key="k")
                    )
            started_at = time.monotonic()
            with pytest.raises(RuntimeError) as timed_out:
                await stat_model_while_checking_auth(
                    CommonRequestParams(model_id="fresh/0", api_key="k")
                )
            assert time.monotonic() - started_at >= 0.15
        finally:
            release.set()

        assert await stat_model_while_checking_auth(
            CommonRequestParams(model_id="fresh/0", api_key="k")
        ) == ("object-detection", "infer")
    executor.shutdown(wait=True)

    assert type(timed_out.value) is RuntimeError
    assert isinstance(timed_out.value.__cause__, requests.exceptions.Timeout)
    assert calls.count("fresh/0") == 1


@pytest.mark.asyncio
async def test_a_burst_of_cold_lookups_larger_than_the_lookup_threads_is_served():
    def _metadata(model_id, api_key=None, **_):
        time.sleep(0.2)
        return _meta()

    burst = model_stat._LOOKUP_THREADS + 8
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ):
        results = await asyncio.gather(
            *(
                stat_model_while_checking_auth(
                    CommonRequestParams(model_id=f"acme/{index}", api_key="k")
                )
                for index in range(burst)
            ),
            return_exceptions=True,
        )

    assert results == [("object-detection", "infer")] * burst


@pytest.mark.asyncio
async def test_pipeline_stage_lookups_share_the_pipeline_lookup_deadline(monkeypatch):
    from inference_server import configuration

    def _metadata(model_id, api_key=None, **_):
        time.sleep(0.3)
        return _meta(task_type="object-detection")

    monkeypatch.setattr(configuration, "MAX_CONCURRENT_IMAGES_PER_REQUEST", 1)
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ), patch("inference_server.framework.model_stat._LOOKUP_DEADLINE_S", 0.4):
        started_at = time.monotonic()
        with pytest.raises(RuntimeError) as timed_out:
            await stat_model_while_checking_auth(
                CommonRequestParams(model_id="pp_ocr/small-medium", api_key="k")
            )
        elapsed = time.monotonic() - started_at

    assert elapsed < 0.55
    assert isinstance(timed_out.value.__cause__, requests.exceptions.Timeout)
    assert _key("pp_ocr/small-medium") not in model_stat._inflight


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_type, architecture, expected",
    [
        ("interactive-instance-segmentation", "sam3", "embed_images"),
        ("vlm", "florence-2", "caption"),
        ("vlm", "moondream2", "caption"),
        ("vlm", "paligemma", "prompt"),
        ("interactive-instance-segmentation", "sam", "embed"),
        ("instance-segmentation", "sam3", "infer"),
        ("object-detection", "rfdetr", "infer"),
        ("vlm", "unknown-architecture", "prompt"),
        ("embedding", None, "embed_images"),
    ],
)
async def test_model_default_action_is_the_family_default_when_dispatch_serves_it(
    task_type, architecture, expected
):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=_registry_meta(task_type=task_type, architecture=architecture),
    ):
        details = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="k")
        )

    assert model_stat.model_default_action(details) == expected
    assert details.default_action == model_stat._DEFAULT_ACTION_BY_TASK_TYPE.get(
        task_type, "infer"
    )


def test_family_whose_backends_declare_different_actions_has_no_family_actions():
    registry = {("fam", "vlm", "hf"): "first", ("fam", "vlm", "onnx"): "second"}
    declared = {"first": ("caption", "prompt"), "second": ("prompt", "caption")}
    with patch.object(model_stat, "REGISTERED_MODELS", registry), patch.object(
        model_stat, "_declared_actions", side_effect=declared.get
    ):
        families = model_stat._model_families()

    assert families[("fam", "vlm")] is None


@pytest.mark.asyncio
async def test_workflow_stat_does_not_reuse_grant_decisions():
    params = CommonRequestParams(model_id="acme/1", api_key="wfgr_fresh")
    with patch.object(
        model_stat,
        "_fetch_and_map",
        side_effect=[
            ModelStat("object-detection", "infer"),
            PermissionError(),
            ModelStat("object-detection", "infer"),
        ],
    ) as fetch:
        first = await stat_model_details_while_checking_auth(
            params, via_stat_route=True
        )
        with pytest.raises(PermissionError):
            await stat_model_details_while_checking_auth(params, via_stat_route=True)
        assert (
            await stat_model_details_while_checking_auth(params, via_stat_route=True)
            == first
        )
        assert fetch.await_count == 3


@pytest.mark.parametrize("mode", ["other_origin", "no_tls", "gateway", "redirect"])
def test_grant_model_lookup_requires_verified_direct_request(monkeypatch, mode):
    base = "https://platform.example"
    monkeypatch.setattr(model_stat.configuration, "API_BASE_URL", base)
    monkeypatch.setattr(
        model_stat.configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal"
    )
    monkeypatch.setattr(
        model_stat.configuration, "ROBOFLOW_API_VERIFY_SSL", mode != "no_tls"
    )
    monkeypatch.setattr(
        model_stat,
        "ROBOFLOW_API_HOST",
        "https://other.example" if mode == "other_origin" else base + "/",
    )
    if mode == "gateway":
        monkeypatch.setattr(
            model_stat.platform_http, "wrap_url", lambda _: "https://gateway.example"
        )
    with rm.Mocker() as api:
        api.get(rm.ANY, status_code=307, headers={"Location": "https://other.example"})
        with pytest.raises(RuntimeError):
            model_stat._get_model_stat(
                "private/1",
                "wfgr_test",
                proxy_url_builder=lambda url, query: url,
                deadline=time.monotonic() + 5,
            )
        assert api.call_count == int(mode == "redirect")
        if api.called:
            assert api.last_request.headers["Authorization"] == "Bearer wfgr_test"
            assert (
                api.last_request.headers["X-Roboflow-Internal-Service-Secret"]
                == "internal"
            )
