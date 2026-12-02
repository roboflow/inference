import gc
import json
import subprocess
import sys
from textwrap import dedent
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError
from roboflow_workflows.core_steps.sinks.s3 import v1


@pytest.fixture
def boto(monkeypatch):
    factory = Mock(side_effect=lambda *args, **kwargs: Mock())
    v1._cached_s3_client.cache_clear()
    monkeypatch.setattr(v1.boto3, "client", factory)
    yield factory
    v1._cached_s3_client.cache_clear()


@pytest.fixture
def s3(boto):
    return v1.create_s3_client("key", "secret", None)


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(v1, "monotonic", clock)
    return clock


def run(block, content, *, upload_interval_seconds=30, **overrides):
    parameters = {
        "file_type": "txt",
        "output_mode": "append_log",
        "bucket_name": "bucket-a",
        "s3_prefix": "logs",
        "file_name_prefix": "run",
        "max_entries_per_file": 1024,
        "upload_interval_seconds": upload_interval_seconds,
        "aws_access_key_id": "key",
        "aws_secret_access_key": "secret",
    }
    return block.run(content=content, **(parameters | overrides))


def bodies(client):
    return [call.kwargs["Body"] for call in client.put_object.call_args_list]


def failed_put():
    return ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "PutObject"
    )


def test_v1_manifest_defaults_to_immediate_uploads_and_accepts_an_interval_selector():
    fields = dict(
        type="roboflow_core/s3_sink@v1",
        name="log",
        content="$inputs.text",
        output_mode="append_log",
        bucket_name="test",
    )
    assert v1.BlockManifest(**fields).upload_interval_seconds == 0
    for value in (0, 30, "$inputs.interval"):
        assert (
            v1.BlockManifest(
                **fields, upload_interval_seconds=value
            ).upload_interval_seconds
            == value
        )
    with pytest.raises(ValidationError):
        v1.BlockManifest(**fields, upload_interval_seconds=-1)


def test_block_instances_reuse_bounded_client_cache_and_require_explicit_credentials(
    boto,
):
    run(v1.S3SinkBlockV1(), "one")
    run(v1.S3SinkBlockV1(), "two", upload_interval_seconds=0)
    original = v1.create_s3_client("key", "secret", None)
    assert boto.call_count == 1
    for credentials in [(None, None), ("key", ""), ("", "secret")]:
        with pytest.raises(ValueError):
            v1.create_s3_client(*credentials, None)
    assert boto.call_count == 1

    for i in range(v1.MAX_CACHED_S3_CLIENTS):
        v1.create_s3_client(f"key-{i}", "secret", None)
    assert v1._cached_s3_client.cache_info().currsize == 32
    assert v1.create_s3_client("key", "secret", None) is not original


def test_interval_rotation_and_close_share_one_object_until_the_limit(s3, clock):
    block = v1.S3SinkBlockV1()
    for index, elapsed in enumerate((0, 10, 30, 31, 32, 33)):
        clock.return_value = elapsed
        result = run(block, str(index), max_entries_per_file=4)
        assert result["error_status"] is False
        assert result["message"].startswith("Data buffered") == (index in (1, 5))

    block.close()
    block.close()
    assert bodies(s3) == [b"0\n", b"0\n1\n2\n", b"0\n1\n2\n3\n", b"4\n", b"4\n5\n"]
    keys = [call.kwargs["Key"] for call in s3.put_object.call_args_list]
    assert keys[0] == keys[1] == keys[2]
    assert keys[3] == keys[4] != keys[0]


def test_string_entry_limit_still_rotates_with_buffering_enabled(s3, clock):
    block = v1.S3SinkBlockV1()
    for value in ("first", "second", "third"):
        run(block, value, max_entries_per_file="2")
    assert bodies(s3) == [b"first\n", b"first\nsecond\n", b"third\n"]


@pytest.mark.parametrize(
    ("mode", "interval", "expected"),
    [
        ("append_log", 0, [b"a\n", b"a\nb\n"]),
        ("separate_files", 3600, [b"a", b"b"]),
    ],
)
def test_immediate_modes_write_each_entry_once(s3, clock, mode, interval, expected):
    block = v1.S3SinkBlockV1()
    for item in ("a", "b"):
        run(block, item, output_mode=mode, upload_interval_seconds=interval)
    block.close()
    assert bodies(s3) == expected


def test_failed_uploads_retry_even_if_the_next_interval_increases(s3, clock):
    block = v1.S3SinkBlockV1()
    s3.put_object.side_effect = [failed_put(), None, failed_put(), None]
    statuses = []
    for i, (elapsed, interval) in enumerate(((0, 30), (1, 60), (31, 30), (32, 120))):
        clock.return_value = elapsed
        statuses.append(
            run(block, str(i), upload_interval_seconds=interval)["error_status"]
        )
    assert statuses == [True, False, True, False]
    assert bodies(s3)[-1] == b"0\n1\n2\n3\n"


def test_failed_rotation_retains_full_object_and_rejects_incoming_entry(s3, clock):
    block = v1.S3SinkBlockV1()
    s3.put_object.side_effect = [None, failed_put(), failed_put(), None, None]
    statuses = [
        run(block, item, max_entries_per_file=limit)["error_status"]
        for item, limit in (("a", 3), ("b", 3), ("c", 3), ("d", 10), ("d", 10))
    ]
    assert statuses == [False, False, True, True, False]
    assert bodies(s3) == [b"a\n", b"a\nb\nc\n", b"a\nb\nc\n", b"a\nb\nc\n", b"d\n"]
    keys = [call.kwargs["Key"] for call in s3.put_object.call_args_list]
    assert len(set(keys[:4])) == 1
    assert keys[4] != keys[0]


@pytest.mark.parametrize(
    "destination_change",
    [
        {"bucket_name": "bucket-b"},
        {"s3_prefix": "other"},
        {"file_name_prefix": "other"},
        {"aws_access_key_id": "other"},
        {"aws_secret_access_key": "rotated"},
        {"aws_region": "eu-west-1"},
        {"file_type": "csv"},
    ],
)
def test_destination_change_flushes_old_log_before_accepting_new_entry(
    s3, clock, destination_change
):
    block = v1.S3SinkBlockV1()
    run(block, "a")
    run(block, "b")
    s3.put_object.side_effect = [failed_put(), None, None]
    failed = run(block, "c", **destination_change)
    assert failed["error_status"] is True
    assert "s3://bucket-a/logs/run_" in failed["message"]
    assert run(block, "c", **destination_change)["error_status"] is False
    new_client = v1.create_s3_client(
        destination_change.get("aws_access_key_id", "key"),
        destination_change.get("aws_secret_access_key", "secret"),
        destination_change.get("aws_region"),
    )
    assert bodies(s3)[:3] == [b"a\n", b"a\nb\n", b"a\nb\n"]
    previous = s3.put_object.call_args_list[2].kwargs
    latest = new_client.put_object.call_args.kwargs
    assert previous["Bucket"] == "bucket-a"
    assert previous["Key"].startswith("logs/run_")
    assert latest["Body"] == b"c\n"
    assert latest["Bucket"] == destination_change.get("bucket_name", "bucket-a")
    assert latest["Key"].startswith(
        f"{destination_change.get('s3_prefix', 'logs')}/{destination_change.get('file_name_prefix', 'run')}_"
    )


def test_evicted_client_does_not_split_an_active_log(s3, clock):
    block = v1.S3SinkBlockV1()
    run(block, "a")
    for i in range(v1.MAX_CACHED_S3_CLIENTS):
        v1.create_s3_client(f"other-{i}", "secret", None)
    result = run(block, "b", s3_prefix="logs/")
    assert result["message"].startswith("Data buffered")
    block.close()
    assert bodies(s3) == [b"a\n", b"a\nb\n"]


def test_json_csv_and_releasing_an_unclosed_block(s3, clock):
    block = v1.S3SinkBlockV1()
    run(block, "name\na", file_type="csv")
    run(block, "name\nb", file_type="csv")
    assert run(block, "{", file_type="json")["error_status"] is True
    assert len(bodies(s3)) == 1

    for i in range(2):
        run(block, json.dumps({"n": i}, indent=2), file_type="json")
    del block
    gc.collect()
    assert bodies(s3) == [
        b"name\na\n",
        b"name\na\nb\n",
        b'{"n": 0}\n',
        b'{"n": 0}\n{"n": 1}\n',
    ]
    assert s3.put_object.call_args.kwargs["ContentType"] == "application/x-ndjson"


def test_close_can_retry_after_failure_without_duplicating_a_successful_put(
    s3, clock, caplog
):
    block = v1.S3SinkBlockV1()
    s3.put_object.side_effect = [None, failed_put(), None]
    run(block, "a")
    run(block, "b")
    block.close()
    assert "Could not flush S3 append log" in caplog.text
    block.close()
    block.close()
    assert bodies(s3) == [b"a\n", b"a\nb\n", b"a\nb\n"]


def test_disabled_sink_never_creates_a_client(boto):
    block = v1.S3SinkBlockV1(disable_sinks=True)
    run(block, "a", aws_access_key_id=None)
    block.close()
    boto.assert_not_called()


def test_live_block_flushes_on_normal_interpreter_exit():
    program = dedent("""
        import json
        from unittest.mock import Mock
        from roboflow_workflows.core_steps.sinks.s3 import v1

        client = Mock()
        client.put_object.side_effect = lambda **kwargs: print(json.dumps(kwargs["Body"].decode()))
        v1.create_s3_client = lambda **kwargs: client
        block = v1.S3SinkBlockV1()
        for entry in ["a", "b"]:
            block.run(content=entry, file_type="txt", output_mode="append_log",
                      bucket_name="test", s3_prefix="", file_name_prefix="log",
                      max_entries_per_file=10, aws_access_key_id="key", aws_secret_access_key="secret",
                      upload_interval_seconds=30)
        assert client.put_object.call_count == 1
        """)
    completed = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert [json.loads(line) for line in completed.stdout.splitlines()] == [
        "a\n",
        "a\nb\n",
    ]
