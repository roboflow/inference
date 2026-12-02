from unittest.mock import Mock

import pytest
from roboflow_workflows.core_steps.sinks.s3 import v1
from roboflow_workflows.execution_engine.core import ExecutionEngine


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_s3_sink_keeps_batches_in_their_selected_bucket_and_flushes_on_close(
    monkeypatch, version
):
    client = Mock()
    monkeypatch.setattr(v1, "create_s3_client", lambda **kwargs: client)
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": "text", "kind": ["string"]},
            {"type": "WorkflowParameter", "name": "bucket", "kind": ["string"]},
        ],
        "steps": [
            {
                "type": f"roboflow_core/s3_sink@{version}",
                "name": "log",
                "content": "$inputs.text",
                "bucket_name": "$inputs.bucket",
                "output_mode": "append_log",
                "file_type": "txt",
                "aws_access_key_id": "key",
                "aws_secret_access_key": "secret",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "message", "selector": "$steps.log.message"}
        ],
    }
    engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={"workflows_core.disable_sinks": False},
    )
    try:
        for bucket, entries in [("bucket-a", ["a1", "a2"]), ("bucket-b", ["b1", "b2"])]:
            results = engine.run(runtime_parameters={"bucket": bucket, "text": entries})
            assert results[0]["message"].startswith("Data saved")
            assert results[1]["message"].startswith(
                "Data buffered" if version == "v2" else "Data saved"
            )
        assert client.put_object.call_count == (3 if version == "v2" else 4)
    finally:
        engine.close()
    engine.close()
    assert [
        (call.kwargs["Bucket"], call.kwargs["Body"])
        for call in client.put_object.call_args_list
    ] == [
        ("bucket-a", b"a1\n"),
        ("bucket-a", b"a1\na2\n"),
        ("bucket-b", b"b1\n"),
        ("bucket-b", b"b1\nb2\n"),
    ]
