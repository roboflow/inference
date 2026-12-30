import time
from pathlib import Path

import pytest

from inference_server.hosted.workflow_dispatch import resolve_dispatch


def test_both_server_packages_ship_the_same_policy():
    repo = Path(__file__).resolve().parents[4]
    legacy = repo / "inference/core/interfaces/http/workflow_dispatch.py"
    current = repo / "inference_server/inference_server/hosted/workflow_dispatch.py"
    assert legacy.read_bytes() == current.read_bytes()
    legacy_credentials = repo / "inference/core/workflow_credentials.py"
    current_credentials = (
        repo / "inference_server/inference_server/workflow_credentials.py"
    )
    assert legacy_credentials.read_bytes() == current_credentials.read_bytes()


@pytest.mark.parametrize(
    "path,operation,non_billable",
    [
        ("/workflows/run", "run", False),
        ("/workflows/blocks/describe", "describe", True),
        ("/initialise_webrtc_worker", "stream", False),
        ("/sam3/concept_segment", "sam3/concept_segment", True),
        ("/sam3/visual_segment", "sam3/visual_segment", True),
        ("/inference_pipelines/pipe-1/terminate", "terminate", False),
    ],
)
def test_dispatch_requires_exact_unexpired_approval(path, operation, non_billable):
    headers = [(b"x-roboflow-workflow-id", b"a")]
    body = {}
    if operation in {"run", "stream", "describe"}:
        body["api_key"] = "wfgr_example"
    else:
        headers.append((b"authorization", b"Bearer wfgr_example"))
    if operation == "run":
        body.update(workflow_id="a", specification={"steps": []})
    if operation == "stream":
        body["workflow_configuration"] = {"workflow_specification": {"steps": []}}
    request = dict(
        scope={"method": "POST", "path": path, "headers": headers},
        credential="wfgr_example",
        body=body,
    )
    assert resolve_dispatch(**request, non_billable=not non_billable) is None
    dispatch = resolve_dispatch(**request, non_billable=non_billable)
    assert dispatch.operation == operation
    assert dispatch.billable is not non_billable
    assert "wfgr_example" not in repr(dispatch)
    decision = {
        "workflowId": "a",
        "operation": operation,
        "expiresAt": int(time.time()) + 60,
    }
    assert dispatch.approved({"workflowGrant": decision, "underCap": True})
    assert dispatch.approved({"workflowGrant": decision}) is non_billable
    assert not dispatch.approved({"underCap": True})
    for change in [
        {"workflowId": "b"},
        {"operation": "unknown"},
        {"expiresAt": int(time.time())},
        {"expiresAt": "never"},
    ]:
        assert not dispatch.approved(
            {"workflowGrant": {**decision, **change}, "underCap": True}
        )


@pytest.mark.parametrize(
    "query",
    [
        b"api_key=other",
        b"api_key=wfgr_example&api_key=other",
        b"workflow_id=a",
        b"countinference=false",
        b"countinference=false&countinference=true",
    ],
)
def test_dispatch_rejects_ambiguous_run_parameters(query):
    assert (
        resolve_dispatch(
            scope={
                "path": "/workflows/run",
                "method": "POST",
                "query_string": query,
                "headers": [(b"x-roboflow-workflow-id", b"a")],
            },
            credential="wfgr_example",
            body={"api_key": "wfgr_example", "workflow_id": "a", "specification": {}},
            non_billable=False,
        )
        is None
    )


def test_dispatch_declines_an_older_workflows_package(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules,
        "roboflow_workflows.core_steps.models.foundation.segment_anything_common.proxy",
        None,
    )
    assert (
        resolve_dispatch(
            scope={
                "method": "POST",
                "path": "/workflows/run",
                "headers": [(b"x-roboflow-workflow-id", b"a")],
            },
            credential="wfgr_example",
            body={
                "api_key": "wfgr_example",
                "workflow_id": "a",
                "specification": {"steps": []},
            },
            non_billable=False,
        )
        is None
    )
