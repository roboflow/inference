import h11
import pytest

from inference_server.middlewares.model_load import HEADER_SAFE_VALUE
from tests.unit_tests.legacy.conftest import FakeGateway

PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}


@pytest.mark.parametrize(
    "workflow_id",
    ["测试", "a\nb", "a\r\nX-Injected: 1", "a\x7fb", " wf-1", "wf-1 ", " "],
)
def test_inline_run_succeeds_without_header_for_unencodable_workflow_id(
    legacy_client, workflow_id
):
    client = legacy_client(FakeGateway())

    response = client.post(
        "/workflows/run",
        json={
            "workflow_id": workflow_id,
            "specification": PASSTHROUGH_WF,
            "inputs": {"x": 3},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 3}]
    assert "X-Workflow-Id" not in response.headers
    assert "X-Injected" not in response.headers


def test_saved_run_succeeds_without_header_for_non_latin1_workflow_id(
    legacy_client, monkeypatch
):
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: PASSTHROUGH_WF,
    )
    client = legacy_client(FakeGateway())

    response = client.post("/ws/workflows/测试", json={"inputs": {"x": 3}})

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 3}]
    assert "X-Workflow-Id" not in response.headers


def test_inline_run_keeps_header_for_encodable_workflow_id(legacy_client):
    client = legacy_client(FakeGateway())

    response = client.post(
        "/workflows/run",
        json={
            "workflow_id": "wf-1",
            "specification": PASSTHROUGH_WF,
            "inputs": {"x": 3},
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["X-Workflow-Id"] == "wf-1"


HEADER_VALUE_TABLE = [
    ("wf-1", True),
    ("a b", True),
    (" wf-1", False),
    ("wf-1 ", False),
    (" ", False),
    ("caf\u00e9", True),
    ("\u00a0x", True),
    ("x\u00ff", True),
    ("a\x00b", False),
    ("a\x7fb", False),
    ("a\x85b", False),
    ("a\nb", False),
    ("测试", False),
]


def _h11_accepts(value):
    try:
        h11.Response(
            status_code=200, headers=[(b"x-workflow-id", value.encode("latin-1"))]
        )
    except (UnicodeEncodeError, h11.LocalProtocolError):
        return False
    return True


@pytest.mark.parametrize("workflow_id, allowed", HEADER_VALUE_TABLE)
def test_header_check_never_allows_value_h11_refuses(workflow_id, allowed):
    assert bool(HEADER_SAFE_VALUE.fullmatch(workflow_id)) is allowed
    if allowed:
        assert _h11_accepts(workflow_id)
