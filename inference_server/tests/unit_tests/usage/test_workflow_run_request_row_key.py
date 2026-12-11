import base64
import io

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from inference_server.workflows import execution
from tests.unit_tests.legacy.conftest import FakeGateway

PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}
RUN_PATHS = [
    "/ws/workflows/wf",
    "/infer/workflows/ws/wf",
    "/workflows/run",
    "/infer/workflows",
]
SPECIFICATION_PATHS = {"/workflows/run", "/infer/workflows"}


@pytest.fixture
def executed_keys(monkeypatch):
    keys = []
    build_init_parameters = execution.build_init_parameters

    def _recording(**kwargs):
        keys.append(kwargs["api_key"])

        return build_init_parameters(**kwargs)

    monkeypatch.setattr(execution, "build_init_parameters", _recording)
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: PASSTHROUGH_WF,
    )
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)

    return keys


def _body(path, **fields):
    body = {"inputs": {"x": 3}, **fields}
    if path in SPECIFICATION_PATHS:
        body["specification"] = PASSTHROUGH_WF

    return body


def _request_row(usage_collector):
    rows = [row for row in usage_collector.rows if row["category"] == "request"]
    assert len(rows) == 1

    return rows[0]


@pytest.mark.parametrize("path", RUN_PATHS)
@pytest.mark.parametrize(
    "query,headers,body_key,env_key,expected_key",
    [
        ("?api_key=query-key", {}, "body-key", None, "body-key"),
        (
            "?api_key=query-key",
            {"Authorization": "Bearer header-key"},
            "body-key",
            None,
            "header-key",
        ),
        ("", {"Authorization": "Bearer header-key"}, "body-key", None, "header-key"),
        ("", {}, "body-key", None, "body-key"),
        ("", {}, None, "env-key", "env-key"),
        ("?api_key=query-key", {}, None, "env-key", "env-key"),
        ("?api_key=query-key", {}, None, None, None),
    ],
)
def test_request_row_of_a_run_is_billed_to_the_key_the_run_executed_with(
    usage_client,
    usage_collector,
    executed_keys,
    monkeypatch,
    path,
    query,
    headers,
    body_key,
    env_key,
    expected_key,
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", env_key)
    client = usage_client(FakeGateway())
    fields = {} if body_key is None else {"api_key": body_key}

    response = client.post(
        f"{path}{query}", json=_body(path, **fields), headers=headers
    )

    assert response.status_code == 200, response.text
    assert executed_keys == [expected_key]
    assert _request_row(usage_collector)["api_key"] == (expected_key or "")


def _jpeg_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return base64.b64encode(buffer.getvalue()).decode()


def test_nested_rows_of_a_run_share_the_request_row_key(
    usage_client, usage_collector, executed_keys, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer", "yolov8", "yolov8-n")
    detections = type(
        "Detections",
        (),
        {
            "xyxy": np.array([[1, 1, 3, 5]], dtype=float),
            "confidence": np.array([0.9]),
            "class_id": np.array([0]),
        },
    )()
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )
    client = usage_client(gateway)
    specification = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "det",
                "image": "$inputs.image",
                "model_id": "ds/1",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "det", "selector": "$steps.det.predictions"}
        ],
    }

    response = client.post(
        "/workflows/run?api_key=query-key",
        json={
            "specification": specification,
            "inputs": {"image": {"type": "base64", "value": _jpeg_b64()}},
            "api_key": "body-key",
        },
    )

    assert response.status_code == 200, response.text
    assert executed_keys == ["body-key"]
    keys = {row["category"]: row["api_key"] for row in usage_collector.rows}
    assert keys == {"model": "body-key", "workflows": "body-key", "request": "body-key"}
