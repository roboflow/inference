import base64
import io

import numpy as np
import pytest
from PIL import Image

from inference_models.models.base.action_recognition import ActionRecognitionPrediction
from inference_server.legacy.bridge import Route
from inference_server.workflows.models_provider import GatewayModelsProvider
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.workflows.test_models_provider import FakeSyncBridge

MODEL_ID = "clips/1"

SAMPLING = {
    "window_seconds": 2.0,
    "sample_fps": 2.0,
    "min_frames": 1,
    "max_frame_side": 64,
    "mode": "sliding_window",
}

SEGMENTS = [
    ActionRecognitionPrediction(
        start_frame_idx=0, end_frame_idx=1, class_name="wave", confidence=0.9
    )
]

BLOCK_TYPES = [
    pytest.param("roboflow_core/roboflow_action_recognition_model@v1", id="v1"),
    pytest.param("roboflow_core/roboflow_action_recognition_model@v2", id="v2"),
    pytest.param("roboflow_core/roboflow_action_recognition_model@v3", id="v3"),
    pytest.param("roboflow_core/roboflow_action_recognition_model@v4", id="v4"),
]


def _model_info(supports_confidence, supports_observed_duration):
    return {
        "actions": {"infer": {}},
        "class_names": ["wave", "jump"],
        "video_sampling": SAMPLING,
        "model_class_name": "VJepaActionRecognition",
        "supports_confidence": supports_confidence,
        "supports_observed_duration": supports_observed_duration,
    }


def _workflow(block_type):
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": block_type,
                "name": "actions",
                "images": "$inputs.image",
                "model_id": MODEL_ID,
                "stride_seconds": 1.0,
                "confidence": 0.3,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "actions", "selector": "$steps.actions.*"}
        ],
    }


def _frame(frame_number):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="JPEG")
    frame = {
        "type": "base64",
        "value": base64.b64encode(buffer.getvalue()).decode(),
        "video_metadata": {
            "video_identifier": "camera",
            "frame_number": frame_number,
            "frame_timestamp": "2026-01-01T00:00:00",
            "fps": 2.0,
            "comes_from_video_file": False,
        },
    }

    return frame


def _run(legacy_client, fake_stat, block_type, model_info):
    fake_stat[MODEL_ID] = ("action-recognition",)
    gateway = FakeGateway(
        predictions={(MODEL_ID, "infer"): SEGMENTS},
        model_info={MODEL_ID: model_info},
    )
    payload = {
        "specification": _workflow(block_type),
        "inputs": {"image": [_frame(frame_number) for frame_number in range(3)]},
        "api_key": "k",
    }

    response = legacy_client(gateway).post("/workflows/run", json=payload)

    return response, gateway


def _window_params(gateway):
    params = [call[3] for call in gateway.calls if call[0] == "infer"]

    return params


def _last_timeline(response, block_type):
    output = response.json()["outputs"][-1]["actions"]
    if block_type.endswith("@v1"):
        assert output["error_status"] == ""
        return output["timeline"]

    assert output["predictions"]["error_status"] == ""
    return output["predictions"]["timeline"]


@pytest.mark.parametrize("block_type", BLOCK_TYPES)
def test_model_without_confidence_or_duration_classifies_the_window(
    legacy_client, fake_stat, block_type
):
    response, gateway = _run(
        legacy_client, fake_stat, block_type, _model_info(False, False)
    )

    assert response.status_code == 200, response.text
    timeline = _last_timeline(response, block_type)
    assert [entry["class"] for entry in timeline] == ["wave"]
    (params,) = _window_params(gateway)
    assert "confidence" not in params and "duration_seconds" not in params
    assert params["fps"] == 2.0


@pytest.mark.parametrize("block_type", BLOCK_TYPES)
def test_model_with_confidence_and_duration_receives_both(
    legacy_client, fake_stat, block_type
):
    response, gateway = _run(
        legacy_client, fake_stat, block_type, _model_info(True, True)
    )

    assert response.status_code == 200, response.text
    timeline = _last_timeline(response, block_type)
    assert [entry["class"] for entry in timeline] == ["wave"]
    (params,) = _window_params(gateway)
    assert params["confidence"] == 0.3
    assert params["duration_seconds"] == pytest.approx(1.5)


def _provider(route_fields):
    bridge = FakeSyncBridge()
    bridge.routes[MODEL_ID] = Route(
        model_id=MODEL_ID,
        registry_id=MODEL_ID,
        task_type="action-recognition",
        action="infer",
        actions={"infer"},
        video_sampling=SAMPLING,
        **route_fields,
    )
    bridge.predictions[(MODEL_ID, "infer")] = SEGMENTS
    provider = GatewayModelsProvider(bridge, api_key=None)

    return provider, bridge


def test_model_proxy_forwards_confidence_and_duration_when_supported():
    provider, bridge = _provider(
        {"supports_confidence": True, "supports_observed_duration": True}
    )
    frames = [np.zeros((4, 4, 3), np.uint8)]

    model = provider.load_action_recognition_model(MODEL_ID)
    segments = model.infer(frames=frames, fps=2.0, confidence=0.3, duration_seconds=1.5)

    assert segments == SEGMENTS
    assert (model.supports_confidence, model.supports_observed_duration) == (
        True,
        True,
    )
    assert bridge.calls[0][2] == {
        "frames": frames,
        "class_names": None,
        "fps": 2.0,
        "confidence": 0.3,
        "duration_seconds": 1.5,
    }


def test_model_proxy_reports_no_flags_when_the_stats_entry_lacks_them():
    from inference_server.legacy.bridge import _apply_metadata

    route = Route(
        model_id=MODEL_ID,
        registry_id=MODEL_ID,
        task_type="action-recognition",
        action="infer",
    )
    _apply_metadata(route, {"actions": {"infer": {}}, "video_sampling": SAMPLING})
    bridge = FakeSyncBridge()
    bridge.routes[MODEL_ID] = route
    bridge.predictions[(MODEL_ID, "infer")] = SEGMENTS

    model = GatewayModelsProvider(bridge, api_key=None).load_action_recognition_model(
        MODEL_ID
    )
    model.infer(frames=[np.zeros((4, 4, 3), np.uint8)], fps=2.0)

    assert (model.supports_confidence, model.supports_observed_duration) == (
        False,
        False,
    )
    assert "confidence" not in bridge.calls[0][2]
    assert "duration_seconds" not in bridge.calls[0][2]
