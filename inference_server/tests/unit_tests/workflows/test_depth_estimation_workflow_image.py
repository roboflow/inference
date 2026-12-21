import base64
import io
import uuid

import cv2
import numpy as np
import pytest
from matplotlib import colormaps
from PIL import Image

from inference_server.legacy.bridge import Route
from inference_server.workflows.models_provider import GatewayModelsProvider
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.workflows.test_models_provider import FakeSyncBridge

_DEPTH_MAP = np.arange(256, dtype=np.float32).reshape(16, 16)


def _depth_levels(depth_map):
    depth_min = depth_map.min()
    depth_max = depth_map.max()
    normalized_depth = (depth_map - depth_min) / (depth_max - depth_min)

    return (normalized_depth * 255.0).astype(np.uint8)


def _opencv_viridis(depth_map):
    colored_depth = cv2.applyColorMap(_depth_levels(depth_map), cv2.COLORMAP_VIRIDIS)

    return cv2.cvtColor(colored_depth, cv2.COLOR_BGR2RGB)


def _matplotlib_viridis(depth_map):
    colored_depth = colormaps["viridis"](_depth_levels(depth_map))

    return (colored_depth[:, :, :3] * 255).astype(np.uint8)


_FAMILIES = [
    pytest.param(
        "depth-anything-v2/small", "DepthAnythingV2HF", _opencv_viridis, id="v2"
    ),
    pytest.param(
        "depth-anything-v3/small", "DepthAnythingV3Torch", _matplotlib_viridis, id="v3"
    ),
]

_ROUTES = [
    ("/workflows/run", True),
    ("/infer/workflows", True),
    ("/ws/workflows/wf", False),
    ("/infer/workflows/ws/wf", False),
]


def _depth_step(model_id):
    return {
        "type": "roboflow_core/depth_estimation@v1",
        "name": "d",
        "images": "$inputs.image",
        "model_version": model_id,
    }


def _depth_image_workflow(model_id):
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [_depth_step(model_id)],
        "outputs": [
            {"type": "JsonField", "name": "depth_image", "selector": "$steps.d.image"},
            {"type": "JsonField", "name": "depth", "selector": "$steps.d.*"},
        ],
    }


def _chained_depth_image_workflow(model_id):
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            _depth_step(model_id),
            {
                "type": "roboflow_core/convert_grayscale@v1",
                "name": "gray",
                "image": "$steps.d.image",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "gray_image",
                "selector": "$steps.gray.image",
            },
        ],
    }


def _jpeg_b64():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def _encoded(numpy_image):
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="expected"),
        numpy_image=numpy_image,
    )

    return image.base64_image


def _run(legacy_client, monkeypatch, path, inline, workflow, model_id, class_name):
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: workflow,
    )
    gateway = FakeGateway(
        predictions={(model_id, "infer"): _DEPTH_MAP},
        model_info={
            model_id: {"actions": {"infer": {}}, "model_class_name": class_name}
        },
    )
    image = {"type": "base64", "value": _jpeg_b64()}
    payload = {"inputs": {"image": image}, "api_key": "k"}
    if inline:
        payload["specification"] = workflow

    response = legacy_client(gateway).post(path, json=payload)

    return response


def _provider(model_id, class_name):
    bridge = FakeSyncBridge()
    bridge.routes[model_id] = Route(
        model_id=model_id,
        registry_id=model_id,
        task_type="depth-estimation",
        action="infer",
        actions={"infer"},
        model_class_name=class_name,
    )
    bridge.predictions[(model_id, "infer")] = _DEPTH_MAP
    provider = GatewayModelsProvider(bridge, api_key=None)

    return provider


@pytest.mark.parametrize("model_id,class_name,legacy_colours", _FAMILIES)
def test_depth_estimation_image_is_the_legacy_colour_map_of_the_model(
    model_id, class_name, legacy_colours
):
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    provider = _provider(model_id, class_name)
    image = {"type": "numpy_object", "value": np.zeros((16, 16, 3), np.uint8)}

    first = provider.run_depth_estimation(model_id, image)["image"]
    second = provider.run_depth_estimation(model_id, image)["image"]

    parent_id = first.parent_metadata.parent_id
    legacy_image = WorkflowImageData(
        numpy_image=legacy_colours(_DEPTH_MAP),
        parent_metadata=ImageParentMetadata(parent_id=parent_id),
    )
    assert isinstance(first, WorkflowImageData)
    assert first.numpy_image.dtype == np.uint8
    assert np.array_equal(first.numpy_image, legacy_image.numpy_image)
    assert str(uuid.UUID(parent_id)) == parent_id
    assert first.parent_metadata == legacy_image.parent_metadata
    assert (
        first.workflow_root_ancestor_metadata
        == legacy_image.workflow_root_ancestor_metadata
    )
    assert second.parent_metadata.parent_id != parent_id


@pytest.mark.parametrize("model_id,class_name,legacy_colours", _FAMILIES)
@pytest.mark.parametrize("path,inline", _ROUTES)
def test_depth_estimation_image_output_is_the_legacy_image(
    legacy_client, monkeypatch, path, inline, model_id, class_name, legacy_colours
):
    workflow = _depth_image_workflow(model_id)

    response = _run(
        legacy_client, monkeypatch, path, inline, workflow, model_id, class_name
    )

    assert response.status_code == 200, response.text
    outputs = response.json()["outputs"][0]
    expected = _encoded(legacy_colours(_DEPTH_MAP))
    assert outputs["depth_image"]["type"] == "base64"
    assert outputs["depth_image"]["value"] == expected
    assert outputs["depth"]["image"]["value"] == expected


@pytest.mark.parametrize("model_id,class_name,legacy_colours", _FAMILIES)
@pytest.mark.parametrize("path,inline", _ROUTES)
def test_depth_estimation_image_feeds_a_downstream_image_block(
    legacy_client, monkeypatch, path, inline, model_id, class_name, legacy_colours
):
    workflow = _chained_depth_image_workflow(model_id)

    response = _run(
        legacy_client, monkeypatch, path, inline, workflow, model_id, class_name
    )

    assert response.status_code == 200, response.text
    gray = cv2.cvtColor(legacy_colours(_DEPTH_MAP), cv2.COLOR_BGR2GRAY)
    assert response.json()["outputs"][0]["gray_image"]["value"] == _encoded(gray)


@pytest.mark.parametrize("model_id,class_name,legacy_colours", _FAMILIES)
def test_depth_estimation_returns_one_legacy_image_per_input_image(
    legacy_client, monkeypatch, model_id, class_name, legacy_colours
):
    workflow = _depth_image_workflow(model_id)
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: workflow,
    )
    gateway = FakeGateway(
        predictions={(model_id, "infer"): _DEPTH_MAP},
        model_info={
            model_id: {"actions": {"infer": {}}, "model_class_name": class_name}
        },
    )
    image = {"type": "base64", "value": _jpeg_b64()}

    response = legacy_client(gateway).post(
        "/workflows/run",
        json={"specification": workflow, "inputs": {"image": [image, image]}},
    )

    assert response.status_code == 200, response.text
    outputs = response.json()["outputs"]
    expected = _encoded(legacy_colours(_DEPTH_MAP))
    assert [output["depth_image"]["value"] for output in outputs] == [
        expected,
        expected,
    ]
    assert [c[0] for c in gateway.calls].count("infer") == 2


_METRIC_MODEL_ALIAS = "yolo26n-depth-768"
_METRIC_MODEL_ID = "yolo26-pretrains/yolo26n-depth"
_METRIC_CLASS_NAME = "YOLO26ForDepthEstimationOnnx"


def _legacy_metric_normalized_depth(depth_map):
    depth_min = depth_map.min()
    depth_max = depth_map.max()

    return (depth_max - depth_map) / (depth_max - depth_min)


def _legacy_metric_image(depth_map):
    depth_for_viz = (_legacy_metric_normalized_depth(depth_map) * 255.0).astype(
        np.uint8
    )
    colored_depth = colormaps["viridis"](depth_for_viz)

    return (colored_depth[:, :, :3] * 255).astype(np.uint8)


def _metric_depth_workflow(model_id):
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [_depth_step(model_id)],
        "outputs": [
            {
                "type": "JsonField",
                "name": "normalized_depth",
                "selector": "$steps.d.normalized_depth",
            },
            {"type": "JsonField", "name": "depth_image", "selector": "$steps.d.image"},
        ],
    }


@pytest.mark.parametrize("path,inline", _ROUTES)
def test_metric_depth_workflow_output_is_the_legacy_inverted_map(
    legacy_client, fake_stat, monkeypatch, path, inline
):
    fake_stat[_METRIC_MODEL_ID] = ("depth-estimation", "infer")
    workflow = _metric_depth_workflow(_METRIC_MODEL_ALIAS)
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: workflow,
    )
    gateway = FakeGateway(
        predictions={(_METRIC_MODEL_ID, "infer"): _DEPTH_MAP},
        model_info={
            _METRIC_MODEL_ID: {
                "actions": {"infer": {}},
                "model_class_name": _METRIC_CLASS_NAME,
            }
        },
    )
    image = {"type": "base64", "value": _jpeg_b64()}
    payload = {"inputs": {"image": image}, "api_key": "k"}
    if inline:
        payload["specification"] = workflow

    response = legacy_client(gateway).post(path, json=payload)

    assert response.status_code == 200, response.text
    outputs = response.json()["outputs"][0]
    normalized_depth = np.asarray(outputs["normalized_depth"], dtype=np.float32)
    assert normalized_depth[0, 0] == 1.0
    assert normalized_depth[-1, -1] == 0.0
    assert np.array_equal(normalized_depth, _legacy_metric_normalized_depth(_DEPTH_MAP))
    assert outputs["depth_image"]["value"] == _encoded(_legacy_metric_image(_DEPTH_MAP))


def test_metric_depth_provider_returns_the_legacy_inverted_map_and_image():
    provider = _provider(_METRIC_MODEL_ID, _METRIC_CLASS_NAME)
    image = {"type": "numpy_object", "value": np.zeros((16, 16, 3), np.uint8)}

    result = provider.run_depth_estimation(_METRIC_MODEL_ID, image)

    legacy_normalized_depth = _legacy_metric_normalized_depth(_DEPTH_MAP)
    assert result["normalized_depth"].dtype == legacy_normalized_depth.dtype
    assert np.array_equal(result["normalized_depth"], legacy_normalized_depth)
    assert np.array_equal(result["image"].numpy_image, _legacy_metric_image(_DEPTH_MAP))
