"""Execute an exported ONNX artifact through native model and request consumers."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from inference_models import (
    ObjectDetectionModel,
    ObjectDetectionModelWithOrientedBoxes,
    OrientedDetections,
)
from inference_models.models.rfdetr.rfdetr_oriented_object_detection_onnx import (
    RFDetrForOrientedObjectDetectionONNX,
)


def _corners(obb):
    """Ordered corners of [cx, cy, width, height, theta] rows, through the public entity."""
    count = len(obb)
    return OrientedDetections(
        obb=obb,
        class_id=torch.zeros(count, dtype=torch.int32),
        confidence=torch.ones(count),
        heading=torch.zeros(count, dtype=torch.bool),
    ).xyxyxyxy


def class_heading():
    return {"plane": True, "stone": False}


def inference_config(size=64, **network_input):
    config = {
        "image_pre_processing": {},
        "network_input": {
            "training_input_size": {"height": size, "width": size},
            "dynamic_spatial_size_supported": False,
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "padding_value": 114,
            "input_channels": 3,
            "scaling_factor": 255,
            "normalization": [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
        },
        "class_names_operations": [
            {"type": "class_name_removal", "class_name": "background_class83422"}
        ],
        "oriented_boxes": {"class_heading": class_heading()},
    }
    config["network_input"].update(network_input)
    return config


def package(
    tmp_path,
    *,
    side=0,
    box=(0.5, 0.5, 0.4, 0.2, 0.3),
    malformed=None,
    class_index=1,
    network_input=None,
    **loader_options,
):
    dets = np.array([[box]], np.float32)
    labels = np.array([[[100.0, -12.0, -12.0]]], np.float32)
    labels[0, 0, class_index] = 12.0
    heading = np.full((1, 1, 4), -10.0, np.float32)
    heading[0, 0, side] = 10.0
    values = {"dets": dets, "labels": labels, "heading": heading}
    if malformed:
        values[malformed][...] = np.nan
    nodes = [
        helper.make_node("Constant", [], [name], value=numpy_helper.from_array(v))
        for name, v in values.items()
    ]
    graph = helper.make_graph(
        nodes,
        "native-obb",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, v.shape)
            for n, v in values.items()
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.save(model, tmp_path / "weights.onnx")
    (tmp_path / "class_names.txt").write_text("background_class83422\nplane\nstone\n")
    (tmp_path / "inference_config.json").write_text(
        json.dumps(inference_config(**(network_input or {})))
    )
    return RFDetrForOrientedObjectDetectionONNX.from_pretrained(
        str(tmp_path), **loader_options
    )


def producer_letterbox(image, size):
    """rf-detr-internal's training Letterbox: max-side resize (rounded), centered on grey 114.

    >>> producer_letterbox(np.zeros((2, 4, 3), np.uint8), 4)[:, 0, 0].tolist()
    [114, 0, 0, 114]
    """
    from PIL import Image

    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(
        Image.fromarray(image).resize(
            (resized_width, resized_height), resample=Image.Resampling.BILINEAR
        ),
        ((size - resized_width) // 2, (size - resized_height) // 2),
    )
    return np.asarray(canvas)


def model_input_pixels(model, image):
    """The RGB uint8 image the model receives, undoing the ImageNet normalization."""
    inputs, metas = model.pre_process([image])
    rgb = np.rint(
        (
            inputs[0].transpose(1, 2, 0) * np.array([0.229, 0.224, 0.225])
            + np.array([0.485, 0.456, 0.406])
        )
        * 255
    ).astype(np.uint8)
    return rgb, metas[0]


@pytest.mark.parametrize("side", range(4))
@pytest.mark.parametrize("wh", [(0.4, 0.2), (0.2, 0.4), (0.3, 0.3)])
def test_all_front_sides_preserve_footprint_and_directed_squares(tmp_path, side, wh):
    model = package(tmp_path, side=side, box=(0.5, 0.5, *wh, 0.3))
    result = model(np.zeros((35, 73, 3), np.uint8), confidence=0.5)[0]
    assert result.class_id.tolist() == [
        0
    ]  # remapped class identity, never background output0
    assert [model.class_names[i] for i in result.class_id.tolist()] == ["plane"]
    assert result.heading.tolist() == [True]
    scale = (64 / 73 + 31 / 35) / 2
    center = [36.5, (32 - 16) / (31 / 35)]
    expected = torch.tensor([[*center, wh[0] * 64 / scale, wh[1] * 64 / scale, 0.3]])
    actual = _corners(result.obb)[0].numpy()
    reference = _corners(expected)[0].numpy()
    np.testing.assert_allclose(
        sorted(map(tuple, actual)), sorted(map(tuple, reference)), atol=1e-5
    )
    expected_angle = (0.3 + side * math.pi / 2 + math.pi) % (2 * math.pi) - math.pi
    assert result.obb[0, 4].item() == pytest.approx(expected_angle, abs=1e-6)
    assert result.obb[0, 2:4].tolist() == pytest.approx(
        [wh[side % 2] * 64 / scale, wh[1 - side % 2] * 64 / scale]
    )
    assert result.obb[0, :2].tolist() == pytest.approx([36.5, 16 / (31 / 35)])
    assert result.xyxy.dtype.is_floating_point


def test_model_is_not_an_axis_aligned_object_detection_model(tmp_path):
    """Code that dispatches on ObjectDetectionModel must not pick this model up and drop the angle."""
    model = package(tmp_path)

    assert isinstance(model, ObjectDetectionModelWithOrientedBoxes)
    assert not isinstance(model, ObjectDetectionModel)


def test_class_heading_travels_in_result_metadata(tmp_path):
    """The base class knows nothing about fronts; the per-class table is result metadata."""
    model = package(tmp_path)
    result = model(np.zeros((35, 73, 3), np.uint8), confidence=0)[0]

    assert not hasattr(ObjectDetectionModelWithOrientedBoxes, "class_heading")
    assert result.image_metadata["class_heading"] == class_heading()
    assert result.to_supervision().metadata["class_heading"] == class_heading()


def test_oriented_detections_without_heading_convert_to_supervision():
    detections = OrientedDetections(
        obb=torch.tensor([[10.0, 20.0, 8.0, 4.0, 0.0]]),
        class_id=torch.tensor([0], dtype=torch.int32),
        confidence=torch.tensor([0.9]),
    )

    converted = detections.to_supervision()

    assert detections.heading is None
    assert "heading" not in converted.data
    assert converted.xyxy.tolist() == [[6.0, 18.0, 14.0, 22.0]]


def test_result_carries_geometry_only_and_derives_bounds_and_corners(tmp_path):
    result = package(tmp_path)(np.zeros((35, 73, 3), np.uint8), confidence=0)[0]

    assert isinstance(result, OrientedDetections)
    assert not hasattr(result, "detection_id") and not hasattr(result, "class_names")
    corners = result.xyxyxyxy
    assert corners.shape == (len(result), 4, 2)
    torch.testing.assert_close(
        result.xyxy, torch.cat((corners.amin(1), corners.amax(1)), dim=-1)
    )
    converted = result.to_supervision()
    np.testing.assert_allclose(converted.data["xyxyxyxy"], corners.numpy())
    np.testing.assert_allclose(converted.data["obb"], result.obb.numpy())
    assert converted.data["heading"].tolist() == result.heading.tolist()


def test_realized_preprocessing_matches_model_similarity_on_odd_image(tmp_path):
    model = package(tmp_path)
    image = np.zeros((35, 73, 3), np.uint8)
    image[17:19, 35:38] = 255
    arrays, metas = model.pre_process([image])
    meta = metas[0]
    assert meta.scale_width == 64 / 73
    assert meta.scale_height == 31 / 35
    assert meta.pad_top == 16
    assert arrays.shape == (1, 3, 64, 64)
    assert arrays.dtype == np.float32
    assert (
        model([image, image], confidence=0.5)[1].obb.tolist()
        == model(image, confidence=0.5)[0].obb.tolist()
    )


@pytest.mark.parametrize(
    "height,width,transformed",
    [
        (
            35,
            73,
            [27.51999855, 27.47000122, 14.79557228, 5.2432189],
        ),
        (
            73,
            35,
            [29.32999992, 23.68000031, 7.09376717, 10.93585682],
        ),
        (
            79,
            101,
            [27.52000046, 25.5, 14.71126556, 8.50504971],
        ),
        (
            1,
            99,
            [27.52000046, 31.37000084, 18.74500084, 0.1399495],
        ),
        (
            64,
            64,
            [27.52000046, 23.68000031, 14.72000027, 10.88000011],
        ),
    ],
)
def test_matches_producer_letterbox_pixels_and_inverts_target_geometry(
    tmp_path, height, width, transformed
):
    # Target geometry from RFDT c54293a Letterbox(64), applied to this gradient and
    # obb=[width*.43,height*.37,width*.23,height*.17,.3]. Pixels are compared with the
    # producer's letterbox in this environment: Pillow's resampling differs between
    # versions, so a pinned pixel hash cannot hold across the CI matrix.
    image = (
        np.arange(height * width * 3, dtype=np.uint32).reshape(height, width, 3) % 251
    ).astype(np.uint8)
    model = package(tmp_path, box=(*[value / 64 for value in transformed], 0.3))
    # The producer letterboxes RGB images.
    inputs, _ = model.pre_process([image], input_color_format="rgb")
    rgb = np.rint(
        (
            inputs[0].transpose(1, 2, 0) * np.array([0.229, 0.224, 0.225])
            + np.array([0.485, 0.456, 0.406])
        )
        * 255
    ).astype(np.uint8)
    expected = producer_letterbox(image, 64)
    assert np.abs(rgb.astype(int) - expected.astype(int)).max() <= 1
    result = model(image)[0]
    assert result.obb[0].tolist() == pytest.approx(
        [width * 0.43, height * 0.37, width * 0.23, height * 0.17, 0.3], abs=1e-5
    )


class TestInputColorFormat:
    """NumPy images are BGR (as cv2 reads them) and tensors RGB, like the other models; input_color_format overrides."""

    @staticmethod
    def rgb_image():
        return (
            np.arange(35 * 73 * 3, dtype=np.uint32).reshape(35, 73, 3) % 251
        ).astype(np.uint8)

    def test_numpy_defaults_to_bgr(self, tmp_path):
        model = package(tmp_path)
        rgb = self.rgb_image()

        from_bgr, _ = model.pre_process([np.ascontiguousarray(rgb[:, :, ::-1])])
        from_rgb, _ = model.pre_process([rgb], input_color_format="rgb")

        np.testing.assert_array_equal(from_bgr, from_rgb)

    def test_tensor_defaults_to_rgb(self, tmp_path):
        model = package(tmp_path)
        rgb = self.rgb_image()

        from_tensor, _ = model.pre_process([torch.from_numpy(rgb).permute(2, 0, 1)])
        from_rgb, _ = model.pre_process([rgb], input_color_format="rgb")

        np.testing.assert_array_equal(from_tensor, from_rgb)

    def test_explicit_bgr_tensor_is_converted(self, tmp_path):
        model = package(tmp_path)
        rgb = self.rgb_image()
        bgr_tensor = torch.from_numpy(np.ascontiguousarray(rgb[:, :, ::-1])).permute(
            2, 0, 1
        )

        from_tensor, _ = model.pre_process([bgr_tensor], input_color_format="bgr")
        from_rgb, _ = model.pre_process([rgb], input_color_format="rgb")

        np.testing.assert_array_equal(from_tensor, from_rgb)


@pytest.mark.parametrize("name", ["dets", "labels", "heading"])
def test_nonfinite_predictions_are_rejected(tmp_path, name):
    model = package(tmp_path, malformed=name)
    with pytest.raises(ValueError, match="finite"):
        model(np.zeros((64, 64, 3), np.uint8))


def test_package_without_class_heading_policy_is_refused(tmp_path):
    # No heading capability is inferred from the graph's four-way heading head.
    package(tmp_path)
    config = inference_config()
    del config["oriented_boxes"]
    (tmp_path / "inference_config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="oriented_boxes"):
        RFDetrForOrientedObjectDetectionONNX.from_pretrained(str(tmp_path))


def test_package_heading_policy_must_name_every_class(tmp_path):
    package(tmp_path)
    config = inference_config()
    config["oriented_boxes"] = {"class_heading": {"plane": True}}
    (tmp_path / "inference_config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="disagree"):
        RFDetrForOrientedObjectDetectionONNX.from_pretrained(str(tmp_path))


def test_axial_class_ignores_heading_head_and_keeps_ordered_geometry(tmp_path):
    model = package(tmp_path, side=1, class_index=2)
    result = model(np.zeros((64, 64, 3), np.uint8))[0]
    assert result.class_id.tolist() == [1]
    assert [model.class_names[i] for i in result.class_id.tolist()] == ["stone"]
    assert result.heading.tolist() == [False]
    assert result.obb[0].tolist() == pytest.approx([32, 32, 25.6, 12.8, 0.3])


def test_empty_confidence_result_keeps_geometry_rank(tmp_path):
    result = package(tmp_path)(np.zeros((64, 64, 3), np.uint8), confidence=1.0)[0]
    assert result.obb.shape == (0, 5)
    assert result.to_supervision().data["xyxyxyxy"].shape == (0, 4, 2)


def test_optional_actual_exported_model(tmp_path):
    fixture = os.environ.get("OBB_EXPORTED_ONNX")
    if fixture is None:
        pytest.skip("Set OBB_EXPORTED_ONNX to the actual RF-DETR export fixture")
    (tmp_path / "weights.onnx").symlink_to(Path(fixture))
    (tmp_path / "class_names.txt").write_text("background_class83422\nplane\nstone\n")
    (tmp_path / "inference_config.json").write_text(json.dumps(inference_config()))
    model = RFDetrForOrientedObjectDetectionONNX.from_pretrained(str(tmp_path))
    result = model(np.zeros((35, 73, 3), np.uint8), confidence=0, max_detections=4)[0]
    assert result.obb.shape == (4, 5)
    assert torch.isfinite(result.obb).all()
    assert set(result.class_id.tolist()) <= {0, 1}


def test_auto_loader_and_request_consumer(tmp_path, monkeypatch):
    package(tmp_path, side=3)
    (tmp_path / "model_config.json").write_text(
        json.dumps(
            {
                "model_architecture": "rfdetr",
                "task_type": "oriented-object-detection",
                "backend_type": "onnx",
            }
        )
    )
    from inference_models import AutoModel

    loaded = AutoModel.from_pretrained(
        str(tmp_path), allow_direct_local_storage_loading=True
    )
    assert isinstance(loaded, RFDetrForOrientedObjectDetectionONNX)
    from inference.core.entities.requests.inference import (
        InferenceRequestImage,
        OrientedObjectDetectionInferenceRequest,
    )
    from inference.core.models import inference_models_adapters as adapters

    monkeypatch.setattr(
        adapters, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )
    adapter = adapters.InferenceModelsOrientedObjectDetectionAdapter(str(tmp_path))
    request = OrientedObjectDetectionInferenceRequest(
        model_id="native/1",
        image=InferenceRequestImage(
            type="numpy_object", value=np.zeros((35, 73, 3), np.uint8)
        ),
        confidence=0.5,
        disable_active_learning=True,
    )
    response = adapter.infer_from_request(request)
    assert response.task_type == "oriented-object-detection"
    assert response.image.width == 73
    assert response.image.height == 35
    row = response.predictions[0]
    assert row.class_id == 0 and row.heading
    assert row.obb[:2] == pytest.approx([36.5, 16 / (31 / 35)])
    assert row.obb[4] == pytest.approx(0.3 - math.pi / 2, abs=1e-6)
    assert "x" not in row.model_dump()


def test_tensor_object_detection_workflow_rejects_oriented_model(tmp_path, monkeypatch):
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.object_detection.v1_tensor import (
        RoboflowObjectDetectionModelBlockV1,
    )
    from roboflow_workflows.errors import RuntimeInputError
    from roboflow_workflows.execution_engine.entities.base import (
        Batch,
        ImageParentMetadata,
        WorkflowImageData,
    )

    from inference.core.interfaces.workflows_models_provider import (
        ModelManagerModelsProvider,
    )
    from inference.core.managers import base as model_managers
    from inference.core.models import inference_models_adapters as adapters

    model = package(tmp_path)
    monkeypatch.setattr(adapters.AutoModel, "from_pretrained", lambda **kwargs: model)
    monkeypatch.setattr(model_managers, "MODELS_CACHE_AUTH_ENABLED", False)
    adapter = adapters.InferenceModelsOrientedObjectDetectionAdapter("native/1")
    manager = model_managers.ModelManager(
        model_registry=None, models={"native/1": adapter}
    )
    block = RoboflowObjectDetectionModelBlockV1(
        model_manager=ModelManagerModelsProvider(manager),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((64, 64, 3), dtype=np.uint8),
    )

    with pytest.raises(
        RuntimeInputError, match="Oriented Object Detection Model block"
    ):
        block.run(
            images=Batch([image], indices=[(0,)]),
            model_id="native/1",
            class_agnostic_nms=None,
            class_filter=None,
            confidence=0.5,
            iou_threshold=None,
            max_detections=None,
            max_candidates=None,
            disable_active_learning=True,
            active_learning_target_dataset=None,
        )


def test_static_crop_preprocessing_is_inverted_before_response(tmp_path):
    package(tmp_path)
    (tmp_path / "inference_config.json").write_text(
        json.dumps(
            {
                **inference_config(),
                "image_pre_processing": {
                    "static-crop": {
                        "enabled": True,
                        "x_min": 10,
                        "x_max": 60,
                        "y_min": 10,
                        "y_max": 30,
                    }
                },
            }
        )
    )
    model = RFDetrForOrientedObjectDetectionONNX.from_pretrained(str(tmp_path))
    result = model(np.zeros((35, 73, 3), np.uint8), confidence=0.5)[0]
    assert result.obb[0, :2].tolist() == pytest.approx([25, 6.5])


@pytest.mark.parametrize("tensor", [False, True])
def test_workflow_block_executes_installed_onnx_request_and_native_transport(
    tmp_path, monkeypatch, tensor
):
    package(tmp_path, side=2)
    (tmp_path / "model_config.json").write_text(
        json.dumps(
            {
                "model_architecture": "rfdetr",
                "task_type": "oriented-object-detection",
                "backend_type": "onnx",
            }
        )
    )
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        Batch,
        ImageParentMetadata,
        OriginCoordinatesSystem,
        WorkflowImageData,
    )

    from inference.core.interfaces.workflows_models_provider import (
        ModelManagerModelsProvider,
    )
    from inference.core.models import inference_models_adapters as adapters

    monkeypatch.setattr(
        adapters, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )
    monkeypatch.setattr(v1, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    adapter = adapters.InferenceModelsOrientedObjectDetectionAdapter(str(tmp_path))

    class LocalManager:
        def add_model(self, **kwargs):
            pass

        def infer_from_request_sync(self, model_id, request, **kwargs):
            response = adapter.infer_from_request(request)
            self.detection_id = response[0].predictions[0].detection_id
            return response

    manager = LocalManager()
    block = v1.RoboflowOrientedObjectDetectionModelBlockV1(
        ModelManagerModelsProvider(manager), None, StepExecutionMode.LOCAL
    )
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image0"),
        workflow_root_ancestor_metadata=ImageParentMetadata(
            "root", OriginCoordinatesSystem(13, 17, 300, 200)
        ),
        numpy_image=np.zeros((35, 73, 3), np.uint8),
    )
    result = block.run(
        Batch([image], indices=[(0,)]),
        model_id="native/1",
        confidence=0.5,
        max_detections=3,
        class_filter=["plane"],
    )
    native = serialise_native_obb(result[0]["predictions"])
    assert native["task_type"] == "oriented-object-detection"
    assert native["predictions"][0]["obb"] == pytest.approx(
        [
            36.5,
            16 / (31 / 35),
            0.4 * 64 / ((64 / 73 + 31 / 35) / 2),
            0.2 * 64 / ((64 / 73 + 31 / 35) / 2),
            0.3 - math.pi,
        ],
        abs=1e-5,
    )
    assert native["predictions"][0]["detection_id"] == manager.detection_id
    assert native["predictions"][0]["parent_id"] == "image0"
    assert native["predictions"][0]["heading"]

    from roboflow_workflows.core_steps.common.tensor_native import (
        native_detections_to_root_coordinates,
    )
    from roboflow_workflows.core_steps.common.utils import (
        sv_detections_to_root_coordinates,
    )
    from roboflow_workflows.core_steps.transformations.per_class_confidence_filter import (
        v1 as confidence_numpy,
    )
    from roboflow_workflows.core_steps.transformations.per_class_confidence_filter import (
        v1_tensor as confidence_tensor,
    )

    filtering = confidence_tensor if tensor else confidence_numpy
    empty = filtering.PerClassConfidenceFilterBlockV1().run(
        predictions=[result[0]["predictions"]], class_thresholds={"plane": 1.0}
    )[0]["predictions"]
    rooted = (
        native_detections_to_root_coordinates(empty)
        if tensor
        else sv_detections_to_root_coordinates(empty)
    )
    serialized = serialise_native_obb(rooted)
    assert serialized["predictions"] == []
    assert serialized["image"] == {"width": 300, "height": 200}
    assert serialized["class_heading"] == native["class_heading"]


def test_unused_frozen_classes_are_retained_without_output_mapping(tmp_path):
    package(tmp_path)
    config = inference_config()
    config["oriented_boxes"]["class_heading"]["unused"] = True
    (tmp_path / "inference_config.json").write_text(json.dumps(config))
    loaded = RFDetrForOrientedObjectDetectionONNX.from_pretrained(str(tmp_path))
    result = loaded(np.zeros((64, 64, 3), np.uint8), confidence=0.5)[0]
    assert result.image_metadata["class_heading"]["unused"] is True


@pytest.mark.parametrize("task", ["oriented-object-detection", "obb-detection"])
def test_standard_train_package_survives_cache_and_offline(
    tmp_path, monkeypatch, requests_mock, task
):
    from inference_models.configuration import ROBOFLOW_API_HOST
    from inference_models.models.auto_loaders import (
        auto_negotiation,
        auto_resolution_cache,
        core,
        model_cache_paths,
    )
    from inference_models.weights_providers import offline_registry

    source = tmp_path / "source"
    source.mkdir()
    package(source, side=1)
    assert {p.name for p in source.iterdir()} == {
        "weights.onnx",
        "class_names.txt",
        "inference_config.json",
    }
    files = []
    for artifact in source.iterdir():
        content = artifact.read_bytes()
        url = f"https://obb-fixture.example/{artifact.name}"
        requests_mock.get(url, content=content)
        files.append(
            {
                "fileHandle": artifact.name,
                "downloadUrl": url,
                "md5Hash": hashlib.md5(content).hexdigest(),
            }
        )
    metadata_url = f"{ROBOFLOW_API_HOST}/models/v1/external/weights"
    requests_mock.get(
        metadata_url,
        json={
            "modelMetadata": {
                "type": "external-model-metadata-v1",
                "modelId": "native/1",
                "modelArchitecture": "rfdetr",
                "taskType": task,
                "modelPackages": [
                    {
                        "type": "external-model-package-v1",
                        "packageId": "nativeonnx",
                        "packageManifest": {
                            "type": "onnx-model-package-v1",
                            "backendType": "onnx",
                            "quantization": "fp32",
                            "dynamicBatchSize": False,
                            "staticBatchSize": 1,
                            "opset": 17,
                        },
                        "packageFiles": files,
                        "trustedSource": True,
                    }
                ],
            }
        },
    )
    for module in (model_cache_paths, auto_resolution_cache, offline_registry):
        monkeypatch.setattr(module, "INFERENCE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(
        auto_negotiation,
        "get_selected_onnx_execution_providers",
        lambda: ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(core, "OFFLINE_MODE_WARM_UP", True)
    options = dict(
        backend="onnx",
        device="cpu",
        api_key="fixture-key",
        onnx_execution_providers=["CPUExecutionProvider"],
    )
    fresh = core.AutoModel.from_pretrained("native/1", **options)
    monkeypatch.setattr(core, "OFFLINE_MODE_WARM_UP", False)
    requests_mock.get(
        metadata_url, exc=AssertionError("metadata network request after warmup")
    )
    cached = core.AutoModel.from_pretrained("native/1", **options)
    monkeypatch.setattr(core, "OFFLINE_MODE", True)
    offline = core.AutoModel.from_pretrained(
        "native/1", use_auto_resolution_cache=False, **options
    )
    image = np.zeros((35, 73, 3), np.uint8)
    expected = fresh(image)[0]
    for loaded in (cached, offline):
        assert loaded.class_heading == fresh.class_heading
        result = loaded(image)[0]
        torch.testing.assert_close(result.obb, expected.obb)
        assert result.class_id.tolist() == [0]
        assert result.heading.tolist() == [True]

    from inference.core.entities.requests.inference import (
        OrientedObjectDetectionInferenceRequest,
    )
    from inference.core.models import inference_models_adapters as adapters
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient

    adapter = adapters.InferenceModelsOrientedObjectDetectionAdapter(
        "native/1",
        api_key="fixture-key",
        onnx_execution_providers=["CPUExecutionProvider"],
    )
    server_url = "http://native-sdk-fixture"
    requests_mock.get(
        f"{server_url}/model/registry",
        json={
            "models": [
                {
                    "model_id": "native/1",
                    "task_type": "oriented-object-detection",
                    "batch_size": 1,
                    "input_height": 64,
                    "input_width": 64,
                }
            ]
        },
    )

    def infer_request(request, context):
        payload = request.json()
        assert payload["confidence"] == 0.5
        payload["disable_active_learning"] = True
        parsed = OrientedObjectDetectionInferenceRequest.model_validate(payload)
        response = adapter.infer_from_request(parsed)
        return response.model_dump(by_alias=True, exclude_none=True)

    requests_mock.post(
        f"{server_url}/infer/oriented_object_detection", json=infer_request
    )
    client = InferenceHTTPClient(
        api_url=server_url, api_key="fixture-key"
    ).select_api_v1()
    client.configure(
        InferenceConfiguration(
            confidence_threshold=0.5, client_downsizing_disabled=False
        )
    )
    response = client.infer(image, model_id="native/1")
    assert response["task_type"] == "oriented-object-detection"
    assert response["image"] == {"width": 73, "height": 35}
    assert response["class_heading"] == class_heading()
    assert response["predictions"][0]["obb"] == pytest.approx(expected.obb[0].tolist())
    batch = client.infer([image, image], model_id="native/1")
    assert len(batch) == 2
    assert all(item["image"] == response["image"] for item in batch)
    assert all(
        item["predictions"][0]["obb"] == pytest.approx(expected.obb[0].tolist())
        for item in batch
    )
    if os.environ.get("OBB_SMOKE_RESPONSE"):
        Path(os.environ["OBB_SMOKE_RESPONSE"]).write_text(json.dumps(response))


@pytest.mark.parametrize("task", ["oriented-object-detection", "object-detection"])
def test_request_factory_preserves_native_or_ordinary_request(task):
    from inference.core.entities.requests.inference import (
        ObjectDetectionInferenceRequest,
        OrientedObjectDetectionInferenceRequest,
        request_from_type,
    )

    request_class = (
        OrientedObjectDetectionInferenceRequest
        if task == "oriented-object-detection"
        else ObjectDetectionInferenceRequest
    )
    original = request_class(
        model_id="native/1",
        image={"type": "base64", "value": "AA=="},
        confidence=0.5,
        class_filter=["plane"],
        id="dispatch-request",
    )
    restored = request_from_type(task, original.model_dump())
    assert type(restored) is request_class
    assert restored.model_dump() == original.model_dump()


@pytest.mark.parametrize("padding", [0, 255])
def test_letterbox_pads_with_the_declared_value(tmp_path, padding):
    """A Fit (black/white edges) in version trains on black/white bars, so inference pads the same."""
    model = package(tmp_path, network_input={"padding_value": padding})

    rgb, meta = model_input_pixels(model, np.full((32, 64, 3), 77, np.uint8))

    assert meta.pad_top == 16
    assert rgb[0, 0].tolist() == [padding] * 3 and rgb[32, 32].tolist() == [77] * 3


def test_center_crop_crops_and_pads_without_scaling(tmp_path):
    """Fill (with center crop) in: the 80 x 48 image keeps its scale, 8 px are cut left and right, 8 px padded black."""
    model = package(
        tmp_path, network_input={"resize_mode": "center-crop", "padding_value": None}
    )
    image = np.zeros((48, 80, 3), np.uint8)
    image[:, 8] = 200

    rgb, meta = model_input_pixels(model, image)

    assert (meta.scale_width, meta.scale_height, meta.pad_left, meta.pad_top) == (
        1.0,
        1.0,
        -8,
        8,
    )
    assert rgb[8:56, 0].tolist() == [[200, 200, 200]] * 48 and rgb[0, 0].tolist() == [
        0,
        0,
        0,
    ]


def test_center_crop_maps_boxes_back_to_the_image(tmp_path):
    model = package(
        tmp_path,
        box=(0.5, 0.5, 0.25, 0.125, 0.3),
        network_input={"resize_mode": "center-crop", "padding_value": None},
    )

    result = model(np.zeros((48, 80, 3), np.uint8))[0]

    assert result.obb[0].tolist() == pytest.approx(
        [40.0, 24.0, 16.0, 8.0, 0.3], abs=1e-5
    )


def test_resize_modes_that_change_the_aspect_ratio_are_refused(tmp_path):
    with pytest.raises(Exception, match="(?i)resize"):
        package(
            tmp_path, network_input={"resize_mode": "stretch", "padding_value": None}
        )


def test_unvalidated_execution_providers_are_refused(tmp_path):
    with pytest.raises(ValueError, match="TensorrtExecutionProvider"):
        package(tmp_path, onnx_execution_providers=["CoreMLExecutionProvider"])


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in __import__("onnxruntime").get_available_providers(),
    reason="needs onnxruntime-gpu with CUDA",
)
def test_cuda_execution_provider_gives_the_cpu_result(tmp_path):
    image = (np.arange(48 * 80 * 3) % 251).astype(np.uint8).reshape(48, 80, 3)
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cuda").mkdir()
    cpu = package(tmp_path / "cpu", onnx_execution_providers=["CPUExecutionProvider"])
    cuda = package(
        tmp_path / "cuda", onnx_execution_providers=["CUDAExecutionProvider"]
    )

    assert cuda._session.get_providers()[0] == "CUDAExecutionProvider"
    assert cuda(image)[0].obb[0].tolist() == pytest.approx(
        cpu(image)[0].obb[0].tolist()
    )
