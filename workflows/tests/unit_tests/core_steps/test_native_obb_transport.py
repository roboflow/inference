import importlib
import json
import math
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from unittest.mock import MagicMock
from uuid import UUID

import numpy as np
import pytest
import supervision as sv
import torch
from pydantic import ValidationError
from roboflow_workflows import environment
from roboflow_workflows.core_steps.common import serializers, serializers_tensor
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    SOURCE_DETECTION_ID_KEY,
    _native_obb_to_sv,
    align_native_obb_optional_values,
    annotate_native_obb,
    deserialize_native_obb,
    drop_native_obb_values_stated_in_some_rows,
    native_corners,
    native_obb_from_inference,
    native_obb_to_sv,
    native_obb_to_tensor,
    replace_native_corners,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_entities import (
    OrientedObjectDetectionInferenceResponse,
    OrientedObjectDetectionPrediction,
    OrientedQuadrilateralPrediction,
    OrientedWorkflowInferenceResponse,
    OrientedWorkflowRectanglePrediction,
)
from roboflow_workflows.core_steps.common.oriented_geometry import grow_obb
from roboflow_workflows.core_steps.common.tensor_native import (
    native_detections_to_root_coordinates,
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
    scale_sv_detections,
    sv_detections_to_root_coordinates,
)
from roboflow_workflows.core_steps.common.vlm_decoding.oriented_detection import (
    decode_oriented_detections,
)
from roboflow_workflows.core_steps.fusion.detections_consensus import (
    v1 as detections_consensus_v1,
)
from roboflow_workflows.core_steps.fusion.detections_stitch import (
    v1 as detections_stitch_v1,
)
from roboflow_workflows.core_steps.fusion.detections_stitch import (
    v1_tensor as detections_stitch_v1_tensor,
)
from roboflow_workflows.core_steps.models.roboflow.object_detection import (
    v1 as object_detection_v1,
)
from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
    v1 as oriented_object_detection_v1,
)
from roboflow_workflows.core_steps.sinks.roboflow.custom_metadata import (
    v1 as custom_metadata_v1,
)
from roboflow_workflows.core_steps.sinks.roboflow.custom_metadata import (
    v1_tensor as custom_metadata_v1_tensor,
)
from roboflow_workflows.core_steps.sinks.roboflow.model_monitoring_inference_aggregator import (
    v1 as model_monitoring_v1,
)
from roboflow_workflows.core_steps.sinks.roboflow.model_monitoring_inference_aggregator import (
    v1_tensor as model_monitoring_v1_tensor,
)
from roboflow_workflows.core_steps.transformations.detections_combine import (
    v1 as detections_combine_v1,
)
from roboflow_workflows.core_steps.transformations.detections_combine import (
    v1_tensor as detections_combine_v1_tensor,
)
from roboflow_workflows.core_steps.transformations.detections_filter import (
    v1 as detections_filter_v1,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop import (
    v1 as dynamic_crop_v1,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop import (
    v1_tensor as dynamic_crop_v1_tensor,
)
from roboflow_workflows.core_steps.transformations.perspective_correction import (
    v1 as perspective_correction_v1,
)
from roboflow_workflows.core_steps.transformations.perspective_correction import (
    v1_tensor as perspective_correction_v1_tensor,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import (
    RuntimeInputError,
    StepExecutionError,
    WorkflowError,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.utils.in_memory_cache import InMemoryWorkflowsCache

from inference_models.models.base.object_detection import Detections
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants


def response():
    return dict(
        task_type="oriented-object-detection",
        image=dict(width=101, height=79),
        class_heading={"plane": True, "stone": False},
        predictions=[
            dict(
                obb=[40.25, 30.75, 12.5, 25.75, -2.9],
                confidence=0.9,
                class_id=7,
                heading=True,
                detection_id="plane0",
                **{"class": "plane"},
            ),
            dict(
                obb=[70.0, 50.0, 10.0, 10.0, math.pi / 2],
                confidence=0.8,
                class_id=9,
                heading=False,
                detection_id="stone1",
                **{"class": "stone"},
            ),
        ],
    )


@pytest.mark.parametrize("upload_first", [True, False])
def test_combine_model_output_with_declared_input_without_parent_ids(upload_first):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    upload = deserialize_native_obb("upload", response())
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    model = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response()), image
    )
    module = v1
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        model = native_obb_to_tensor(model)
        module = v1_tensor

    first, second = (upload, model) if upload_first else (model, upload)
    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]
    rows = serialise_native_obb(combined)["predictions"]
    assert [row["parent_id"] for row in rows] == [
        "upload" if upload_first else "image"
    ] * 4
    assert [row["heading"] for row in rows] == [True, False] * 2


@pytest.mark.parametrize(
    "first_width,second_width,conflict",
    [
        (202, None, False),
        (None, 202, False),
        (202, 202, False),
        (None, None, False),
        (202, 200, True),
        (200, 202, True),
    ],
)
def test_combine_reconciles_original_dimensions(first_width, second_width, conflict):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.errors import RuntimeInputError

    def projected(name, width):
        payload = response()
        payload["perspective_transform"] = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
        if width is not None:
            payload["original_image"] = {"width": width, "height": 158}
        return deserialize_native_obb(name, payload)

    first = projected("first", first_width)
    second = projected("second", second_width)
    module = v1_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v1
    block = module.DetectionsCombineBlockV1()
    if conflict:
        with pytest.raises(RuntimeInputError, match="original image dimensions"):
            block.run(first, second)
        return

    combined = block.run(first, second)["predictions"]
    result = serialise_native_obb(combined)
    assert result["image"] == {"width": 101, "height": 79}
    assert len(result["predictions"]) == 4
    if first_width is None and second_width is None:
        assert "original_image" not in result
    else:
        assert result["original_image"] == {"width": 202, "height": 158}


@pytest.mark.parametrize("upload_first", [True, False])
@pytest.mark.parametrize("offset,legacy", [(0, False), (20, False), (0, True)])
@pytest.mark.parametrize("empty", [True, False])
def test_combine_replays_crop_in_own_coordinates(upload_first, offset, legacy, empty):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.core_steps.transformations.dynamic_crop import (
        v1 as numpy_crop,
    )
    from roboflow_workflows.core_steps.transformations.dynamic_crop import (
        v1_tensor as tensor_crop,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    pixels = np.zeros((158, 202, 3), dtype=np.uint8)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"), numpy_image=pixels
    )
    crop = WorkflowImageData.create_crop(
        origin_image_data=image,
        crop_identifier="crop",
        cropped_image=pixels[:79, offset : offset + 101],
        offset_x=offset,
        offset_y=0,
    )
    payload = response()
    if empty:
        payload["predictions"] = []
    direct = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), crop
    )
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        direct = native_obb_to_tensor(direct)
    saved = serialise_native_obb(direct)
    assert saved["original_image"] == {"width": 202, "height": 158}
    assert saved["perspective_transform"] is not None
    if legacy:
        del saved["perspective_transform"], saved["original_image"]
    replay = deserialize_native_obb("saved", saved)
    module = v1_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v1
    first, second = (replay, direct) if upload_first else (direct, replay)
    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    result = serialise_native_obb(combined)
    assert result["image"] == payload["image"]
    assert result["original_image"] == {"width": 202, "height": 158}
    restore = (
        native_detections_to_root_coordinates
        if ENABLE_TENSOR_DATA_REPRESENTATION
        else sv_detections_to_root_coordinates
    )
    expected = result["image"] if upload_first else result["original_image"]
    assert serialise_native_obb(restore(combined))["image"] == expected
    if empty:
        assert result["predictions"] == []
        return

    assert len(result["predictions"]) == 4
    matrix = np.asarray(result["perspective_transform"]).reshape(3, 3)
    for row in result["predictions"][::2]:
        x, y, w = np.linalg.solve(matrix, [*row["obb"][:2], 1])
        assert (x / w, y / w) == pytest.approx((40.25 + offset, 30.75))

    # A replay on the live crop must not turn it into a new root for later crops.
    cropper = tensor_crop if ENABLE_TENSOR_DATA_REPRESENTATION else numpy_crop
    nested = cropper.crop_image(crop, combined, 0, "black")[0]["predictions"]
    parent = serialise_native_obb(restore(nested))
    assert parent["image"] == result["original_image"]
    assert parent["predictions"][0]["obb"][:2] == pytest.approx((40.25 + offset, 30.75))


@pytest.mark.parametrize("explicit_first", [True, False])
@pytest.mark.parametrize("conflict", [True, False])
def test_combine_uses_crop_source_dimensions(explicit_first, conflict):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.errors import RuntimeInputError

    direct = response()
    for row in direct["predictions"]:
        row["root_parent_origin"] = dict(
            offset_x=20, offset_y=13, width=150, height=110
        )
    replay = response()
    replay["perspective_transform"] = [1, 0, -20, 0, 1, -13, 0, 0, 1]
    if conflict:
        replay["original_image"] = {"width": 151, "height": 110}

    first = deserialize_native_obb("direct", direct)
    second = deserialize_native_obb("replay", replay)
    if explicit_first:
        first, second = second, first

    block = (
        v1_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v1
    ).DetectionsCombineBlockV1()
    if conflict:
        with pytest.raises(RuntimeInputError, match="original image dimensions"):
            block.run(first, second)
        return

    result = serialise_native_obb(block.run(first, second)["predictions"])
    assert result["original_image"] == {"width": 150, "height": 110}
    matrix = np.asarray(result["perspective_transform"]).reshape(3, 3)
    assert (matrix / matrix[2, 2]).ravel() == pytest.approx(
        replay["perspective_transform"]
    )


@pytest.mark.parametrize("scale", [1e-13, -1e-13])
def test_combine_matches_rescaled_flip_but_rejects_shifted_boxes(scale):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.errors import RuntimeInputError

    def upload(name, factor, width):
        payload = response()
        flip = np.array([-1, 0, width, 0, 1, 0, 0, 0, 1])
        payload["perspective_transform"] = (flip * factor).tolist()
        return deserialize_native_obb(name, payload)

    block = (
        v1_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v1
    ).DetectionsCombineBlockV1()
    direct = upload("direct", 1, 101)
    replay = upload("replay", scale, 101)
    for first, second in ((direct, replay), (replay, direct)):
        result = serialise_native_obb(block.run(first, second)["predictions"])
        assert len(result["predictions"]) == 4
        matrix = np.asarray(result["perspective_transform"]).reshape(3, 3)
        x, y, w = matrix @ [20, 30, 1]
        assert (x / w, y / w) == pytest.approx((81, 30))

    shifted = upload("shifted", scale, 102)
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        block.run(direct, shifted)


def test_combine_accepts_equivalent_projections_after_two_flips():
    from roboflow_workflows.core_steps.classical_cv.image_preprocessing.v1 import (
        _flip_transform,
    )
    from roboflow_workflows.core_steps.common.oriented import (
        image_with_prediction_projection,
        merge_native_semantics,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
        compose_perspective_transform,
    )

    payload = response()
    payload["image"]["width"] = 98
    direct = native_obb_from_inference(payload)
    direct.metadata["root_parent_coordinates"] = [1, 0]
    flipped = native_obb_from_inference(payload)
    transform = (1, 0, -1, 0, 1, 0, 0, 0, 1)
    for _ in range(2):
        transform = compose_perspective_transform(
            _flip_transform(98, 79, "horizontal"), previous=transform
        )
    flipped.metadata["perspective_transform"] = transform
    assert merge_native_semantics(direct, flipped) == response()["class_heading"]

    # A subsequent crop must keep the live image's full-size parent as well.
    pixels = np.zeros((158, 202, 3), dtype=np.uint8)
    root = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"), numpy_image=pixels
    )
    crop = WorkflowImageData.create_crop(root, "crop", pixels[:79, 1:99], 1, 0)
    flipped.metadata["original_image"] = {"width": 202, "height": 158}
    assert image_with_prediction_projection(crop, flipped.metadata) is crop
    flipped.metadata["original_image"]["width"] = 203
    assert image_with_prediction_projection(crop, flipped.metadata) is not crop


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("warp_image", [True, False])
def test_perspective_correction_uses_resized_image_for_local_predictions(
    version, warp_image
):
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
        v2,
        v2_tensor,
    )
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    source = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"),
        numpy_image=np.zeros((158, 202, 3), dtype=np.uint8),
    )
    resized = WorkflowImageData.copy_and_replace(
        source,
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
        perspective_transform=(0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1),
    )
    if version == 1:
        block = (
            v1_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v1
        ).PerspectiveCorrectionBlockV1()
    else:
        block = (
            v2_tensor if ENABLE_TENSOR_DATA_REPRESENTATION else v2
        ).PerspectiveCorrectionBlockV2()

    [result] = block.run(
        images=[resized],
        predictions=[deserialize_native_obb("upload", response())],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=101,
        transformed_rect_height=79,
        extend_perspective_polygon_by_detections_anchor="",
        warp_image=warp_image,
    )

    boxes = serialise_native_obb(result["corrected_coordinates"])
    assert boxes["original_image"] == {"width": 202, "height": 158}
    assert boxes["perspective_transform"] == pytest.approx(
        resized.perspective_transform
    )
    if warp_image:
        assert boxes["perspective_transform"] == pytest.approx(
            result["warped_image"].perspective_transform
        )


def test_native_serialization_never_drops_heading_or_rounds_geometry():
    original = response()
    transport = native_obb_from_inference(original)
    result = serialise_native_obb(transport)
    for source, row in zip(original["predictions"], result["predictions"]):
        assert row["obb"] == pytest.approx(source["obb"])
        assert row["heading"] is source["heading"]
        assert row["class_id"] == source["class_id"]
        assert row["detection_id"] == source["detection_id"]
    from roboflow_workflows.core_steps.common.serializers import serialise_sv_detections

    assert serialise_sv_detections(transport) == result
    assert "x" not in result["predictions"][0]
    assert json.loads(json.dumps(result))["class_heading"] == original["class_heading"]


@pytest.mark.parametrize("tensor", [False, True])
def test_row_selection_and_combine_keep_front_alignment(tensor):
    original = native_obb_from_inference(response())
    if tensor:
        from roboflow_workflows.core_steps.transformations.detections_combine.v1_tensor import (
            DetectionsCombineBlockV1,
        )

        original = native_obb_to_tensor(original)
        first = take_detections_by_indices(original, [1])
        second = take_detections_by_indices(original, [0])
        combined = DetectionsCombineBlockV1().run(first, second)["predictions"]
    else:
        from roboflow_workflows.core_steps.transformations.detections_combine.v1 import (
            DetectionsCombineBlockV1,
        )

        first, second = original[[1]], original[[0]]
        combined = DetectionsCombineBlockV1().run(first, second)["predictions"]
    rows = serialise_native_obb(combined)["predictions"]
    assert [r["detection_id"] for r in rows] == ["stone1", "plane0"]
    assert [r["heading"] for r in rows] == [False, True]
    assert rows[1]["obb"] == pytest.approx(response()["predictions"][0]["obb"])


@pytest.mark.parametrize("tensor", [False, True])
def test_root_offset_moves_shape_and_front_together_in_float(tensor):
    transport = native_obb_from_inference(response())
    for key, value in {
        "root_parent_coordinates": [10, 20],
        "root_parent_dimensions": [200, 300],
        "root_parent_id": "root",
        "parent_id": "crop",
    }.items():
        transport.data[key] = np.asarray([value] * len(transport))
        transport.metadata[key] = value
    if tensor:
        transport = native_detections_to_root_coordinates(
            native_obb_to_tensor(transport)
        )
    else:
        transport = sv_detections_to_root_coordinates(transport)
    rows = serialise_native_obb(transport)
    assert rows["image"] == dict(width=300, height=200)
    assert rows["predictions"][0]["obb"] == pytest.approx(
        [50.25, 50.75, 12.5, 25.75, -2.9]
    )


def test_scale_preserves_order_and_anisotropy_is_explicit_quadrilateral():
    transport = native_obb_from_inference(response())
    scaled = scale_sv_detections(transport, scale=1.7)
    row = serialise_native_obb(scaled)["predictions"][0]
    assert row["obb"] == pytest.approx(
        [40.25 * 1.7, 30.75 * 1.7, 12.5 * 1.7, 25.75 * 1.7, -2.9]
    )
    warped = scale_sv_detections(
        transport, scale=(1.4, 0.7), update_scaling_metadata=False
    )
    row = serialise_native_obb(warped)["predictions"][0]
    assert "obb" not in row and row["geometry_type"] == "quadrilateral"
    corners = np.asarray(row["corners"])
    before = transport.data["xyxyxyxy"][0]
    np.testing.assert_allclose(corners, before * [1.4, 0.7], atol=1e-10)
    np.testing.assert_allclose(
        corners[1] - corners[0], (before[1] - before[0]) * [1.4, 0.7]
    )
    restored = serialise_native_obb(
        native_obb_from_inference(dict(warped=1, **serialise_native_obb(warped)))
    )
    np.testing.assert_allclose(restored["predictions"][0]["corners"], corners)


@pytest.mark.parametrize("field", ["heading", "detection_id", "obb"])
def test_missing_native_semantics_rejects(field):
    malformed = response()
    del malformed["predictions"][0][field]
    with pytest.raises((ValueError, KeyError)):
        native_obb_from_inference(malformed)


def test_conflicting_heading_rejects_instead_of_defaulting():
    malformed = response()
    malformed["predictions"][0]["heading"] = False
    with pytest.raises(ValueError, match="heading"):
        native_obb_from_inference(malformed)


@pytest.mark.parametrize("tensor", [False, True])
def test_empty_native_results_retain_frozen_schema(tensor):
    value = response()
    value["predictions"] = []
    transport = native_obb_from_inference(value)
    if tensor:
        transport = native_obb_to_tensor(transport)
    assert serialise_native_obb(transport) == value


def test_native_visualization_uses_rotated_footprint_and_front():
    value = response()
    value["predictions"] = value["predictions"][:1]
    transport = native_obb_from_inference(value)
    image = np.zeros((79, 101, 3), np.uint8)
    annotated = annotate_native_obb(image, transport)
    assert np.count_nonzero(annotated) > 0
    assert np.any(np.all(annotated == [51, 182, 255], axis=-1))
    # Center stays empty: this is a footprint/front-edge render, not an AABB fill.
    assert not annotated[31, 40].any()


@pytest.mark.parametrize("tensor", [False, True])
def test_dynamic_crop_and_root_restore_preserve_original_native_tuple(tensor):
    from copy import deepcopy

    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_batch_of_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.dynamic_crop.v1 import crop_image
    from roboflow_workflows.execution_engine.entities.base import (
        Batch,
        ImageParentMetadata,
        WorkflowImageData,
    )

    original = response()
    original["predictions"] = original["predictions"][:1]
    transport = native_obb_from_inference(original)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image0"),
        numpy_image=np.zeros((79, 101, 3), np.uint8),
    )
    transport = attach_parents_coordinates_to_batch_of_sv_detections(
        images=Batch([image], indices=[(0,)]), predictions=[transport]
    )[0]
    before = deepcopy(transport)
    if tensor:
        from roboflow_workflows.core_steps.transformations.dynamic_crop.v1_tensor import (
            crop_image as tensor_crop,
        )

        cropped = tensor_crop(image, native_obb_to_tensor(transport), 0, "black")[0]
    else:
        cropped = crop_image(
            image, transport, mask_opacity=0, background_color="black"
        )[0]
    localized = cropped["predictions"]
    assert serialise_native_obb(localized)["image"] == {
        "height": cropped["crops"].numpy_image.shape[0],
        "width": cropped["crops"].numpy_image.shape[1],
    }
    restored = (
        native_detections_to_root_coordinates(localized)
        if tensor
        else sv_detections_to_root_coordinates(localized)
    )
    assert serialise_native_obb(restored)["predictions"][0]["obb"] == pytest.approx(
        original["predictions"][0]["obb"], abs=1e-9
    )

    if tensor:
        from roboflow_workflows.core_steps.common.tensor_native import (
            take_detections_by_indices,
        )

        empty = take_detections_by_indices(localized, [])
        rooted_empty = native_detections_to_root_coordinates(empty)
    else:
        rooted_empty = sv_detections_to_root_coordinates(localized[:0])
    assert serialise_native_obb(rooted_empty)["image"] == original["image"]
    assert serialise_native_obb(transport)["predictions"][0]["obb"] == pytest.approx(
        original["predictions"][0]["obb"]
    )

    assert transport.metadata == before.metadata
    for key in transport.data:
        np.testing.assert_array_equal(transport.data[key], before.data[key])


def test_workflow_schema_accepts_explicit_quadrilateral_result():
    from roboflow_workflows.core_steps.common.oriented_entities import (
        OrientedWorkflowInferenceResponse,
    )

    transport = native_obb_from_inference(response())
    warped = scale_sv_detections(
        transport, scale=(1.4, 0.7), update_scaling_metadata=False
    )
    parsed = OrientedWorkflowInferenceResponse.model_validate(
        serialise_native_obb(warped)
    )
    assert parsed.predictions[0].geometry_type == "quadrilateral"


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", ["neither", "first", "second", "both"])
def test_combination_preserves_full_frozen_maps_and_rejects_conflicts(tensor, empty):
    from copy import deepcopy

    from roboflow_workflows.core_steps.common.oriented import (
        _native_obb_to_sv,
        merge_native_semantics,
    )

    original = response()
    other = response()
    original["predictions"] = original["predictions"][:1]
    other["predictions"] = other["predictions"][1:]
    original["class_heading"] = {"plane": True}
    other["class_heading"] = {"stone": False}
    if empty in {"first", "both"}:
        original["predictions"] = []
    if empty in {"second", "both"}:
        other["predictions"] = []
    first = native_obb_from_inference(original)
    other["class_heading"]["unused"] = True
    second = native_obb_from_inference(other)
    if tensor:
        from roboflow_workflows.core_steps.transformations.detections_combine.v1_tensor import (
            DetectionsCombineBlockV1,
        )

    else:
        from roboflow_workflows.core_steps.transformations.detections_combine.v1 import (
            DetectionsCombineBlockV1,
        )
    first, second = native_obb_to_tensor(first), native_obb_to_tensor(second)
    if not tensor:
        first, second = _native_obb_to_sv(first), _native_obb_to_sv(second)
    headers = [
        deepcopy(value.image_metadata if tensor else value.metadata)
        for value in (first, second)
    ]
    before = [serialise_native_obb(value) for value in (first, second)]
    combined = DetectionsCombineBlockV1().run(first, second)["predictions"]
    assert serialise_native_obb(combined)["class_heading"]["unused"] is True
    assert serialise_native_obb(combined)["image"] == original["image"]
    assert [row["class"] for row in serialise_native_obb(combined)["predictions"]] == [
        row["class"] for value in before for row in value["predictions"]
    ]
    assert [serialise_native_obb(value) for value in (first, second)] == before
    assert [
        value.image_metadata if tensor else value.metadata for value in (first, second)
    ] == headers
    metadata = second.image_metadata if tensor else second.metadata
    metadata["class_heading"]["plane"] = False
    with pytest.raises(ValueError, match="Conflicting"):
        merge_native_semantics(first, second)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("tensor_input", [False, True])
def test_declared_kind_deserialization_uses_current_carrier(
    monkeypatch, tensor, empty, tensor_input
):
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    original = response()
    if empty:
        original["predictions"] = []
    supplied = (
        native_obb_to_tensor(native_obb_from_inference(original))
        if tensor_input
        else original
    )
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    value = deserialize_native_obb("input", supplied)
    assert isinstance(value, sv.Detections) is not tensor
    serialized = serialise_native_obb(value)
    assert serialized["image"] == original["image"]
    assert serialized["class_heading"] == original["class_heading"]
    if empty:
        assert serialized["predictions"] == []
    else:
        assert serialized["predictions"][0]["obb"] == pytest.approx(
            original["predictions"][0]["obb"]
        )


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "operation",
    [
        {"type": "DetectionsShift", "shift_x": 30, "shift_y": 20},
        {"type": "DetectionsOffset", "offset_x": 20, "offset_y": 10},
        {
            "type": "DetectionsRename",
            "class_map": {"plane": "aircraft", "stone": "rock"},
        },
    ],
)
@pytest.mark.parametrize("marker", ["both", "image", "rows", "empty"])
def test_query_geometry_operations_follow_native_boxes_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tensor: bool,
    operation: Dict[str, Any],
    marker: str,
) -> None:
    """Apply shift, offset and rename to the oriented box; keep the input as it was."""
    from roboflow_workflows.core_steps.common.oriented import is_native_obb
    from roboflow_workflows.core_steps.common.query_language.operations.core import (
        execute_operations,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )

    original = response()
    if marker == "empty":
        original["predictions"] = []
    transport = native_obb_from_inference(original)
    if marker == "rows":
        del transport.metadata["native_obb"]
    elif marker == "image":
        del transport.data["native_obb"]
    if tensor:
        transport = native_obb_to_tensor(transport)
    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    before_bounds = np.asarray(transport.xyxy).copy()
    before_serialized = serialise_native_obb(transport)

    result = execute_operations(transport, operations=[operation])

    np.testing.assert_array_equal(transport.xyxy, before_bounds)
    assert serialise_native_obb(transport) == before_serialized
    assert type(result) is type(transport)
    assert is_native_obb(result)
    serialized = serialise_native_obb(result)
    assert len(serialized["predictions"]) == len(before_serialized["predictions"])
    for row, source in zip(serialized["predictions"], before_serialized["predictions"]):
        expected = list(source["obb"])
        expected_class = source["class"]
        if operation["type"] == "DetectionsShift":
            expected[0] += 30
            expected[1] += 20
        elif operation["type"] == "DetectionsOffset":
            expected[2] += 20
            expected[3] += 10
        else:
            expected_class = operation["class_map"][source["class"]]
        assert row["obb"] == pytest.approx(expected)
        assert row["class"] == expected_class
        assert row["heading"] is source["heading"]
        assert row["detection_id"] == source["detection_id"]
    # The upright bounds follow the corners.
    corners = [_corners_of(row["obb"]) for row in serialized["predictions"]]
    expected_bounds = (
        np.concatenate((np.min(corners, axis=1), np.max(corners, axis=1)), axis=1)
        if corners
        else np.empty((0, 4))
    )
    np.testing.assert_allclose(np.asarray(result.xyxy), expected_bounds, atol=1e-4)


def _corners_of(obb: List[float]) -> np.ndarray:
    cx, cy, width, height, angle = obb
    c, s = math.cos(angle), math.sin(angle)
    local = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ]
    )
    return local @ np.array([[c, s], [-s, c]]) + [cx, cy]


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "operation, expected",
    [
        (
            {"type": "DetectionsShift", "shift_x": 30, "shift_y": 20},
            [[40, 40, 60, 60]],
        ),
        (
            {"type": "DetectionsOffset", "offset_x": 20, "offset_y": 10},
            [[0, 15, 40, 45]],
        ),
    ],
)
def test_query_geometry_operations_preserve_ordinary_detection_behavior(
    monkeypatch, tensor, operation, expected
):
    """Keep ordinary AABB shift/offset results and input-copy behavior intact."""
    from roboflow_workflows.core_steps.common.query_language.operations.core import (
        execute_operations,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )

    transport = sv.Detections(
        xyxy=np.array([[10, 20, 30, 40]], dtype=float),
        class_id=np.array([7]),
        confidence=np.array([0.9]),
    )
    if tensor:
        import torch

        from inference_models.models.base.object_detection import Detections

        transport = Detections(
            xyxy=torch.as_tensor(transport.xyxy),
            class_id=torch.as_tensor(transport.class_id),
            confidence=torch.as_tensor(transport.confidence),
        )
    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)

    result = execute_operations(transport, operations=[operation])

    np.testing.assert_array_equal(result.xyxy, expected)
    np.testing.assert_array_equal(transport.xyxy, [[10, 20, 30, 40]])


def test_legacy_corner_scaling_keeps_existing_rounded_aabb_contract():
    """Native float geometry does not change unmarked legacy corner carriers."""
    corners = np.array([[[1.1, 2.2], [11.3, 2.2], [11.3, 12.4], [1.1, 12.4]]])
    source = sv.Detections(
        xyxy=np.array([[1.1, 2.2, 11.3, 12.4]]), data={"xyxyxyxy": corners}
    )

    result = scale_sv_detections(source, 2, update_scaling_metadata=False)

    np.testing.assert_array_equal(result.xyxy, [[2, 4, 23, 25]])
    np.testing.assert_array_equal(result.data["xyxyxyxy"], corners)


def test_legacy_perspective_corners_keep_rounding_and_dtype():
    """The existing oriented carrier retains its float32 rounded corners."""
    from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
        correct_detections,
    )
    from roboflow_workflows.core_steps.transformations.perspective_correction.v1_tensor import (
        _correct_oriented_box_in_metadata,
    )

    corners = np.array([[[1.1, 2.2], [11.3, 2.2], [11.3, 12.4], [1.1, 12.4]]])
    matrix = np.array([[1.0, 0.0, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    source = sv.Detections(
        xyxy=np.array([[1.1, 2.2, 11.3, 12.4]]), data={"xyxyxyxy": corners}
    )
    expected = np.around(corners + [0.25, 0.5]).astype(np.float32)

    result = correct_detections(source, matrix, 100, 100)
    entry = {"xyxyxyxy": corners[0]}
    _correct_oriented_box_in_metadata(entry, matrix)

    np.testing.assert_array_equal(result.data["xyxyxyxy"], expected)
    assert result.data["xyxyxyxy"].dtype == np.float32
    np.testing.assert_array_equal(entry["xyxyxyxy"], expected[0])
    assert entry["xyxyxyxy"].dtype == np.float32


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    "boundary",
    [
        "converter",
        "serialized",
        "carrier",
        "tensor_serialized",
        "tensor_carrier",
        "tensor_rle_serialized",
        "tensor_rle_carrier",
    ],
)
def test_ordinary_detection_boundaries_reject_native_payloads(empty, boundary):
    from roboflow_workflows.core_steps.common.deserializers import (
        deserialize_detections_kind,
    )
    from roboflow_workflows.core_steps.common.utils import (
        convert_inference_detections_batch_to_sv_detections,
    )
    from roboflow_workflows.errors import RuntimeInputError

    payload = response()
    if empty:
        payload["predictions"] = []
    with pytest.raises(RuntimeInputError, match="oriented_object_detection_prediction"):
        if boundary == "converter":
            convert_inference_detections_batch_to_sv_detections([payload])
        elif boundary.startswith("tensor"):
            from roboflow_workflows.core_steps.common.deserializers_tensor import (
                deserialize_detections_kind as deserialize_tensor,
            )

            if "rle" in boundary:
                from roboflow_workflows.core_steps.common.deserializers_tensor import (
                    deserialize_rle_detections_kind as deserialize_tensor,
                )
            value = (
                native_obb_to_tensor(native_obb_from_inference(payload))
                if boundary.endswith("carrier")
                else payload
            )
            deserialize_tensor("detections", value)
        else:
            value = (
                native_obb_from_inference(payload) if boundary == "carrier" else payload
            )
            deserialize_detections_kind("detections", value)


def test_ordinary_detection_boundaries_preserve_aabb_predictions():
    from roboflow_workflows.core_steps.common.deserializers import (
        deserialize_detections_kind,
    )
    from roboflow_workflows.core_steps.common.utils import (
        convert_inference_detections_batch_to_sv_detections,
    )

    payload = dict(
        image=dict(width=100, height=80),
        predictions=[
            dict(
                x=20,
                y=30,
                width=10,
                height=20,
                confidence=0.9,
                class_id=7,
                detection_id="ordinary",
                **{"class": "plane"},
            )
        ],
    )
    for value in (
        convert_inference_detections_batch_to_sv_detections([payload])[0],
        deserialize_detections_kind("detections", payload),
    ):
        np.testing.assert_array_equal(value.xyxy, [[15, 20, 25, 40]])
        assert value["detection_id"].tolist() == ["ordinary"]
        assert deserialize_detections_kind("detections", value) is value

    from roboflow_workflows.core_steps.common.deserializers_tensor import (
        deserialize_detections_kind as deserialize_tensor,
    )

    tensor_value = deserialize_tensor("detections", payload)
    np.testing.assert_array_equal(tensor_value.xyxy.cpu(), [[15, 20, 25, 40]])
    assert tensor_value.bboxes_metadata[0]["detection_id"] == "ordinary"
    tensor_value.bboxes_metadata = [None]
    assert deserialize_tensor("detections", tensor_value) is tensor_value

    from roboflow_workflows.core_steps.common.deserializers_tensor import (
        deserialize_rle_detections_kind as deserialize_rle_tensor,
    )

    payload["predictions"][0]["rle_mask"] = {"size": [80, 100], "counts": [8000]}
    rle_value = deserialize_rle_tensor("detections", payload)
    np.testing.assert_array_equal(rle_value.xyxy.cpu(), [[15, 20, 25, 40]])
    assert rle_value.mask.to_coco_rle_masks() == [{"size": [80, 100], "counts": [8000]}]
    assert deserialize_rle_tensor("detections", rle_value) is rle_value


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "obb, window",
    [
        ([5, 50, 30, 20, 0], (0, 40, 20, 60)),
        ([50, 5, 20, 30, 0], (40, 0, 60, 20)),
        ([95, 95, 30, 30, 0], (80, 80, 100, 100)),
        ([-50, 50, 30, 20, 0], None),
    ],
)
def test_native_crop_clips_pixels_and_origin_without_clipping_ordered_front(
    tensor, obb, window
):
    from roboflow_workflows.core_steps.transformations.dynamic_crop import v1, v1_tensor
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["image"] = dict(width=100, height=100)
    payload["predictions"] = payload["predictions"][:1]
    payload["predictions"][0]["obb"] = obb
    prediction = native_obb_from_inference(payload)
    image_data = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image0"), numpy_image=image_data
    )
    if tensor:
        result = v1_tensor.crop_image(
            image, native_obb_to_tensor(prediction), 0, "black"
        )[0]
    else:
        result = v1.crop_image(image, prediction, 0, "black")[0]
    if window is None:
        assert result == {"crops": None, "predictions": None}
        return

    x1, y1, x2, y2 = window
    crop = result["crops"]
    np.testing.assert_array_equal(crop.numpy_image, image_data[y1:y2, x1:x2])
    assert crop.parent_metadata.parent_id == "plane0"
    assert crop.parent_metadata.origin_coordinates.left_top_x == x1
    assert crop.parent_metadata.origin_coordinates.left_top_y == y1
    row = serialise_native_obb(result["predictions"])["predictions"][0]
    assert row["obb"] == pytest.approx([obb[0] - x1, obb[1] - y1, *obb[2:]])
    assert row["heading"] is True
    assert row["detection_id"] == "plane0"
    assert (
        serialise_native_obb(result["predictions"])["class_heading"]
        == payload["class_heading"]
    )


@pytest.mark.parametrize(
    "tensor, row_metadata", [(False, None), (True, None), (True, {"class": "plane"})]
)
def test_query_rename_preserves_ordinary_classes_and_ids(
    monkeypatch, tensor, row_metadata
):
    from roboflow_workflows.core_steps.common.query_language.operations.core import (
        execute_operations,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )

    transport = sv.Detections(
        xyxy=np.array([[10, 20, 30, 40]], dtype=float),
        class_id=np.array([7]),
        confidence=np.array([0.9]),
        data={"class_name": np.array(["plane"])},
    )
    if tensor:
        import torch

        from inference_models.models.base.object_detection import Detections

        transport = Detections(
            xyxy=torch.as_tensor(transport.xyxy),
            class_id=torch.as_tensor(transport.class_id),
            confidence=torch.as_tensor(transport.confidence),
            bboxes_metadata=[row_metadata],
            image_metadata={"class_names": {7: "plane"}},
        )
    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    result = execute_operations(
        transport,
        operations=[{"type": "DetectionsRename", "class_map": {"plane": "aircraft"}}],
    )
    names = (
        result.image_metadata["class_names"][int(result.class_id[0])]
        if tensor
        else result["class_name"][0]
    )
    assert names == "aircraft"
    assert int(result.class_id[0]) == 0


def test_query_rename_declaration_includes_native_kind() -> None:
    from roboflow_workflows.core_steps.common.query_language.entities.operations import (
        DetectionsRename,
    )

    schema = DetectionsRename.model_json_schema()
    for kinds in (schema["input_kind"], schema["output_kind"]):
        names = [kind.name for kind in kinds]
        assert "object_detection_prediction" in names
        assert "oriented_object_detection_prediction" in names


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("consumer", ["per_class", "parent_class", "filter"])
def test_native_colliding_class_ids_keep_row_names_through_filter(
    monkeypatch, tensor, consumer
):
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1 as combine,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1_tensor as combine_tensor,
    )
    from roboflow_workflows.core_steps.transformations.per_class_confidence_filter import (
        v1,
        v1_tensor,
    )

    value = response()
    sources = []
    for row in value["predictions"]:
        row["class_id"] = 0
        row["confidence"] = 0.7
        row["parent_id"] = "image"
        source = native_obb_from_inference({**value, "predictions": [row]})
        sources.append(native_obb_to_tensor(source) if tensor else source)
    module = combine_tensor if tensor else combine
    merged = module.DetectionsCombineBlockV1().run(*sources)["predictions"]
    from roboflow_workflows.core_steps.common.query_language.entities.operations import (
        DetectionsProperty,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )

    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    assert base.extract_detections_property(
        merged, DetectionsProperty.CLASS_NAME, "test"
    ) == ["plane", "stone"]
    if consumer == "per_class":
        module = v1_tensor if tensor else v1
        result = module.PerClassConfidenceFilterBlockV1().run(
            predictions=[merged],
            class_thresholds={"plane": 0.9, "stone": 0.1},
        )[0]["predictions"]
        expected = "stone"
    else:
        from roboflow_workflows.core_steps.common.query_language.operations.core import (
            execute_operations,
        )
        from roboflow_workflows.core_steps.common.query_language.operations.detection import (
            base as single_detection,
        )

        monkeypatch.setattr(
            single_detection, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor
        )
        operation = (
            {"type": "PickDetectionsByParentClass", "parent_class": "plane"}
            if consumer == "parent_class"
            else {
                "type": "DetectionsFilter",
                "filter_operation": {
                    "type": "StatementGroup",
                    "operator": "and",
                    "statements": [
                        {
                            "type": "BinaryStatement",
                            "negate": False,
                            "left_operand": {
                                "type": "DynamicOperand",
                                "operand_name": "_",
                                "operations": [
                                    {
                                        "type": "ExtractDetectionProperty",
                                        "property_name": "class_name",
                                    }
                                ],
                            },
                            "comparator": {"type": "=="},
                            "right_operand": {
                                "type": "StaticOperand",
                                "value": "plane",
                            },
                        }
                    ],
                },
            }
        )
        result = execute_operations(merged, operations=[operation])
        expected = "plane"
    rows = serialise_native_obb(result)["predictions"]
    assert [(row["class"], row["class_id"]) for row in rows] == [(expected, 0)]


@pytest.mark.parametrize("tensor", [False, True])
def test_native_empty_visualization_block_returns_unchanged_image(tensor):
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection.v1 import (
        NativeOBBVisualizationBlockV1,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    value = response()
    value["predictions"] = []
    predictions = native_obb_from_inference(value)
    if tensor:
        predictions = native_obb_to_tensor(predictions)
    pixels = np.full((79, 101, 3), 123, dtype=np.uint8)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"), numpy_image=pixels
    )
    result = NativeOBBVisualizationBlockV1().run(image, predictions, 2)
    np.testing.assert_array_equal(result["image"].numpy_image, pixels)


@pytest.mark.parametrize("empty", [False, True])
def test_compiled_native_perspective_roundtrip_preserves_ordered_subpixel_quad(empty):
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "InferenceImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": ["oriented_object_detection_prediction"],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/perspective_correction@v1",
                "name": "warp",
                "images": "$inputs.image",
                "predictions": "$inputs.predictions",
                "perspective_polygons": [[0, 0], [90, 7], [100, 78], [2, 75]],
                "transformed_rect_width": 103,
                "transformed_rect_height": 83,
                "extend_perspective_polygon_by_detections_anchor": "CENTER",
                "warp_image": False,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.warp.corrected_coordinates",
                "coordinates_system": "own",
            }
        ],
    }
    payload = response()
    if empty:
        payload["predictions"] = []
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        result = engine.run(
            runtime_parameters={
                "image": np.zeros((79, 101, 3), dtype=np.uint8),
                "predictions": [payload],
            },
            serialize_results=True,
        )[0]["result"]
    finally:
        engine.close()
    assert result["image"] == {"height": 83, "width": 103}
    assert result["class_heading"] == payload["class_heading"]
    if empty:
        assert result["predictions"] == []
        return

    row = result["predictions"][0]
    assert row["geometry_type"] == "quadrilateral"
    corners = np.asarray(row["corners"])
    assert np.isfinite(corners).all()
    assert np.any(np.abs(corners - np.rint(corners)) > 0.01)
    restored = serialise_native_obb(native_obb_from_inference(result))
    np.testing.assert_allclose(restored["predictions"][0]["corners"], corners)
    assert row["heading"] is True
    assert row["detection_id"] == "plane0"


@pytest.mark.parametrize("tensor", [False, True])
def test_warp_preserves_unknown_original_size_for_replayed_projection(tensor):
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["perspective_transform"] = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
    predictions = native_obb_from_inference(payload)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("pixels"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    module = v1_tensor if tensor else v1
    [result] = module.PerspectiveCorrectionBlockV1().run(
        images=[image],
        predictions=[native_obb_to_tensor(predictions) if tensor else predictions],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=101,
        transformed_rect_height=79,
        extend_perspective_polygon_by_detections_anchor="",
        warp_image=True,
    )
    detected = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response()), result["warped_image"]
    )
    for value in (result["corrected_coordinates"], detected):
        envelope = serialise_native_obb(value)
        assert "original_image" not in envelope
        assert envelope["perspective_transform"] == pytest.approx(
            payload["perspective_transform"]
        )


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_dynamic_crop_replays_uploaded_projection(tensor, mapped):
    from roboflow_workflows.core_steps.transformations.dynamic_crop import v1, v1_tensor
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["perspective_transform"] = None
    if mapped:
        payload["original_image"] = {"width": 202, "height": 158}
        payload["perspective_transform"] = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
    predictions = native_obb_from_inference(payload)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("pixels"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    module = v1_tensor if tensor else v1
    if tensor:
        predictions = native_obb_to_tensor(predictions)
    source = serialise_native_obb(predictions)
    result = module.crop_image(image, predictions, 0, "black", include_source=True)[0]
    assert serialise_native_obb(result["source_prediction"]) == {
        **source,
        "predictions": source["predictions"][:1],
    }
    cropped = result["predictions"]
    parent = (
        native_detections_to_root_coordinates
        if tensor
        else sv_detections_to_root_coordinates
    )(cropped)
    for result in (cropped, parent):
        envelope = serialise_native_obb(result)
        if not mapped:
            assert envelope["perspective_transform"] is None
            continue
        assert envelope["original_image"] == payload["original_image"]
        matrix = np.asarray(envelope["perspective_transform"]).reshape(3, 3)
        sx, sy, w = np.linalg.solve(matrix, [*envelope["predictions"][0]["obb"][:2], 1])
        assert (sx / w, sy / w) == pytest.approx((81, 62))
    assert image.perspective_transform is None
    assert (
        serialise_native_obb(predictions)["perspective_transform"]
        == payload["perspective_transform"]
    )


@pytest.mark.parametrize("tensor", [False, True])
def test_dynamic_crop_pairs_an_unmapped_replay_only_with_its_source_image(tensor):
    from roboflow_workflows.core_steps.common.oriented import (
        UNPROJECTABLE_FRAME_ID_KEY,
        merge_native_semantics,
    )
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.dynamic_crop import v1, v1_tensor
    from roboflow_workflows.errors import RuntimeInputError
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    upload = native_obb_from_inference(dict(response(), perspective_transform=None))
    original_id = upload.metadata[UNPROJECTABLE_FRAME_ID_KEY]
    if tensor:
        upload = native_obb_to_tensor(upload)

    module = v1_tensor if tensor else v1
    detections = []
    for color, width in ((0, 101), (255, 101), (0, 202)):
        image = WorkflowImageData(
            parent_metadata=ImageParentMetadata("pixels"),
            numpy_image=np.full((79, width, 3), color, dtype=np.uint8),
        )
        pair = module.crop_image(image, upload, 0, "black", include_source=True)[0]
        fresh = response()
        fresh["image"]["width"] = width
        detected = attach_parents_coordinates_to_sv_detections(
            native_obb_from_inference(fresh), pair["source_image"]
        )
        if tensor:
            detected = native_obb_to_tensor(detected)
        if width != response()["image"]["width"]:
            with pytest.raises(
                RuntimeInputError, match="original image coordinates are unavailable"
            ):
                merge_native_semantics(pair["source_prediction"], detected)
            continue

        assert (
            merge_native_semantics(pair["source_prediction"], detected)
            == response()["class_heading"]
        )
        detections.append(detected)

    header = upload.image_metadata if tensor else upload.metadata
    assert header[UNPROJECTABLE_FRAME_ID_KEY] == original_id
    with pytest.raises(
        RuntimeInputError, match="original image coordinates are unavailable"
    ):
        merge_native_semantics(*detections)


@pytest.mark.parametrize("tensor", [False, True])
def test_combine_compares_implicit_crop_with_explicit_projection(tensor):
    from roboflow_workflows.core_steps.common.oriented import merge_native_semantics
    from roboflow_workflows.errors import RuntimeInputError

    def prediction(dx, explicit=False):
        payload = response()
        if explicit:
            payload["perspective_transform"] = [1, 0, -20, 0, 1, -13, 0, 0, 1]
        value = native_obb_from_inference(payload)
        value.metadata["root_parent_coordinates"] = [dx, 13]
        return native_obb_to_tensor(value) if tensor else value

    # Two horizontal flips restore the same crop and leave its translation explicit.
    direct = prediction(20)
    assert (
        merge_native_semantics(direct, prediction(0, explicit=True))
        == response()["class_heading"]
    )
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        merge_native_semantics(direct, prediction(21))
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        merge_native_semantics(prediction(21), prediction(0, explicit=True))


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("warp", [None, False, True])
def test_combine_subsets_of_one_unprojectable_input(tensor, warp):
    from roboflow_workflows.core_steps.common.oriented import merge_native_semantics
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.errors import RuntimeInputError
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    def replay():
        value = native_obb_from_inference(dict(response(), perspective_transform=None))
        if tensor:
            value = native_obb_to_tensor(value)
        if warp is None:
            return value
        module = v1_tensor if tensor else v1
        [warped] = module.PerspectiveCorrectionBlockV1().run(
            images=[
                WorkflowImageData(
                    parent_metadata=ImageParentMetadata("image"),
                    numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
                )
            ],
            predictions=[value],
            perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
            transformed_rect_width=201,
            transformed_rect_height=157,
            extend_perspective_polygon_by_detections_anchor="",
            warp_image=warp,
        )
        if warp:
            from roboflow_workflows.core_steps.common.oriented import (
                UNPROJECTABLE_FRAME_ID_KEY,
            )

            corrected = warped["corrected_coordinates"]
            header = corrected.image_metadata if tensor else corrected.metadata
            assert (
                header[UNPROJECTABLE_FRAME_ID_KEY]
                == warped["warped_image"].unprojectable_frame_id
            )
        return warped["corrected_coordinates"]

    value = replay()
    first, second = (
        take_detections_by_indices(value, [i]) if tensor else value[i] for i in (0, 1)
    )
    assert merge_native_semantics(first, second) == response()["class_heading"]
    with pytest.raises(
        RuntimeInputError, match="original image coordinates are unavailable"
    ):
        merge_native_semantics(first, replay())


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("upload", [False, True])
def test_perspective_correction_maps_cropped_predictions_to_the_source_image(
    tensor, upload
):
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    pixels = np.zeros((110, 150, 3), dtype=np.uint8)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"), numpy_image=pixels
    )
    crop = WorkflowImageData.create_crop(
        origin_image_data=image,
        crop_identifier="crop",
        cropped_image=pixels[13:92, 20:121],
        offset_x=20,
        offset_y=13,
    )
    predictions = native_obb_from_inference(response())
    if not upload:
        predictions = attach_parents_coordinates_to_sv_detections(predictions, crop)
    module = v1_tensor if tensor else v1
    if tensor:
        predictions = native_obb_to_tensor(predictions)

    [warped] = module.PerspectiveCorrectionBlockV1().run(
        images=[crop],
        predictions=[predictions],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=201,
        transformed_rect_height=157,
        extend_perspective_polygon_by_detections_anchor="",
        warp_image=True,
    )
    local = warped["corrected_coordinates"]
    root = (
        native_detections_to_root_coordinates(local)
        if tensor
        else sv_detections_to_root_coordinates(local)
    )
    local_envelope = serialise_native_obb(local)
    assert local_envelope["perspective_transform"] == pytest.approx(
        warped["warped_image"].perspective_transform
    )
    for predictions in (local_envelope, serialise_native_obb(root)):
        assert predictions["image"] == {"width": 201, "height": 157}
        assert predictions["original_image"] == {"width": 150, "height": 110}
        x, y = predictions["predictions"][0]["obb"][:2]
        transform = np.asarray(predictions["perspective_transform"]).reshape(3, 3)
        source_x, source_y, w = np.linalg.solve(transform, [x, y, 1])
        assert (source_x / w, source_y / w) == pytest.approx((60.25, 43.75))


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("calibration", [False, True])
def test_combine_after_warp_uses_the_new_canvas_in_either_order(tensor, calibration):
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v2,
        v2_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    pixels = np.zeros((158, 202, 3), dtype=np.uint8)
    calibrated = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"),
        numpy_image=pixels,
        source_projection_unavailable=calibration,
    )
    crop = WorkflowImageData.create_crop(
        origin_image_data=calibrated,
        crop_identifier="crop",
        cropped_image=pixels[11:90, 20:121],
        offset_x=20,
        offset_y=11,
    )

    def predict(image):
        height, width = image.get_height_and_width()
        payload = response()
        payload["image"] = {"width": width, "height": height}
        boxes = attach_parents_coordinates_to_sv_detections(
            native_obb_from_inference(payload), image
        )
        return native_obb_to_tensor(boxes) if tensor else boxes

    warp = (v2_tensor if tensor else v2).PerspectiveCorrectionBlockV2()
    combine = (v1_tensor if tensor else v1).DetectionsCombineBlockV1()
    to_root = (
        native_detections_to_root_coordinates
        if tensor
        else sv_detections_to_root_coordinates
    )
    [result] = warp.run(
        images=[crop],
        predictions=[predict(crop)],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=201,
        transformed_rect_height=157,
        extend_perspective_polygon_by_detections_anchor="",
        warp_image=True,
    )
    corrected = result["corrected_coordinates"]
    fresh = predict(result["warped_image"])
    for first, second in ((corrected, fresh), (fresh, corrected)):
        combined = combine.run(first, second)["predictions"]
        output = serialise_native_obb(to_root(combined))
        assert output["image"] == {"width": 201, "height": 157}
        if calibration:
            assert output["perspective_transform"] is None
        else:
            assert output["perspective_transform"] == pytest.approx(
                (2, 0, -40.5, 0, 2, -22.5, 0, 0, 1)
            )
        centers = sorted(row["obb"][:2] for row in output["predictions"])
        np.testing.assert_allclose(
            centers, [[40.25, 30.75], [70, 50], [80, 61], [139.5, 99.5]]
        )


def test_only_crops_after_a_new_unmapped_frame_contribute_offsets():
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        OriginCoordinatesSystem,
        WorkflowImageData,
    )

    pixels = np.zeros((158, 202, 3), dtype=np.uint8)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"),
        numpy_image=pixels,
        source_projection_unavailable=True,
    )
    crop = WorkflowImageData.create_crop(image, "crop", pixels[11:90, 20:121], 20, 11)
    new_frame = WorkflowImageData.copy_and_replace(
        crop, numpy_image=crop.numpy_image.copy(), source_projection_unavailable=True
    )
    nested = WorkflowImageData.create_crop(
        new_frame, "nested", new_frame.numpy_image[5:70, 6:90], 6, 5
    )
    assert nested.projected_root_metadata.origin_coordinates == OriginCoordinatesSystem(
        left_top_x=6, left_top_y=5, origin_width=101, origin_height=79
    )


class FixtureModel:
    def __init__(self, empty=False):
        self.empty = empty

    def add_model(self, **_):
        pass

    def run_oriented_object_detection(self, **_):
        payload = response()
        if self.empty:
            payload["predictions"] = []
        return [payload]


@pytest.mark.parametrize("bottom_right", [0, 1e-16])
def test_native_obb_normalizes_near_zero_pivot_without_dividing_by_it(bottom_right):
    payload = response()
    payload["perspective_transform"] = [2, 0, 0, 0, 1, 1, 0, 1, bottom_right]
    result = native_obb_from_inference(payload)
    assert result.metadata["perspective_transform"] == pytest.approx(
        [1, 0, 0, 0, 0.5, 0.5, 0, 0.5, bottom_right / 2]
    )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("scale,pivot", [(1e200, 1), (1e10, 1e-4)])
def test_native_obb_limits_uploaded_and_normalized_coefficients(empty, scale, pivot):
    payload = response()
    if empty:
        payload["predictions"] = []
    payload["perspective_transform"] = [scale, 0, 0, 0, scale, 0, 0, 0, pivot]
    with pytest.raises(ValueError, match="magnitude limit"):
        native_obb_from_inference(payload)


def test_native_obb_rejects_transform_that_becomes_singular_when_normalized():
    payload = response()
    payload["perspective_transform"] = [1e10, 0, 0, 0, 1e10, 0, 0, 0, 1e-316]
    with pytest.raises(ValueError, match="invertible"):
        native_obb_from_inference(payload)

    payload["predictions"] = []
    assert not len(native_obb_from_inference(payload))


@pytest.mark.parametrize("empty", [False, True])
def test_native_resize_json_maps_prediction_back_to_original_canvas(empty):
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "steps": [
                {
                    "type": "roboflow_core/image_preprocessing@v1",
                    "name": "resize",
                    "image": "$inputs.image",
                    "task_type": "resize",
                    "width": 101,
                    "height": 79,
                },
                {
                    "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                    "name": "detect",
                    "images": "$steps.resize.image",
                    "model_id": "planes/1",
                },
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "boxes",
                    "selector": "$steps.detect.predictions",
                },
                {
                    "type": "JsonField",
                    "name": "local",
                    "selector": "$steps.detect.predictions",
                    "coordinates_system": "own",
                },
            ],
        },
        init_parameters={
            "workflows_core.model_manager": FixtureModel(empty=empty),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        [result] = engine.run(
            runtime_parameters={"image": np.zeros((158, 202, 3), dtype=np.uint8)},
            serialize_results=True,
        )
    finally:
        engine.close()

    boxes = result["boxes"]
    assert boxes["image"] == result["local"]["image"] == {"width": 101, "height": 79}
    assert (
        boxes["original_image"]
        == result["local"]["original_image"]
        == {"width": 202, "height": 158}
    )
    restored = serialise_native_obb(native_obb_from_inference(boxes))
    assert restored["original_image"] == boxes["original_image"]
    if empty:
        assert boxes["predictions"] == []
        return
    transform = np.asarray(boxes["perspective_transform"]).reshape(3, 3)
    x, y = boxes["predictions"][0]["obb"][:2]
    assert (x, y) == pytest.approx((40.25, 30.75))
    sx, sy, w = np.linalg.solve(transform, [x, y, 1])
    assert (sx / w, sy / w) == pytest.approx((80.5, 61.5))


@pytest.mark.parametrize("fisheye", [False, True])
def test_native_camera_calibration_preserves_local_boxes_without_a_source_mapping(
    fisheye,
):
    from copy import deepcopy

    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.common.oriented import merge_native_semantics
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.transformations.detections_filter.v1 import (
        OPERATIONS_EXAMPLE,
    )
    from roboflow_workflows.execution_engine.core import ExecutionEngine
    from roboflow_workflows.execution_engine.entities.base import WorkflowImageData

    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/image_preprocessing@v1",
                "name": "flip",
                "image": "$inputs.image",
                "task_type": "flip",
                "flip_type": "horizontal",
            },
            {
                "type": "roboflow_core/camera-calibration@v1",
                "name": "calibrate",
                "image": "$steps.flip.image",
                "fx": 90,
                "fy": 90,
                "cx": 50,
                "cy": 39,
                "k1": 0.12,
                "k2": 0,
                "k3": 0,
                "p1": 0,
                "p2": 0,
                "use_fisheye_model": fisheye,
            },
            {
                "type": "roboflow_core/absolute_static_crop@v1",
                "name": "crop",
                "images": "$steps.calibrate.calibrated_image",
                "x_center": 51,
                "y_center": 40,
                "width": 90,
                "height": 70,
            },
            {
                "type": "roboflow_core/image_preprocessing@v1",
                "name": "resize",
                "image": "$steps.crop.crops",
                "task_type": "resize",
                "width": 101,
                "height": 79,
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "detect",
                "images": "$steps.resize.image",
                "model_id": "planes/1",
            },
            {
                "type": "roboflow_core/oriented_box_visualization@v1",
                "name": "draw",
                "image": "$steps.resize.image",
                "predictions": "$steps.detect.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.detect.predictions",
            },
            {"type": "JsonField", "name": "preview", "selector": "$steps.draw.image"},
            {
                "type": "JsonField",
                "name": "local",
                "selector": "$steps.detect.predictions",
                "coordinates_system": "own",
            },
            {
                "type": "JsonField",
                "name": "model_image",
                "selector": "$steps.resize.image",
            },
        ],
    }
    for label in ("plane", "stone"):
        operations = deepcopy(OPERATIONS_EXAMPLE)
        operations[0]["filter_operation"]["statements"][0]["right_operand"] = {
            "type": "StaticOperand",
            "value": [label],
        }
        workflow["steps"].append(
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": label,
                "predictions": "$steps.detect.predictions",
                "operations": operations,
            }
        )
    workflow["steps"].append(
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combine",
            "prediction_one": "$steps.plane.predictions",
            "prediction_two": "$steps.stone.predictions",
        }
    )
    workflow["outputs"].append(
        {
            "type": "JsonField",
            "name": "combined",
            "selector": "$steps.combine.predictions",
        }
    )
    engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": FixtureModel(),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    inputs = {"image": np.zeros((79, 101, 3), dtype=np.uint8)}
    try:
        [result] = engine.run(runtime_parameters=inputs)
        [serialized] = engine.run(runtime_parameters=inputs, serialize_results=True)
    finally:
        engine.close()

    prediction = serialized["predictions"]
    assert prediction["predictions"][0]["parent_id"] == "image"
    assert prediction["perspective_transform"] is None
    roundtrip = serialise_native_obb(native_obb_from_inference(prediction))
    assert roundtrip["perspective_transform"] is None
    assert prediction["image"] == serialized["local"]["image"]
    assert (
        prediction["predictions"][0]["obb"]
        == serialized["local"]["predictions"][0]["obb"]
    )
    assert serialized["combined"] == prediction
    assert np.any(np.all(result["preview"].numpy_image == [51, 182, 255], axis=-1))

    local = result["local"]
    image = result["model_image"]
    other_carrier = WorkflowImageData.copy_and_replace(
        origin_image_data=image, numpy_image=image.numpy_image.copy()
    )
    other = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response()), other_carrier
    )
    if not isinstance(local, sv.Detections):
        other = native_obb_to_tensor(other)
    assert merge_native_semantics(local, other) == response()["class_heading"]

    # A new calibration with the same dimensions still creates a different frame.
    independent = WorkflowImageData.copy_and_replace(
        image, numpy_image=image.numpy_image.copy(), source_projection_unavailable=True
    )
    other = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response()), independent
    )
    if not isinstance(local, sv.Detections):
        other = native_obb_to_tensor(other)
    from roboflow_workflows.errors import RuntimeInputError

    with pytest.raises(
        RuntimeInputError, match="original image coordinates are unavailable"
    ):
        merge_native_semantics(local, other)


@pytest.mark.parametrize("initially_empty", [False, True])
def test_empty_tensor_bridge_retains_root_frame_for_serialization(initially_empty):
    from roboflow_workflows.core_steps.common.oriented import _native_obb_to_sv

    value = response()
    if initially_empty:
        value["predictions"] = []
    source = native_obb_from_inference(value)
    source.metadata.update(
        parent_id="crop",
        root_parent_id="root",
        root_parent_coordinates=[13, 17],
        root_parent_dimensions=[200, 300],
    )
    bridged = _native_obb_to_sv(native_obb_to_tensor(source))
    restored = sv_detections_to_root_coordinates(bridged[:0])
    assert restored.metadata["parent_id"] == "root"
    assert serialise_native_obb(restored)["image"] == {"height": 200, "width": 300}
    assert serialise_native_obb(restored)["predictions"] == []


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("initially_empty", [False, True])
def test_parent_class_query_empty_result_remains_native(
    monkeypatch, tensor, initially_empty
):
    from roboflow_workflows.core_steps.common.query_language.operations.core import (
        execute_operations,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )

    payload = response()
    if initially_empty:
        payload["predictions"] = []
    source = native_obb_from_inference(payload)
    if tensor:
        source = native_obb_to_tensor(source)
    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    selected = execute_operations(
        source,
        operations=[{"type": "PickDetectionsByParentClass", "parent_class": "absent"}],
    )
    serialized = serialise_native_obb(selected)
    assert serialized == {**payload, "predictions": []}
    module = v1_tensor if tensor else v1
    combined = module.DetectionsCombineBlockV1().run(selected, selected)["predictions"]
    assert serialise_native_obb(combined) == serialized


@pytest.mark.parametrize("tensor", [False, True])
def test_native_identity_perspective_keeps_tight_bounds_and_bbox_filter(
    monkeypatch, tensor
):
    from roboflow_workflows.core_steps.common.oriented import _native_obb_to_sv
    from roboflow_workflows.core_steps.common.query_language.operations.core import (
        execute_operations,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detection import (
        base as single,
    )
    from roboflow_workflows.core_steps.common.query_language.operations.detections import (
        base,
    )
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["predictions"] = payload["predictions"][:1]
    source = native_obb_from_inference(payload)
    if tensor:
        source = native_obb_to_tensor(source)
    before = serialise_native_obb(source)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata("image"),
        numpy_image=np.zeros((79, 101, 3), np.uint8),
    )
    module = v1_tensor if tensor else v1
    warped = module.PerspectiveCorrectionBlockV1().run(
        images=[image],
        predictions=[source],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=101,
        transformed_rect_height=79,
        extend_perspective_polygon_by_detections_anchor="CENTER",
        warp_image=False,
    )[0]["corrected_coordinates"]
    converted = _native_obb_to_sv(warped)
    corners = converted.data["xyxyxyxy"]
    np.testing.assert_allclose(
        converted.xyxy,
        np.concatenate((corners.min(1), corners.max(1)), axis=1),
        atol=1e-6,
    )
    assert serialise_native_obb(source) == before
    if tensor:
        from roboflow_workflows.core_steps.common.tensor_native import read_host_mirror

        mirror = read_host_mirror(warped.bboxes_metadata, len(warped))
        assert mirror is not None
        np.testing.assert_allclose(mirror[0], converted.xyxy, atol=1e-6)
    monkeypatch.setattr(base, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    monkeypatch.setattr(single, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    operation = {
        "type": "DetectionsFilter",
        "filter_operation": {
            "type": "StatementGroup",
            "operator": "and",
            "statements": [
                {
                    "type": "BinaryStatement",
                    "negate": False,
                    "left_operand": {
                        "type": "DynamicOperand",
                        "operand_name": "_",
                        "operations": [
                            {
                                "type": "ExtractDetectionProperty",
                                "property_name": "x_min",
                            }
                        ],
                    },
                    "comparator": {"type": "(Number) >"},
                    "right_operand": {"type": "StaticOperand", "value": 31.05},
                }
            ],
        },
    }
    assert len(execute_operations(source, operations=[operation])) == 1
    assert len(execute_operations(warped, operations=[operation])) == 1


@pytest.mark.parametrize("initially_empty", [False, True])
def test_native_scale_updates_header_before_rows_can_disappear(initially_empty):
    payload = response()
    if initially_empty:
        payload["predictions"] = []
    source = native_obb_from_inference(payload)
    for key, value in [
        ("scaling_relative_to_parent", 1.25),
        ("scaling_relative_to_root_parent", 0.5),
    ]:
        source.metadata[key] = value
        source.data[key] = np.full(len(source), value)
    scaled = scale_sv_detections(source, 2.0, target_size_wh=(203, 159))
    assert scaled.metadata["image_dimensions"] == [159, 203]
    assert scaled.metadata["scaling_relative_to_parent"] == 2.5
    assert scaled.metadata["scaling_relative_to_root_parent"] == 1.0
    if len(scaled):
        np.testing.assert_array_equal(
            scaled.data["image_dimensions"], [[159, 203]] * len(scaled)
        )
        np.testing.assert_array_equal(
            scaled.data["scaling_relative_to_parent"], [2.5] * len(scaled)
        )
    assert serialise_native_obb(native_obb_to_tensor(scaled[:0]))["image"] == {
        "height": 159,
        "width": 203,
    }
    assert source.metadata["image_dimensions"] == [79, 101]
    assert source.metadata["scaling_relative_to_parent"] == 1.25


def test_native_carrier_header_wins_without_mutating_input(monkeypatch):
    from copy import deepcopy

    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    source = native_obb_from_inference(response())
    source.metadata.update(
        root_parent_id="root",
        root_parent_coordinates=[13, 17],
        root_parent_dimensions=[200, 300],
    )
    source.data["image_dimensions"][:] = [333, 444]
    source.data["root_parent_id"] = np.array(["stale"] * len(source))
    source.data["root_parent_coordinates"] = np.tile([100, 100], (len(source), 1))
    source.data["root_parent_dimensions"] = np.tile([333, 444], (len(source), 1))
    before = deepcopy(source)
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    normalized = deserialize_native_obb("input", source)
    assert serialise_native_obb(normalized)["image"] == {"width": 101, "height": 79}
    tensor = native_obb_to_tensor(normalized)
    assert tensor.image_metadata["image_dimensions"] == [79, 101]
    assert tensor.image_metadata["root_parent_dimensions"] == [200, 300]
    rooted = sv_detections_to_root_coordinates(normalized)
    bridged_empty = take_detections_by_indices(native_obb_to_tensor(rooted), [])
    assert serialise_native_obb(bridged_empty)["image"] == {"width": 300, "height": 200}
    assert rooted.metadata["root_parent_coordinates"] == [0, 0]
    assert rooted.metadata["parent_id"] == "root"
    assert source.metadata == before.metadata
    for key in source.data:
        np.testing.assert_array_equal(source.data[key], before.data[key])


def test_native_model_block_takes_thresholds_and_class_filter_from_inputs():
    """Like other model blocks, numeric thresholds and the class filter can come from workflow inputs."""
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )

    manifest = v1.BlockManifest.model_validate(
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
            "max_detections": "$inputs.max_detections",
            "class_filter": "$inputs.class_filter",
        }
    )

    assert (manifest.confidence, manifest.max_detections, manifest.class_filter) == (
        "$inputs.confidence",
        "$inputs.max_detections",
        "$inputs.class_filter",
    )


@pytest.mark.parametrize("field,value", [("confidence", 1.5), ("max_detections", 0)])
def test_native_model_block_still_validates_literal_values(field, value):
    from pydantic import ValidationError
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )

    with pytest.raises(ValidationError):
        v1.BlockManifest.model_validate(
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "model",
                "images": "$inputs.image",
                "model_id": "workspace/model",
                field: value,
            }
        )


def test_native_model_block_declares_no_restrictions():
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )

    block = v1.RoboflowOrientedObjectDetectionModelBlockV1(
        model_manager=None, api_key="key", step_execution_mode=StepExecutionMode.REMOTE
    )
    manifest = v1.BlockManifest(
        type="roboflow_core/roboflow_oriented_object_detection_model@v1",
        name="model",
        images="$inputs.image",
        model_id="workspace/project/1",
    )

    assert v1.BlockManifest.get_restrictions() == []
    assert manifest.get_actual_restrictions().items == []
    assert block is not None


def test_native_model_block_remote_step_calls_the_self_hosted_server(monkeypatch):
    """A remote step against a self-hosted server uses API v1, no client downsizing, and keeps native rows."""
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    calls = {}

    class FakeClient:
        def __init__(self, api_url, api_key):
            calls["api_url"] = api_url

        def select_api_v1(self):
            calls["api_v1"] = True

        def configure(self, configuration):
            calls["configuration"] = configuration

        def infer(self, images, model_id):
            calls["model_id"] = model_id
            return response()

    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_TARGET", "self-hosted")
    monkeypatch.setattr(v1, "InferenceHTTPClient", FakeClient)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    block = v1.RoboflowOrientedObjectDetectionModelBlockV1(
        model_manager=None, api_key="key", step_execution_mode=StepExecutionMode.REMOTE
    )

    (output,) = block.run(
        [image],
        model_id="workspace/project/1",
        confidence=0.4,
        max_detections=300,
        class_filter=None,
    )

    assert (calls["api_url"], calls["api_v1"], calls["model_id"]) == (
        v1.LOCAL_INFERENCE_API_URL,
        True,
        "workspace/project/1",
    )
    assert calls["configuration"].client_downsizing_disabled is True
    assert len(output["predictions"]) == 2


def test_native_model_block_remote_step_calls_the_hosted_api(monkeypatch):
    """A remote step against the hosted API uses the detect URL and API v0, no client downsizing, and keeps native rows."""
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    calls = {}

    class FakeClient:
        def __init__(self, api_url, api_key):
            calls["api_url"] = api_url

        def select_api_v0(self):
            calls["api_v0"] = True

        def configure(self, configuration):
            calls["configuration"] = configuration

        def infer(self, images, model_id):
            calls["model_id"] = model_id
            return response()

    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_TARGET", "hosted")
    monkeypatch.setattr(v1, "InferenceHTTPClient", FakeClient)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    block = v1.RoboflowOrientedObjectDetectionModelBlockV1(
        model_manager=None, api_key="key", step_execution_mode=StepExecutionMode.REMOTE
    )

    (output,) = block.run(
        [image],
        model_id="workspace/project/1",
        confidence=0.4,
        max_detections=300,
        class_filter=None,
    )

    assert (calls["api_url"], calls["api_v0"], calls["model_id"]) == (
        v1.HOSTED_DETECT_URL,
        True,
        "workspace/project/1",
    )
    assert calls["configuration"].client_downsizing_disabled is True
    assert len(output["predictions"]) == 2


@pytest.mark.parametrize("empty", [False, True])
def test_object_detection_block_reports_an_oriented_model_as_input_error(
    empty: bool,
) -> None:
    """A wrong model choice is the caller's error, so it must not become HTTP 500.

    This covers the NumPy block (``object_detection.v1``), whatever representation
    the process runs with. The tensor sibling (``object_detection.v1_tensor``)
    does not call the changed converter; its behaviour is unchanged and is not
    pinned here.
    """

    payload = response()
    if empty:
        payload["predictions"] = []
    model_manager = MagicMock()
    model_manager.run_object_detection.return_value = [payload]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    block = object_detection_v1.RoboflowObjectDetectionModelBlockV1(
        model_manager=model_manager,
        api_key="key",
        step_execution_mode=StepExecutionMode.LOCAL,
    )

    with pytest.raises(RuntimeInputError) as error:
        block.run(
            images=Batch([image], indices=[(0,)]),
            model_id="workspace/project/1",
            class_agnostic_nms=False,
            class_filter=None,
            confidence=0.4,
            iou_threshold=0.3,
            max_detections=300,
            max_candidates=3000,
            disable_active_learning=True,
            active_learning_target_dataset=None,
        )

    # The Execution Engine re-raises a WorkflowError as it is; any other error
    # is wrapped into StepExecutionError, which the server reports as HTTP 500.
    assert isinstance(error.value, WorkflowError)
    assert not isinstance(error.value, ValueError)
    assert error.value.public_message == (
        "Native oriented detections require the "
        "oriented_object_detection_prediction kind and the "
        "Oriented Object Detection model block."
    )


# Decision D3b (maintainer, 2026-12-30): oriented predictions built by repo
# code state their `prediction_type` and their `inference_id` inside a workflow,
# as ordinary detections do. A NumPy carrier states both per row, in two data
# columns. A tensor carrier also states both once per image, in its header.
#
# The column names and the header keys of a carrier are a contract:
# `sv.Detections.merge` refuses two carriers that differ in them, and Detections
# Stitch v1 and Detections Consensus v1 call it directly on their inputs. The
# tests below pin the layout of every repo producer, what keeps working for a
# carrier built without the two columns, and the one accepted regression.
ORIENTED = "oriented-object-detection"
STATED = {"prediction_type", "inference_id"}
PARSED_COLUMNS = {
    "xyxyxyxy",
    "heading",
    "class_name",
    "detection_id",
    "native_obb",
    "image_dimensions",
} | STATED
PARSED_HEADER = {"native_obb", "class_heading", "image_dimensions"}
TENSOR_HEADER = PARSED_HEADER | {"class_names", "prediction_type"}
LINEAGE = {
    "parent_id",
    "parent_coordinates",
    "parent_dimensions",
    "root_parent_id",
    "root_parent_coordinates",
    "root_parent_dimensions",
}


def _workflow_image(parent_id: str = "image") -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=parent_id),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )


def _model_prediction(
    *, rows: slice = slice(None), inference_id: str = "inference-1"
) -> sv.Detections:
    """Build what the Oriented Object Detection Model block builds, as NumPy."""

    payload = {**response(), "inference_id": inference_id}
    payload["predictions"] = payload["predictions"][rows]
    return attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), _workflow_image()
    )


def _hand_built_carrier(
    *, detection_id: str = "custom0", stated: bool = False
) -> sv.Detections:
    """Build an oriented carrier without any helper of ``common/oriented.py``.

    This is what a block outside this repository does: it writes the columns
    and the header keys itself. By default it writes the columns a model
    prediction had before decision D3b, so it states no type and no id.
    """
    corners = np.array([[[10.0, 10.0], [50.0, 10.0], [50.0, 30.0], [10.0, 30.0]]])
    frame = {
        "image_dimensions": [79, 101],
        "root_parent_id": "image",
        "root_parent_coordinates": [0, 0],
        "root_parent_dimensions": [79, 101],
        "parent_id": "image",
        "parent_coordinates": [0, 0],
        "parent_dimensions": [79, 101],
    }
    carrier = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 30.0]]),
        class_id=np.array([7]),
        confidence=np.array([0.7]),
        data={
            "xyxyxyxy": corners,
            "heading": np.array([True]),
            "class_name": np.array(["plane"]),
            "detection_id": np.array([detection_id]),
            "native_obb": np.array([True]),
            **{key: np.array([value]) for key, value in frame.items()},
        },
        metadata={
            "native_obb": True,
            "class_heading": {"plane": True, "stone": False},
            **frame,
        },
    )
    if stated:
        carrier.data["prediction_type"] = np.array([ORIENTED])
        carrier.data["inference_id"] = np.array(["custom-inference"])
    return carrier


def _row_values(carrier: Union[sv.Detections, Detections], key: str) -> List[str]:
    if isinstance(carrier, sv.Detections):
        return [str(value) for value in carrier.data[key]]
    return [str(row[key]) for row in carrier.bboxes_metadata]


def _is_fresh_id(value: str) -> bool:
    return str(UUID(value)) == value


def _stitch(first: sv.Detections, second: sv.Detections) -> sv.Detections:
    """Run Detections Stitch v1, which calls ``sv.Detections.merge`` on its inputs."""

    return detections_stitch_v1.DetectionsStitchBlockV1().run(
        reference_image=_workflow_image(),
        predictions=[first, second],
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]


def _consensus(first: sv.Detections, second: sv.Detections) -> sv.Detections:
    """Run Detections Consensus v1, which merges the detections that agree."""

    [agreed] = detections_consensus_v1.DetectionsConsensusBlockV1().run(
        predictions_batches=[[first], [second]],
        required_votes=2,
        class_aware=True,
        iou_threshold=0.3,
        confidence=0.0,
        classes_to_consider=None,
        required_objects=None,
        presence_confidence_aggregation=detections_consensus_v1.AggregationMode.MAX,
        detections_merge_confidence_aggregation=detections_consensus_v1.AggregationMode.AVERAGE,
        detections_merge_coordinates_aggregation=detections_consensus_v1.AggregationMode.AVERAGE,
        detections_merge_mask_aggregation=detections_consensus_v1.MaskAggregationMode.UNION,
    )
    return agreed["predictions"]


def _merge_directly(
    first: sv.Detections, second: sv.Detections
) -> Tuple[sv.Detections, sv.Detections]:
    return _stitch(first, second), _consensus(first, second)


def _same_box(hand_built: sv.Detections) -> sv.Detections:
    """Build a model prediction of one row that holds the hand-built box."""
    fresh = _model_prediction(rows=slice(0, 1))
    fresh.data["xyxyxyxy"] = hand_built.data["xyxyxyxy"].copy()
    fresh.xyxy = hand_built.xyxy.copy()
    return fresh


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    "extra_response_fields, extra_header",
    [
        ({"time": 0.1}, set()),
        (
            {"perspective_transform": None},
            {"perspective_transform", "_native_obb_unprojectable_frame_id"},
        ),
    ],
)
def test_parsed_response_states_its_type_and_the_inference_id_of_the_response(
    empty: bool, extra_response_fields: Dict[str, Any], extra_header: Set[str]
) -> None:
    payload = {**response(), "inference_id": "inference-1", **extra_response_fields}
    if empty:
        payload["predictions"] = []
    count = len(payload["predictions"])

    carrier = native_obb_from_inference(payload)

    assert isinstance(carrier, sv.Detections)
    assert set(carrier.data) == PARSED_COLUMNS
    # The header gains nothing: `sv.Detections.merge` needs equal headers, and
    # two predictions have two inference ids.
    assert set(carrier.metadata) == PARSED_HEADER | extra_header
    assert _row_values(carrier, "prediction_type") == [ORIENTED] * count
    assert _row_values(carrier, "inference_id") == ["inference-1"] * count
    assert carrier.tracker_id is None and carrier.mask is None


@pytest.mark.parametrize("without", [{}, {"inference_id": None}, {"inference_id": ""}])
def test_parsed_response_without_an_inference_id_gets_a_fresh_one(
    without: Dict[str, Optional[str]],
) -> None:
    # The rule for a producer that has no id (a VLM answer, a workflow input):
    # one fresh id per prediction, so every carrier has the same columns.
    first = native_obb_from_inference({**response(), **without})
    second = native_obb_from_inference({**response(), **without})

    [first_id] = set(_row_values(first, "inference_id"))
    [second_id] = set(_row_values(second, "inference_id"))
    assert _is_fresh_id(first_id) and _is_fresh_id(second_id)
    assert first_id != second_id
    assert set(first.data) == PARSED_COLUMNS


def test_model_block_output_states_type_and_inference_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def __init__(self, api_url: str, api_key: str) -> None:
            pass

        def select_api_v1(self) -> None:
            pass

        def select_api_v0(self) -> None:
            pass

        def configure(self, configuration: Any) -> None:
            pass

        def infer(self, images: Any, model_id: str) -> List[Dict[str, Any]]:
            return [
                {**response(), "inference_id": "inference-1"},
                {**response(), "inference_id": "inference-2", "predictions": []},
            ]

    monkeypatch.setattr(oriented_object_detection_v1, "InferenceHTTPClient", FakeClient)
    block = oriented_object_detection_v1.RoboflowOrientedObjectDetectionModelBlockV1(
        model_manager=None, api_key="key", step_execution_mode=StepExecutionMode.REMOTE
    )

    outputs = block.run(
        [_workflow_image("image-0"), _workflow_image("image-1")],
        model_id="workspace/project/1",
        confidence=0.4,
        max_detections=300,
        class_filter=None,
    )

    assert [set(output) for output in outputs] == [{"predictions"}] * 2
    full, empty = (output["predictions"] for output in outputs)
    if oriented_object_detection_v1.ENABLE_TENSOR_DATA_REPRESENTATION:
        assert set(full.image_metadata) == TENSOR_HEADER | LINEAGE | {"inference_id"}
        assert full.image_metadata["prediction_type"] == ORIENTED
        assert full.image_metadata["inference_id"] == "inference-1"
        assert [set(row) for row in full.bboxes_metadata] == [
            PARSED_COLUMNS | LINEAGE
        ] * 2
        # A prediction without rows has no row to read the inference id from.
        assert set(empty.image_metadata) == TENSOR_HEADER | LINEAGE
        assert empty.bboxes_metadata == []
    else:
        for carrier in (full, empty):
            assert set(carrier.data) == PARSED_COLUMNS | LINEAGE
            assert set(carrier.metadata) == PARSED_HEADER | LINEAGE
    assert _row_values(full, "prediction_type") == [ORIENTED] * 2
    assert _row_values(full, "inference_id") == ["inference-1"] * 2
    assert len(serialise_native_obb(full)["predictions"]) == 2
    assert serialise_native_obb(empty)["predictions"] == []


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("supplied", [True, False])
def test_workflow_input_states_type_and_inference_id(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, empty: bool, supplied: bool
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = response()
    if empty:
        payload["predictions"] = []
    if supplied:
        payload["inference_id"] = "inference-1"
    count = len(payload["predictions"])
    # An input row without parent ids takes the parameter name as both ids.
    parents = set() if empty else {"parent_id", "root_parent_id"}

    carrier = deserialize_native_obb("upload", payload)

    if tensor:
        assert set(carrier.image_metadata) == (
            TENSOR_HEADER | parents | (set() if empty else {"inference_id"})
        )
        assert carrier.image_metadata["prediction_type"] == ORIENTED
        assert [set(row) for row in carrier.bboxes_metadata] == [
            PARSED_COLUMNS | parents
        ] * count
        header_ids = {carrier.image_metadata.get("inference_id")} - {None}
        assert header_ids == set(_row_values(carrier, "inference_id"))
    else:
        assert isinstance(carrier, sv.Detections)
        # A carrier without rows keeps its empty `parent_id` column: an empty
        # first source of Detections Consensus needs the row identity column.
        assert set(carrier.data) == PARSED_COLUMNS | (parents or {"parent_id"})
        assert set(carrier.metadata) == PARSED_HEADER | parents
    assert _row_values(carrier, "prediction_type") == [ORIENTED] * count
    ids = _row_values(carrier, "inference_id")
    assert len(set(ids)) == (0 if empty else 1)
    # The id of the input when it supplies one, otherwise a fresh one.
    assert all(
        value == "inference-1" if supplied else _is_fresh_id(value) for value in ids
    )


@pytest.mark.parametrize("empty", [False, True])
def test_tensor_conversion_states_both_in_the_header_and_keeps_the_rows(
    empty: bool,
) -> None:
    source = _model_prediction(rows=slice(0) if empty else slice(None))

    carrier = native_obb_to_tensor(source)
    restored = _native_obb_to_sv(carrier)

    stated = {"prediction_type": ORIENTED}
    if not empty:
        stated["inference_id"] = "inference-1"
    assert carrier.image_metadata == {
        **source.metadata,
        **stated,
        "class_names": {} if empty else {7: "plane", 9: "stone"},
    }
    assert len(carrier.bboxes_metadata) == len(source)
    for index, row in enumerate(carrier.bboxes_metadata):
        assert set(row) == set(source.data) == PARSED_COLUMNS | LINEAGE
        for key, value in row.items():
            assert np.array_equal(value, source.data[key][index]), key
    assert carrier.xyxy.tolist() == source.xyxy.tolist()
    assert carrier.class_id.tolist() == source.class_id.tolist()
    assert carrier.confidence.tolist() == source.confidence.tolist()
    # And back. Without rows there is no row to take a column from, as on main.
    assert restored.metadata == carrier.image_metadata
    assert STATED <= set(restored.data)
    if not empty:
        assert set(restored.data) == set(source.data)
        for key, column in source.data.items():
            assert np.array_equal(restored.data[key], column), key
    assert serialise_native_obb(restored) == serialise_native_obb(source)


def test_tensor_carriers_read_as_numpy_inputs_keep_no_header_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two tensor carriers hold two inference ids in their headers. Read with
    the NumPy representation they must still merge, as on main, so the
    deserializer drops the header copies; the data columns state both."""

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    first = native_obb_to_tensor(_model_prediction(inference_id="inference-1"))
    second = native_obb_to_tensor(_model_prediction(inference_id="inference-2"))
    assert first.image_metadata["inference_id"] == "inference-1"

    carriers = [deserialize_native_obb("upload", value) for value in (first, second)]

    for carrier in carriers:
        assert isinstance(carrier, sv.Detections)
        assert not STATED & set(carrier.metadata)
        assert STATED <= set(carrier.data)
    merged = sv.Detections.merge(carriers)
    assert (
        _row_values(merged, "inference_id") == ["inference-1"] * 2 + ["inference-2"] * 2
    )
    stitched, _ = _merge_directly(*carriers)
    assert len(serialise_native_obb(stitched)["predictions"]) == 4


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_serialized_output_is_what_it_was_before_the_two_columns(
    tensor: bool, empty: bool
) -> None:
    """Nothing changes on the wire: the serializer does not write the two columns."""

    payload = response()
    if empty:
        payload["predictions"] = []
    transport = native_obb_from_inference({**payload, "inference_id": "inference-1"})
    if tensor:
        transport = native_obb_to_tensor(transport)

    serialized = serialise_native_obb(transport)

    assert set(serialized) == {"predictions", "image", "task_type", "class_heading"}
    assert [set(row) for row in serialized["predictions"]] == [
        {"class", "class_id", "confidence", "heading", "detection_id", "obb"}
    ] * len(payload["predictions"])
    assert serialized["image"] == payload["image"]
    assert serialized["class_heading"] == payload["class_heading"]
    for row, source in zip(serialized["predictions"], payload["predictions"]):
        assert row["obb"] == pytest.approx(source["obb"])
        assert {key: value for key, value in row.items() if key != "obb"} == {
            key: value for key, value in source.items() if key != "obb"
        }
    OrientedWorkflowInferenceResponse.model_validate(serialized)
    # A carrier that states neither serializes to the same payload.
    assert serialise_native_obb(_hand_built_carrier()) == serialise_native_obb(
        _hand_built_carrier(stated=True)
    )


@pytest.mark.parametrize("hand_built_first", [True, False])
def test_hand_built_carrier_without_the_two_columns_does_not_merge_directly(
    hand_built_first: bool,
) -> None:
    """The regression that decision D3b accepts (maintainer, 2026-12-30).

    An oriented ``sv.Detections`` built by hand in a custom or plugin block,
    without the ``prediction_type`` and ``inference_id`` columns, merged
    directly with a carrier built by repo code in Detections Stitch v1 or
    Detections Consensus v1, raises the supervision error about unequal data
    keys. On main the two carriers have the same columns and merge. This is
    intended; do not "fix" it without a new decision.
    """
    hand_built = _hand_built_carrier()
    fresh = _same_box(hand_built)
    assert set(fresh.data) - set(hand_built.data) == STATED
    first, second = (hand_built, fresh) if hand_built_first else (fresh, hand_built)

    # Consensus merges the detections of two sources that agree on one box.
    for merge in (lambda a, b: sv.Detections.merge([a, b]), _stitch, _consensus):
        with pytest.raises(ValueError, match="must have the same keys to merge"):
            merge(first, second)


@pytest.mark.parametrize("hand_built_first", [True, False])
@pytest.mark.parametrize("repaired_by", ["workflow input", "own columns"])
def test_hand_built_carrier_that_states_both_merges_directly(
    monkeypatch: pytest.MonkeyPatch, hand_built_first: bool, repaired_by: str
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    hand_built = _hand_built_carrier()
    fresh = _same_box(hand_built)
    if repaired_by == "workflow input":
        # Any carrier that passes repo code gets the two columns.
        hand_built = deserialize_native_obb("upload", hand_built)
        assert _is_fresh_id(_row_values(hand_built, "inference_id")[0])
    else:
        hand_built = _hand_built_carrier(stated=True)
    first, second = (hand_built, fresh) if hand_built_first else (fresh, hand_built)

    stitched, agreed = _merge_directly(first, second)

    assert stitched.data["detection_id"].tolist() == (
        ["custom0", "plane0"] if hand_built_first else ["plane0", "custom0"]
    )
    assert len(serialise_native_obb(stitched)["predictions"]) == 2
    # Both sources hold the same box, so they agree on one detection.
    assert len(agreed) == 1


def test_two_hand_built_carriers_without_the_two_columns_still_merge_directly() -> None:
    first, second = _hand_built_carrier(), _hand_built_carrier(detection_id="custom1")

    stitched, agreed = _merge_directly(first, second)

    assert stitched.data["detection_id"].tolist() == ["custom0", "custom1"]
    assert not STATED & set(stitched.data)
    assert len(agreed) == 1


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("hand_built_first", [True, False])
@pytest.mark.parametrize("converted", [True, False])
def test_hand_built_carrier_combines_with_a_model_prediction(
    tensor: bool, hand_built_first: bool, converted: bool
) -> None:
    """Detections Combine keeps working for a carrier without the two columns."""

    hand_built, fresh = _hand_built_carrier(), _model_prediction()
    module = detections_combine_v1
    if tensor:
        module, fresh = detections_combine_v1_tensor, native_obb_to_tensor(fresh)
        if converted:
            hand_built = native_obb_to_tensor(hand_built)
        else:
            # A tensor carrier built by hand: its rows state no type and no id.
            hand_built = Detections(
                xyxy=torch.as_tensor(hand_built.xyxy),
                class_id=torch.as_tensor(hand_built.class_id),
                confidence=torch.as_tensor(hand_built.confidence),
                image_metadata={**hand_built.metadata, "class_names": {7: "plane"}},
                bboxes_metadata=[
                    {key: column[0] for key, column in hand_built.data.items()}
                ],
            )
    first, second = (hand_built, fresh) if hand_built_first else (fresh, hand_built)

    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    serialized = serialise_native_obb(combined)
    assert [row["detection_id"] for row in serialized["predictions"]] == (
        ["custom0", "plane0", "stone1"]
        if hand_built_first
        else ["plane0", "stone1", "custom0"]
    )
    # Every row of the result states both, also when it is read as NumPy.
    as_numpy = _native_obb_to_sv(combined)
    assert set(as_numpy.data) == PARSED_COLUMNS | LINEAGE
    assert _row_values(as_numpy, "prediction_type") == [ORIENTED] * 3
    ids = _row_values(as_numpy, "inference_id")
    model_rows = slice(1, 3) if hand_built_first else slice(0, 2)
    assert ids[model_rows] == ["inference-1"] * 2
    if not tensor:
        assert set(combined.data) == PARSED_COLUMNS | LINEAGE
        assert set(combined.metadata) == PARSED_HEADER | LINEAGE
        assert _is_fresh_id(ids[0 if hand_built_first else 2])


def test_model_prediction_and_vlm_prediction_have_the_same_layout() -> None:
    """Every producer builds the same columns, so their outputs keep combining."""

    model = _model_prediction()
    module = detections_combine_v1
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        model = native_obb_to_tensor(model)
        module = detections_combine_v1_tensor
    answer = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "plane",
                    "cx": 50.0,
                    "cy": 40.0,
                    "length": 20.0,
                    "width": 10.0,
                    "angle_deg": 15.0,
                }
            ]
        }
    )
    error_status, vlm = decode_oriented_detections(
        answer,
        image=_workflow_image(),
        labels=["plane", "stone"],
        class_heading={"plane": True, "stone": False},
        upload_width=101,
        upload_height=79,
    )
    assert error_status is False

    if ENABLE_TENSOR_DATA_REPRESENTATION:
        assert set(vlm.image_metadata) == set(model.image_metadata)
        assert [set(row) for row in vlm.bboxes_metadata] == [
            set(model.bboxes_metadata[0])
        ]
    else:
        assert set(vlm.data) == set(model.data) == PARSED_COLUMNS | LINEAGE
        assert set(vlm.metadata) == set(model.metadata) == PARSED_HEADER | LINEAGE
        # Two producers, two ids: Stitch and Consensus merge them directly.
        stitched, _ = _merge_directly(model, vlm)
        assert len(stitched) == 3
    # A VLM answer has no inference id: it gets a fresh one.
    assert _is_fresh_id(_row_values(vlm, "inference_id")[0])
    for first, second in ((model, vlm), (vlm, model)):
        combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]
        rows = serialise_native_obb(combined)["predictions"]
        assert sorted(row["class"] for row in rows) == ["plane", "plane", "stone"]


@pytest.mark.parametrize("tensor", [False, True])
def test_type_and_inference_id_survive_filter_crop_and_perspective_correction(
    tensor: bool,
) -> None:
    image = _workflow_image()
    source = _model_prediction()
    correction = perspective_correction_v1
    if tensor:
        source = native_obb_to_tensor(source)
        selected = take_detections_by_indices(source, [1])
        cropped = dynamic_crop_v1_tensor.crop_image(image, source, 0, "black")
        correction = perspective_correction_v1_tensor
    else:
        selected = source[[1]]
        cropped = dynamic_crop_v1.crop_image(
            image, source, mask_opacity=0, background_color="black"
        )
    warped = correction.PerspectiveCorrectionBlockV1().run(
        images=[image],
        predictions=[source],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=101,
        transformed_rect_height=79,
        extend_perspective_polygon_by_detections_anchor="CENTER",
        warp_image=False,
    )[0]["corrected_coordinates"]

    results = [selected, warped] + [crop["predictions"] for crop in cropped]
    assert [len(result) for result in results] == [1, 2, 1, 1]
    for result in results:
        as_numpy = _native_obb_to_sv(result)
        assert _row_values(as_numpy, "prediction_type") == [ORIENTED] * len(result)
        assert _row_values(as_numpy, "inference_id") == ["inference-1"] * len(result)
        if tensor:
            assert result.image_metadata["prediction_type"] == ORIENTED
    if tensor:
        # Perspective Correction rebuilds the header without an inference id,
        # as it does for ordinary detections; the other blocks keep it.
        assert "inference_id" not in warped.image_metadata
        for result in results[:1] + results[2:]:
            assert result.image_metadata["inference_id"] == "inference-1"


class _DictCache:
    def __init__(self) -> None:
        self._values = {}

    def get(self, key: str) -> Any:
        return self._values.get(key)

    def set(self, key: str, value: Any, expire: Optional[float] = None) -> None:
        self._values[key] = value


@pytest.mark.parametrize("tensor", [False, True])
def test_custom_metadata_receives_the_inference_id_of_an_oriented_prediction(
    tensor: bool,
) -> None:
    predictions = _model_prediction(inference_id="inference-1")
    if tensor:
        predictions = native_obb_to_tensor(predictions)
    platform_client = MagicMock()
    platform_client.get_roboflow_workspace.return_value = "workspace"
    module = custom_metadata_v1_tensor if tensor else custom_metadata_v1
    block = module.RoboflowCustomMetadataBlockV1(
        cache=_DictCache(),
        api_key="key",
        background_tasks=None,
        thread_pool_executor=None,
        platform_client=platform_client,
    )

    result = block.run(
        fire_and_forget=False,
        field_name="location",
        field_value="toronto",
        predictions=predictions,
    )

    # On main this block answers "no inference_ids were received" here.
    assert result == {
        "error_status": False,
        "message": "Custom metadata upload was successful",
    }
    platform_client.add_custom_metadata.assert_called_once_with(
        api_key="key",
        workspace_id="workspace",
        inference_ids=["inference-1"],
        field_name="location",
        field_value="toronto",
    )


@pytest.mark.parametrize("tensor", [False, True])
def test_model_monitoring_receives_model_type_and_inference_id(tensor: bool) -> None:
    predictions = _model_prediction(inference_id="inference-1")
    if tensor:
        predictions = native_obb_to_tensor(predictions)
    platform_client = MagicMock()
    platform_client.get_roboflow_workspace.return_value = "workspace"
    platform_client.get_system_info.return_value = {}
    module = model_monitoring_v1_tensor if tensor else model_monitoring_v1
    block = module.ModelMonitoringInferenceAggregatorBlockV1(
        cache=_DictCache(),
        api_key="key",
        background_tasks=None,
        thread_pool_executor=None,
        platform_client=platform_client,
    )

    result = block.run(
        fire_and_forget=False,
        frequency=0,
        predictions=predictions,
        unique_aggregator_key="oriented-model-monitoring",
        model_id="workspace/project/1",
    )

    assert result == {"error_status": False, "message": "Data sent successfully"}
    [call] = platform_client.send_inference_results_to_model_monitoring.call_args_list
    reported = sorted(
        call.args[2]["inference_results"], key=lambda row: row["class_name"]
    )
    # On main both fields are empty strings for an oriented prediction.
    assert reported == [
        {
            "class_name": "plane",
            "confidence": pytest.approx(0.9),
            "inference_id": "inference-1",
            "model_type": ORIENTED,
            "model_id": "workspace/project/1",
        },
        {
            "class_name": "stone",
            "confidence": pytest.approx(0.8),
            "inference_id": "inference-1",
            "model_type": ORIENTED,
            "model_id": "workspace/project/1",
        },
    ]


def _two_model_runs_combined(tensor: bool) -> Union[sv.Detections, Detections]:
    """Join two oriented model runs with Detections Combine v1.

    Row 0 (plane, 0.9) comes from ``inference-1`` and row 1 (stone, 0.8) from
    ``inference-2``. The tensor header states ``inference-1``, the id of row 0.
    """
    first = _model_prediction(rows=slice(0, 1), inference_id="inference-1")
    second = _model_prediction(rows=slice(1, 2), inference_id="inference-2")
    module = detections_combine_v1
    if tensor:
        module = detections_combine_v1_tensor
        first, second = native_obb_to_tensor(first), native_obb_to_tensor(second)
    return module.DetectionsCombineBlockV1().run(first, second)["predictions"]


def _keep_rows(
    carrier: Union[sv.Detections, Detections], rows: List[int]
) -> Union[sv.Detections, Detections]:
    """Keep the given rows, as Detections Filter does."""
    if isinstance(carrier, sv.Detections):
        return carrier[rows]
    return take_detections_by_indices(carrier, rows)


def _sink_platform_client() -> MagicMock:
    platform_client = MagicMock()
    platform_client.get_roboflow_workspace.return_value = "workspace"
    platform_client.get_system_info.return_value = {}
    return platform_client


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "kept_rows, expected_ids",
    [
        ([0, 1], ["inference-1", "inference-2"]),
        ([0], ["inference-1"]),
        ([1], ["inference-2"]),
        ([], None),
    ],
)
def test_custom_metadata_tags_the_inference_of_every_kept_oriented_row(
    tensor: bool, kept_rows: List[int], expected_ids: Optional[List[str]]
) -> None:
    # Finding R01: the tensor block read the header id, which is the id of the
    # first row before the filter. It tagged a model run whose detection the
    # filter had removed, also when no row was left.
    predictions = _keep_rows(_two_model_runs_combined(tensor), kept_rows)
    platform_client = _sink_platform_client()
    module = custom_metadata_v1_tensor if tensor else custom_metadata_v1
    block = module.RoboflowCustomMetadataBlockV1(
        cache=_DictCache(),
        api_key="key",
        background_tasks=None,
        thread_pool_executor=None,
        platform_client=platform_client,
    )

    result = block.run(
        fire_and_forget=False,
        field_name="location",
        field_value="toronto",
        predictions=predictions,
    )

    if expected_ids is None:
        assert result["error_status"] is True
        assert "no inference_ids were received" in result["message"]
        platform_client.add_custom_metadata.assert_not_called()
        return
    assert result == {
        "error_status": False,
        "message": "Custom metadata upload was successful",
    }
    [call] = platform_client.add_custom_metadata.call_args_list
    assert sorted(call.kwargs.pop("inference_ids")) == expected_ids
    assert call.kwargs == {
        "api_key": "key",
        "workspace_id": "workspace",
        "field_name": "location",
        "field_value": "toronto",
    }


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "kept_rows, expected",
    [
        ([0, 1], [("plane", 0.9, "inference-1"), ("stone", 0.8, "inference-2")]),
        ([0], [("plane", 0.9, "inference-1")]),
        ([1], [("stone", 0.8, "inference-2")]),
        ([], []),
    ],
)
def test_model_monitoring_reports_the_inference_of_every_kept_oriented_row(
    tensor: bool, kept_rows: List[int], expected: List[Tuple[str, float, str]]
) -> None:
    # Finding R01: the tensor block paired every row with the header id.
    predictions = _keep_rows(_two_model_runs_combined(tensor), kept_rows)
    platform_client = _sink_platform_client()
    module = model_monitoring_v1_tensor if tensor else model_monitoring_v1
    block = module.ModelMonitoringInferenceAggregatorBlockV1(
        cache=_DictCache(),
        api_key="key",
        background_tasks=None,
        thread_pool_executor=None,
        platform_client=platform_client,
    )

    result = block.run(
        fire_and_forget=False,
        frequency=0,
        predictions=predictions,
        unique_aggregator_key="oriented-model-monitoring",
        model_id="workspace/project/1",
    )

    assert result == {"error_status": False, "message": "Data sent successfully"}
    [call] = platform_client.send_inference_results_to_model_monitoring.call_args_list
    reported = sorted(
        call.args[2]["inference_results"], key=lambda row: row["class_name"]
    )
    assert reported == [
        {
            "class_name": class_name,
            "confidence": pytest.approx(confidence),
            "inference_id": inference_id,
            "model_type": ORIENTED,
            "model_id": "workspace/project/1",
        }
        for class_name, confidence, inference_id in expected
    ]


class _TwoModelRuns:
    """Stands in for the model manager: one plane per run, at 0.7 and at 0.95.

    Model ``forklifts/1`` answers with inference id ``run-forklifts/1`` and
    confidence 0.7, model ``forklifts/2`` with ``run-forklifts/2`` and 0.95.
    """

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(self, **kwargs: Any) -> List[Dict[str, Any]]:
        model_id = kwargs["model_id"]
        payload = response()
        payload["inference_id"] = f"run-{model_id}"
        payload["predictions"] = payload["predictions"][:1]
        payload["predictions"][0]["detection_id"] = f"plane-{model_id}"
        payload["predictions"][0]["confidence"] = (
            0.95 if model_id == "forklifts/2" else 0.7
        )
        return [payload]


_MONITORING_KEY = "two-model-runs"
_MONITORING_LAST_REPORT = (
    "workflows:steps_cache:roboflow_core/model_monitoring_inference_aggregator@v1:"
    f"{_MONITORING_KEY}:last_report_time"
)


def _run_two_models_filter_and_sinks(
    minimal_confidence: float,
) -> Tuple[Dict[str, Any], MagicMock]:
    """Run `two models -> Combine v1 -> Filter v1 -> both sinks` in the engine.

    Returns the two step outputs and the platform client that took the calls.
    """
    detect = {
        "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
        "name": "first",
        "images": "$inputs.image",
        "model_id": "forklifts/1",
    }
    steps = [
        detect,
        {**detect, "name": "second", "model_id": "forklifts/2"},
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combine",
            "prediction_one": "$steps.first.predictions",
            "prediction_two": "$steps.second.predictions",
        },
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": "filter",
            "predictions": "$steps.combine.predictions",
            "operations": [
                {
                    "type": "DetectionsFilter",
                    "filter_operation": {
                        "type": "StatementGroup",
                        "statements": [
                            {
                                "type": "BinaryStatement",
                                "left_operand": {
                                    "type": "DynamicOperand",
                                    "operations": [
                                        {
                                            "type": "ExtractDetectionProperty",
                                            "property_name": "confidence",
                                        }
                                    ],
                                },
                                "comparator": {"type": "(Number) >="},
                                "right_operand": {
                                    "type": "StaticOperand",
                                    "value": minimal_confidence,
                                },
                            }
                        ],
                    },
                }
            ],
        },
        {
            "type": "roboflow_core/first_non_empty_or_default@v1",
            "name": "model_id",
            "data": ["$inputs.model_id"],
            "default": "forklifts/1",
        },
        {
            "type": "roboflow_core/roboflow_custom_metadata@v1",
            "name": "metadata",
            "predictions": "$steps.filter.predictions",
            "field_name": "location",
            "field_value": "dock-3",
            "fire_and_forget": False,
        },
        {
            "type": "roboflow_core/model_monitoring_inference_aggregator@v1",
            "name": "monitoring",
            "predictions": "$steps.filter.predictions",
            "model_id": "$steps.model_id.output",
            "frequency": 1,
            "unique_aggregator_key": _MONITORING_KEY,
            "fire_and_forget": False,
        },
    ]
    platform_client = _sink_platform_client()
    cache = InMemoryWorkflowsCache()
    # The last report is a minute old, so this run reports.
    cache.set(
        _MONITORING_LAST_REPORT, (datetime.now() - timedelta(seconds=60)).isoformat()
    )
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {"type": "WorkflowParameter", "name": "model_id"},
            ],
            "steps": steps,
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "metadata",
                    "selector": "$steps.metadata.*",
                },
                {
                    "type": "JsonField",
                    "name": "monitoring",
                    "selector": "$steps.monitoring.*",
                },
            ],
        },
        init_parameters={
            "workflows_core.model_manager": _TwoModelRuns(),
            "workflows_core.api_key": "key",
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.platform_client": platform_client,
            "workflows_core.cache": cache,
        },
    )
    try:
        [result] = engine.run(
            runtime_parameters={
                "image": np.zeros((79, 101, 3), dtype=np.uint8),
                "model_id": "forklifts/1",
            },
            serialize_results=True,
        )
    finally:
        engine.close()
    return result, platform_client


@pytest.mark.parametrize(
    "minimal_confidence, tagged_runs, reported",
    [
        (0.1, ["run-forklifts/1", "run-forklifts/2"], [(0.95, "run-forklifts/2")]),
        (0.9, ["run-forklifts/2"], [(0.95, "run-forklifts/2")]),
        (0.99, None, []),
    ],
)
def test_workflow_sinks_follow_the_oriented_rows_that_pass_the_filter(
    minimal_confidence: float,
    tagged_runs: Optional[List[str]],
    reported: List[Tuple[float, str]],
) -> None:
    # Finding R01, in the representation the environment selects. Both
    # representations must send the same calls.
    result, platform_client = _run_two_models_filter_and_sinks(minimal_confidence)

    if tagged_runs is None:
        assert result["metadata"]["error_status"] is True
        platform_client.add_custom_metadata.assert_not_called()
    else:
        assert result["metadata"] == {
            "error_status": False,
            "message": "Custom metadata upload was successful",
        }
        [call] = platform_client.add_custom_metadata.call_args_list
        assert sorted(call.kwargs["inference_ids"]) == tagged_runs
    assert result["monitoring"] == {
        "error_status": False,
        "message": "Data sent successfully",
    }
    [call] = platform_client.send_inference_results_to_model_monitoring.call_args_list
    assert call.args[2]["inference_results"] == [
        {
            "class_name": "plane",
            "confidence": pytest.approx(confidence),
            "inference_id": inference_id,
            "model_type": ORIENTED,
            "model_id": "forklifts/1",
        }
        for confidence, inference_id in reported
    ]


@pytest.mark.parametrize(
    "comparator, compared_with, kept",
    [
        ("==", ORIENTED, 2),
        ("!=", ORIENTED, 0),
        ("==", "object-detection", 0),
    ],
)
def test_detections_filter_reads_the_prediction_type_of_an_oriented_prediction(
    comparator: str, compared_with: str, kept: int
) -> None:
    # A known effect of decision D3b (2026-12-30), named in the CHANGELOG: the
    # query language reads the `prediction_type` an oriented prediction now
    # states. Before, the property had no value for an oriented prediction, so
    # `== "oriented-object-detection"` kept no row and `!=` kept every row.
    # The block follows the data representation of the test run: it reads the
    # row column in NumPy mode and the header in tensor mode.

    predictions = _model_prediction()
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        predictions = native_obb_to_tensor(predictions)
    before = serialise_native_obb(predictions)
    manifest = detections_filter_v1.BlockManifest.model_validate(
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": "filter",
            "predictions": "$steps.model.predictions",
            "operations": [
                {
                    "type": "DetectionsFilter",
                    "filter_operation": {
                        "type": "StatementGroup",
                        "statements": [
                            {
                                "type": "BinaryStatement",
                                "left_operand": {
                                    "type": "DynamicOperand",
                                    "operations": [
                                        {
                                            "type": "ExtractDetectionProperty",
                                            "property_name": "prediction_type",
                                        }
                                    ],
                                },
                                "comparator": {"type": comparator},
                                "right_operand": {
                                    "type": "StaticOperand",
                                    "value": compared_with,
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )

    [result] = detections_filter_v1.DetectionsFilterBlockV1().run(
        predictions=[predictions],
        operations=manifest.operations,
        operations_parameters={},
    )

    assert len(result["predictions"]) == kept
    assert len(serialise_native_obb(result["predictions"])["predictions"]) == kept
    assert serialise_native_obb(predictions) == before


# --------------------------------------------------------------------------
# Optional row values that blocks add: tracker id, time in zone, area, ...
# --------------------------------------------------------------------------

# One value per row of `response()`, in the order the serializer writes them.
OPTIONAL_VALUES = {
    "tracker_id": [7, 9],
    "path_deviation": [12.5, 3.25],
    "time_in_zone": [1.5, 0.0],
    "data": ["code-a", "code-b"],
    "velocity": [[1.0, -2.0], [0.5, 0.25]],
    "speed": [2.25, 0.5],
    "smoothed_velocity": [[0.5, -1.0], [0.25, 0.125]],
    "smoothed_speed": [1.125, 0.25],
    "area_px": [4800.0, 1800.0],
    "area_converted": [48.0, 18.0],
    # `None` is a value here: no target was found for the second row.
    "nearest_target_distance": [33.5, None],
}
ALWAYS_WRITTEN = ["class", "class_id", "confidence", "heading", "detection_id"]
QUADRILATERALS = [
    [[10.0, 10.0], [60.0, 14.0], [58.0, 40.0], [12.0, 36.0]],
    [[70.5, 20.0], [90.0, 22.0], [88.0, 44.0], [71.0, 40.0]],
]


def _payload_with_optional_values(
    geometry: str = "rectangle", only_rows: Tuple[int, ...] = (0, 1)
) -> Dict[str, Any]:
    """Build a Workflow response whose rows hold every optional value."""
    payload = response()
    for index, row in enumerate(payload["predictions"]):
        if geometry == "quadrilateral":
            del row["obb"]
            row.update(geometry_type="quadrilateral", corners=QUADRILATERALS[index])
        if index in only_rows:
            row.update({key: values[index] for key, values in OPTIONAL_VALUES.items()})
    return payload


def _carrier_from(
    payload: Dict[str, Any], tensor: bool
) -> Union[sv.Detections, Detections]:
    carrier = native_obb_from_inference(payload)
    return native_obb_to_tensor(carrier) if tensor else carrier


def _optional_part(row: Dict[str, Any]) -> Dict[str, Any]:
    return {key: row[key] for key in OPTIONAL_VALUES if key in row}


def _assert_same_payload(first: Dict[str, Any], second: Dict[str, Any]) -> None:
    """Equal JSON. A native tuple is recomputed from corners, so it gets a tolerance."""

    def without_tuples(payload: Dict[str, Any]) -> str:
        rows = [
            {key: value for key, value in row.items() if key != "obb"}
            for row in payload["predictions"]
        ]
        return json.dumps({**payload, "predictions": rows})

    assert without_tuples(first) == without_tuples(second)
    for left, right in zip(first["predictions"], second["predictions"]):
        assert list(left) == list(right)
        if "obb" in left:
            assert left["obb"] == pytest.approx(right["obb"], abs=1e-9)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("geometry", ["rectangle", "quadrilateral"])
def test_optional_row_values_survive_the_wire_round_trip(
    tensor: bool, geometry: str
) -> None:
    payload = _payload_with_optional_values(geometry)
    first = serialise_native_obb(_carrier_from(payload, tensor))

    shape = ["obb"] if geometry == "rectangle" else ["geometry_type", "corners"]
    for index, row in enumerate(first["predictions"]):
        # The fields that were always written come first, in their old order.
        assert list(row) == ALWAYS_WRITTEN + shape + list(OPTIONAL_VALUES)
        assert _optional_part(row) == _optional_part(payload["predictions"][index])
        for key, value in _optional_part(row).items():
            assert type(value) in (int, float, str, list, type(None)), key
        assert "prediction_type" not in row and "inference_id" not in row
    parsed = OrientedWorkflowInferenceResponse.model_validate(first)
    row_model = (
        OrientedWorkflowRectanglePrediction
        if geometry == "rectangle"
        else OrientedQuadrilateralPrediction
    )
    for index, row in enumerate(parsed.predictions):
        assert type(row) is row_model
        dumped = row.model_dump(by_alias=True)
        assert {key: dumped[key] for key in OPTIONAL_VALUES} == _optional_part(
            payload["predictions"][index]
        )
    second = serialise_native_obb(_carrier_from(first, tensor))
    _assert_same_payload(first, second)
    if geometry == "quadrilateral":
        assert json.dumps(first) == json.dumps(second)


@pytest.mark.parametrize("geometry", ["rectangle", "quadrilateral"])
def test_optional_row_values_survive_a_workflow_input(geometry: str) -> None:
    """Workflow output sent as a Workflow input, in the configured representation."""

    payload = _payload_with_optional_values(geometry)

    first = serialise_native_obb(deserialize_native_obb("upload", payload))
    second = serialise_native_obb(deserialize_native_obb("upload", first))

    for row, source in zip(first["predictions"], payload["predictions"]):
        assert _optional_part(row) == _optional_part(source)
    _assert_same_payload(first, second)


@pytest.mark.parametrize("tensor", [False, True])
def test_carrier_without_optional_values_serializes_as_before(tensor: bool) -> None:
    """The whole payload, pinned: no optional key, no null, the old key order."""
    payload = response()
    payload["predictions"][0]["parent_id"] = "crop-1"
    payload["predictions"][1]["parent_id"] = "crop-1"

    serialized = serialise_native_obb(_carrier_from(payload, tensor))

    assert serialized == {
        "predictions": [
            {
                "class": "plane",
                "class_id": 7,
                "confidence": 0.9,
                "heading": True,
                "detection_id": "plane0",
                "obb": pytest.approx([40.25, 30.75, 12.5, 25.75, -2.9]),
                "parent_id": "crop-1",
            },
            {
                "class": "stone",
                "class_id": 9,
                "confidence": 0.8,
                "heading": False,
                "detection_id": "stone1",
                "obb": pytest.approx([70.0, 50.0, 10.0, 10.0, math.pi / 2]),
                "parent_id": "crop-1",
            },
        ],
        "image": {"height": 79, "width": 101},
        "task_type": "oriented-object-detection",
        "class_heading": {"plane": True, "stone": False},
    }
    assert list(serialized) == ["predictions", "image", "task_type", "class_heading"]
    assert [list(row) for row in serialized["predictions"]] == [
        ALWAYS_WRITTEN + ["obb", "parent_id"]
    ] * 2


def _upright_rows_with_optional_values(
    tensor: bool, tracker_ids: List[Optional[int]]
) -> List[Dict[str, Any]]:
    """Serialize ordinary detections that hold the same optional values."""

    values = {
        key: value for key, value in OPTIONAL_VALUES.items() if key != "tracker_id"
    }
    if not tensor:
        detections = sv.Detections(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 20.0]]),
            class_id=np.array([7, 9]),
            confidence=np.array([0.9, 0.8]),
            tracker_id=np.array(tracker_ids, dtype=object),
            data={
                "class_name": np.array(["plane", "stone"]),
                "detection_id": np.array(["plane0", "stone1"]),
                **{key: np.array(value) for key, value in values.items()},
            },
        )
        return serializers.serialise_sv_detections(detections)["predictions"]

    detections = Detections(
        xyxy=torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 20.0]]),
        class_id=torch.tensor([7, 9]),
        confidence=torch.tensor([0.9, 0.8]),
        image_metadata={"class_names": {7: "plane", 9: "stone"}},
        bboxes_metadata=[
            {
                "detection_id": detection_id,
                "tracker_id": tracker_ids[index],
                **{key: value[index] for key, value in values.items()},
            }
            for index, detection_id in enumerate(["plane0", "stone1"])
        ],
    )
    return serializers_tensor.serialise_sv_detections(detections)["predictions"]


@pytest.mark.parametrize("tensor", [False, True])
def test_optional_row_values_use_the_keys_and_values_of_ordinary_detections(
    tensor: bool,
) -> None:
    ordinary = _upright_rows_with_optional_values(tensor, tracker_ids=[7, 9])

    carrier = _carrier_from(_payload_with_optional_values(), tensor)
    oriented = serialise_native_obb(carrier)["predictions"]

    for row, twin in zip(oriented, ordinary):
        assert json.dumps(_optional_part(row)) == json.dumps(_optional_part(twin))
        # Neither serializer writes these two per row.
        for key in ("prediction_type", "inference_id"):
            assert key not in row and key not in twin
    # The only keys of the ordinary row that the oriented row lacks: its box.
    assert set(ordinary[0]) - set(oriented[0]) == {"x", "y", "width", "height"}


@pytest.mark.parametrize("tensor", [False, True])
def test_tracker_id_of_some_rows_is_written_as_for_ordinary_detections(
    tensor: bool,
) -> None:
    """One tracked row and one untracked row in the same carrier."""

    carrier = _carrier_from(response(), tensor)
    if tensor:
        # What tensor Detections Combine returns for a tracked and an
        # untracked input: the rows have different keys.
        tracked = dict(carrier.bboxes_metadata[0], tracker_id=7, time_in_zone=1.5)
        carrier = replace(
            carrier, bboxes_metadata=[tracked, carrier.bboxes_metadata[1]]
        )
    else:
        carrier.tracker_id = np.array([7, None], dtype=object)
    ordinary = _upright_rows_with_optional_values(tensor, tracker_ids=[7, None])
    assert "tracker_id" in ordinary[0] and "tracker_id" not in ordinary[1]

    serialized = serialise_native_obb(carrier)

    first, second = serialized["predictions"]
    assert first["tracker_id"] == 7 and type(first["tracker_id"]) is int
    assert list(second) == ALWAYS_WRITTEN + ["obb"]
    assert ("time_in_zone" in first) is tensor
    # The reader keeps tracker ids only when every row states one, as the
    # reader of ordinary detections does. Nothing else is lost.
    again = serialise_native_obb(_carrier_from(serialized, tensor))
    del first["tracker_id"]
    _assert_same_payload(serialized, again)


@pytest.mark.parametrize("tensor", [False, True])
def test_no_target_distance_is_written_as_null_as_for_ordinary_detections(
    tensor: bool,
) -> None:
    ordinary = _upright_rows_with_optional_values(tensor, tracker_ids=[7, 9])
    assert ordinary[1]["nearest_target_distance"] is None

    carrier = _carrier_from(_payload_with_optional_values(), tensor)
    rows = serialise_native_obb(carrier)["predictions"]

    assert rows[0]["nearest_target_distance"] == 33.5
    assert "nearest_target_distance" in rows[1]
    assert rows[1]["nearest_target_distance"] is None


def test_workflow_input_with_optional_values_in_some_rows() -> None:
    """A row without a value gets none; the other rows keep theirs."""

    payload = _payload_with_optional_values(only_rows=(1,))
    # These three are stated in every row or in none (see the tests below).
    for key in ("nearest_target_distance", "velocity", "smoothed_velocity"):
        del payload["predictions"][1][key]

    serialized = serialise_native_obb(deserialize_native_obb("upload", payload))

    first, second = serialized["predictions"]
    assert _optional_part(first) == {}
    # The tracker id is stated in one row only, so it is not read.
    expected = _optional_part(payload["predictions"][1])
    assert expected.pop("tracker_id") == 9
    assert _optional_part(second) == expected


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("without_value", ["no key", None])
def test_workflow_input_with_a_tracker_id_in_some_rows_has_no_tracker_ids(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, without_value: Optional[str]
) -> None:
    """Tracker ids are stated for every row or for none; a partial statement is dropped."""

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    some_rows = response()
    some_rows["predictions"][0].update(tracker_id=7, time_in_zone=1.5)
    if without_value is None:
        some_rows["predictions"][1]["tracker_id"] = None

    # Nothing is raised, and no row gets `None` as its tracker id.
    assert native_obb_from_inference(some_rows).tracker_id is None
    carrier = deserialize_native_obb("upload", some_rows)

    if tensor:
        assert all("tracker_id" not in entry for entry in carrier.bboxes_metadata)
    else:
        assert carrier.tracker_id is None
    rows = serialise_native_obb(carrier)["predictions"]
    assert all("tracker_id" not in row for row in rows)
    # The other values of the rows are kept.
    assert [row.get("time_in_zone", "no key") for row in rows] == [1.5, "no key"]

    every_row = response()
    for row, tracker_id in zip(every_row["predictions"], (7, 9)):
        row["tracker_id"] = tracker_id
    parsed = native_obb_from_inference(every_row)
    assert parsed.tracker_id.tolist() == [7, 9]
    assert parsed.tracker_id.dtype.kind == "i"
    rows = serialise_native_obb(deserialize_native_obb("upload", every_row))
    assert [row["tracker_id"] for row in rows["predictions"]] == [7, 9]
    assert native_obb_from_inference(response()).tracker_id is None


def test_workflow_input_states_nearest_target_distance_in_every_row_or_in_none() -> (
    None
):
    """null means "no target", so a row without the key cannot be read back."""

    def distances(payload: Dict[str, Any]) -> List[Any]:
        serialized = serialise_native_obb(deserialize_native_obb("upload", payload))
        return [
            row.get("nearest_target_distance", "no key")
            for row in serialized["predictions"]
        ]

    # What tensor Detections Combine writes after Nearest Neighbor Detection
    # Match for one of its two inputs: number, no key, null.
    some_rows = response()
    some_rows["predictions"].append(
        dict(some_rows["predictions"][0], detection_id="plane2")
    )
    some_rows["predictions"][0]["nearest_target_distance"] = 10.0
    some_rows["predictions"][2]["nearest_target_distance"] = None
    with pytest.raises(ValueError, match="nearest_target_distance"):
        deserialize_native_obb("upload", some_rows)

    every_row = response()
    every_row["predictions"][0]["nearest_target_distance"] = 10.0
    every_row["predictions"][1]["nearest_target_distance"] = None
    assert distances(every_row) == [10.0, None]
    assert distances(response()) == ["no key", "no key"]


@pytest.mark.parametrize("key", ["velocity", "smoothed_velocity"])
def test_workflow_input_states_a_vector_value_in_every_row_or_in_none(key: str) -> None:
    """A NumPy column of vectors cannot hold "no value" for one row.

    Property Definition and Detections Filter would read such a row as having
    a value, so the input is refused.
    """

    def vectors(payload: Dict[str, Any]) -> List[Any]:
        serialized = serialise_native_obb(deserialize_native_obb("upload", payload))
        return [row.get(key, "no key") for row in serialized["predictions"]]

    # What tensor Detections Combine writes after Velocity for one of its two
    # inputs: a vector, no key. A null instead of no key is refused as well.
    for without_value in ("no key", None):
        some_rows = response()
        some_rows["predictions"][0][key] = [1.0, -2.0]
        if without_value is None:
            some_rows["predictions"][1][key] = None
        with pytest.raises(ValueError, match=f"{key} must be provided for every row"):
            deserialize_native_obb("upload", some_rows)

    every_row = response()
    every_row["predictions"][0][key] = [1.0, -2.0]
    every_row["predictions"][1][key] = [3.0, 4.5]
    assert vectors(every_row) == [[1.0, -2.0], [3.0, 4.5]]
    assert vectors(response()) == ["no key", "no key"]


@pytest.mark.parametrize("key", ["velocity", "smoothed_velocity"])
@pytest.mark.parametrize("order", ["some_rows_first", "every_row_first"])
def test_merge_of_a_vector_value_in_some_rows_with_one_in_every_row(
    key: str, order: str
) -> None:
    """`sv.Detections.merge` joins the two columns; before, their shapes differed."""

    some_rows, every_row = response(), response()
    for row, value in zip(some_rows["predictions"], ([1.0, -2.0], [9.0, 9.0])):
        row[key] = value
    for row, value in zip(every_row["predictions"], ([0.5, 0.25], [3.0, 4.5])):
        row[key] = value
        row["detection_id"] += "-second"
    expected = {
        "some_rows_first": [[1.0, -2.0], "no key", [0.5, 0.25], [3.0, 4.5]],
        "every_row_first": [[0.5, 0.25], [3.0, 4.5], [1.0, -2.0], "no key"],
    }[order]
    # A workflow input states the value in every row or in none. A tensor
    # carrier can hold it in some rows (tensor Detections Combine), so the
    # carrier is built from one: the value of the second row is deleted.
    carriers = [
        native_obb_to_tensor(deserialize_native_obb("upload", payload))
        for payload in (some_rows, every_row)
    ]
    del carriers[0].bboxes_metadata[1][key]
    carriers = [native_obb_to_sv(carrier) for carrier in carriers]
    if order == "every_row_first":
        carriers.reverse()

    merged = sv.Detections.merge(carriers)

    for carrier in (merged, native_obb_to_tensor(merged)):
        rows = serialise_native_obb(carrier)["predictions"]
        assert [row.get(key, "no key") for row in rows] == expected
        for row, value in zip(rows, expected):
            assert _optional_part(row) == ({} if value == "no key" else {key: value})
            if value != "no key":
                assert type(row[key]) is list
                assert all(type(cell) is float for cell in row[key])
        json.dumps(rows)


def test_workflow_input_rejects_a_tracker_id_that_is_not_a_number() -> None:
    payload = response()
    for row in payload["predictions"]:
        row["tracker_id"] = "left"

    with pytest.raises(ValueError):
        deserialize_native_obb("upload", payload)


def test_model_response_row_has_none_of_the_optional_fields() -> None:
    """The model response (HTTP and SDK) is not the Workflow row and stays as it was."""

    assert list(OrientedObjectDetectionPrediction.model_fields) == [
        "obb",
        "confidence",
        "class_name",
        "class_id",
        "heading",
        "detection_id",
        "parent_id",
    ]
    for row_model in (
        OrientedWorkflowRectanglePrediction,
        OrientedQuadrilateralPrediction,
    ):
        optional = {
            name: field
            for name, field in row_model.model_fields.items()
            if name in OPTIONAL_VALUES
        }
        assert list(optional) == list(OPTIONAL_VALUES)
        assert all(not field.is_required() for field in optional.values())
    # A row object of the model response is still accepted as a Workflow row.
    model_row = OrientedObjectDetectionPrediction(**response()["predictions"][0])
    parsed = OrientedWorkflowInferenceResponse(
        predictions=[model_row],
        image={"width": 101, "height": 79},
        class_heading={"plane": True},
    )
    assert parsed.predictions[0].obb == model_row.obb
    assert parsed.predictions[0].tracker_id is None


@pytest.mark.parametrize("geometry", ["rectangle", "quadrilateral"])
def test_workflow_schema_rejects_an_optional_value_of_the_wrong_type(
    geometry: str,
) -> None:
    payload = _payload_with_optional_values(geometry)
    payload["predictions"][0]["tracker_id"] = "left"

    with pytest.raises(ValidationError):
        OrientedWorkflowInferenceResponse.model_validate(payload)


def _block_module(path: str) -> Any:
    suffix = "_tensor" if ENABLE_TENSOR_DATA_REPRESENTATION else ""
    return importlib.import_module(f"roboflow_workflows.core_steps.{path}{suffix}")


def _model_output(
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[WorkflowImageData, Union[sv.Detections, Detections]]:
    """Build what the Oriented Object Detection Model block emits."""

    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    carrier = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload or response()), image
    )
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        carrier = native_obb_to_tensor(carrier)
    return image, carrier


def test_mask_area_measurement_output_serializes_its_areas() -> None:
    _, predictions = _model_output()
    before = serialise_native_obb(predictions)
    block = _block_module(
        "classical_cv.mask_area_measurement.v1"
    ).MaskAreaMeasurementBlockV1()

    output = block.run(predictions=predictions, pixels_per_unit=10.0)["predictions"]

    rows = serialise_native_obb(output)["predictions"]
    for row, source in zip(rows, before["predictions"]):
        assert list(row) == list(source) + ["area_px", "area_converted"]
        assert type(row["area_px"]) is float and row["area_px"] > 0
        assert row["area_converted"] == pytest.approx(row["area_px"] / 100.0)
        assert {key: row[key] for key in source} == source


def test_tracker_output_serializes_its_tracker_ids() -> None:
    image, predictions = _model_output()
    before = serialise_native_obb(predictions)
    block = _block_module("trackers.bytetrack.v1").ByteTrackBlockV1()

    for _ in range(3):
        output = block.run(image=image, detections=predictions)["tracked_detections"]

    rows = serialise_native_obb(output)["predictions"]
    assert len(rows) == 2
    for row, source in zip(rows, before["predictions"]):
        assert list(row) == list(source) + ["tracker_id"]
        assert type(row["tracker_id"]) is int
    assert rows[0]["tracker_id"] != rows[1]["tracker_id"]


@pytest.mark.parametrize("tracked", ["both", "neither", "first"])
def test_detections_combine_of_tracked_and_untracked_oriented_detections(
    tracked: str,
) -> None:
    def track(
        carrier: Union[sv.Detections, Detections], tracker_ids: List[int]
    ) -> Union[sv.Detections, Detections]:
        if isinstance(carrier, sv.Detections):
            carrier.tracker_id = np.array(tracker_ids)
            return carrier
        return replace(
            carrier,
            bboxes_metadata=[
                dict(entry, tracker_id=tracker_id)
                for entry, tracker_id in zip(carrier.bboxes_metadata, tracker_ids)
            ],
        )

    second_payload = response()
    for row in second_payload["predictions"]:
        row["detection_id"] += "-second"
    _, first = _model_output()
    _, second = _model_output(second_payload)
    untracked = serialise_native_obb(first)["predictions"] + (
        serialise_native_obb(second)["predictions"]
    )
    if tracked in ("both", "first"):
        first = track(first, [7, 9])
    if tracked == "both":
        second = track(second, [11, 13])
    block = _block_module("transformations.detections_combine.v1")
    block = block.DetectionsCombineBlockV1()

    # Both data representations join a tracked and an untracked input (finding
    # R14). Tracker ids are stated for every row or for none, so the result
    # has none: no row gets `None` as its tracker id.
    output = block.run(prediction_one=first, prediction_two=second)["predictions"]

    rows = serialise_native_obb(output)["predictions"]
    expected = {
        "both": [7, 9, 11, 13],
        "neither": [None] * 4,
        "first": [None] * 4,
    }
    assert [row.get("tracker_id") for row in rows] == expected[tracked]
    if isinstance(output, sv.Detections):
        assert (output.tracker_id is None) is (tracked != "both")
    else:
        assert ["tracker_id" in entry for entry in output.bboxes_metadata] == [
            tracked == "both"
        ] * 4
    assert [
        {key: value for key, value in row.items() if key != "tracker_id"}
        for row in rows
    ] == untracked
    assert ["tracker_id" in row for row in rows] == [
        value is not None for value in expected[tracked]
    ]


def _offset_like_v2(
    carrier: Union[sv.Detections, Detections], *, state_source: bool = True
) -> Union[sv.Detections, Detections]:
    """Build what the oriented path of Detection Offset v2 builds.

    The boxes grow by 20 x 10 px. Every row gets a new detection id and its
    previous detection id in the per-row ``parent_id``, as Detection Offset v1
    and v2 write it. With ``state_source`` the row also states the previous
    detection id under ``source_detection_id``.
    """
    grown = replace_native_corners(carrier, grow_obb(native_corners(carrier), 20, 10))
    if isinstance(grown, sv.Detections):
        previous_ids = carrier["detection_id"].copy()
        grown["parent_id"] = previous_ids
        if state_source:
            grown[SOURCE_DETECTION_ID_KEY] = previous_ids.copy()
        grown["detection_id"] = np.array([f"grown-{value}" for value in previous_ids])
        return grown
    return replace(
        grown,
        bboxes_metadata=[
            {
                **entry,
                "parent_id": entry["detection_id"],
                **(
                    {SOURCE_DETECTION_ID_KEY: entry["detection_id"]}
                    if state_source
                    else {}
                ),
                "detection_id": f"grown-{entry['detection_id']}",
            }
            for entry in grown.bboxes_metadata
        ],
    )


def _parent_ids(payload: Dict[str, Any]) -> List[Optional[str]]:
    return [row.get("parent_id") for row in payload["predictions"]]


def _without(payload: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    return {
        **payload,
        "predictions": [
            {key: value for key, value in row.items() if key not in keys}
            for row in payload["predictions"]
        ],
    }


@pytest.mark.parametrize("tensor", [False, True])
def test_serialized_parent_id_is_the_source_detection_a_block_stated(
    tensor: bool,
) -> None:
    # Finding R08: both rows were written with the image id as parent, so the
    # grown boxes could not be joined back to the boxes they were made from.
    source = _model_prediction()
    if tensor:
        source = native_obb_to_tensor(source)
    grown = _offset_like_v2(source)

    payload = serialise_native_obb(grown)

    assert _parent_ids(serialise_native_obb(source)) == ["image", "image"]
    assert _parent_ids(payload) == ["plane0", "stone1"]
    assert [row["detection_id"] for row in payload["predictions"]] == [
        "grown-plane0",
        "grown-stone1",
    ]
    # The rows change in nothing else, and `parent_id` keeps its place in the
    # row. The response states the parent of the image frame once (R18).
    unlinked = serialise_native_obb(_offset_like_v2(source, state_source=False))
    assert payload.pop("frame_parent_id") == "image"
    assert "frame_parent_id" not in unlinked
    assert _without(payload, "parent_id") == _without(unlinked, "parent_id")
    assert [list(row) for row in payload["predictions"]] == [
        list(row) for row in unlinked["predictions"]
    ]
    # The image frame still has one parent: blocks that compare the parent of
    # their inputs (Detections Consensus) read it from the normalised rows.
    as_numpy = native_obb_to_sv(grown)
    assert as_numpy.metadata["parent_id"] == "image"
    assert _row_values(as_numpy, "parent_id") == ["image", "image"]
    assert _row_values(as_numpy, SOURCE_DETECTION_ID_KEY) == ["plane0", "stone1"]
    assert_native_invariants(grown)


@pytest.mark.parametrize("tensor", [False, True])
def test_per_row_parent_id_without_a_stated_source_is_written_as_before(
    tensor: bool,
) -> None:
    # Detection Offset v1 writes the per-row `parent_id` only. Its Workflow
    # JSON for oriented detections stays what it was: the parent of the frame.
    source = _model_prediction()
    if tensor:
        source = native_obb_to_tensor(source)

    payload = serialise_native_obb(_offset_like_v2(source, state_source=False))

    assert _parent_ids(payload) == ["image", "image"]


@pytest.mark.parametrize("tensor", [False, True])
def test_stated_source_detection_survives_filter_and_root_coordinates(
    tensor: bool,
) -> None:
    # A prediction made on a crop at (6, 5) of the 101 x 79 px image: the
    # output in the coordinates of the input image moves the boxes and keeps
    # the source detection of each row.
    image = _workflow_image()
    crop = WorkflowImageData.create_crop(
        image, "crop-1", image.numpy_image[5:70, 6:90], 6, 5
    )
    payload = {**response(), "image": {"width": 84, "height": 65}}
    source = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), crop
    )
    if tensor:
        source = native_obb_to_tensor(source)
    grown = _keep_rows(_offset_like_v2(source), [1])
    unlinked = _keep_rows(_offset_like_v2(source, state_source=False), [1])
    to_root = (
        native_detections_to_root_coordinates
        if tensor
        else sv_detections_to_root_coordinates
    )

    own, in_root = serialise_native_obb(grown), serialise_native_obb(to_root(grown))

    assert _parent_ids(own) == _parent_ids(in_root) == ["stone1"]
    # Without a stated source the parent is the frame, as before: the crop in
    # its own coordinates, the input image after the conversion. With a stated
    # source the response names that frame in `frame_parent_id`.
    assert _parent_ids(serialise_native_obb(unlinked)) == ["crop-1"]
    assert _parent_ids(serialise_native_obb(to_root(unlinked))) == ["image"]
    assert own["frame_parent_id"] == "crop-1"
    assert in_root.pop("frame_parent_id") == "image"
    assert _without(in_root, "parent_id") == _without(
        serialise_native_obb(to_root(unlinked)), "parent_id"
    )
    assert in_root["predictions"][0]["obb"][:2] == pytest.approx([76.0, 55.0])


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("stated_by", ["first", "second", "both"])
def test_detections_combine_keeps_the_stated_source_detections(
    tensor: bool, stated_by: str
) -> None:
    # Detections Combine checks that both inputs are in one image frame and
    # joins them. Rows that state a source detection keep it; the other rows
    # keep the parent of the frame. Both data representations agree.
    first = _model_prediction(rows=slice(0, 1))
    second = _model_prediction(rows=slice(1, 2))
    module = detections_combine_v1
    if tensor:
        module = detections_combine_v1_tensor
        first, second = native_obb_to_tensor(first), native_obb_to_tensor(second)
    if stated_by in ("first", "both"):
        first = _offset_like_v2(first)
    if stated_by in ("second", "both"):
        second = _offset_like_v2(second)

    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    expected = {
        "first": ["plane0", "image"],
        "second": ["image", "stone1"],
        "both": ["plane0", "stone1"],
    }
    assert _parent_ids(serialise_native_obb(combined)) == expected[stated_by]
    as_numpy = native_obb_to_sv(combined)
    assert _row_values(as_numpy, "parent_id") == ["image", "image"]
    assert_native_invariants(combined)
    # The rows without a source detection hold no value when converted.
    as_tensor = native_obb_to_tensor(combined)
    assert [SOURCE_DETECTION_ID_KEY in row for row in as_tensor.bboxes_metadata] == [
        stated_by in ("first", "both"),
        stated_by in ("second", "both"),
    ]


@pytest.mark.parametrize("tensor", [False, True])
def test_detections_combine_without_a_stated_source_has_the_columns_of_before(
    tensor: bool,
) -> None:
    first = _model_prediction(rows=slice(0, 1))
    second = _model_prediction(rows=slice(1, 2))
    module = detections_combine_v1
    if tensor:
        module = detections_combine_v1_tensor
        first, second = native_obb_to_tensor(first), native_obb_to_tensor(second)

    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    as_numpy = native_obb_to_sv(combined)
    assert set(as_numpy.data) == PARSED_COLUMNS | LINEAGE
    assert set(as_numpy.metadata) == PARSED_HEADER | LINEAGE | (
        {"class_names"} if tensor else set()
    )
    assert _parent_ids(serialise_native_obb(combined)) == ["image", "image"]


@pytest.mark.parametrize("kept_rows", [[0, 1], [1]])
@pytest.mark.parametrize("carrier", ["numpy", "tensor", "json"])
def test_workflow_json_keeps_the_stated_source_detection_in_both_coordinate_systems(
    kept_rows: List[int], carrier: str
) -> None:
    # Finding R08 through the Execution Engine, in the data representation the
    # environment selects. The workflow input is the carrier that Detection
    # Offset v2 builds, or the Workflow JSON of that carrier; Detections Filter
    # passes its rows on.
    source = _model_prediction()
    if carrier == "tensor":
        source = native_obb_to_tensor(source)
    supplied = _offset_like_v2(source)
    if carrier == "json":
        supplied = serialise_native_obb(supplied)
    workflow = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": ["oriented_object_detection_prediction"],
            }
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": "$inputs.predictions",
                "operations": [
                    {
                        "type": "DetectionsFilter",
                        "filter_operation": {
                            "type": "StatementGroup",
                            "statements": [
                                {
                                    "type": "BinaryStatement",
                                    "left_operand": {
                                        "type": "DynamicOperand",
                                        "operations": [
                                            {
                                                "type": "ExtractDetectionProperty",
                                                "property_name": "confidence",
                                            }
                                        ],
                                    },
                                    "comparator": {"type": "(Number) <="},
                                    "right_operand": {
                                        "type": "StaticOperand",
                                        "value": 0.95 if len(kept_rows) == 2 else 0.85,
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": coordinates_system,
                "selector": "$steps.filter.predictions",
                "coordinates_system": coordinates_system,
            }
            for coordinates_system in ("own", "parent")
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        [result] = engine.run(
            runtime_parameters={"predictions": [supplied]},
            serialize_results=True,
        )
    finally:
        engine.close()

    expected = [["plane0", "stone1"][row] for row in kept_rows]
    assert _parent_ids(result["own"]) == expected
    assert _parent_ids(result["parent"]) == expected
    assert result["own"] == result["parent"]


@pytest.mark.parametrize("tensor", [False, True])
def test_stated_source_detections_survive_a_workflow_input(
    monkeypatch: pytest.MonkeyPatch, tensor: bool
) -> None:
    # Workflow JSON that names a different parent per detection is read back
    # with the parent of each detection. Before, every detection got the
    # parent of the first one, which is wrong for the other rows.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = serialise_native_obb(_offset_like_v2(_model_prediction()))
    assert _parent_ids(payload) == ["plane0", "stone1"]

    parsed = native_obb_from_inference(payload)
    carrier = deserialize_native_obb("upload", payload)

    assert _parent_ids(serialise_native_obb(parsed)) == ["plane0", "stone1"]
    again = serialise_native_obb(carrier)
    assert _parent_ids(again) == ["plane0", "stone1"]
    # The boxes come back within float rounding; every other value is equal.
    assert _without(again, "obb") == _without(payload, "obb")
    for row, expected in zip(again["predictions"], payload["predictions"]):
        assert row["obb"] == pytest.approx(expected["obb"], abs=1e-9)
    # The response states the parent of the image frame, so the frame comes
    # back as well (finding R18). Before, it was read from the first row.
    as_numpy = native_obb_to_sv(carrier)
    assert as_numpy.metadata["parent_id"] == "image"
    assert _row_values(as_numpy, "parent_id") == ["image", "image"]
    assert _row_values(as_numpy, SOURCE_DETECTION_ID_KEY) == ["plane0", "stone1"]


@pytest.mark.parametrize("tensor", [False, True])
def test_workflow_input_without_frame_parent_id_is_read_as_before(
    monkeypatch: pytest.MonkeyPatch, tensor: bool
) -> None:
    # A response written before `frame_parent_id` existed, or by hand: the
    # parent of the image frame is the parent the first row names.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = serialise_native_obb(_offset_like_v2(_model_prediction()))
    del payload["frame_parent_id"]

    carrier = deserialize_native_obb("upload", payload)

    as_numpy = native_obb_to_sv(carrier)
    assert as_numpy.metadata["parent_id"] == "plane0"
    assert _row_values(as_numpy, "parent_id") == ["plane0", "plane0"]
    assert _row_values(as_numpy, SOURCE_DETECTION_ID_KEY) == ["plane0", "stone1"]
    assert _parent_ids(serialise_native_obb(carrier)) == ["plane0", "stone1"]


@pytest.mark.parametrize("tensor", [False, True])
def test_workflow_input_with_one_parent_for_every_row_is_read_as_before(
    monkeypatch: pytest.MonkeyPatch, tensor: bool
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = serialise_native_obb(_model_prediction())
    assert _parent_ids(payload) == ["image", "image"]

    carrier = deserialize_native_obb("upload", payload)

    assert serialise_native_obb(carrier) == payload
    as_numpy = native_obb_to_sv(carrier)
    assert as_numpy.metadata["parent_id"] == "image"
    assert SOURCE_DETECTION_ID_KEY not in as_numpy.data


def _json_input_with_row_parents(prefix: str, parents: List[str]) -> Dict[str, Any]:
    """Build Workflow JSON of a model prediction whose rows name ``parents``.

    Every row states the whole image ``image`` as its root parent, so two such
    inputs are predictions of the same image.
    """
    payload = serialise_native_obb(_model_prediction())
    whole_image = {"offset_x": 0, "offset_y": 0, "width": 101, "height": 79}
    return {
        **payload,
        "predictions": [
            {
                **row,
                "detection_id": f"{prefix}-{row['detection_id']}",
                "parent_id": parent,
                "parent_origin": whole_image,
                "root_parent_id": "image",
                "root_parent_origin": whole_image,
            }
            for row, parent in zip(payload["predictions"], parents)
        ],
    }


def _run_two_json_inputs_through_filters(
    last_step: Dict[str, Any],
    *,
    a: Union[Dict[str, Any], sv.Detections, Detections],
    b: Union[Dict[str, Any], sv.Detections, Detections],
) -> Dict[str, Any]:
    """Run inputs ``a`` and ``b`` through a keep-all Detections Filter v1 each.

    ``last_step`` reads ``$steps.filter_a.predictions`` and
    ``$steps.filter_b.predictions``. The result has its predictions in own and
    in parent coordinates, in the data representation the environment selects.
    """
    keep_all = [
        {
            "type": "DetectionsFilter",
            "filter_operation": {
                "type": "StatementGroup",
                "statements": [
                    {
                        "type": "BinaryStatement",
                        "left_operand": {
                            "type": "DynamicOperand",
                            "operations": [
                                {
                                    "type": "ExtractDetectionProperty",
                                    "property_name": "confidence",
                                }
                            ],
                        },
                        "comparator": {"type": "(Number) >="},
                        "right_operand": {"type": "StaticOperand", "value": 0.0},
                    }
                ],
            },
        }
    ]
    workflow = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": name,
                "kind": ["oriented_object_detection_prediction"],
            }
            for name in ("a", "b")
        ],
        "steps": [
            *(
                {
                    "type": "roboflow_core/detections_filter@v1",
                    "name": f"filter_{name}",
                    "predictions": f"$inputs.{name}",
                    "operations": keep_all,
                }
                for name in ("a", "b")
            ),
            {**last_step, "name": "last"},
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": coordinates_system,
                "selector": "$steps.last.predictions",
                "coordinates_system": coordinates_system,
            }
            for coordinates_system in ("own", "parent")
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        [result] = engine.run(
            runtime_parameters={"a": [a], "b": [b]}, serialize_results=True
        )
    finally:
        engine.close()
    return result


def test_consensus_v1_of_two_json_inputs_whose_rows_name_different_parents() -> None:
    # Both inputs are boxes of the same image. Rows that name different parents
    # must not change the image the inputs belong to, so Consensus still
    # matches them.
    result = _run_two_json_inputs_through_filters(
        {
            "type": "roboflow_core/detections_consensus@v1",
            "predictions_batches": [
                "$steps.filter_a.predictions",
                "$steps.filter_b.predictions",
            ],
            "required_votes": 2,
        },
        a=_json_input_with_row_parents("a", ["image", "other"]),
        b=_json_input_with_row_parents("b", ["image", "other"]),
    )

    assert len(result["own"]["predictions"]) == 2
    assert len(result["parent"]["predictions"]) == 2
    assert _parent_ids(result["own"]) == ["image", "image"]
    assert _parent_ids(result["parent"]) == ["image", "image"]


@pytest.mark.parametrize(
    "first, expected",
    [
        ("a", ["image", "other", "image", "image"]),
        ("b", ["image", "image", "image", "other"]),
    ],
)
def test_combine_v1_of_json_inputs_keeps_the_parent_each_row_named(
    first: str, expected: List[str]
) -> None:
    # The rows of input `b` name `image`. They must not get the name of the
    # other input, and both coordinate systems must say the same.
    second = "b" if first == "a" else "a"
    result = _run_two_json_inputs_through_filters(
        {
            "type": "roboflow_core/detections_combine@v1",
            "prediction_one": f"$steps.filter_{first}.predictions",
            "prediction_two": f"$steps.filter_{second}.predictions",
        },
        a=_json_input_with_row_parents("a", ["image", "other"]),
        b=_json_input_with_row_parents("b", ["image", "image"]),
    )

    assert _parent_ids(result["own"]) == expected
    assert _parent_ids(result["parent"]) == expected


# --------------------------------------------------------------------------
# Finding R14: oriented inputs whose optional columns differ still merge
# --------------------------------------------------------------------------
# On main a Workflow input of oriented detections lost the tracker id, the
# optional values and a per-row parent, so two inputs always had the same
# columns. Now the input keeps them, and `sv.Detections.merge` refuses carriers
# whose columns differ. Detections Consensus v1, Detections Combine v1 and
# Detections Stitch v1 (NumPy) therefore align the columns first.

# One value for both rows of an input. The second tuple item tells whether a
# row may lack the value; the others are stated in every row or in none.
ONE_SIDED_VALUES = {
    "tracker_id": (4, False),
    "path_deviation": (0.5, True),
    "time_in_zone": (2.5, True),
    "data": ("code", True),
    "velocity": ([4.0, 5.0], False),
    "speed": (1.5, True),
    "smoothed_velocity": ([2.0, 2.5], False),
    "smoothed_speed": (0.75, True),
    "area_px": (200.0, True),
    "area_converted": (2.0, True),
    "nearest_target_distance": (2.0, False),
}
ROW_MAY_LACK = [key for key, (_, may_lack) in ONE_SIDED_VALUES.items() if may_lack]
EVERY_ROW_OR_NONE = [key for key in ONE_SIDED_VALUES if key not in ROW_MAY_LACK]
STATED_BY = ["a", "b", "both", "none"]
CONSENSUS_V1_STEP = {
    "type": "roboflow_core/detections_consensus@v1",
    "predictions_batches": [
        "$steps.filter_a.predictions",
        "$steps.filter_b.predictions",
    ],
    "required_votes": 2,
}


def _two_json_inputs(
    key: Optional[str] = None,
    stated_by: str = "none",
    parents: Tuple[str, str] = ("image", "image"),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build two Workflow inputs with the same two boxes of the image ``image``.

    The rows of the inputs named in ``stated_by`` hold the optional value
    ``key``. The rows of input ``a`` name the parents ``parents``.
    """
    a = _json_input_with_row_parents("a", list(parents))
    b = _json_input_with_row_parents("b", ["image", "image"])
    for name, payload in (("a", a), ("b", b)):
        if key is not None and stated_by in (name, "both"):
            for row in payload["predictions"]:
                row[key] = ONE_SIDED_VALUES[key][0]
    return a, b


def _two_inputs(
    monkeypatch: pytest.MonkeyPatch, *args: Any, tensor: bool = False, **kwargs: Any
) -> Tuple[Union[sv.Detections, Detections], Union[sv.Detections, Detections]]:
    """Read ``_two_json_inputs`` as a workflow does, in the given representation."""
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    a, b = _two_json_inputs(*args, **kwargs)
    return deserialize_native_obb("a", a), deserialize_native_obb("b", b)


def _values_after_a_merge(
    key: str, stated_by: str, *, every_row_or_none: Optional[bool] = None
) -> List[Any]:
    """Tell the values of ``key`` in the rows of input ``a``, then of input ``b``.

    ``"no key"`` stands for a row without the key. ``every_row_or_none`` tells
    whether the result leaves the value out when one input has none; by default
    it follows the rule of the key.
    """
    value = ONE_SIDED_VALUES[key][0]
    if every_row_or_none is None:
        every_row_or_none = key in EVERY_ROW_OR_NONE
    if stated_by == "both":
        return [value] * 4
    if stated_by == "none" or every_row_or_none:
        return ["no key"] * 4
    return [value if stated_by == name else "no key" for name in "aabb"]


def _entry_values(carrier: Detections, key: str) -> List[Any]:
    """Read ``key`` from the rows of a tensor carrier; ``"no key"`` for a row without it."""
    values = [entry.get(key, "no key") for entry in carrier.bboxes_metadata]
    return [
        value.tolist() if isinstance(value, np.ndarray) else value for value in values
    ]


def _upright(
    detection_id: str, *, tracker_id: Optional[int] = None, **columns: Any
) -> sv.Detections:
    frame = {
        "parent_id": "image",
        "parent_coordinates": [0, 0],
        "parent_dimensions": [79, 101],
        "root_parent_id": "image",
        "root_parent_coordinates": [0, 0],
        "root_parent_dimensions": [79, 101],
        "image_dimensions": [79, 101],
    }
    return sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 30.0]]),
        class_id=np.array([7]),
        confidence=np.array([0.7]),
        tracker_id=None if tracker_id is None else np.array([tracker_id]),
        data={
            "class_name": np.array(["plane"]),
            "detection_id": np.array([detection_id]),
            **{key: np.array([value]) for key, value in {**frame, **columns}.items()},
        },
    )


@pytest.mark.parametrize(
    "case", ["equal columns", "one input", "one empty", "upright", "not a carrier"]
)
def test_alignment_returns_the_given_sequence_when_nothing_has_to_change(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    first, second = _two_inputs(monkeypatch, "area_px", "both")
    carriers = {
        "equal columns": [first, second],
        "one input": [first],
        # `sv.Detections.merge` skips an empty carrier, so its columns are free.
        "one empty": [first, _two_inputs(monkeypatch)[1][:0]],
        # Only oriented detections are aligned.
        "upright": [_upright("u0", tracker_id=3), _upright("u1", area_px=5.0)],
        "not a carrier": [first, None],
    }[case]

    assert align_native_obb_optional_values(carriers) is carriers


@pytest.mark.parametrize("key", ROW_MAY_LACK)
@pytest.mark.parametrize("stated_by", ["a", "b"])
def test_alignment_keeps_a_value_that_a_row_may_lack(
    monkeypatch: pytest.MonkeyPatch, key: str, stated_by: str
) -> None:
    first, second = _two_inputs(monkeypatch, key, stated_by)
    with_value, without = (first, second) if stated_by == "a" else (second, first)
    columns_before = [set(first.data), set(second.data)]

    def column(carrier: sv.Detections) -> Optional[np.ndarray]:
        return carrier.tracker_id if key == "tracker_id" else carrier.data.get(key)

    aligned = align_native_obb_optional_values([first, second])

    aligned_with, aligned_without = (
        aligned if stated_by == "a" else list(reversed(aligned))
    )
    # The carrier that has the value is passed on as it is.
    assert aligned_with is with_value
    assert column(aligned_without).tolist() == [None, None]
    assert column(aligned_without).dtype == object
    assert set(aligned[0].data) == set(aligned[1].data)
    # The other input is not modified, and its arrays are shared, not copied.
    assert [set(first.data), set(second.data)] == columns_before
    assert column(without) is None
    assert aligned_without.data["xyxyxyxy"] is without.data["xyxyxyxy"]
    assert len(sv.Detections.merge(aligned)) == 4


@pytest.mark.parametrize("key", EVERY_ROW_OR_NONE)
@pytest.mark.parametrize("stated_by", ["a", "b"])
def test_alignment_removes_a_value_stated_in_every_row_or_in_none(
    monkeypatch: pytest.MonkeyPatch, key: str, stated_by: str
) -> None:
    first, second = _two_inputs(monkeypatch, key, stated_by)
    with_value, without = (first, second) if stated_by == "a" else (second, first)

    def column(carrier: sv.Detections) -> Optional[np.ndarray]:
        return carrier.tracker_id if key == "tracker_id" else carrier.data.get(key)

    aligned = align_native_obb_optional_values([first, second])

    # No value is made up for the rows of the other input: a tracker id of
    # `None` would be taken for one track by the tracking blocks.
    assert column(aligned[0]) is None and column(aligned[1]) is None
    # The input that has the value is not modified.
    assert column(with_value) is not None
    assert aligned[0 if stated_by == "b" else 1] is without
    merged = sv.Detections.merge(aligned)
    assert len(merged) == 4 and column(merged) is None


def test_alignment_gives_every_carrier_the_mark_of_the_source_detection_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = _two_inputs(monkeypatch, parents=("image", "other"))
    assert SOURCE_DETECTION_ID_KEY in first.data
    assert SOURCE_DETECTION_ID_KEY not in second.data
    assert set(first.metadata) != set(second.metadata)

    aligned = align_native_obb_optional_values([second, first])

    assert aligned[0].data[SOURCE_DETECTION_ID_KEY].tolist() == [None, None]
    assert aligned[1].data[SOURCE_DETECTION_ID_KEY].tolist() == ["image", "other"]
    assert set(aligned[0].metadata) == set(aligned[1].metadata)
    assert set(second.metadata) != set(first.metadata)
    assert len(sv.Detections.merge(aligned)) == 4


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("key", list(ONE_SIDED_VALUES))
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_combine_v1_of_inputs_where_one_states_an_optional_value(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, key: str, stated_by: str
) -> None:
    first, second = _two_inputs(monkeypatch, key, stated_by, tensor=tensor)
    module = detections_combine_v1_tensor if tensor else detections_combine_v1

    combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    payload = serialise_native_obb(combined)
    rows = payload["predictions"]
    # A row keeps the values it has. A value that is stated in every row or in
    # none is left out when one input has none, in both data representations.
    expected = _values_after_a_merge(key, stated_by)
    assert [row.get(key, "no key") for row in rows] == expected
    if tensor:
        assert _entry_values(combined, key) == expected
        # The inputs are not modified.
        for carrier, name in ((first, "a"), (second, "b")):
            assert all(
                (key in entry) is (stated_by in (name, "both"))
                for entry in carrier.bboxes_metadata
            )
    # Nothing else changes in the rows.
    assert [row["detection_id"] for row in rows] == [
        "a-plane0",
        "a-stone1",
        "b-plane0",
        "b-stone1",
    ]
    assert _parent_ids(payload) == ["image"] * 4
    for row in rows:
        assert set(row) - {key} == set(ALWAYS_WRITTEN + ["obb", "parent_id"])
    assert_native_invariants(combined)
    # The result can leave the workflow and come back as an input.
    again = serialise_native_obb(deserialize_native_obb("again", payload))
    _assert_same_payload(payload, again)


@pytest.mark.parametrize("empty", ["first", "second", "both"])
def test_combine_v1_of_an_empty_input_and_one_with_optional_values(
    monkeypatch: pytest.MonkeyPatch, empty: str
) -> None:
    # An input without rows takes part in no merge, so the rows of the other
    # input keep every value, also one that is stated in every row or in none.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    a, b = _two_json_inputs()
    for row in a["predictions"]:
        row.update(tracker_id=4, area_px=200.0, velocity=[4.0, 5.0])
    valued, plain = deserialize_native_obb("a", a), deserialize_native_obb("b", b)
    first, second = {
        "first": (plain[:0], valued),
        "second": (valued, plain[:0]),
        "both": (valued[:0], plain[:0]),
    }[empty]

    combined = detections_combine_v1.DetectionsCombineBlockV1().run(first, second)

    payload = serialise_native_obb(combined["predictions"])
    assert [
        (row.get("tracker_id"), row.get("area_px"), row.get("velocity"))
        for row in payload["predictions"]
    ] == ([] if empty == "both" else [(4, 200.0, [4.0, 5.0])] * 2)
    assert_native_invariants(combined["predictions"])


@pytest.mark.parametrize("key", list(ONE_SIDED_VALUES))
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_consensus_v1_block_of_inputs_where_one_states_an_optional_value(
    monkeypatch: pytest.MonkeyPatch, key: str, stated_by: str
) -> None:
    reference = _consensus(*_two_inputs(monkeypatch))
    first, second = _two_inputs(monkeypatch, key, stated_by)
    columns_before = [set(first.data), set(second.data)]

    agreed = _consensus(first, second)

    # Consensus v1 builds its output rows itself, without optional values.
    assert len(agreed) == 2
    assert agreed.tracker_id is None
    assert set(agreed.data) == set(reference.data)
    np.testing.assert_array_equal(agreed.xyxy, reference.xyxy)
    np.testing.assert_array_equal(agreed.confidence, reference.confidence)
    assert agreed.data["class_name"].tolist() == ["plane", "stone"]
    assert [set(first.data), set(second.data)] == columns_before


@pytest.mark.parametrize("empty", ["first", "second"])
def test_consensus_v1_block_of_an_empty_input_and_one_with_optional_values(
    monkeypatch: pytest.MonkeyPatch, empty: str
) -> None:
    valued, plain = _two_inputs(monkeypatch, "tracker_id", "a")
    sources = (plain[:0], valued) if empty == "first" else (valued, plain[:0])

    # One source cannot reach two votes; nothing is raised, as before.
    assert len(_consensus(*sources)) == 0


@pytest.mark.parametrize("key", ["tracker_id", "area_px", "velocity", None])
@pytest.mark.parametrize("stated_by", ["a", "b"])
def test_stitch_v1_block_of_crops_where_one_states_an_optional_value(
    monkeypatch: pytest.MonkeyPatch, key: Optional[str], stated_by: str
) -> None:
    # `key=None`: the rows of one input name two parents, so only that input
    # states a source detection per row.
    parents = ("image", "image") if key else ("image", "other")
    first, second = _two_inputs(
        monkeypatch, key, "a" if key is None else stated_by, parents
    )
    if key is None and stated_by == "b":
        first, second = second, first

    stitched = _stitch(first, second)

    payload = serialise_native_obb(stitched)
    assert len(payload["predictions"]) == 4
    if key is None:
        named = ["image", "other"] if stated_by == "a" else ["image", "image"]
        assert _parent_ids(payload) == named + (
            ["image", "image"] if stated_by == "a" else ["image", "other"]
        )
    else:
        expected = _values_after_a_merge(key, stated_by)
        assert [row.get(key, "no key") for row in payload["predictions"]] == expected
    assert_native_invariants(stitched)


@pytest.mark.parametrize("empty", ["first", "second"])
def test_stitch_v1_block_of_an_empty_crop_and_one_with_optional_values(
    monkeypatch: pytest.MonkeyPatch, empty: str
) -> None:
    # A crop without rows takes part in no merge: the rows of the other crop
    # keep every value, also one that is stated in every row or in none.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    a, b = _two_json_inputs()
    for row in a["predictions"]:
        row.update(tracker_id=4, area_px=200.0, velocity=[4.0, 5.0])
    valued, plain = deserialize_native_obb("a", a), deserialize_native_obb("b", b)
    crops = (plain[:0], valued) if empty == "first" else (valued, plain[:0])

    stitched = _stitch(*crops)

    rows = serialise_native_obb(stitched)["predictions"]
    assert [
        (row.get("tracker_id"), row.get("area_px"), row.get("velocity")) for row in rows
    ] == [(4, 200.0, [4.0, 5.0])] * 2
    assert_native_invariants(stitched)


def _stitch_tensor(first: Detections, second: Detections) -> Detections:
    """Run the tensor sibling of Detections Stitch v1 on two tensor carriers."""

    return detections_stitch_v1_tensor.DetectionsStitchBlockV1().run(
        reference_image=_workflow_image(),
        predictions=[first, second],
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]


@pytest.mark.parametrize("block", ["combine", "stitch", "consensus"])
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_joined_oriented_carriers_state_tracker_ids_for_every_row_or_for_none(
    monkeypatch: pytest.MonkeyPatch, block: str, stated_by: str
) -> None:
    """NumPy blocks: a tracked and an untracked input join without `None` ids."""

    def combine(first: sv.Detections, second: sv.Detections) -> sv.Detections:
        block = detections_combine_v1.DetectionsCombineBlockV1()
        return block.run(first, second)["predictions"]

    run = {"combine": combine, "stitch": _stitch, "consensus": _consensus}[block]
    first, second = _two_inputs(monkeypatch, "tracker_id", stated_by)
    merged_carriers: List[sv.Detections] = []
    merge = sv.Detections.merge

    def recording_merge(detections_list: List[sv.Detections]) -> sv.Detections:
        merged_carriers.extend(detections_list)
        return merge(detections_list)

    monkeypatch.setattr(sv.Detections, "merge", recording_merge)

    output = run(first, second)

    # Every carrier that reaches `sv.Detections.merge` has a tracker id in
    # every row or no tracker ids at all.
    assert merged_carriers
    for carrier in merged_carriers:
        if carrier.tracker_id is not None:
            assert stated_by == "both"
            assert carrier.tracker_id.dtype.kind == "i"
            assert None not in carrier.tracker_id.tolist()
    if block == "consensus":
        # Consensus v1 builds its output rows itself, without tracker ids.
        assert len(output) == 2 and output.tracker_id is None
    elif stated_by == "both":
        assert output.tracker_id.tolist() == [4] * 4
        assert output.tracker_id.dtype.kind == "i"
    else:
        assert len(output) == 4 and output.tracker_id is None
    # The inputs are not modified.
    assert (first.tracker_id is None) is (stated_by not in ("a", "both"))
    assert (second.tracker_id is None) is (stated_by not in ("b", "both"))


@pytest.mark.parametrize(
    "consumer, error_source",
    [
        ({"type": "roboflow_core/velocity@v1"}, "VelocityBlock"),
        (
            {
                "type": "roboflow_core/time_in_zone@v2",
                "zone": [[0, 0], [101, 0], [101, 79], [0, 79]],
            },
            "TimeInZoneBlockV2",
        ),
    ],
)
@pytest.mark.parametrize("stated_by", ["a", "b"])
def test_combine_v1_of_tracked_and_untracked_inputs_is_untracked_for_tracking_blocks(
    consumer: Dict[str, Any], error_source: str, stated_by: str
) -> None:
    """The chain of the review: the tracking block reports untracked detections.

    Before, with the default NumPy data representation, the untracked rows
    held `None` as their tracker id. Velocity v1 raised a `TypeError` and Time
    in Zone v2 counted them as one object.
    """

    a, b = _two_json_inputs("tracker_id", stated_by)
    steps = [
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": f"filter_{name}",
            "predictions": f"$inputs.{name}",
            "operations": [],
        }
        for name in ("a", "b")
    ]
    steps.append(
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combine",
            "prediction_one": "$steps.filter_a.predictions",
            "prediction_two": "$steps.filter_b.predictions",
        }
    )
    inputs = [
        {"type": "WorkflowImage", "name": "image"},
        *(
            {
                "type": "WorkflowBatchInput",
                "name": name,
                "kind": ["oriented_object_detection_prediction"],
            }
            for name in ("a", "b")
        ),
    ]
    parameters = {
        "image": [np.zeros((79, 101, 3), dtype=np.uint8)],
        "a": [a],
        "b": [b],
    }

    def run(workflow_steps: List[Dict[str, Any]], selector: str) -> Dict[str, Any]:
        engine = ExecutionEngine.init(
            workflow_definition={
                "version": "1.0",
                "inputs": inputs,
                "steps": workflow_steps,
                "outputs": [{"type": "JsonField", "name": "out", "selector": selector}],
            }
        )
        try:
            [result] = engine.run(runtime_parameters=parameters, serialize_results=True)
        finally:
            engine.close()
        return result

    # Detections Combine v1 itself succeeds and states no tracker id.
    combined = run(steps, "$steps.combine.predictions")["out"]["predictions"]
    assert len(combined) == 4
    assert all("tracker_id" not in row for row in combined)

    tracking = {
        **consumer,
        "name": "tracking",
        "image": "$inputs.image",
        "detections": "$steps.combine.predictions",
    }
    with pytest.raises(StepExecutionError) as error:
        run(steps + [tracking], "$steps.tracking.*")
    assert (
        f"tracker_id not initialized, {error_source} requires detections to be "
        "tracked"
    ) in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize("block", ["combine", "stitch"])
@pytest.mark.parametrize("key", list(ONE_SIDED_VALUES))
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_combine_v1_and_stitch_v1_give_the_same_json_in_both_data_representations(
    monkeypatch: pytest.MonkeyPatch, block: str, key: str, stated_by: str
) -> None:
    def combine(
        module: Any,
    ) -> Callable[..., Union[sv.Detections, Detections]]:
        return lambda first, second: module.DetectionsCombineBlockV1().run(
            first, second
        )["predictions"]

    run_numpy, run_tensor = {
        "combine": (
            combine(detections_combine_v1),
            combine(detections_combine_v1_tensor),
        ),
        "stitch": (_stitch, _stitch_tensor),
    }[block]

    from_numpy = serialise_native_obb(
        run_numpy(*_two_inputs(monkeypatch, key, stated_by, tensor=False))
    )
    joined = run_tensor(*_two_inputs(monkeypatch, key, stated_by, tensor=True))
    from_tensor = serialise_native_obb(joined)

    expected = _values_after_a_merge(key, stated_by)
    assert _entry_values(joined, key) == expected
    assert [row.get(key, "no key") for row in from_tensor["predictions"]] == expected
    _assert_same_payload(from_numpy, from_tensor)
    # The JSON is accepted as a Workflow input again, in both representations.
    for tensor in (False, True):
        monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
        again = serialise_native_obb(deserialize_native_obb("again", from_tensor))
        _assert_same_payload(from_tensor, again)


@pytest.mark.parametrize("block", ["combine", "stitch"])
@pytest.mark.parametrize("without_target", ["a", "b"])
def test_no_target_distance_counts_as_stated_when_tensor_rows_are_joined(
    monkeypatch: pytest.MonkeyPatch, block: str, without_target: str
) -> None:
    """`None` of `nearest_target_distance` means "no target": the value is kept."""

    def combine(
        module: Any,
    ) -> Callable[..., Union[sv.Detections, Detections]]:
        return lambda first, second: module.DetectionsCombineBlockV1().run(
            first, second
        )["predictions"]

    run_numpy, run_tensor = {
        "combine": (
            combine(detections_combine_v1),
            combine(detections_combine_v1_tensor),
        ),
        "stitch": (_stitch, _stitch_tensor),
    }[block]

    def inputs(tensor: bool) -> Tuple[Any, Any]:
        monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
        a, b = _two_json_inputs("nearest_target_distance", "both")
        for row in (a if without_target == "a" else b)["predictions"]:
            row["nearest_target_distance"] = None
        return deserialize_native_obb("a", a), deserialize_native_obb("b", b)

    from_numpy = serialise_native_obb(run_numpy(*inputs(tensor=False)))
    from_tensor = serialise_native_obb(run_tensor(*inputs(tensor=True)))

    expected = [None if name == without_target else 2.0 for name in "aabb"]
    for payload in (from_numpy, from_tensor):
        assert [
            row.get("nearest_target_distance", "no key")
            for row in payload["predictions"]
        ] == expected
    _assert_same_payload(from_numpy, from_tensor)
    again = serialise_native_obb(deserialize_native_obb("again", from_tensor))
    _assert_same_payload(from_tensor, again)


def test_values_stated_in_some_tensor_rows_are_removed_from_every_row() -> None:
    rows = [
        {
            "detection_id": "0",
            "tracker_id": 4,
            "velocity": [1.0, 2.0],
            "smoothed_velocity": None,
            "nearest_target_distance": None,
            "speed": 2.0,
            "time_in_zone": 1.5,
        },
        {
            "detection_id": "1",
            "tracker_id": None,
            "smoothed_velocity": [0.5, 1.0],
            "speed": None,
        },
    ]

    drop_native_obb_values_stated_in_some_rows(rows)

    # A key without a value is not a statement, except the "no target" of
    # `nearest_target_distance`. Values that a row may lack are kept.
    assert rows == [
        {"detection_id": "0", "speed": 2.0, "time_in_zone": 1.5},
        {"detection_id": "1", "speed": None},
    ]

    every_row = [
        {"tracker_id": 4, "velocity": [1.0, 2.0], "nearest_target_distance": None},
        {"tracker_id": 5, "velocity": [0.0, 0.0], "nearest_target_distance": 3.5},
    ]
    kept = [dict(row) for row in every_row]
    drop_native_obb_values_stated_in_some_rows(kept)
    assert kept == every_row
    no_rows: List[dict] = []
    drop_native_obb_values_stated_in_some_rows(no_rows)
    assert no_rows == []


@pytest.mark.parametrize("block", ["combine", "stitch"])
def test_upright_tensor_rows_with_different_values_are_joined_as_before(
    block: str,
) -> None:
    """Only oriented detections are changed: ordinary rows keep what they have."""

    def upright(detection_id: str, **values: Any) -> Detections:
        return Detections(
            xyxy=torch.tensor([[10.0, 10.0, 50.0, 30.0]]),
            class_id=torch.tensor([7]),
            confidence=torch.tensor([0.7]),
            image_metadata={
                "class_names": {7: "plane"},
                "parent_id": "image",
                "parent_coordinates": [0, 0],
                "parent_dimensions": [79, 101],
                "root_parent_id": "image",
                "root_parent_coordinates": [0, 0],
                "root_parent_dimensions": [79, 101],
                "image_dimensions": [79, 101],
            },
            bboxes_metadata=[{"detection_id": detection_id, **values}],
        )

    values = {
        "tracker_id": 3,
        "velocity": [1.0, 2.0],
        "smoothed_velocity": [0.5, 1.0],
        "nearest_target_distance": None,
    }
    first, second = upright("u0", **values), upright("u1")

    if block == "combine":
        joined = detections_combine_v1_tensor.DetectionsCombineBlockV1().run(
            first, second
        )["predictions"]
    else:
        joined = _stitch_tensor(first, second)

    assert [
        {key: entry[key] for key in values if key in entry}
        for entry in joined.bboxes_metadata
    ] == [values, {}]


@pytest.mark.parametrize("block", ["combine", "stitch", "consensus"])
def test_upright_inputs_with_different_columns_are_refused_as_before(
    block: str,
) -> None:
    # The alignment is for oriented detections only. Ordinary detections keep
    # the behaviour of `sv.Detections.merge` in each of the three blocks.
    def combine(first: sv.Detections, second: sv.Detections) -> sv.Detections:
        block = detections_combine_v1.DetectionsCombineBlockV1()
        return block.run(first, second)["predictions"]

    run = {"combine": combine, "stitch": _stitch, "consensus": _consensus}[block]

    with pytest.raises(ValueError, match="tracker_id"):
        run(_upright("u0", tracker_id=3), _upright("u1"))
    with pytest.raises(ValueError, match="must have the same keys to merge"):
        run(_upright("u0", area_px=5.0), _upright("u1"))
    tracked = run(_upright("u0", tracker_id=3), _upright("u1", tracker_id=5))
    if block != "consensus":
        assert tracked.tracker_id.tolist() == [3, 5]


@pytest.mark.parametrize(
    "parents_a, parents_b",
    [
        (["image", "other"], ["image", "other"]),
        (["image", "other"], ["image", "image"]),
        (["image", "image"], ["image", "other"]),
        (["image", "image"], ["image", "image"]),
    ],
)
def test_consensus_v1_workflow_of_json_inputs_with_any_parent_pattern(
    parents_a: List[str], parents_b: List[str]
) -> None:
    # Finding R14, the case of the report: the rows of one input name two
    # parents, the rows of the other name one. Main returned two objects.
    result = _run_two_json_inputs_through_filters(
        CONSENSUS_V1_STEP,
        a=_json_input_with_row_parents("a", parents_a),
        b=_json_input_with_row_parents("b", parents_b),
    )

    for coordinates_system in ("own", "parent"):
        rows = result[coordinates_system]["predictions"]
        assert [(row["class"], row["parent_id"]) for row in rows] == [
            ("plane", "image"),
            ("stone", "image"),
        ]
        assert [row["confidence"] for row in rows] == pytest.approx([0.9, 0.8])
        assert [row["x"] for row in rows] == pytest.approx([40.25, 70.0])
        assert [row["y"] for row in rows] == pytest.approx([30.75, 50.0])


@pytest.mark.parametrize("key", list(ONE_SIDED_VALUES))
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_consensus_v1_workflow_of_json_inputs_where_one_states_an_optional_value(
    key: str, stated_by: str
) -> None:
    a, b = _two_json_inputs(key, stated_by)

    result = _run_two_json_inputs_through_filters(CONSENSUS_V1_STEP, a=a, b=b)

    rows = result["own"]["predictions"]
    assert [(row["class"], row["parent_id"]) for row in rows] == [
        ("plane", "image"),
        ("stone", "image"),
    ]
    assert all(key not in row for row in rows)


@pytest.mark.parametrize("key", list(ONE_SIDED_VALUES))
@pytest.mark.parametrize("stated_by", STATED_BY)
def test_combine_v1_workflow_of_json_inputs_where_one_states_an_optional_value(
    key: str, stated_by: str
) -> None:
    combine = {
        "type": "roboflow_core/detections_combine@v1",
        "prediction_one": "$steps.filter_a.predictions",
        "prediction_two": "$steps.filter_b.predictions",
    }
    a, b = _two_json_inputs(key, stated_by)

    result = _run_two_json_inputs_through_filters(combine, a=a, b=b)

    expected = _values_after_a_merge(key, stated_by)
    for coordinates_system in ("own", "parent"):
        rows = result[coordinates_system]["predictions"]
        assert [row["detection_id"] for row in rows] == [
            "a-plane0",
            "a-stone1",
            "b-plane0",
            "b-stone1",
        ]
        assert [row.get(key, "no key") for row in rows] == expected
        assert _parent_ids(result[coordinates_system]) == ["image"] * 4
    # The JSON of the result is accepted as a Workflow input again, in both
    # data representations.
    again = serialise_native_obb(deserialize_native_obb("again", result["own"]))
    _assert_same_payload(result["own"], again)


def _crop_json(
    index: int, key: Optional[str] = None, parents: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Build Workflow JSON of the boxes found on crop ``index`` of a 202 x 79 image.

    The crops are the left and the right half, each 101 x 79 px.
    """
    payload = response()
    origin = {"offset_x": 101 * index, "offset_y": 0, "width": 101, "height": 79}
    root = {"offset_x": 101 * index, "offset_y": 0, "width": 202, "height": 79}
    for position, row in enumerate(payload["predictions"]):
        row.update(
            detection_id=f"crop{index}-{row['detection_id']}",
            parent_id=(parents or [f"crop-{index}"] * 2)[position],
            parent_origin=origin,
            root_parent_id="image",
            root_parent_origin=root,
        )
        if key is not None:
            row[key] = ONE_SIDED_VALUES[key][0]
    return payload


@pytest.mark.parametrize(
    "key",
    [
        "tracker_id",
        "area_px",
        "velocity",
        "smoothed_velocity",
        "nearest_target_distance",
        None,
    ],
)
@pytest.mark.parametrize("stated_by", ["a", "b", "both", "none"])
def test_stitch_v1_workflow_of_json_crops_where_one_states_an_optional_value(
    key: Optional[str], stated_by: str
) -> None:
    # The failure is reachable in Detections Stitch v1 with a Workflow input
    # that holds one prediction per crop. `key=None`: the rows of a crop name
    # two parents, so only that crop states a source detection per row.
    def crop(index: int, name: str) -> Dict[str, Any]:
        stated = stated_by in (name, "both")
        if key is None:
            return _crop_json(index, parents=["crop", "other"] if stated else None)
        return _crop_json(index, key if stated else None)

    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "crops",
                "kind": ["oriented_object_detection_prediction"],
                "dimensionality": 2,
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": "$inputs.crops",
                "operations": [],
            },
            {
                "type": "roboflow_core/detections_stitch@v1",
                "name": "stitch",
                "reference_image": "$inputs.image",
                "predictions": "$steps.filter.predictions",
                "overlap_filtering_strategy": "none",
                "iou_threshold": 0.3,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "stitched",
                "selector": "$steps.stitch.predictions",
            }
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        [result] = engine.run(
            runtime_parameters={
                "image": [np.zeros((79, 202, 3), dtype=np.uint8)],
                "crops": [[crop(0, "a"), crop(1, "b")]],
            },
            serialize_results=True,
        )
    finally:
        engine.close()

    rows = result["stitched"]["predictions"]
    assert [row["detection_id"] for row in rows] == [
        "crop0-plane0",
        "crop0-stone1",
        "crop1-plane0",
        "crop1-stone1",
    ]
    # The boxes of the second crop move by its offset of 101 px.
    assert [row["obb"][0] for row in rows] == pytest.approx(
        [40.25, 70.0, 141.25, 171.0]
    )
    if key is not None:
        assert [row.get(key, "no key") for row in rows] == _values_after_a_merge(
            key, stated_by
        )
        # The JSON of the result is accepted as a Workflow input again, in
        # both data representations.
        again = serialise_native_obb(
            deserialize_native_obb("again", result["stitched"])
        )
        assert [
            row.get(key, "no key") for row in again["predictions"]
        ] == _values_after_a_merge(key, stated_by)


# --------------------------------------------------------------------------
# Finding R18: Workflow JSON states the parent of the image frame
# --------------------------------------------------------------------------
# A row that states its source detection writes it as `parent_id`. The parent
# of the image frame then has no place in the rows, so the response states it
# once, in `frame_parent_id`. Detection Offset v2 lives in another pull
# request; `_offset_like_v2` builds the carrier it builds.

FRAME_PARENT_ID = "frame_parent_id"


def _frame_and_sources(
    carrier: Union[sv.Detections, Detections],
) -> Tuple[str, List[Optional[str]]]:
    """Read the parent of the image frame and the source detection of every row."""
    as_numpy = native_obb_to_sv(carrier)
    assert set(_row_values(as_numpy, "parent_id")) <= {as_numpy.metadata["parent_id"]}
    sources = as_numpy.data.get(SOURCE_DETECTION_ID_KEY, [None] * len(as_numpy))
    return as_numpy.metadata["parent_id"], list(sources)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
def test_offset_result_comes_back_from_json_with_its_frame_and_its_sources(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, rows: slice
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    source = _model_prediction(rows=rows)
    if tensor:
        source = native_obb_to_tensor(source)
    grown = _offset_like_v2(source)
    source_ids = ["plane0", "stone1"][rows]

    payload = serialise_native_obb(grown)
    replayed = deserialize_native_obb("upload", payload)

    assert payload[FRAME_PARENT_ID] == "image"
    assert _parent_ids(payload) == source_ids
    assert list(payload) == [
        "predictions",
        "image",
        "task_type",
        "class_heading",
        FRAME_PARENT_ID,
    ]
    OrientedWorkflowInferenceResponse.model_validate(payload)
    # Both identities come back, also for one detection: nothing is derived
    # from how many different parents the rows name.
    assert _frame_and_sources(grown) == ("image", source_ids)
    assert _frame_and_sources(replayed) == ("image", source_ids)
    _assert_same_payload(payload, serialise_native_obb(replayed))
    assert_native_invariants(replayed)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("grown_first", [True, False])
def test_mixed_collection_comes_back_from_json_with_its_frame_and_its_sources(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, grown_first: bool
) -> None:
    # Detections Combine joins a grown box with an untouched one. The row of
    # the untouched box names the image frame; it states no source detection.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    grown = _model_prediction(rows=slice(0, 1))
    untouched = _model_prediction(rows=slice(1, 2))
    module = detections_combine_v1
    if tensor:
        module = detections_combine_v1_tensor
        grown, untouched = native_obb_to_tensor(grown), native_obb_to_tensor(untouched)
    grown = _offset_like_v2(grown)
    inputs = (grown, untouched) if grown_first else (untouched, grown)
    combined = module.DetectionsCombineBlockV1().run(*inputs)["predictions"]
    expected = ["plane0", None] if grown_first else [None, "plane0"]

    payload = serialise_native_obb(combined)
    replayed = deserialize_native_obb("upload", payload)

    assert payload[FRAME_PARENT_ID] == "image"
    assert _parent_ids(payload) == [value or "image" for value in expected]
    assert _frame_and_sources(replayed) == ("image", expected)
    _assert_same_payload(payload, serialise_native_obb(replayed))
    as_tensor = native_obb_to_tensor(native_obb_to_sv(replayed))
    assert [SOURCE_DETECTION_ID_KEY in row for row in as_tensor.bboxes_metadata] == [
        value is not None for value in expected
    ]


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_response_without_source_detections_states_no_frame_parent_id(
    tensor: bool, empty: bool
) -> None:
    # Responses that need no second identity stay byte-identical.
    source = _model_prediction()
    if tensor:
        source = native_obb_to_tensor(source)
    grown = _offset_like_v2(source)
    carriers = [source, _offset_like_v2(source, state_source=False)]
    if empty:
        # No row is left to state a source detection.
        carriers = [_keep_rows(carrier, []) for carrier in carriers + [grown]]

    for carrier in carriers:
        payload = serialise_native_obb(carrier)

        assert list(payload) == ["predictions", "image", "task_type", "class_heading"]
        assert FRAME_PARENT_ID not in json.dumps(payload)


def test_workflow_input_reads_frame_parent_id_for_rows_with_and_without_parents() -> (
    None
):
    def read(payload: Dict[str, Any]) -> Tuple[str, List[Optional[str]]]:
        return _frame_and_sources(native_obb_from_inference(payload))

    stated = {**response(), FRAME_PARENT_ID: "image"}
    # Rows that name no parent belong to the stated frame.
    assert read(stated) == ("image", [None, None])
    # A row that names the frame itself states no source detection.
    for row, parent in zip(stated["predictions"], ["image", "plane0"]):
        row["parent_id"] = parent
    assert read(stated) == ("image", [None, "plane0"])
    for row in stated["predictions"]:
        row["parent_id"] = "image"
    carrier = native_obb_from_inference(stated)
    assert SOURCE_DETECTION_ID_KEY not in carrier.data
    assert FRAME_PARENT_ID not in serialise_native_obb(carrier)
    # A response without rows is read as before.
    empty = {**response(), "predictions": [], FRAME_PARENT_ID: "image"}
    assert "parent_id" not in native_obb_from_inference(empty).metadata
    assert set(native_obb_from_inference(empty).data) == set(
        native_obb_from_inference({**response(), "predictions": []}).data
    )


@pytest.mark.parametrize("value", ["", 7, ["image"]])
def test_workflow_input_rejects_a_frame_parent_id_that_is_not_a_name(
    value: Union[str, int, List[str]],
) -> None:
    payload = {**response(), FRAME_PARENT_ID: value}

    with pytest.raises(ValueError, match="frame_parent_id"):
        native_obb_from_inference(payload)
    with pytest.raises(ValueError, match="frame_parent_id"):
        deserialize_native_obb("upload", payload)


def test_workflow_schema_lists_frame_parent_id_as_an_optional_field() -> None:
    field = OrientedWorkflowInferenceResponse.model_fields[FRAME_PARENT_ID]

    assert not field.is_required() and field.default is None
    assert field.description
    schema = OrientedWorkflowInferenceResponse.model_json_schema()
    assert FRAME_PARENT_ID in schema["properties"]
    assert FRAME_PARENT_ID not in schema.get("required", [])
    # The response of the model outside Workflows has no such field.
    assert FRAME_PARENT_ID not in OrientedObjectDetectionInferenceResponse.model_fields
    # A response without the field is still valid, with the field unset.
    parsed = OrientedWorkflowInferenceResponse.model_validate(
        serialise_native_obb(_model_prediction())
    )
    assert parsed.frame_parent_id is None


def _whole_image_json(prefix: str, rows: slice = slice(None)) -> Dict[str, Any]:
    payload = _json_input_with_row_parents(prefix, ["image", "image"])
    return {**payload, "predictions": payload["predictions"][rows]}


def _with_whole_image_origin(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add the lineage fields that ``_json_input_with_row_parents`` states.

    Workflow JSON of oriented detections does not hold them, as on main, and
    Detections Consensus v1 builds its output rows from them.
    """
    whole_image = {"offset_x": 0, "offset_y": 0, "width": 101, "height": 79}
    lineage = {
        "parent_origin": whole_image,
        "root_parent_id": "image",
        "root_parent_origin": whole_image,
    }
    return {
        **payload,
        "predictions": [{**row, **lineage} for row in payload["predictions"]],
    }


def _grown_input(
    rows: slice, carrier: str
) -> Union[Dict[str, Any], sv.Detections, Detections]:
    """Build the Offset-like result of a Workflow input, as a carrier or as JSON."""
    grown = _offset_like_v2(deserialize_native_obb("a", _whole_image_json("a", rows)))
    if carrier == "json":
        return _with_whole_image_origin(serialise_native_obb(grown))
    return grown


# The grown boxes overlap the boxes they were made from by 0.30 and 0.17.
LOOSE_CONSENSUS_V1_STEP = {**CONSENSUS_V1_STEP, "iou_threshold": 0.1}


@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
def test_consensus_v1_workflow_gives_the_same_for_an_offset_result_and_its_json(
    rows: slice,
) -> None:
    # Finding R18 through the Execution Engine, in the data representation the
    # environment selects: the grown boxes and another prediction of the same
    # image agree, also after the grown boxes went through JSON. Before, the
    # replayed input named the first source detection as its image and
    # Consensus refused it. One detection failed as well.
    other = _whole_image_json("b", rows)
    results = {
        carrier: _run_two_json_inputs_through_filters(
            LOOSE_CONSENSUS_V1_STEP, a=_grown_input(rows, carrier), b=other
        )
        for carrier in ("direct", "json")
    }

    def summary(result: Dict[str, Any]) -> List[Tuple[str, str, float, float, float]]:
        return [
            (row["class"], row["parent_id"], row["x"], row["y"], row["confidence"])
            for row in result["own"]["predictions"]
        ]

    assert [row[:2] for row in summary(results["direct"])] == [
        ("plane", "image"),
        ("stone", "image"),
    ][rows]
    assert summary(results["json"]) == summary(results["direct"])


@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
@pytest.mark.parametrize("grown_first", [True, False])
def test_combine_v1_workflow_gives_the_same_for_an_offset_result_and_its_json(
    rows: slice, grown_first: bool
) -> None:
    # The untouched rows keep the image as their parent. Before, a replayed
    # input gave them the first source detection of the grown rows.
    step = {
        "type": "roboflow_core/detections_combine@v1",
        "prediction_one": "$steps.filter_a.predictions",
        "prediction_two": "$steps.filter_b.predictions",
    }
    if not grown_first:
        step["prediction_one"], step["prediction_two"] = (
            step["prediction_two"],
            step["prediction_one"],
        )
    other = _whole_image_json("b", rows)
    results = {
        carrier: _run_two_json_inputs_through_filters(
            step, a=_grown_input(rows, carrier), b=other
        )
        for carrier in ("direct", "json")
    }

    sources, untouched = ["a-plane0", "a-stone1"][rows], ["image", "image"][rows]
    expected = sources + untouched if grown_first else untouched + sources
    for carrier, result in results.items():
        assert _parent_ids(result["own"]) == expected, carrier
        assert _parent_ids(result["parent"]) == expected, carrier
        assert result["own"][FRAME_PARENT_ID] == "image", carrier
    _assert_same_payload(results["direct"]["own"], results["json"]["own"])
    # The mixed collection goes through JSON once more and still joins a third
    # prediction of the image: every box of it has a match.
    again = _run_two_json_inputs_through_filters(
        LOOSE_CONSENSUS_V1_STEP,
        a=_with_whole_image_origin(results["json"]["own"]),
        b=_whole_image_json("c", rows),
    )
    assert _parent_ids(again["own"]) == untouched


@pytest.mark.parametrize("tensor", [False, True])
def test_input_whose_rows_name_different_parents_is_saved_without_frame_parent_id(
    monkeypatch: pytest.MonkeyPatch, tensor: bool
) -> None:
    # Such an input states no `frame_parent_id`: its image frame is the parent
    # of the first row, and every row keeps its parent as its source detection.
    # Saved without the key it is read back the same. With the key, the first
    # row came back without its source, so Detections Combine gave it the
    # parent of the other input.
    rows_name_parents, whole_image = _two_inputs(
        monkeypatch, parents=("src1", "src2"), tensor=tensor
    )
    module = detections_combine_v1_tensor if tensor else detections_combine_v1
    combine = module.DetectionsCombineBlockV1().run

    # Detections Filter passes both rows on; the result goes through JSON.
    saved = json.loads(
        json.dumps(serialise_native_obb(_keep_rows(rows_name_parents, [0, 1])))
    )
    direct = combine(whole_image, rows_name_parents)["predictions"]
    replayed = combine(whole_image, deserialize_native_obb("a", saved))["predictions"]

    assert _parent_ids(saved) == ["src1", "src2"]
    assert _parent_ids(serialise_native_obb(direct)) == [
        "image",
        "image",
        "src1",
        "src2",
    ]
    assert _parent_ids(serialise_native_obb(replayed)) == _parent_ids(
        serialise_native_obb(direct)
    )
    assert FRAME_PARENT_ID not in saved


def test_combine_v1_workflow_gives_the_same_for_such_an_input_and_its_json() -> None:
    # The same through the Execution Engine, in the data representation the
    # environment selects.
    step = {
        "type": "roboflow_core/detections_combine@v1",
        "prediction_one": "$steps.filter_a.predictions",
        "prediction_two": "$steps.filter_b.predictions",
    }
    rows_name_parents = _json_input_with_row_parents("b", ["src1", "src2"])
    saved = serialise_native_obb(
        _keep_rows(deserialize_native_obb("b", rows_name_parents), [0, 1])
    )
    results = {
        carrier: _run_two_json_inputs_through_filters(
            step, a=_whole_image_json("a"), b=payload
        )
        for carrier, payload in (("direct", rows_name_parents), ("json", saved))
    }

    for carrier, result in results.items():
        assert _parent_ids(result["own"]) == ["image", "image", "src1", "src2"], carrier
        assert _parent_ids(result["parent"]) == _parent_ids(result["own"]), carrier
    assert FRAME_PARENT_ID not in saved


@pytest.mark.parametrize("tensor", [False, True])
def test_input_whose_frame_parent_is_the_text_none_is_saved_with_frame_parent_id(
    monkeypatch: pytest.MonkeyPatch, tensor: bool
) -> None:
    # The parent of the image frame is the text "None" and the first row states
    # no source detection. Before, a row without a source was read as a row
    # whose source is "None": the response was saved without the key, and the
    # first row came back with the source detection "None".
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    frame_named_none = deserialize_native_obb(
        "a",
        {
            **_json_input_with_row_parents("a", ["None", "src2"]),
            FRAME_PARENT_ID: "None",
        },
    )
    whole_image = deserialize_native_obb("b", _whole_image_json("b"))
    module = detections_combine_v1_tensor if tensor else detections_combine_v1
    combine = module.DetectionsCombineBlockV1().run

    # Detections Filter passes both rows on; the result goes through JSON.
    saved = json.loads(
        json.dumps(serialise_native_obb(_keep_rows(frame_named_none, [0, 1])))
    )
    direct = combine(whole_image, frame_named_none)["predictions"]
    replayed = combine(whole_image, deserialize_native_obb("a", saved))["predictions"]

    assert saved[FRAME_PARENT_ID] == "None"
    assert _parent_ids(saved) == ["None", "src2"]
    assert _parent_ids(serialise_native_obb(direct)) == [
        "image",
        "image",
        "image",
        "src2",
    ]
    assert _parent_ids(serialise_native_obb(replayed)) == _parent_ids(
        serialise_native_obb(direct)
    )


# --------------------------------------------------------------------------
# Finding R23: Detections Combine v1 after an input without rows
# --------------------------------------------------------------------------
# A Workflow input of oriented detections without rows names no image: no row
# is left to name it. Detections Combine v1 takes the image frame of its
# first input, so the header of its output then names no image either and the
# rows keep their `parent_id`. The NumPy block first writes the image of each
# input to its rows. The tensor block did not: the rows of Detection Offset
# hold the detection they were made from in their `parent_id`, that value
# stayed in the output, and every reader took it as the image.
# Now the rows of the second input name the image that its header states.
# Detection Offset v2 lives in another pull request; `_offset_like_v2` builds
# the carrier it builds and, without `state_source`, the one of Offset v1.

KEEP_ALL_ROWS = [
    {
        "type": "DetectionsFilter",
        "filter_operation": {
            "type": "StatementGroup",
            "statements": [
                {
                    "type": "BinaryStatement",
                    "left_operand": {
                        "type": "DynamicOperand",
                        "operations": [
                            {
                                "type": "ExtractDetectionProperty",
                                "property_name": "confidence",
                            }
                        ],
                    },
                    "comparator": {"type": "(Number) >="},
                    "right_operand": {"type": "StaticOperand", "value": 0.0},
                }
            ],
        },
    }
]


def _input_without_rows(name: str = "b") -> Union[sv.Detections, Detections]:
    """Read a Workflow input of oriented detections that has no detection."""
    payload = {**_whole_image_json(name), "predictions": []}
    return deserialize_native_obb(name, payload)


def _combine_v1(tensor: bool) -> Callable[..., Union[sv.Detections, Detections]]:
    module = detections_combine_v1_tensor if tensor else detections_combine_v1

    def combine(
        first: Union[sv.Detections, Detections],
        second: Union[sv.Detections, Detections],
    ) -> Union[sv.Detections, Detections]:
        return module.DetectionsCombineBlockV1().run(first, second)["predictions"]

    return combine


def _parents_or_image(sources: List[Optional[str]]) -> List[str]:
    return [value or "image" for value in sources]


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
@pytest.mark.parametrize("empty_first", [True, False])
@pytest.mark.parametrize("state_source", [True, False])
def test_combine_v1_of_an_input_without_rows_and_an_offset_result_names_the_image(
    monkeypatch: pytest.MonkeyPatch,
    tensor: bool,
    rows: slice,
    empty_first: bool,
    state_source: bool,
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    combine = _combine_v1(tensor)
    grown = _offset_like_v2(
        deserialize_native_obb("a", _whole_image_json("a", rows)),
        state_source=state_source,
    )
    empty = _input_without_rows()
    sources = ["a-plane0", "a-stone1"][rows] if state_source else [None] * rows.stop

    combined = combine(*((empty, grown) if empty_first else (grown, empty)))

    payload = json.loads(json.dumps(serialise_native_obb(combined)))
    assert _frame_and_sources(combined) == ("image", sources)
    assert _parent_ids(payload) == _parents_or_image(sources)
    assert payload.get(FRAME_PARENT_ID) == ("image" if state_source else None)
    assert_native_invariants(combined)
    # The JSON comes back with the same image and the same source detections.
    replayed = deserialize_native_obb("upload", payload)
    assert _frame_and_sources(replayed) == ("image", sources)
    _assert_same_payload(payload, serialise_native_obb(replayed))
    # Another prediction of the image joins the output: its rows keep the image.
    # Before, they got the first source detection of the grown rows.
    untouched = deserialize_native_obb("c", _whole_image_json("c", rows))
    joined = combine(combined, untouched)
    assert _frame_and_sources(joined) == ("image", sources + [None] * rows.stop)
    assert (
        _parent_ids(serialise_native_obb(joined))
        == _parents_or_image(sources) + ["image"] * rows.stop
    )
    # The output is the second input of another Detections Combine.
    nested = combine(_input_without_rows("d"), combined)
    assert _frame_and_sources(nested) == ("image", sources)
    _assert_same_payload(payload, serialise_native_obb(nested))


@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
@pytest.mark.parametrize("state_source", [True, False])
def test_combine_v1_of_an_input_without_rows_gives_one_json_in_every_order_and_mode(
    monkeypatch: pytest.MonkeyPatch, rows: slice, state_source: bool
) -> None:
    payloads = []
    for tensor in (False, True):
        monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
        for empty_first in (True, False):
            grown = _offset_like_v2(
                deserialize_native_obb("a", _whole_image_json("a", rows)),
                state_source=state_source,
            )
            inputs = (_input_without_rows(), grown)
            combined = _combine_v1(tensor)(*inputs[:: 1 if empty_first else -1])
            payloads.append(serialise_native_obb(combined))

    for payload in payloads[1:]:
        _assert_same_payload(payloads[0], payload)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("first_has_rows", [False, True])
@pytest.mark.parametrize("first_image", ["image", "other-image"])
def test_combine_v1_keeps_the_image_that_its_first_input_states(
    monkeypatch: pytest.MonkeyPatch,
    tensor: bool,
    first_has_rows: bool,
    first_image: str,
) -> None:
    # The model block states the image also for a prediction without rows.
    # Detections Combine keeps the frame of such a first input, as before: the
    # second input does not replace an image that the first one states.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = response()
    payload["predictions"] = payload["predictions"][: 1 if first_has_rows else 0]
    first = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), _workflow_image(first_image)
    )
    second = _model_prediction(rows=slice(1, 2))
    if tensor:
        first, second = native_obb_to_tensor(first), native_obb_to_tensor(second)

    combined = _combine_v1(tensor)(first, _offset_like_v2(second))

    sources = [None, "stone1"] if first_has_rows else ["stone1"]
    assert _frame_and_sources(combined) == (first_image, sources)
    saved = serialise_native_obb(combined)
    assert saved[FRAME_PARENT_ID] == first_image
    assert _parent_ids(saved) == [value or first_image for value in sources]


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize(
    "second", ["workflow input", "model", "filtered offset result"]
)
def test_combine_v1_of_two_inputs_without_rows(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, second: str
) -> None:
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    combine = _combine_v1(tensor)
    model = _model_prediction()
    if tensor:
        model = native_obb_to_tensor(model)
    without_rows = {
        "workflow input": _input_without_rows("c"),
        "model": _keep_rows(model, []),
        "filtered offset result": _keep_rows(_offset_like_v2(model), []),
    }[second]

    combined = combine(_input_without_rows(), without_rows)

    # The JSON of an output without rows is what it was.
    assert serialise_native_obb(combined) == {
        "predictions": [],
        "image": {"height": 79, "width": 101},
        "task_type": "oriented-object-detection",
        "class_heading": {"plane": True, "stone": False},
    }
    assert_native_invariants(combined)
    # The output takes part in a later Detections Combine as its inputs do.
    grown = _offset_like_v2(deserialize_native_obb("a", _whole_image_json("a")))
    later = combine(combined, grown)
    assert _frame_and_sources(later) == ("image", ["a-plane0", "a-stone1"])
    assert serialise_native_obb(later)[FRAME_PARENT_ID] == "image"


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("second", ["other size", "crop"])
def test_combine_v1_still_refuses_another_image_after_an_input_without_rows(
    monkeypatch: pytest.MonkeyPatch, tensor: bool, second: str
) -> None:
    # An input without rows states the size of its image. A second input of an
    # image of another size, or of a crop of the image, is refused as before.
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    payload = response()
    if second == "other size":
        payload["image"] = {"width": 120, "height": 80}
        image = WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="image"),
            numpy_image=np.zeros((80, 120, 3), dtype=np.uint8),
        )
    else:
        image = WorkflowImageData.create_crop(
            WorkflowImageData(
                parent_metadata=ImageParentMetadata(parent_id="image"),
                numpy_image=np.zeros((200, 300, 3), dtype=np.uint8),
            ),
            "crop-1",
            np.zeros((79, 101, 3), dtype=np.uint8),
            20,
            13,
        )
    other = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), image
    )
    if tensor:
        other = native_obb_to_tensor(other)

    for inputs in (
        (_input_without_rows(), _offset_like_v2(other)),
        (_offset_like_v2(other), _input_without_rows()),
    ):
        with pytest.raises(RuntimeInputError, match="oriented detections must"):
            _combine_v1(tensor)(*inputs)


def _run_combine_v1_after_an_offset(
    offset: str, *, rows: slice, empty_first: bool
) -> Dict[str, Any]:
    """Run Detection Offset, then Detections Combine v1 with an input without rows.

    With ``offset="v1"`` the workflow runs Detection Offset v1 on input ``a``
    (through Detections Filter, which passes oriented detections on). With
    ``offset="v2"`` the input ``grown`` declares no kind, so the Execution
    Engine hands the carrier that Detection Offset v2 builds to Detections
    Combine as it is, as after an Offset v2 step. A second Detections Combine
    joins the untouched input ``c``. The data representation is the one the
    environment selects.
    """
    oriented = ["oriented_object_detection_prediction"]
    inputs = [
        {"type": "WorkflowBatchInput", "name": name, "kind": oriented}
        for name in ("b", "c")
    ]
    parameters = {
        "b": [{**_whole_image_json("b"), "predictions": []}],
        "c": [_whole_image_json("c", rows)],
    }
    steps = []
    if offset == "v1":
        inputs.append({"type": "WorkflowBatchInput", "name": "a", "kind": oriented})
        parameters["a"] = [_whole_image_json("a", rows)]
        steps = [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": "$inputs.a",
                "operations": KEEP_ALL_ROWS,
            },
            {
                "type": "roboflow_core/detection_offset@v1",
                "name": "offset",
                "predictions": "$steps.filter.predictions",
                "offset_width": 20,
                "offset_height": 10,
            },
        ]
        grown = "$steps.offset.predictions"
    else:
        inputs.append({"type": "WorkflowBatchInput", "name": "grown"})
        parameters["grown"] = [
            _offset_like_v2(deserialize_native_obb("a", _whole_image_json("a", rows)))
        ]
        grown = "$inputs.grown"
    one, two = ("$inputs.b", grown) if empty_first else (grown, "$inputs.b")
    steps += [
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combined",
            "prediction_one": one,
            "prediction_two": two,
        },
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "joined",
            "prediction_one": "$steps.combined.predictions",
            "prediction_two": "$inputs.c",
        },
    ]
    workflow = {
        "version": "1.0",
        "inputs": inputs,
        "steps": steps,
        "outputs": [
            {
                "type": "JsonField",
                "name": f"{step}_{coordinates_system}",
                "selector": f"$steps.{step}.predictions",
                "coordinates_system": coordinates_system,
            }
            for step in ("combined", "joined")
            for coordinates_system in ("own", "parent")
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        [result] = engine.run(runtime_parameters=parameters, serialize_results=True)
    finally:
        engine.close()
    return result


@pytest.mark.parametrize("rows", [slice(0, 1), slice(0, 2)])
@pytest.mark.parametrize("empty_first", [True, False])
@pytest.mark.parametrize("offset", ["v1", "v2"])
def test_combine_v1_workflow_of_an_input_without_rows_and_an_offset_result(
    rows: slice, empty_first: bool, offset: str
) -> None:
    # Finding R23 through the Execution Engine. Detection Offset v1 states no
    # source detection, so its rows name the image; the rows of Offset v2 name
    # the detection they were made from, and the response names the image.
    # Before, with `ENABLE_TENSOR_DATA_REPRESENTATION` and the input without
    # rows first, every row named the first detection of input `a`.
    result = _run_combine_v1_after_an_offset(offset, rows=rows, empty_first=empty_first)

    sources = ["a-plane0", "a-stone1"][rows] if offset == "v2" else [None] * rows.stop
    for coordinates_system in ("own", "parent"):
        combined = result[f"combined_{coordinates_system}"]
        assert _parent_ids(combined) == _parents_or_image(sources)
        assert combined.get(FRAME_PARENT_ID) == ("image" if offset == "v2" else None)
        assert _parent_ids(result[f"joined_{coordinates_system}"]) == (
            _parents_or_image(sources) + ["image"] * rows.stop
        )
    assert result["combined_own"] == result["combined_parent"]
    # The JSON of the output goes back in as a Workflow input. Detections
    # Consensus still takes it as a prediction of the image: every grown box
    # has a match in input `c`. Before, Consensus refused the two inputs.
    again = _run_two_json_inputs_through_filters(
        LOOSE_CONSENSUS_V1_STEP,
        a=_with_whole_image_origin(json.loads(json.dumps(result["combined_own"]))),
        b=_whole_image_json("c", rows),
    )
    assert _parent_ids(again["own"]) == ["image"] * rows.stop
    assert [row["class"] for row in again["own"]["predictions"]] == [
        "plane",
        "stone",
    ][rows]


@pytest.mark.parametrize("offset", ["none", "v1"])
def test_consensus_v1_right_after_combine_v1_of_an_input_without_rows(
    offset: str,
) -> None:
    # The header of that Detections Combine output names no image, as before.
    # The tensor Detections Consensus v1 reads the image and its origin from
    # the header: with an image but no origin there, its output could not be
    # serialized. So the fix of finding R23 writes the rows and leaves the
    # header as it was, and this workflow returns what it returned.
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        pytest.skip(
            "With the NumPy data representation this workflow fails as on main: "
            "the output of Detections Combine has no origin columns."
        )
    oriented = ["oriented_object_detection_prediction"]
    steps = [
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": f"filter_{name}",
            "predictions": f"$inputs.{name}",
            "operations": KEEP_ALL_ROWS,
        }
        for name in ("a", "c")
    ]
    grown = "$steps.filter_a.predictions"
    if offset == "v1":
        steps.append(
            {
                "type": "roboflow_core/detection_offset@v1",
                "name": "offset",
                "predictions": grown,
                "offset_width": 20,
                "offset_height": 10,
            }
        )
        grown = "$steps.offset.predictions"
    steps += [
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combined",
            "prediction_one": "$inputs.b",
            "prediction_two": grown,
        },
        {
            **LOOSE_CONSENSUS_V1_STEP,
            "name": "vote",
            "predictions_batches": [
                "$steps.combined.predictions",
                "$steps.filter_c.predictions",
            ],
        },
    ]
    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": name, "kind": oriented}
            for name in ("a", "b", "c")
        ],
        "steps": steps,
        "outputs": [
            {
                "type": "JsonField",
                "name": "vote",
                "selector": "$steps.vote.predictions",
            }
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        [result] = engine.run(
            runtime_parameters={
                "a": [_whole_image_json("a")],
                "b": [{**_whole_image_json("b"), "predictions": []}],
                "c": [_whole_image_json("c")],
            },
            serialize_results=True,
        )
    finally:
        engine.close()

    assert [row["class"] for row in result["vote"]["predictions"]] == [
        "plane",
        "stone",
    ]
