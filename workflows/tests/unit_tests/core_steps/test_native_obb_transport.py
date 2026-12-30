import json
import math

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.oriented import (
    annotate_native_obb,
    native_obb_from_inference,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    native_detections_to_root_coordinates,
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.utils import (
    scale_sv_detections,
    sv_detections_to_root_coordinates,
)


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
def test_query_geometry_operations_reject_native_without_mutation(
    monkeypatch, tensor, operation, marker
):
    """Reject native geometry through the dispatcher before changing either view."""
    from roboflow_workflows.core_steps.common.query_language.errors import (
        InvalidInputTypeError,
    )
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

    with pytest.raises(InvalidInputTypeError, match="native oriented detections"):
        execute_operations(transport, operations=[operation])

    np.testing.assert_array_equal(transport.xyxy, before_bounds)
    assert serialise_native_obb(transport) == before_serialized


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


def test_query_rename_declaration_excludes_native_kind():
    from roboflow_workflows.core_steps.common.query_language.entities.operations import (
        DetectionsRename,
    )

    schema = DetectionsRename.model_json_schema()
    for kinds in (schema["input_kind"], schema["output_kind"]):
        names = [kind.name for kind in kinds]
        assert "object_detection_prediction" in names
        assert "oriented_object_detection_prediction" not in names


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
def test_object_detection_block_reports_an_oriented_model_as_input_error(empty):
    """A wrong model choice is the caller's error, so it must not become HTTP 500.

    This covers the NumPy block (``object_detection.v1``), whatever representation
    the process runs with. The tensor sibling (``object_detection.v1_tensor``)
    does not call the changed converter; its behaviour is unchanged and is not
    pinned here.
    """
    from unittest.mock import MagicMock

    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.object_detection import v1
    from roboflow_workflows.errors import RuntimeInputError, WorkflowError
    from roboflow_workflows.execution_engine.entities.base import (
        Batch,
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    if empty:
        payload["predictions"] = []
    model_manager = MagicMock()
    model_manager.run_object_detection.return_value = [payload]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    block = v1.RoboflowObjectDetectionModelBlockV1(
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


PREDICTION_TYPE = "oriented-object-detection"


def _prediction_types(carrier):
    """Read the prediction type the way consumers of each carrier read it."""
    if isinstance(carrier, sv.Detections):
        return carrier.data["prediction_type"].tolist()
    return carrier.image_metadata["prediction_type"]


@pytest.mark.parametrize("empty", [False, True])
def test_native_carrier_states_its_prediction_type(empty):
    payload = response()
    if empty:
        payload["predictions"] = []
    rows = len(payload["predictions"])

    transport = native_obb_from_inference(payload)
    tensor = native_obb_to_tensor(transport)

    # NumPy carriers keep one value per row, as ordinary detection blocks do.
    assert _prediction_types(transport) == [PREDICTION_TYPE] * rows
    assert transport.data["prediction_type"].shape == (rows,)
    # The NumPy header stays as it was: sv.Detections.merge compares headers.
    assert "prediction_type" not in transport.metadata
    # Tensor carriers keep one value per image, in the header.
    assert _prediction_types(tensor) == PREDICTION_TYPE


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_prediction_type_and_inference_id_stay_out_of_serialized_output(tensor, empty):
    from roboflow_workflows.core_steps.common.oriented_entities import (
        OrientedWorkflowInferenceResponse,
    )

    payload = response()
    if empty:
        payload["predictions"] = []
    transport = native_obb_from_inference({**payload, "inference_id": "inference-1"})
    if tensor:
        transport = native_obb_to_tensor(transport)

    serialized = serialise_native_obb(transport)

    # The wire format of oriented detections is exactly what it was.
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


def test_native_model_block_output_states_its_prediction_type(monkeypatch):
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection import (
        v1,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    class FakeClient:
        def __init__(self, api_url, api_key):
            pass

        def select_api_v1(self):
            pass

        def select_api_v0(self):
            pass

        def configure(self, configuration):
            pass

        def infer(self, images, model_id):
            return [response(), {**response(), "predictions": []}]

    monkeypatch.setattr(v1, "InferenceHTTPClient", FakeClient)
    images = [
        WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id=f"image-{index}"),
            numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
        )
        for index in range(2)
    ]
    block = v1.RoboflowOrientedObjectDetectionModelBlockV1(
        model_manager=None, api_key="key", step_execution_mode=StepExecutionMode.REMOTE
    )

    outputs = block.run(
        images,
        model_id="workspace/project/1",
        confidence=0.4,
        max_detections=300,
        class_filter=None,
    )

    # The block has one output; nothing was added next to `predictions`.
    assert [set(output) for output in outputs] == [{"predictions"}] * 2
    full, empty = (output["predictions"] for output in outputs)
    if v1.ENABLE_TENSOR_DATA_REPRESENTATION:
        assert _prediction_types(full) == _prediction_types(empty) == PREDICTION_TYPE
    else:
        assert _prediction_types(full) == [PREDICTION_TYPE] * 2
        assert _prediction_types(empty) == []
    assert len(serialise_native_obb(full)["predictions"]) == 2
    assert serialise_native_obb(empty)["predictions"] == []


def test_combine_model_output_with_vlm_output_keeps_working():
    """Detections Combine needs equal columns: every producer states the type."""
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.core_steps.common.vlm_decoding.oriented_detection import (
        decode_oriented_detections,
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
        image=image,
        labels=["plane", "stone"],
        class_heading={"plane": True, "stone": False},
        upload_width=101,
        upload_height=79,
    )
    assert error_status is False

    for first, second in ((model, vlm), (vlm, model)):
        combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]
        rows = serialise_native_obb(combined)["predictions"]
        assert sorted(row["class"] for row in rows) == ["plane", "plane", "stone"]


@pytest.mark.parametrize("tensor", [False, True])
def test_perspective_correction_keeps_the_native_prediction_type(tensor):
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1,
        v1_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    predictions = native_obb_from_inference(response())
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

    corrected = result["corrected_coordinates"]
    assert _prediction_types(corrected) == (
        PREDICTION_TYPE if tensor else [PREDICTION_TYPE] * 2
    )
    assert len(serialise_native_obb(corrected)["predictions"]) == 2


def _carrier_from_before_prediction_type(tensor, empty, *, strip=True):
    """Build a carrier as code written before ``prediction_type`` builds it.

    Such a carrier has no ``prediction_type`` column. Its tensor form also lacks
    the header key; the rows of a tensor carrier never repeat the native value.
    With ``strip=False`` the same carrier states its type, which gives the
    reference result.
    """
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["predictions"] = [] if empty else payload["predictions"][:1]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    carrier = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), image
    )
    if not tensor:
        if strip:
            del carrier.data["prediction_type"]
        return carrier
    carrier = native_obb_to_tensor(carrier)
    assert all("prediction_type" not in row for row in carrier.bboxes_metadata)
    if strip:
        del carrier.image_metadata["prediction_type"]
    return carrier


def _fresh_model_carrier(tensor):
    from roboflow_workflows.core_steps.common.utils import (
        attach_parents_coordinates_to_sv_detections,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    payload = response()
    payload["predictions"] = payload["predictions"][1:]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    carrier = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), image
    )
    return native_obb_to_tensor(carrier) if tensor else carrier


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_carrier_without_prediction_type_gets_the_native_value(tensor, empty):
    from roboflow_workflows.core_steps.common.oriented import native_obb_to_sv

    carrier = _carrier_from_before_prediction_type(tensor, empty)
    before = serialise_native_obb(carrier)

    normalised = native_obb_to_sv(carrier)

    rows = 0 if empty else 1
    assert normalised.data["prediction_type"].tolist() == [PREDICTION_TYPE] * rows
    assert normalised.data["prediction_type"].shape == (rows,)
    assert normalised.data["prediction_type"].dtype.kind == "U"
    # The input is not modified and the wire format does not gain a field.
    if tensor:
        assert "prediction_type" not in carrier.image_metadata
        assert all("prediction_type" not in row for row in carrier.bboxes_metadata)
    else:
        assert "prediction_type" not in carrier.data
    assert serialise_native_obb(normalised) == before
    assert set(before) == {"predictions", "image", "task_type", "class_heading"}
    assert all("prediction_type" not in row for row in before["predictions"])


@pytest.mark.parametrize("stated", [PREDICTION_TYPE, "object-detection"])
def test_tensor_rows_that_disagree_on_prediction_type_key_convert(stated):
    """A tensor carrier can hold rows with and without the key.

    Fresh rows state no type. A row built by other code can state one: the
    oriented value (carriers of an earlier revision of this change did) or
    another value.
    """
    from roboflow_workflows.core_steps.common.oriented import native_obb_to_sv

    payload = response()
    carrier = native_obb_to_tensor(native_obb_from_inference(payload))
    assert all("prediction_type" not in row for row in carrier.bboxes_metadata)
    carrier.bboxes_metadata[1]["prediction_type"] = stated

    normalised = native_obb_to_sv(carrier)
    back = native_obb_to_tensor(normalised)

    # A row that states no type gets the native value; a stated one is kept.
    assert normalised.data["prediction_type"].tolist() == [PREDICTION_TYPE, stated]
    assert len(serialise_native_obb(carrier)["predictions"]) == 2
    # Back in a tensor carrier: rows that all state the native value hold no
    # key. Rows that state different types hold a value each, so no row reads
    # as None where the column is rebuilt.
    assert [row.get("prediction_type") for row in back.bboxes_metadata] == (
        [None, None] if stated == PREDICTION_TYPE else [PREDICTION_TYPE, stated]
    )
    assert native_obb_to_sv(back).data["prediction_type"].tolist() == [
        PREDICTION_TYPE,
        stated,
    ]
    assert serialise_native_obb(back) == serialise_native_obb(carrier)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("old_first", [True, False])
@pytest.mark.parametrize("deserialized", [False, True])
def test_carrier_without_prediction_type_combines_with_a_fresh_prediction(
    monkeypatch, tensor, empty, old_first, deserialized
):
    """A carrier built by code from before ``prediction_type`` must keep combining."""
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb
    from roboflow_workflows.core_steps.common.oriented_entities import (
        OrientedWorkflowInferenceResponse,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1,
        v1_tensor,
    )

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", tensor)
    module = v1_tensor if tensor else v1

    def combine(strip):
        old = _carrier_from_before_prediction_type(tensor, empty, strip=strip)
        if deserialized:
            old = deserialize_native_obb("input", old)
        fresh = _fresh_model_carrier(tensor)
        first, second = (old, fresh) if old_first else (fresh, old)
        combined = module.DetectionsCombineBlockV1().run(first, second)["predictions"]
        # Read on the returned carrier, before the serializer normalises a copy.
        if tensor:
            # Tensor readers take the type from the header. It must not depend
            # on which input comes first, also when the first one is empty.
            assert combined.image_metadata["prediction_type"] == PREDICTION_TYPE
        else:
            # The NumPy header never holds the key; the rows state the type.
            assert "prediction_type" not in combined.metadata
            assert combined.data["prediction_type"].tolist() == (
                [PREDICTION_TYPE] * len(combined)
            )
        return serialise_native_obb(combined)

    serialized = combine(strip=True)

    expected = [] if empty else ["plane0"]
    expected = expected + ["stone1"] if old_first else ["stone1"] + expected
    assert [row["detection_id"] for row in serialized["predictions"]] == expected
    # The wire format is what two carriers that state their type give.
    assert serialized == combine(strip=False)
    assert set(serialized) == {"predictions", "image", "task_type", "class_heading"}
    assert all(
        set(row)
        == {
            "class",
            "class_id",
            "confidence",
            "heading",
            "detection_id",
            "obb",
            "parent_id",
        }
        for row in serialized["predictions"]
    )
    OrientedWorkflowInferenceResponse.model_validate(serialized)


@pytest.mark.parametrize("first_states", [None, "object-detection", PREDICTION_TYPE])
@pytest.mark.parametrize(
    "second_states", [None, "object-detection", PREDICTION_TYPE, "missing"]
)
def test_combined_header_takes_the_prediction_type_of_the_first_input_that_states_one(
    first_states, second_states
):
    from roboflow_workflows.core_steps.common.oriented import combined_native_header

    def header(stated):
        result = dict(
            native_obb_to_tensor(native_obb_from_inference(response())).image_metadata
        )
        del result["prediction_type"]
        if stated != "missing":
            result["prediction_type"] = stated
        return result

    first, second = header(first_states), header(second_states)
    before = (dict(first), dict(second))

    combined = combined_native_header(
        first, second, class_heading={"plane": True, "stone": False}
    )

    # The first input wins. The second one only fills a type the first lacks.
    stated_by_second = None if second_states == "missing" else second_states
    assert combined["prediction_type"] == (first_states or stated_by_second)
    assert (first, second) == before


def test_combined_numpy_header_has_no_prediction_type():
    from roboflow_workflows.core_steps.common.oriented import combined_native_header

    first = native_obb_from_inference(response()).metadata
    second = native_obb_from_inference(response()).metadata
    assert "prediction_type" not in first and "prediction_type" not in second

    combined = combined_native_header(
        first, second, class_heading={"plane": True, "stone": False}
    )

    assert "prediction_type" not in combined
    assert set(combined) == set(first)


def _perspective_corrected(carrier):
    """Run tensor Perspective Correction with a mapping that moves nothing."""
    from roboflow_workflows.core_steps.transformations.perspective_correction import (
        v1_tensor,
    )
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )
    [result] = v1_tensor.PerspectiveCorrectionBlockV1().run(
        images=[image],
        predictions=[carrier],
        perspective_polygons=[[0, 0], [100, 0], [100, 78], [0, 78]],
        transformed_rect_width=101,
        transformed_rect_height=79,
        extend_perspective_polygon_by_detections_anchor="",
        warp_image=True,
    )
    return result["corrected_coordinates"]


def _tensor_carriers_stating_object_detection(empty, through_block):
    """Build the tensor state that exists in workflows from before this change.

    Tensor Perspective Correction gives a carrier without a stated type the
    header value ``object-detection`` and keeps ``native_obb``; the rows get no
    ``prediction_type``. Returns that carrier, the same carrier built with the
    type stated everywhere, and a fresh second prediction in the same frame.
    """
    old = _carrier_from_before_prediction_type(True, empty)
    reference = _carrier_from_before_prediction_type(True, empty, strip=False)
    fresh = _fresh_model_carrier(True)
    if through_block:
        old, reference, fresh = map(_perspective_corrected, (old, reference, fresh))
    else:
        old.image_metadata["prediction_type"] = "object-detection"
    return old, reference, fresh


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("through_block", [True, False])
def test_tensor_carrier_stating_object_detection_keeps_its_header_value(
    monkeypatch, empty, through_block
):
    """A stated ``prediction_type`` is never overwritten; see ``native_obb_to_tensor``."""
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import (
        deserialize_native_obb,
        is_native_obb,
    )

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", True)
    old, reference, _ = _tensor_carriers_stating_object_detection(empty, through_block)
    # The state itself: an oriented carrier whose header says `object-detection`.
    assert is_native_obb(old) and old.image_metadata["native_obb"] is True
    assert old.image_metadata["prediction_type"] == "object-detection"
    assert all("prediction_type" not in row for row in old.bboxes_metadata or [])
    assert reference.image_metadata["prediction_type"] == PREDICTION_TYPE
    header_before = dict(old.image_metadata)

    replayed = deserialize_native_obb("input", old)
    converted = native_obb_to_tensor(old)

    assert replayed.image_metadata["prediction_type"] == "object-detection"
    assert converted.image_metadata["prediction_type"] == "object-detection"
    assert old.image_metadata == header_before
    # The wire format is that of the same carrier built with the type stated.
    expected = serialise_native_obb(reference)
    assert len(expected["predictions"]) == (0 if empty else 1)
    assert serialise_native_obb(old) == expected
    assert serialise_native_obb(replayed) == expected
    assert serialise_native_obb(converted) == expected


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("through_block", [True, False])
@pytest.mark.parametrize("old_first", [True, False])
def test_tensor_carrier_stating_object_detection_combines_with_a_fresh_prediction(
    empty, through_block, old_first
):
    from roboflow_workflows.core_steps.common.oriented_entities import (
        OrientedWorkflowInferenceResponse,
    )
    from roboflow_workflows.core_steps.transformations.detections_combine import (
        v1_tensor,
    )

    def combine(old, fresh):
        first, second = (old, fresh) if old_first else (fresh, old)
        return v1_tensor.DetectionsCombineBlockV1().run(first, second)["predictions"]

    old, reference, fresh = _tensor_carriers_stating_object_detection(
        empty, through_block
    )

    combined = combine(old, fresh)

    # The first input wins for the whole header, the stated type included.
    assert combined.image_metadata["prediction_type"] == (
        "object-detection" if old_first else PREDICTION_TYPE
    )
    serialized = serialise_native_obb(combined)
    expected = [] if empty else ["plane0"]
    expected = expected + ["stone1"] if old_first else ["stone1"] + expected
    assert [row["detection_id"] for row in serialized["predictions"]] == expected
    assert serialized == serialise_native_obb(combine(reference, fresh))
    OrientedWorkflowInferenceResponse.model_validate(serialized)


def _tensor_pair_read_in_a_numpy_process(monkeypatch):
    """Deserialize two tensor carriers with the NumPy representation selected.

    Both hold the same row. The first has no ``prediction_type`` anywhere, as
    code from before that key builds it. The second states it in its header,
    as tensor carriers do now. Returns the two results and the two sources.
    """
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
    without_key = _carrier_from_before_prediction_type(True, False)
    with_key = _carrier_from_before_prediction_type(True, False, strip=False)
    assert "prediction_type" not in without_key.image_metadata
    assert with_key.image_metadata["prediction_type"] == PREDICTION_TYPE
    for source in (without_key, with_key):
        assert all("prediction_type" not in row for row in source.bboxes_metadata)

    results = [
        deserialize_native_obb("input", source) for source in (without_key, with_key)
    ]

    assert all(isinstance(result, sv.Detections) for result in results)
    return results, [without_key, with_key]


def test_tensor_carriers_read_in_a_numpy_process_have_equal_headers(monkeypatch):
    """Tensor carriers with and without the header key must keep merging."""
    (old, new), sources = _tensor_pair_read_in_a_numpy_process(monkeypatch)

    # A NumPy carrier states the type in its data column, not in its header.
    assert set(old.metadata) == set(new.metadata)
    for result in (old, new):
        assert "prediction_type" not in result.metadata
        assert result.data["prediction_type"].tolist() == [PREDICTION_TYPE]
    for first, second in ((old, new), (new, old)):
        merged = sv.Detections.merge([first, second])
        assert merged.data["detection_id"].tolist() == ["plane0", "plane0"]
        assert merged.data["prediction_type"].tolist() == [PREDICTION_TYPE] * 2
        assert "prediction_type" not in merged.metadata
    # Dropping the header copy leaves the wire format as it was.
    serialized = [serialise_native_obb(result) for result in (old, new)]
    assert serialized[0] == serialized[1]
    assert serialized == [serialise_native_obb(source) for source in sources]
    assert set(serialized[0]) == {"predictions", "image", "task_type", "class_heading"}
    # The sources still hold what they held.
    assert "prediction_type" not in sources[0].image_metadata
    assert sources[1].image_metadata["prediction_type"] == PREDICTION_TYPE


@pytest.mark.parametrize("old_first", [True, False])
def test_tensor_carriers_read_in_a_numpy_process_pass_stitch_and_consensus(
    monkeypatch, old_first
):
    """Detections Stitch v1 and Detections Consensus v1 merge carriers directly."""
    from roboflow_workflows.core_steps.fusion.detections_consensus import (
        v1 as consensus,
    )
    from roboflow_workflows.core_steps.fusion.detections_stitch import v1 as stitch
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    (old, new), _ = _tensor_pair_read_in_a_numpy_process(monkeypatch)
    first, second = (old, new) if old_first else (new, old)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )

    stitched = stitch.DetectionsStitchBlockV1().run(
        reference_image=image,
        predictions=[first, second],
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]
    [agreed] = consensus.DetectionsConsensusBlockV1().run(
        predictions_batches=[[first], [second]],
        required_votes=2,
        class_aware=True,
        iou_threshold=0.3,
        confidence=0.0,
        classes_to_consider=None,
        required_objects=None,
        presence_confidence_aggregation=consensus.AggregationMode.MAX,
        detections_merge_confidence_aggregation=consensus.AggregationMode.AVERAGE,
        detections_merge_coordinates_aggregation=consensus.AggregationMode.AVERAGE,
        detections_merge_mask_aggregation=consensus.MaskAggregationMode.UNION,
    )

    assert stitched.data["detection_id"].tolist() == ["plane0", "plane0"]
    assert "prediction_type" not in stitched.metadata
    assert len(serialise_native_obb(stitched)["predictions"]) == 2
    # Both sources saw the same box, so they agree on one detection.
    assert len(agreed["predictions"]) == 1


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("through_block", [True, False])
def test_numpy_process_drops_a_header_that_states_object_detection(
    monkeypatch, empty, through_block
):
    """The NumPy exit drops the header key whatever it says; see the deserializer."""
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    old, reference, _ = _tensor_carriers_stating_object_detection(empty, through_block)
    assert old.image_metadata["prediction_type"] == "object-detection"
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)

    replayed = deserialize_native_obb("input", old)

    assert isinstance(replayed, sv.Detections)
    assert "prediction_type" not in replayed.metadata
    assert replayed.data["prediction_type"].tolist() == (
        [] if empty else [PREDICTION_TYPE]
    )
    # The source is not modified.
    assert old.image_metadata["prediction_type"] == "object-detection"
    assert serialise_native_obb(replayed) == serialise_native_obb(reference)


def _legacy_and_reference_read_in_a_numpy_process(monkeypatch, through_block):
    """Deserialize a legacy and a current tensor carrier as NumPy carriers.

    The legacy carrier states ``object-detection`` in its header (what tensor
    Perspective Correction gives a carrier without a stated type). The reference
    carrier states the oriented value. Both hold the same row. Returns the two
    NumPy results and the two tensor sources.
    """
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    old, reference, _ = _tensor_carriers_stating_object_detection(False, through_block)
    assert old.image_metadata["prediction_type"] == "object-detection"
    assert reference.image_metadata["prediction_type"] == PREDICTION_TYPE
    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)

    results = [deserialize_native_obb("input", source) for source in (old, reference)]

    assert all(isinstance(result, sv.Detections) for result in results)
    return results, [old, reference]


@pytest.mark.parametrize("through_block", [True, False])
def test_legacy_and_reference_tensor_carriers_merge_in_a_numpy_process(
    monkeypatch, through_block
):
    """A header that says ``object-detection`` must not block a NumPy merge."""
    (old, new), sources = _legacy_and_reference_read_in_a_numpy_process(
        monkeypatch, through_block
    )

    assert set(old.metadata) == set(new.metadata)
    for result in (old, new):
        assert "prediction_type" not in result.metadata
        assert result.data["prediction_type"].tolist() == [PREDICTION_TYPE]
    for first, second in ((old, new), (new, old)):
        merged = sv.Detections.merge([first, second])
        assert merged.data["detection_id"].tolist() == ["plane0", "plane0"]
        assert merged.data["prediction_type"].tolist() == [PREDICTION_TYPE] * 2
        assert "prediction_type" not in merged.metadata
        assert len(serialise_native_obb(merged)["predictions"]) == 2
    # Dropping the header key leaves the wire format as it was.
    serialized = [serialise_native_obb(result) for result in (old, new)]
    assert serialized[0] == serialized[1]
    assert serialized == [serialise_native_obb(source) for source in sources]
    assert "prediction_type" not in serialized[0]
    assert all("prediction_type" not in row for row in serialized[0]["predictions"])
    # The sources still hold what they held.
    assert sources[0].image_metadata["prediction_type"] == "object-detection"
    assert sources[1].image_metadata["prediction_type"] == PREDICTION_TYPE


@pytest.mark.parametrize("through_block", [True, False])
@pytest.mark.parametrize("old_first", [True, False])
def test_legacy_and_reference_tensor_carriers_pass_numpy_stitch_and_consensus(
    monkeypatch, through_block, old_first
):
    """Detections Stitch v1 and Detections Consensus v1 merge carriers directly."""
    from roboflow_workflows.core_steps.fusion.detections_consensus import (
        v1 as consensus,
    )
    from roboflow_workflows.core_steps.fusion.detections_stitch import v1 as stitch
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    (old, new), _ = _legacy_and_reference_read_in_a_numpy_process(
        monkeypatch, through_block
    )
    first, second = (old, new) if old_first else (new, old)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((79, 101, 3), dtype=np.uint8),
    )

    stitched = stitch.DetectionsStitchBlockV1().run(
        reference_image=image,
        predictions=[first, second],
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]
    [agreed] = consensus.DetectionsConsensusBlockV1().run(
        predictions_batches=[[first], [second]],
        required_votes=2,
        class_aware=True,
        iou_threshold=0.3,
        confidence=0.0,
        classes_to_consider=None,
        required_objects=None,
        presence_confidence_aggregation=consensus.AggregationMode.MAX,
        detections_merge_confidence_aggregation=consensus.AggregationMode.AVERAGE,
        detections_merge_coordinates_aggregation=consensus.AggregationMode.AVERAGE,
        detections_merge_mask_aggregation=consensus.MaskAggregationMode.UNION,
    )

    assert stitched.data["detection_id"].tolist() == ["plane0", "plane0"]
    assert "prediction_type" not in stitched.metadata
    assert len(serialise_native_obb(stitched)["predictions"]) == 2
    # Both sources saw the same box, so they agree on one detection.
    assert len(agreed["predictions"]) == 1


def _prediction_types_for_a_custom_python_block(carrier):
    """Read the column a custom Python block sees for a tensor carrier."""
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
        native_detections_to_sv,
    )

    return native_detections_to_sv(carrier).data["prediction_type"].tolist()


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("source", ["model", "workflow input"])
def test_fresh_tensor_carrier_states_its_type_in_the_header_only(
    monkeypatch, empty, source
):
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", True)
    payload = response()
    if empty:
        payload["predictions"] = []
    rows = len(payload["predictions"])

    carrier = (
        native_obb_to_tensor(native_obb_from_inference(payload))
        if source == "model"
        else deserialize_native_obb("input", payload)
    )

    # As ordinary tensor detections: one value per image, none per row.
    assert carrier.image_metadata["prediction_type"] == PREDICTION_TYPE
    assert len(carrier.bboxes_metadata) == rows
    assert all("prediction_type" not in row for row in carrier.bboxes_metadata)
    assert _prediction_types_for_a_custom_python_block(carrier) == (
        [PREDICTION_TYPE] * rows
    )


@pytest.mark.parametrize("empty", [False, True])
def test_perspective_corrected_legacy_carrier_shows_its_header_type_to_custom_blocks(
    monkeypatch, empty
):
    """A per-row value outranks the header where a custom Python block reads it.

    Tensor Perspective Correction gives a carrier without a stated type the
    header value ``object-detection``. Replaying that carrier must not add rows
    that say otherwise.
    """
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import deserialize_native_obb

    monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", True)
    old, reference, _ = _tensor_carriers_stating_object_detection(empty, True)
    rows = 0 if empty else 1
    assert _prediction_types_for_a_custom_python_block(old) == (
        ["object-detection"] * rows
    )

    replayed = deserialize_native_obb("input", old)

    assert replayed.image_metadata["prediction_type"] == "object-detection"
    assert len(replayed.bboxes_metadata) == rows
    assert all("prediction_type" not in row for row in replayed.bboxes_metadata)
    assert _prediction_types_for_a_custom_python_block(replayed) == (
        ["object-detection"] * rows
    )
    assert serialise_native_obb(replayed) == serialise_native_obb(reference)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("stated", [PREDICTION_TYPE, "object-detection"])
@pytest.mark.parametrize("route", ["conversion", "numpy process"])
def test_tensor_to_numpy_to_tensor_keeps_header_and_rows(
    monkeypatch, empty, stated, route
):
    from roboflow_workflows import environment
    from roboflow_workflows.core_steps.common.oriented import (
        deserialize_native_obb,
        native_obb_to_sv,
    )

    source = _carrier_from_before_prediction_type(True, empty, strip=False)
    source.image_metadata["prediction_type"] = stated
    serialized = serialise_native_obb(source)

    if route == "conversion":
        middle = native_obb_to_sv(source)
    else:
        monkeypatch.setattr(environment, "ENABLE_TENSOR_DATA_REPRESENTATION", False)
        middle = deserialize_native_obb("input", source)
    back = native_obb_to_tensor(middle)

    assert isinstance(middle, sv.Detections)
    if route == "numpy process":
        # The NumPy exit of the deserializer drops the header key, so the way
        # back fills in the oriented value, whatever the source header said.
        assert "prediction_type" not in middle.metadata
        expected_header = dict(source.image_metadata, prediction_type=PREDICTION_TYPE)
    else:
        assert middle.metadata["prediction_type"] == stated
        expected_header = source.image_metadata
    assert back.image_metadata == expected_header
    assert len(back.bboxes_metadata) == len(source.bboxes_metadata)
    for row, expected in zip(back.bboxes_metadata, source.bboxes_metadata):
        assert set(row) == set(expected)
        assert "prediction_type" not in row
    assert serialise_native_obb(middle) == serialized
    assert serialise_native_obb(back) == serialized


def test_mixed_prediction_types_reach_a_custom_python_block_complete():
    """Rows that state different types keep a value in every row.

    Only a hand-built carrier has such rows. A column with a gap would show
    ``None`` to a custom Python block for the oriented row.
    """
    from roboflow_workflows.core_steps.common.oriented import (
        assert_native_invariants,
        native_obb_to_sv,
    )

    carrier = native_obb_from_inference(response())
    carrier.data["prediction_type"] = np.asarray([PREDICTION_TYPE, "object-detection"])

    converted = native_obb_to_tensor(carrier)

    expected = [PREDICTION_TYPE, "object-detection"]
    assert [row["prediction_type"] for row in converted.bboxes_metadata] == expected
    assert converted.image_metadata["prediction_type"] == PREDICTION_TYPE
    assert _prediction_types_for_a_custom_python_block(converted) == expected
    assert native_obb_to_sv(converted).data["prediction_type"].tolist() == expected
    assert_native_invariants(converted)
    assert serialise_native_obb(converted) == serialise_native_obb(carrier)
    # The input is not modified.
    assert carrier.data["prediction_type"].tolist() == expected


@pytest.mark.parametrize("header", [None, PREDICTION_TYPE, "object-detection"])
@pytest.mark.parametrize("empty", [False, True])
def test_all_native_prediction_types_reach_a_custom_python_block_from_the_header(
    header, empty
):
    """Rows that all state the native value hold no key; the header speaks."""
    payload = response()
    if empty:
        payload["predictions"] = []
    rows = len(payload["predictions"])
    carrier = native_obb_from_inference(payload)
    assert carrier.data["prediction_type"].tolist() == [PREDICTION_TYPE] * rows
    if header is not None:
        carrier.metadata["prediction_type"] = header

    converted = native_obb_to_tensor(carrier)

    shown = header or PREDICTION_TYPE
    assert converted.image_metadata["prediction_type"] == shown
    assert len(converted.bboxes_metadata) == rows
    assert all("prediction_type" not in row for row in converted.bboxes_metadata)
    assert _prediction_types_for_a_custom_python_block(converted) == [shown] * rows
