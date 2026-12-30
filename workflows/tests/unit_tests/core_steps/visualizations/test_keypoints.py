from typing import Optional

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.keypoints import MAX_KEYPOINT_SLOTS
from roboflow_workflows.core_steps.common.utils import (
    add_inference_keypoints_to_sv_detections,
)
from roboflow_workflows.core_steps.visualizations.keypoint.v1 import (
    COCO_KEYPOINT_NAMES,
    KeypointManifest,
    KeypointVisualizationBlockV1,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

TEST_PREDICTIONS = sv.Detections(
    xyxy=np.array(
        [[615, 16, 1438, 960], [145, 203, 760, 744]],
        dtype=np.float64,
    ),
    class_id=np.array([0, 0]),
    data={
        "keypoints_xy": [
            [
                [1135.0, 301.0],
                [1217.0, 246.0],
                [1072.0, 246.0],
                [1326.0, 291.0],
                [991.0, 290.0],
                [1440.0, 623.0],
                [836.0, 642.0],
                [1440.0, 848.0],
                [714.0, 924.0],
                [1273.0, 624.0],
                [785.0, 863.0],
                [1303.0, 960.0],
                [957.0, 960.0],
                [1098.0, 940.0],
                [798.0, 900.0],
                [1145.0, 926.0],
                [1131.0, 877.0],
            ],
            [
                [547.0, 356.0],
                [589.0, 334.0],
                [504.0, 329.0],
                [636.0, 372.0],
                [444.0, 362.0],
                [690.0, 574.0],
                [358.0, 537.0],
                [722.0, 776.0],
                [196.0, 677.0],
                [689.0, 759.0],
                [325.0, 532.0],
                [623.0, 871.0],
                [419.0, 859.0],
                [575.0, 813.0],
                [365.0, 809.0],
                [484.0, 835.0],
                [406.0, 826.0],
            ],
        ],
        "keypoints_confidence": [
            [
                0.9955374002456665,
                0.9850325584411621,
                0.9924459457397461,
                0.6771311163902283,
                0.8257092237472534,
                0.6847628355026245,
                0.988980770111084,
                0.020470470190048218,
                0.4994047284126282,
                0.10626623034477234,
                0.4919512867927551,
                0.002728283405303955,
                0.013417482376098633,
                0.00026804208755493164,
                0.0010205507278442383,
                0.00011846423149108887,
                0.0002935826778411865,
            ],
            [
                0.9964120388031006,
                0.9867579340934753,
                0.9912893772125244,
                0.7188618779182434,
                0.8569645881652832,
                0.9544534683227539,
                0.9891356229782104,
                0.503325343132019,
                0.8857028484344482,
                0.6204462647438049,
                0.9193166494369507,
                0.13720226287841797,
                0.26782700419425964,
                0.0065190792083740234,
                0.014030814170837402,
                0.001272827386856079,
                0.0018590092658996582,
            ],
        ],
        "keypoints_class_name": [
            [
                "nose",
                "left_eye",
                "right_eye",
                "left_ear",
                "right_ear",
                "left_shoulder",
                "right_shoulder",
                "left_elbow",
                "right_elbow",
                "left_wrist",
                "right_wrist",
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle",
            ],
            [
                "nose",
                "left_eye",
                "right_eye",
                "left_ear",
                "right_ear",
                "left_shoulder",
                "right_shoulder",
                "left_elbow",
                "right_elbow",
                "left_wrist",
                "right_wrist",
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle",
            ],
        ],
    },
)


@pytest.mark.parametrize(
    "type_alias",
    ["roboflow_core/keypoint_visualization@v1", "KeypointVisualization"],
)
@pytest.mark.parametrize("images_field_alias", ["images", "image"])
def test_keypoint_validation_when_valid_manifest_is_given(
    type_alias: str,
    images_field_alias: str,
) -> None:
    # given
    data = {
        "type": type_alias,
        "name": "keypoints1",
        "predictions": "$steps.kp_model.predictions",
        images_field_alias: "$inputs.image",
        "annotator_type": "edge",
        "color": "#A351FB",
        "thickness": 2,
        "radius": 10,
    }

    # when
    result = KeypointManifest.model_validate(data)

    # then
    assert result == KeypointManifest(
        type=type_alias,
        name="keypoints1",
        images="$inputs.image",
        predictions="$steps.kp_model.predictions",
        annotator_type="edge",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )


def test_keypoint_validation_when_invalid_image_is_given() -> None:
    # given
    data = {
        "type": "KeypointVisualization",
        "name": "keypoints1",
        "images": "invalid",
        "predictions": "$steps.kp_model.predictions",
        "annotator_type": "edge",
        "color": "#A351FB",
    }

    # when
    with pytest.raises(ValidationError):
        _ = KeypointManifest.model_validate(data)


def test_keypoint_visualization_block_edge() -> None:
    # given
    block = KeypointVisualizationBlockV1()

    start_image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=TEST_PREDICTIONS,
        copy_image=True,
        annotator_type="edge",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")

    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (1000, 1000, 3)
    # check if the image is modified
    assert not np.array_equal(
        output.get("image").numpy_image, np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    # check that the image is copied
    assert (
        output.get("image").numpy_image.__array_interface__["data"][0]
        != start_image.__array_interface__["data"][0]
    )


def test_keypoint_visualization_block_vertex() -> None:
    # given
    block = KeypointVisualizationBlockV1()

    start_image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=TEST_PREDICTIONS,
        copy_image=True,
        annotator_type="vertex",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")

    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (1000, 1000, 3)
    # check if the image is modified
    assert not np.array_equal(
        output.get("image").numpy_image, np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    # check that the image is copied
    assert (
        output.get("image").numpy_image.__array_interface__["data"][0]
        != start_image.__array_interface__["data"][0]
    )


def test_keypoint_visualization_block_vertex_label() -> None:
    # given
    block = KeypointVisualizationBlockV1()

    start_image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=TEST_PREDICTIONS,
        copy_image=True,
        annotator_type="vertex",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")

    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (1000, 1000, 3)
    # check if the image is modified
    assert not np.array_equal(
        output.get("image").numpy_image, np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    # check that the image is copied
    assert (
        output.get("image").numpy_image.__array_interface__["data"][0]
        != start_image.__array_interface__["data"][0]
    )


def test_keypoint_visualization_block_nocopy() -> None:
    # given
    block = KeypointVisualizationBlockV1()

    start_image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=TEST_PREDICTIONS,
        copy_image=False,
        annotator_type="edge",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")

    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (1000, 1000, 3)
    # check if the image is modified
    assert not np.array_equal(
        output.get("image").numpy_image, np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    # check if the image reference references the same memory space as the start_image
    assert (
        output.get("image").numpy_image.__array_interface__["data"][0]
        == start_image.__array_interface__["data"][0]
    )


def test_keypoint_visualization_block_no_predictions() -> None:
    # given
    block = KeypointVisualizationBlockV1()
    start_image = np.zeros((1000, 1000, 3), dtype=np.uint8)

    empty_predictions = sv.Detections.empty()

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=empty_predictions,
        copy_image=True,
        annotator_type="edge",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")

    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (1000, 1000, 3)

    # check if the image is unchanged since there were no predictions
    assert np.array_equal(
        output.get("image").numpy_image, np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    # check that the image is copied
    assert (
        output.get("image").numpy_image.__array_interface__["data"][0]
        != start_image.__array_interface__["data"][0]
    )


def _partial_pose_predictions(keypoint_ids: list) -> sv.Detections:
    # One detection holding only the given COCO keypoints, stored the way
    # `add_inference_keypoints_to_sv_detections` stores a filtered response:
    # real keypoints first, padding after.
    width = len(keypoint_ids)
    xy = [[100.0 + 10 * i, 100.0 + 20 * i] for i in keypoint_ids]
    return sv.Detections(
        xyxy=np.array([[50, 50, 450, 450]], dtype=np.float64),
        class_id=np.array([0]),
        data={
            "keypoints_xy": np.array([xy], dtype=np.float32).reshape(1, width, 2),
            "keypoints_confidence": np.full((1, width), 0.9, dtype=np.float32),
            "keypoints_class_name": np.array(
                [[COCO_KEYPOINT_NAMES[i] for i in keypoint_ids]], dtype=object
            ),
            "keypoints_class_id": np.array([keypoint_ids], dtype=int),
        },
    )


def test_keypoints_are_placed_by_class_id_when_earlier_keypoints_are_missing() -> None:
    # given: left_eye (1) and left_ear (3) were filtered out by the model
    predictions = _partial_pose_predictions([0, 2, 4, 5, 6])

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert key_points.xy.shape == (1, 17, 2)
    for keypoint_id in [0, 2, 4, 5, 6]:
        assert tuple(key_points.xy[0, keypoint_id]) == (
            100.0 + 10 * keypoint_id,
            100.0 + 20 * keypoint_id,
        )
    for missing_id in [1, 3] + list(range(7, 17)):
        assert tuple(key_points.xy[0, missing_id]) == (0.0, 0.0)
    assert key_points.data["class_name"][0, 2] == "right_eye"
    assert key_points.data["class_name"][0, 1] == ""


def test_keypoint_visualization_block_draws_edges_for_upper_body_only() -> None:
    # given: only the upper body (keypoints 0-10) is in frame for every person,
    # so the stored keypoints never reach the 17 the COCO skeleton lookup needs
    predictions = _partial_pose_predictions(list(range(11)))
    start_image = np.zeros((500, 500, 3), dtype=np.uint8)

    # when
    output = KeypointVisualizationBlockV1().run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=start_image,
        ),
        predictions=predictions,
        copy_image=True,
        annotator_type="edge",
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
    )

    # then
    assert output["image"].numpy_image.any(), "upper-body edges must be drawn"


def _tool_predictions(instances_keypoint_ids: list) -> sv.Detections:
    # Instances of a three-vertex skeleton (tip, joint, base) holding only the
    # given keypoints, stored the way keypoint models and VLM blocks store them.
    names = ["tip", "joint", "base"]
    detections = sv.Detections(
        xyxy=np.array([[50, 50, 450, 450]] * len(instances_keypoint_ids), dtype=float),
        class_id=np.zeros(len(instances_keypoint_ids), dtype=int),
    )
    predictions = add_inference_keypoints_to_sv_detections(
        inference_prediction=[
            {
                "keypoints": [
                    {
                        "x": 100.0 + 100 * keypoint_id,
                        "y": 100.0 + 50 * keypoint_id,
                        "confidence": 1.0,
                        "class": names[keypoint_id],
                        "class_id": keypoint_id,
                    }
                    for keypoint_id in keypoint_ids
                ]
            }
            for keypoint_ids in instances_keypoint_ids
        ],
        detections=detections,
    )
    return predictions


def _render_edges(
    predictions: sv.Detections,
    edges: list,
    block: Optional[KeypointVisualizationBlockV1] = None,
    annotator_type: str = "edge",
) -> np.ndarray:
    output = (block or KeypointVisualizationBlockV1()).run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        predictions=predictions,
        copy_image=True,
        annotator_type=annotator_type,
        color="#A351FB",
        text_color="black",
        text_scale=0.5,
        text_thickness=1,
        text_padding=10,
        thickness=2,
        radius=10,
        edges=edges,
    )
    return output["image"].numpy_image


def test_keypoint_visualization_block_draws_nothing_when_no_instance_has_keypoints() -> (
    None
):
    # given: every keypoint of every instance was left out, so the keypoint
    # arrays have no slot for the edges to name
    predictions = _tool_predictions([[], []])

    # when
    rendered = _render_edges(predictions, edges=[(1, 2), (2, 3)])

    # then
    assert predictions.data["keypoints_xy"].shape == (2, 0, 2)
    assert not rendered.any()


def test_keypoint_visualization_block_skips_edges_to_a_vertex_no_instance_has() -> None:
    # given: no instance has the skeleton's last vertex, so the keypoint arrays
    # end before the vertex the second edge names
    predictions = _tool_predictions([[0, 1], [0, 1]])

    # when
    rendered = _render_edges(predictions, edges=[(1, 2), (2, 3)])

    # then: the first edge is drawn as if the second were not there
    assert rendered.any()
    assert np.array_equal(rendered, _render_edges(predictions, edges=[(1, 2)]))


def test_keypoint_visualization_block_draws_the_edges_given_to_each_run() -> None:
    # given: one block drawing the same keypoints with other edges, as a compiled
    # workflow does when its edges come from a runtime input
    block = KeypointVisualizationBlockV1()
    predictions = _tool_predictions([[0, 1, 2]])
    _render_edges(predictions, edges=[(1, 2)], block=block)

    # when
    rendered = _render_edges(predictions, edges=[(2, 3)], block=block)

    # then
    assert np.array_equal(rendered, _render_edges(predictions, edges=[(2, 3)]))
    assert not np.array_equal(rendered, _render_edges(predictions, edges=[(1, 2)]))


def test_keypoint_visualization_block_does_not_pad_past_the_slot_limit() -> None:
    # given: edges can come from runtime input, so a vertex number must not size
    # the keypoint arrays beyond the per-skeleton slot limit
    predictions = _tool_predictions([[0, 1]])

    # when / then: supervision still rejects the edge
    with pytest.raises(ValueError, match="keypoint range"):
        _render_edges(predictions, edges=[(1, MAX_KEYPOINT_SLOTS + 1)])


def test_keypoints_without_class_ids_are_used_as_stored() -> None:
    # given
    predictions = _partial_pose_predictions([0, 2, 4])
    del predictions.data["keypoints_class_id"]

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert np.array_equal(key_points.xy, predictions.data["keypoints_xy"])


def test_keypoints_of_non_coco_skeleton_are_not_widened_to_coco() -> None:
    # given
    predictions = _partial_pose_predictions([0, 2, 4])
    predictions.data["keypoints_class_name"] = np.array(
        [["tip", "joint", "base"]], dtype=object
    )

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert key_points.xy.shape == (1, 5, 2)
    assert tuple(key_points.xy[0, 4]) == (140.0, 180.0)


def test_keypoints_with_coco_names_out_of_coco_order_are_not_widened() -> None:
    # given: a custom two-point skeleton reusing COCO names at other positions
    predictions = _partial_pose_predictions([0, 1])
    predictions.data["keypoints_class_name"] = np.array(
        [["left_wrist", "right_wrist"]], dtype=object
    )

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then: COCO's first bone would otherwise join the two wrists
    assert key_points.xy.shape == (1, 2, 2)


def test_keypoints_with_class_id_at_the_slot_limit_are_placed() -> None:
    # given: the highest class id a skeleton may use
    predictions = _partial_pose_predictions([0])
    predictions.data["keypoints_class_id"] = np.array(
        [[MAX_KEYPOINT_SLOTS - 1]], dtype=int
    )

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert key_points.xy.shape == (1, MAX_KEYPOINT_SLOTS, 2)
    assert tuple(key_points.xy[0, MAX_KEYPOINT_SLOTS - 1]) == (100.0, 100.0)


def test_keypoints_with_class_id_beyond_the_slot_limit_are_used_as_stored() -> None:
    # given: runtime input can carry any class id; one slot past the limit stays
    # far below the padding cell limit, so only the slot limit stops the widening
    predictions = _partial_pose_predictions([0])
    predictions.data["keypoints_class_id"] = np.array([[MAX_KEYPOINT_SLOTS]], dtype=int)

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert key_points.xy.shape == (1, 1, 2)


def test_padding_slots_are_not_scattered_onto_the_nose() -> None:
    # given: the first person has only nose and right_eye, padded to the batch
    # width with the padding class name and class id 0, like
    # `add_inference_keypoints_to_sv_detections` stores it
    predictions = sv.Detections(
        xyxy=np.array([[50, 50, 450, 450], [10, 10, 40, 40]], dtype=np.float64),
        class_id=np.array([0, 0]),
        data={
            "keypoints_xy": np.array(
                [
                    [[100.0, 100.0], [120.0, 140.0], [0.0, 0.0]],
                    [[200.0, 200.0], [210.0, 220.0], [220.0, 240.0]],
                ],
                dtype=np.float32,
            ),
            "keypoints_confidence": np.array(
                [[0.9, 0.8, 0.0], [0.9, 0.9, 0.9]], dtype=np.float32
            ),
            "keypoints_class_name": np.array(
                [["nose", "right_eye", ""], ["nose", "left_eye", "right_eye"]],
                dtype=object,
            ),
            "keypoints_class_id": np.array([[0, 2, 0], [0, 1, 2]], dtype=int),
        },
    )

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then: the padding row (class id 0) must not overwrite the real nose
    assert key_points.xy.shape == (2, 17, 2)
    assert tuple(key_points.xy[0, 0]) == (100.0, 100.0)
    assert tuple(key_points.xy[0, 2]) == (120.0, 140.0)
    assert tuple(key_points.xy[0, 1]) == (0.0, 0.0)
    assert key_points.data["class_name"][0, 0] == "nose"
    assert key_points.data["class_name"][0, 1] == ""


def test_keypoints_with_negative_class_id_are_used_as_stored() -> None:
    # given
    predictions = _partial_pose_predictions([0, 2])
    predictions.data["keypoints_class_id"] = np.array([[0, -1]], dtype=int)

    # when
    key_points = KeypointVisualizationBlockV1().convert_detections_to_keypoints(
        predictions
    )

    # then
    assert np.array_equal(key_points.xy, predictions.data["keypoints_xy"])


def _skeleton_predictions(keypoint_names: list) -> sv.Detections:
    detections = sv.Detections(
        xyxy=np.array([[10, 10, 490, 490]], dtype=float),
        class_id=np.zeros(1, dtype=int),
    )
    predictions = add_inference_keypoints_to_sv_detections(
        inference_prediction=[
            {
                "keypoints": [
                    {
                        "x": 20.0 + 3 * keypoint_id,
                        "y": 20.0 + 2 * keypoint_id + 5 * (keypoint_id % 3),
                        "confidence": 1.0,
                        "class": keypoint_name,
                        "class_id": keypoint_id,
                    }
                    for keypoint_id, keypoint_name in enumerate(keypoint_names)
                ]
            }
        ],
        detections=detections,
    )
    return predictions


def test_keypoint_visualization_block_draws_vertices_for_17_keypoints_other_than_coco() -> (
    None
):
    # given
    predictions = _skeleton_predictions([f"kp_{i}" for i in range(17)])

    # when
    rendered = _render_edges(predictions, edges=None)

    # then
    assert rendered.any()
    assert np.array_equal(
        rendered, _render_edges(predictions, edges=None, annotator_type="vertex")
    )


def test_keypoint_visualization_block_draws_vertices_for_skeleton_without_default_edges() -> (
    None
):
    # given
    predictions = _skeleton_predictions([f"kp_{i}" for i in range(133)])

    # when
    rendered = _render_edges(predictions, edges=None)

    # then
    assert rendered.any()
    assert np.array_equal(
        rendered, _render_edges(predictions, edges=None, annotator_type="vertex")
    )


def test_keypoint_visualization_block_draws_coco_bones_for_coco_skeleton() -> None:
    # given
    predictions = _skeleton_predictions(list(COCO_KEYPOINT_NAMES))

    # when
    rendered = _render_edges(predictions, edges=None)

    # then
    assert rendered.any()
    assert not np.array_equal(
        rendered, _render_edges(predictions, edges=None, annotator_type="vertex")
    )


def test_keypoint_visualization_block_draws_given_edges_for_skeleton_other_than_coco() -> (
    None
):
    # given
    predictions = _skeleton_predictions([f"kp_{i}" for i in range(17)])

    # when
    rendered = _render_edges(predictions, edges=[(1, 2)])

    # then
    assert not np.array_equal(
        rendered, _render_edges(predictions, edges=None, annotator_type="vertex")
    )


def test_keypoint_visualization_block_keeps_default_skeleton_without_keypoint_class_ids() -> (
    None
):
    # given
    predictions = _skeleton_predictions([f"kp_{i}" for i in range(17)])
    del predictions.data["keypoints_class_id"]

    # when
    rendered = _render_edges(predictions, edges=None)

    # then
    assert rendered.any()
    assert not np.array_equal(
        rendered, _render_edges(predictions, edges=None, annotator_type="vertex")
    )
