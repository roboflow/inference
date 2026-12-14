"""Tensor-native sibling of the partial-skeleton tests in ``test_keypoints.py``.

The tensor Keypoint Visualization renders ``KeyPoints.to_supervision()`` directly, so
it depends on the native ``KeyPoints`` keeping skeleton slots. Locally executed models
emit the full skeleton; remotely executed model steps, the rollup block and the
dynamic-block boundary rebuild ``KeyPoints`` through ``build_native_key_points``.
"""

from types import SimpleNamespace
from typing import Optional

import numpy as np
from roboflow_workflows.core_steps.common.keypoints import COCO_KEYPOINT_NAMES
from roboflow_workflows.core_steps.common.tensor_native import (
    native_detections_from_inference_predictions,
)
from roboflow_workflows.core_steps.models.roboflow.keypoint_detection.v1_tensor import (
    _attach_remote_keypoints_to_bboxes_metadata,
    _native_key_points_from_inference_predictions,
)
from roboflow_workflows.core_steps.visualizations.keypoint.v1_tensor import (
    KeypointVisualizationBlockV1,
    _is_skeleton_known_not_to_be_coco,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)


def _remote_pose_response(keypoints: list) -> list:
    return [
        {
            "x": 250,
            "y": 250,
            "width": 400,
            "height": 400,
            "confidence": 0.9,
            "class": "person",
            "class_id": 0,
            "keypoints": [
                {
                    "x": 100.0 + 10 * class_id,
                    "y": 100.0 + 20 * class_id,
                    "confidence": 0.9,
                    "class": class_name,
                    "class_id": class_id,
                }
                for class_id, class_name in keypoints
            ],
        }
    ]


def _render_edges(
    response: list,
    edges: Optional[list] = None,
    block: Optional[KeypointVisualizationBlockV1] = None,
    annotator_type: str = "edge",
    with_detections: bool = False,
) -> np.ndarray:
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some"),
        numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
    )
    key_points = _native_key_points_from_inference_predictions(
        detection_dicts=response, image_metadata={}
    )
    detections = None
    if with_detections:
        detections = native_detections_from_inference_predictions(
            image=image, predictions=response, prediction_type="keypoint-detection"
        )
        _attach_remote_keypoints_to_bboxes_metadata(
            detections=detections, detection_dicts=response
        )
    output = (block or KeypointVisualizationBlockV1()).run(
        image=image,
        predictions=(key_points, detections),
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


def test_tensor_keypoint_visualization_draws_edges_for_upper_body_only() -> None:
    # given: a remotely executed model step returned only COCO keypoints 0-10
    response = _remote_pose_response([(i, COCO_KEYPOINT_NAMES[i]) for i in range(11)])

    # when
    rendered = _render_edges(response)

    # then
    assert rendered.any(), "upper-body edges must be drawn"


def test_tensor_keypoint_visualization_does_not_draw_coco_bones_for_other_order() -> (
    None
):
    # given: a custom skeleton that reuses COCO names but numbers them differently
    response = _remote_pose_response([(0, "left_eye"), (1, "right_eye"), (2, "nose")])

    # when
    rendered = _render_edges(response)

    # then: no default skeleton for three keypoints, so nothing is drawn
    assert not rendered.any()


def test_tensor_keypoint_visualization_draws_nothing_when_no_instance_has_keypoints() -> (
    None
):
    # given: a remotely executed model step left out every keypoint
    response = _remote_pose_response([])

    # when
    rendered = _render_edges(response, edges=[(1, 2), (2, 3)])

    # then
    assert not rendered.any()


def test_tensor_keypoint_visualization_skips_edges_to_a_vertex_no_instance_has() -> (
    None
):
    # given: no instance has the last vertex of a three-vertex skeleton
    response = _remote_pose_response([(0, "tip"), (1, "joint")])

    # when
    rendered = _render_edges(response, edges=[(1, 2), (2, 3)])

    # then: the first edge is drawn as if the second were not there
    assert rendered.any()
    assert np.array_equal(rendered, _render_edges(response, edges=[(1, 2)]))


def test_tensor_keypoint_visualization_draws_the_edges_given_to_each_run() -> None:
    # given: one block drawing the same keypoints with other edges, as a compiled
    # workflow does when its edges come from a runtime input
    block = KeypointVisualizationBlockV1()
    response = _remote_pose_response([(0, "tip"), (1, "joint"), (2, "base")])
    _render_edges(response, edges=[(1, 2)], block=block)

    # when
    rendered = _render_edges(response, edges=[(2, 3)], block=block)

    # then
    assert np.array_equal(rendered, _render_edges(response, edges=[(2, 3)]))
    assert not np.array_equal(rendered, _render_edges(response, edges=[(1, 2)]))


def _skeleton_response(keypoint_names: list) -> list:
    response = _remote_pose_response(list(enumerate(keypoint_names)))
    return response


def test_tensor_keypoint_visualization_draws_vertices_for_17_keypoints_other_than_coco() -> (
    None
):
    # given
    response = _skeleton_response([f"kp_{i}" for i in range(17)])

    # when
    rendered = _render_edges(response, with_detections=True)

    # then
    assert rendered.any()
    assert np.array_equal(
        rendered,
        _render_edges(response, annotator_type="vertex", with_detections=True),
    )


def test_tensor_keypoint_visualization_draws_vertices_for_skeleton_without_default_edges() -> (
    None
):
    # given
    response = _skeleton_response([f"kp_{i}" for i in range(133)])

    # when
    rendered = _render_edges(response, with_detections=True)

    # then
    assert rendered.any()
    assert np.array_equal(
        rendered,
        _render_edges(response, annotator_type="vertex", with_detections=True),
    )


def test_tensor_keypoint_visualization_draws_coco_bones_for_coco_skeleton() -> None:
    # given
    response = _skeleton_response(list(COCO_KEYPOINT_NAMES))

    # when
    rendered = _render_edges(response, with_detections=True)

    # then
    assert rendered.any()
    assert not np.array_equal(
        rendered,
        _render_edges(response, annotator_type="vertex", with_detections=True),
    )


def test_tensor_keypoint_visualization_draws_given_edges_for_skeleton_other_than_coco() -> (
    None
):
    # given
    response = _skeleton_response([f"kp_{i}" for i in range(17)])

    # when
    rendered = _render_edges(response, edges=[(1, 2)], with_detections=True)

    # then
    assert not np.array_equal(
        rendered,
        _render_edges(response, annotator_type="vertex", with_detections=True),
    )


def test_tensor_keypoint_visualization_keeps_default_skeleton_without_detections() -> (
    None
):
    # given
    response = _skeleton_response([f"kp_{i}" for i in range(17)])

    # when
    rendered = _render_edges(response)

    # then
    assert rendered.any()
    assert not np.array_equal(
        rendered, _render_edges(response, annotator_type="vertex")
    )


def test_tensor_keypoint_visualization_skips_bbox_metadata_entries_that_are_not_dicts() -> (
    None
):
    # given
    detections = SimpleNamespace(bboxes_metadata=[None])

    # when
    result = _is_skeleton_known_not_to_be_coco(detections)

    # then
    assert result is False
