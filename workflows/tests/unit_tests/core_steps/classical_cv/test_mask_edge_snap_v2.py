from typing import Callable, Dict, Tuple

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap._edge_snapping import (
    _snap_points,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1 import (
    MaskEdgeSnapBlockV1,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1_tensor import (
    MaskEdgeSnapBlockV1 as MaskEdgeSnapBlockV1Tensor,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v2 import (
    MaskEdgeSnapBlockV2,
    MaskEdgeSnapManifest,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v2_tensor import (
    MaskEdgeSnapBlockV2 as MaskEdgeSnapBlockV2Tensor,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v2_tensor import (
    MaskEdgeSnapManifest as MaskEdgeSnapManifestTensor,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import torch_mask_to_coco_rle

SnapMasks = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]


def _run(block, *, image: np.ndarray, segmentation) -> Tuple[np.ndarray, np.ndarray]:
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=image,
        ),
        segmentation=segmentation,
        pixel_tolerance=15,
        sigma=1.0,
        min_contour_area=50.0,
        dilation_iterations=2,
        boundary_band_width=15,
        adaptive_window_size=41,
    )
    snapped_masks = np.asarray(output["refined_segmentation"].mask)
    edges = np.asarray(output["edges"].mask)

    return snapped_masks, edges


def _to_sv_detections(masks: np.ndarray) -> sv.Detections:
    return sv.Detections(
        xyxy=sv.mask_to_xyxy(masks=masks),
        mask=masks,
        confidence=np.ones(len(masks)),
        class_id=np.zeros(len(masks), dtype=int),
    )


@pytest.fixture(params=["numpy", "tensor", "tensor_rle"])
def snap_masks(request: pytest.FixtureRequest) -> SnapMasks:
    def snap(image: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if request.param == "numpy":
            return _run(
                MaskEdgeSnapBlockV2(),
                image=image,
                segmentation=_to_sv_detections(masks),
            )

        native_masks = torch.from_numpy(masks)
        if request.param == "tensor_rle":
            native_masks = InstancesRLEMasks.from_coco_rle_masks(
                masks.shape[1:], [torch_mask_to_coco_rle(mask) for mask in native_masks]
            )
        segmentation = InstanceDetections(
            xyxy=torch.from_numpy(sv.mask_to_xyxy(masks=masks)),
            class_id=torch.zeros(len(masks), dtype=torch.long),
            confidence=torch.ones(len(masks)),
            mask=native_masks,
        )

        return _run(MaskEdgeSnapBlockV2Tensor(), image=image, segmentation=segmentation)

    return snap


@pytest.mark.parametrize("manifest", [MaskEdgeSnapManifest, MaskEdgeSnapManifestTensor])
def test_mask_edge_snap_v2_manifest(manifest) -> None:
    result = manifest.model_validate(
        {
            "type": "roboflow_core/mask_edge_snap@v2",
            "name": "mask_edge_snap",
            "image": "$inputs.image",
            "segmentation": "$steps.segmentation_model.predictions",
        }
    )

    assert result.type == "roboflow_core/mask_edge_snap@v2"


def test_mask_edge_snap_v2_keeps_holes_when_image_has_no_edges(
    snap_masks: SnapMasks,
) -> None:
    # given
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=bool)
    mask[8:88, 8:88] = True
    mask[16:40, 16:40] = False
    mask[48:80, 16:80] = False
    mask[56:72, 30:60] = True  # separate region inside the second hole
    mask[100:120, 20:100] = True

    # when
    snapped_masks, _ = snap_masks(image, mask[None])

    # then
    np.testing.assert_array_equal(snapped_masks, mask[None])


def test_mask_edge_snap_v2_snaps_hole_to_image_edge(snap_masks: SnapMasks) -> None:
    # given
    washer = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(washer, center=(150, 150), radius=120, color=1, thickness=-1)
    cv2.circle(washer, center=(150, 150), radius=60, color=0, thickness=-1)
    image = np.where(washer[..., None], 170, 60).astype(np.uint8).repeat(3, axis=2)
    # Prediction that is 6 px too thin on both sides.
    predicted_mask = cv2.erode(washer, np.ones((13, 13), dtype=np.uint8)) > 0

    # when
    snapped_masks, _ = snap_masks(image, predicted_mask[None])

    # then
    assert not snapped_masks[0, 150, 150]
    assert snapped_masks[0].sum() == pytest.approx(washer.sum(), rel=0.03)


def test_mask_edge_snap_v2_matches_v1_for_masks_without_holes(
    snap_masks: SnapMasks,
) -> None:
    # given
    objects = np.zeros((2, 200, 300), dtype=np.uint8)
    cv2.circle(objects[0], center=(80, 100), radius=50, color=1, thickness=-1)
    cv2.rectangle(objects[1], pt1=(170, 50), pt2=(260, 150), color=1, thickness=-1)
    image = np.where(objects.any(axis=0), 170, 60).astype(np.uint8)
    image = np.repeat(image[..., None], 3, axis=2)
    cv2.circle(image, center=(215, 145), radius=2, color=(255, 255, 255), thickness=-1)
    kernel = np.ones((9, 9), dtype=np.uint8)
    masks = np.stack([cv2.erode(mask, kernel) > 0 for mask in objects])

    # when
    expected_masks, expected_edges = _run(
        MaskEdgeSnapBlockV1(), image=image, segmentation=_to_sv_detections(masks)
    )
    snapped_masks, edges = snap_masks(image, masks)

    # then
    assert not np.array_equal(expected_masks, masks)
    np.testing.assert_array_equal(snapped_masks, expected_masks)
    np.testing.assert_array_equal(edges, expected_edges)


def test_mask_edge_snap_v2_matches_v1_for_0_255_masks() -> None:
    # given
    image = np.full((300, 300, 3), 60, dtype=np.uint8)
    cv2.circle(image, (150, 150), 120, color=(170, 170, 170), thickness=-1)
    cv2.circle(image, (150, 150), 40, color=(60, 60, 60), thickness=-1)
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(mask, (150, 150), 116, color=255, thickness=-1)
    segmentation = InstanceDetections(
        xyxy=torch.tensor([[34.0, 34.0, 266.0, 266.0]]),
        class_id=torch.zeros(1, dtype=torch.long),
        confidence=torch.ones(1),
        mask=torch.from_numpy(mask[None]),
    )

    # when
    expected_masks, expected_edges = _run(
        MaskEdgeSnapBlockV1Tensor(), image=image, segmentation=segmentation
    )
    snapped_masks, edges = _run(
        MaskEdgeSnapBlockV2Tensor(), image=image, segmentation=segmentation
    )

    # then
    np.testing.assert_array_equal(snapped_masks, expected_masks)
    np.testing.assert_array_equal(edges, expected_edges)


def test_mask_edge_snap_v2_matches_v1_at_large_coordinates() -> None:
    # given
    width = 32000
    center = (width - 70, 60)
    image = np.full((120, width, 3), 60, dtype=np.uint8)
    cv2.ellipse(image, center, (50, 38), 17, 0, 360, (170, 170, 170), -1)
    mask = np.zeros((120, width), dtype=np.uint8)
    cv2.ellipse(mask, center, (44, 32), 17, 0, 360, 1, -1)
    segmentation = _to_sv_detections(mask[None] > 0)

    # when
    expected_masks, _ = _run(
        MaskEdgeSnapBlockV1(), image=image, segmentation=segmentation
    )
    snapped_masks, _ = _run(
        MaskEdgeSnapBlockV2(), image=image, segmentation=segmentation
    )

    # then
    np.testing.assert_array_equal(snapped_masks, expected_masks)


@pytest.mark.parametrize(
    "tolerance, edge_strengths, expected_y",
    [
        (3, {7: 4.0, 13: 4.0}, 7),
        (3, {11: 2.0, 8: 3.0}, 8),
        (3, {9: 2.0, 8: 3.0, 7: 6.0}, 9),
        (3, {9: 2.0, 7: 7.0}, 7),
        (3, {10: 9.0, 8: 3.0}, 8),
        (3, {}, 10),
        (0, {9: 2.0}, 10),
    ],
    ids=[
        "equal_on_both_sides",
        "equal_but_farther_outside",
        "equal_near_and_far",
        "far_edge_scores_higher",
        "edge_under_the_point_is_ignored",
        "no_edges",
        "zero_tolerance",
    ],
)
def test_snap_points_picks_edge_by_score_then_by_search_order(
    tolerance: int, edge_strengths: Dict[int, float], expected_y: int
) -> None:
    # given
    mask = np.zeros((41, 41), dtype=np.uint8)
    mask[10:31, 10:31] = 1
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    points = contours[0].reshape(-1, 2).astype(np.float32)
    top_edge_point = np.flatnonzero((points == (20, 10)).all(axis=1))[0]
    edge_strength = np.zeros((41, 41), dtype=np.float32)
    for y, strength in edge_strengths.items():
        edge_strength[y, 20] = strength

    # when
    snapped_points = _snap_points(
        points, edge_strength=edge_strength, tolerance=tolerance
    )

    # then
    assert snapped_points[top_edge_point].tolist() == [20, expected_y]


@pytest.mark.parametrize("min_contour_area", [0.0, 50.0, 1000.0])
def test_mask_edge_snap_v2_filters_nested_edges_like_v1(
    min_contour_area: float,
) -> None:
    # given
    image = np.full((300, 300, 3), 60, dtype=np.uint8)
    for radius, level in ((130, 170), (90, 60), (40, 170), (4, 60)):
        cv2.circle(image, (150, 150), radius, color=(level,) * 3, thickness=-1)
    parameters = {
        "image": WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=image,
        ),
        "segmentation": sv.Detections.empty(),
        "pixel_tolerance": 15,
        "sigma": 1.0,
        "min_contour_area": min_contour_area,
        "dilation_iterations": 2,
        "boundary_band_width": 15,
        "adaptive_window_size": 41,
    }

    # when
    expected_edges = MaskEdgeSnapBlockV1().run(**parameters)["edges"]
    edges = MaskEdgeSnapBlockV2().run(**parameters)["edges"]

    # then
    np.testing.assert_array_equal(edges.mask, expected_edges.mask)


def test_mask_edge_snap_v2_passes_empty_segmentation_through() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    empty_segmentation = sv.Detections.empty()

    output = MaskEdgeSnapBlockV2().run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=image,
        ),
        segmentation=empty_segmentation,
        pixel_tolerance=15,
        sigma=1.0,
        min_contour_area=50.0,
        dilation_iterations=2,
        boundary_band_width=15,
        adaptive_window_size=41,
    )

    assert output["refined_segmentation"] is empty_segmentation
    assert len(output["edges"]) == 0
