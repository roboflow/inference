"""Regression tests for the background color annotator."""

import cv2
import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.visualizations.common.annotators.background_color import (
    BackgroundColorAnnotator,
)


@pytest.mark.parametrize("opacity", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("case", ["overlap", "disjoint", "black", "empty", "blank"])
def test_background_matches_per_mask_copy(case, opacity):
    rng = np.random.default_rng(9)
    scene = rng.integers(0, 256, size=(39, 57, 3), dtype=np.uint8)
    if case == "black":
        scene.fill(0)

    count = 0 if case == "empty" else 2
    masks = np.zeros((count, 39, 57), dtype=bool)
    if case not in ("empty", "blank"):
        masks[0, 2:24, :29] = True
        start = 30 if case == "disjoint" else 19
        masks[1, 13:35, start:48] = True

    detections = sv.Detections(xyxy=np.zeros((count, 4)), mask=masks)
    original = scene.copy()
    original_masks = masks.copy()
    color = sv.Color.RED
    expected = cv2.addWeighted(
        scene, 1 - opacity, np.full_like(scene, color.as_bgr()), opacity, 0
    )
    for mask in masks:
        expected[mask] = scene[mask]

    actual = BackgroundColorAnnotator(color=color, opacity=opacity).annotate(
        scene=scene, detections=detections
    )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(scene, original)
    np.testing.assert_array_equal(masks, original_masks)
    assert not np.shares_memory(scene, actual)


@pytest.mark.parametrize("force_box", [True, False])
def test_background_restores_boxes_when_masks_are_absent_or_ignored(force_box):
    scene = np.full((5, 7, 3), 255, dtype=np.uint8)
    detections = sv.Detections(
        xyxy=np.array([[2, 1, 5, 4]]),
        mask=np.zeros((1, 5, 7), dtype=bool) if force_box else None,
    )
    expected = np.zeros_like(scene)
    expected[1:4, 2:5] = 255

    actual = BackgroundColorAnnotator(opacity=1.0, force_box=force_box).annotate(
        scene=scene, detections=detections
    )

    np.testing.assert_array_equal(actual, expected)
