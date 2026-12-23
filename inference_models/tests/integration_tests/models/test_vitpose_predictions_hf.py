from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from inference_models.models.vitpose.vitpose_hf import (
    COCO_PERSON_KEYPOINT_NAMES,
    ViTPoseHF,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
PERSON_IMAGE_PATH = (
    REPO_ROOT / "tests/inference/models_predictions_tests/assets/person_image.jpg"
)


def _load_person_image_bgr() -> np.ndarray:
    image = cv2.imread(str(PERSON_IMAGE_PATH))
    if image is None:
        pytest.skip(f"Sample image not available at {PERSON_IMAGE_PATH}")
    return image


def _assert_anatomical_person_pose(xy: np.ndarray, confidence: np.ndarray) -> None:
    assert xy.shape == (17, 2)
    assert confidence.shape == (17,)
    assert np.all((confidence >= 0.0) & (confidence <= 1.0))

    # Shoulders (5, 6) above hips (11, 12) above knees (13, 14) above ankles (15, 16).
    shoulder_y = float(np.mean(xy[[5, 6], 1]))
    hip_y = float(np.mean(xy[[11, 12], 1]))
    knee_y = float(np.mean(xy[[13, 14], 1]))
    ankle_y = float(np.mean(xy[[15, 16], 1]))
    assert shoulder_y < hip_y < knee_y < ankle_y


@pytest.mark.slow
def test_vitpose_hf_two_stage_and_external_boxes() -> None:
    image_bgr = _load_person_image_bgr()
    model = ViTPoseHF.from_pretrained("usyd-community/vitpose-base-simple")

    key_points_list, detections_list = model(image_bgr, confidence=0.4)

    assert len(key_points_list) == 1
    assert detections_list is not None
    assert len(detections_list) == 1

    key_points = key_points_list[0]
    detections = detections_list[0]
    assert len(key_points) >= 1
    assert len(detections) == len(key_points)
    assert model.class_names == ["person"]
    assert model.key_points_classes == [COCO_PERSON_KEYPOINT_NAMES]

    sv_key_points = key_points.to_supervision()
    assert sv_key_points.xy.shape == (len(key_points), 17, 2)
    assert np.array_equal(
        sv_key_points.visible, key_points.confidence.cpu().numpy() > 0
    )
    _assert_anatomical_person_pose(
        xy=sv_key_points.xy[0],
        confidence=sv_key_points.keypoint_confidence[0],
    )

    # Passing the detected box directly should reproduce identical keypoints.
    first_box = detections.xyxy[0:1].cpu().tolist()
    override_kps, _ = model(image_bgr, boxes=[first_box])
    assert torch.allclose(
        override_kps[0].xy[0].cpu(),
        key_points.xy[0].cpu(),
        atol=1e-3,
    )


@pytest.mark.slow
def test_vitpose_plus_hf_moe_predictions() -> None:
    image_bgr = _load_person_image_bgr()
    model = ViTPoseHF.from_pretrained(
        "usyd-community/vitpose-plus-base",
        detector_model_id=None,
    )

    # Approximate person box on person_image.jpg (640x427).
    person_box = [[[274.0, 160.0, 360.0, 380.0]]]
    key_points_list, detections_list = model(image_bgr, boxes=person_box)

    assert len(key_points_list) == 1
    assert detections_list is not None
    assert len(key_points_list[0]) == 1

    sv_key_points = key_points_list[0].to_supervision()
    _assert_anatomical_person_pose(
        xy=sv_key_points.xy[0],
        confidence=sv_key_points.keypoint_confidence[0],
    )
