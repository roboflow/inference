from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import numpy as np
import pytest
import torch

from inference_models.errors import CorruptedModelPackageError, ModelInputError
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.models.auto_loaders.models_registry import (
    KEYPOINT_DETECTION_TASK,
    resolve_model_class,
)
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)
from inference_models.models.vitpose.vitpose_hf import (
    COCO_PERSON_KEYPOINT_NAMES,
    COCO_PERSON_SKELETON,
    ViTPoseHF,
    _resolve_download_lock,
    _xyxy_to_xywh,
)


class _FakeDetector(ObjectDetectionModel):
    def __init__(
        self,
        class_names: List[str],
        outputs_per_image: List[Detections],
    ):
        self._class_names = class_names
        self._outputs_per_image = outputs_per_image
        self.calls: List[dict] = []

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **kwargs):
        raise NotImplementedError

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    def pre_process(self, images, **kwargs):
        return images, []

    def forward(self, pre_processed_images, **kwargs):
        self.calls.append(
            {
                "num_images": len(pre_processed_images),
                "kwargs": kwargs,
            }
        )
        return self._outputs_per_image[: len(pre_processed_images)]

    def post_process(self, model_results, pre_processing_meta, **kwargs):
        return model_results


class _FakePoseModel:
    def __init__(self, num_experts: int = 1, num_labels: int = 17):
        self.config = SimpleNamespace(
            num_labels=num_labels,
            id2label={index: f"kp_{index}" for index in range(num_labels)},
            backbone_config=SimpleNamespace(num_experts=num_experts),
        )
        self.forward_calls: List[dict] = []

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        self.forward_calls.append(kwargs)
        batch_size = kwargs["pixel_values"].shape[0]
        return SimpleNamespace(
            heatmaps=torch.zeros((batch_size, self.config.num_labels, 64, 48))
        )


class _FakePoseProcessor:
    def __init__(self, num_keypoints: int = 17, score_value: float = 0.85):
        self._num_keypoints = num_keypoints
        self._score_value = score_value
        self.preprocess_calls: List[dict] = []
        self.postprocess_calls: List[dict] = []

    def __call__(self, images, boxes, return_tensors="pt"):
        self.preprocess_calls.append(
            {
                "num_images": len(images),
                "boxes": boxes,
            }
        )
        total_boxes = sum(len(image_boxes) for image_boxes in boxes)
        return {
            "pixel_values": torch.zeros((total_boxes, 3, 256, 192), dtype=torch.float32)
        }

    def post_process_pose_estimation(self, outputs, boxes):
        self.postprocess_calls.append({"boxes": boxes})
        per_image_results = []
        for image_boxes in boxes:
            image_poses = []
            for box in image_boxes:
                x, y, width, height = box
                keypoints = torch.tensor(
                    [
                        [x + (index + 1) * width / 20.0, y + height / 2.0]
                        for index in range(self._num_keypoints)
                    ],
                    dtype=torch.float32,
                )
                scores = torch.linspace(
                    0.1,
                    self._score_value,
                    steps=self._num_keypoints,
                    dtype=torch.float32,
                )
                labels = torch.arange(self._num_keypoints, dtype=torch.long)
                image_poses.append(
                    {
                        "keypoints": keypoints,
                        "scores": scores,
                        "labels": labels,
                        "bbox": torch.tensor(box, dtype=torch.float32),
                    }
                )
            per_image_results.append(image_poses)
        return per_image_results


def test_vitpose_registered_in_models_registry() -> None:
    resolved_cls = resolve_model_class(
        model_architecture="vitpose",
        task_type=KEYPOINT_DETECTION_TASK,
        backend=BackendType.HF,
    )

    assert resolved_cls is ViTPoseHF


def test_xyxy_to_xywh_conversion() -> None:
    boxes = np.array([[10.0, 20.0, 110.0, 220.0]], dtype=np.float32)

    converted = _xyxy_to_xywh(boxes)

    assert converted == [[10.0, 20.0, 100.0, 200.0]]


def test_two_stage_filters_rfdetr_person_class_and_handles_empty_frames() -> None:
    # RF-DETR COCO labels put "background" at 0 and "person" at 1.
    det_image_0 = Detections(
        xyxy=torch.tensor(
            [
                [10.0, 20.0, 110.0, 220.0],
                [5.0, 5.0, 50.0, 50.0],
                [200.0, 30.0, 260.0, 180.0],
            ],
            dtype=torch.float32,
        ),
        class_id=torch.tensor([1, 2, 1], dtype=torch.int64),
        confidence=torch.tensor([0.92, 0.99, 0.81], dtype=torch.float32),
    )
    det_image_1 = Detections(
        xyxy=torch.tensor([[1.0, 2.0, 30.0, 40.0]], dtype=torch.float32),
        class_id=torch.tensor([2], dtype=torch.int64),
        confidence=torch.tensor([0.95], dtype=torch.float32),
    )
    detector = _FakeDetector(
        class_names=["background", "person", "car"],
        outputs_per_image=[det_image_0, det_image_1],
    )
    pose_model = _FakePoseModel(num_experts=1)
    pose_processor = _FakePoseProcessor()

    model = ViTPoseHF(
        pose_model=pose_model,
        pose_processor=pose_processor,
        detector_model=detector,
        device=torch.device("cpu"),
    )
    batch = [
        np.zeros((240, 320, 3), dtype=np.uint8),
        np.zeros((240, 320, 3), dtype=np.uint8),
    ]

    keypoints_list, detections_list = model(batch, confidence=0.5)

    assert model.class_names == ["person"]
    assert model.key_points_classes == [COCO_PERSON_KEYPOINT_NAMES]
    assert model.skeletons == [COCO_PERSON_SKELETON]
    assert len(keypoints_list) == 2
    assert len(detections_list) == 2

    # Image 0 has 2 people (the "car" at index 1 was dropped).
    assert len(keypoints_list[0]) == 2
    assert keypoints_list[0].xy.shape == (2, 17, 2)
    assert keypoints_list[0].confidence.shape == (2, 17)
    assert torch.all(keypoints_list[0].class_id == 0)
    assert detections_list[0].xyxy.shape == (2, 4)
    assert torch.allclose(
        detections_list[0].confidence,
        torch.tensor([0.92, 0.81]),
    )

    # Image 1 had no person detections; ViTPose only processed image 0.
    assert len(keypoints_list[1]) == 0
    assert keypoints_list[1].xy.shape == (0, 17, 2)
    assert detections_list[1].xyxy.shape == (0, 4)
    assert pose_processor.preprocess_calls[0]["num_images"] == 1
    assert "dataset_index" not in pose_model.forward_calls[0]


def test_external_boxes_override_skips_stage1_detector() -> None:
    detector = _FakeDetector(
        class_names=["background", "person"],
        outputs_per_image=[],
    )
    pose_model = _FakePoseModel(num_experts=1)
    pose_processor = _FakePoseProcessor()

    model = ViTPoseHF(
        pose_model=pose_model,
        pose_processor=pose_processor,
        detector_model=detector,
        device=torch.device("cpu"),
    )
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    keypoints_list, detections_list = model(
        image,
        boxes=[[[20.0, 30.0, 120.0, 180.0]]],
    )

    assert len(detector.calls) == 0
    assert pose_processor.preprocess_calls[0]["boxes"] == [[[20.0, 30.0, 100.0, 150.0]]]
    assert len(keypoints_list[0]) == 1
    assert detections_list[0].xyxy.tolist() == [[20.0, 30.0, 120.0, 180.0]]


def test_detectorless_mode_falls_back_to_full_image_crop() -> None:
    pose_model = _FakePoseModel(num_experts=1)
    pose_processor = _FakePoseProcessor()

    model = ViTPoseHF(
        pose_model=pose_model,
        pose_processor=pose_processor,
        detector_model=None,
        device=torch.device("cpu"),
    )
    image = np.zeros((180, 240, 3), dtype=np.uint8)

    keypoints_list, detections_list = model(image)

    assert pose_processor.preprocess_calls[0]["boxes"] == [[[0.0, 0.0, 240.0, 180.0]]]
    assert len(keypoints_list[0]) == 1
    assert detections_list[0].xyxy.tolist() == [[0.0, 0.0, 240.0, 180.0]]


def test_vitpose_plus_moe_passes_dataset_index() -> None:
    pose_model = _FakePoseModel(num_experts=6)
    pose_processor = _FakePoseProcessor()

    model = ViTPoseHF(
        pose_model=pose_model,
        pose_processor=pose_processor,
        detector_model=None,
        device=torch.device("cpu"),
        dataset_index=0,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    model(
        image,
        boxes=[[[0.0, 0.0, 40.0, 80.0], [50.0, 10.0, 90.0, 90.0]]],
        dataset_index=0,
    )

    dataset_index = pose_model.forward_calls[0]["dataset_index"]
    assert dataset_index.shape == (2,)
    assert dataset_index.dtype == torch.long
    assert torch.all(dataset_index == 0)


def test_keypoint_threshold_zeroes_low_confidence_keypoints() -> None:
    pose_model = _FakePoseModel(num_experts=1)
    pose_processor = _FakePoseProcessor(score_value=0.9)

    model = ViTPoseHF(
        pose_model=pose_model,
        pose_processor=pose_processor,
        detector_model=None,
        device=torch.device("cpu"),
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    keypoints_list, _ = model(image, key_points_threshold=0.5)
    kp: KeyPoints = keypoints_list[0]
    sv_kp = kp.to_supervision()

    assert kp.confidence.shape == (1, 17)
    assert bool((kp.confidence == 0.0).any())
    assert bool((kp.confidence >= 0.5).any())
    assert sv_kp.xy.shape == (1, 17, 2)


def test_external_boxes_length_mismatch_raises() -> None:
    model = ViTPoseHF(
        pose_model=_FakePoseModel(),
        pose_processor=_FakePoseProcessor(),
        detector_model=None,
        device=torch.device("cpu"),
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ModelInputError):
        model(image, boxes=[])


def test_from_pretrained_accepts_detector_dependency_and_rejects_invalid() -> None:
    fake_detector = _FakeDetector(class_names=["person"], outputs_per_image=[])
    fake_pose = _FakePoseModel()
    fake_processor = _FakePoseProcessor()

    with (
        patch(
            "inference_models.models.vitpose.vitpose_hf.VitPoseForPoseEstimation.from_pretrained",
            return_value=fake_pose,
        ),
        patch(
            "inference_models.models.vitpose.vitpose_hf.AutoImageProcessor.from_pretrained",
            return_value=fake_processor,
        ),
    ):
        model = ViTPoseHF.from_pretrained(
            "usyd-community/vitpose-base-simple",
            device=torch.device("cpu"),
            model_dependencies={"detector": fake_detector},
        )
        assert model._detector_model is fake_detector

        with pytest.raises(CorruptedModelPackageError):
            ViTPoseHF.from_pretrained(
                "usyd-community/vitpose-base-simple",
                device=torch.device("cpu"),
                model_dependencies={"detector": object()},
            )


def test_resolve_download_lock_uses_filelock_only_when_online(tmp_path) -> None:
    from filelock import FileLock

    offline_lock = _resolve_download_lock(
        model_name_or_path="usyd-community/vitpose-base-simple",
        cache_dir=tmp_path / "readonly-cache",
        local_files_only=True,
    )
    assert not isinstance(offline_lock, FileLock)
    assert not (tmp_path / "readonly-cache").exists()

    online_lock = _resolve_download_lock(
        model_name_or_path="usyd-community/vitpose-base-simple",
        cache_dir=tmp_path / "writable-cache",
        local_files_only=False,
    )
    assert isinstance(online_lock, FileLock)
    assert (tmp_path / "writable-cache" / ".locks").is_dir()
