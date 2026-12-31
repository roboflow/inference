from datetime import datetime
from unittest.mock import patch

import numpy as np
import pytest
import torch
from streamvision.camera.entities import VideoFrame
from streamvision.stream.entities import ModelConfig

from inference.core.entities.requests.inference import (
    KeypointsDetectionInferenceRequest,
)
from inference.core.entities.responses.inference import (
    KeypointsDetectionInferenceResponse,
)
from inference.core.interfaces.legacy_stream.model_handlers.roboflow_models import (
    default_process_frame,
)
from inference.core.registries.roboflow import get_model_type
from inference.models.vitpose.vitpose import (
    VITPOSE_MODEL_VARIANTS,
    ViTPose,
    resolve_vitpose_checkpoint,
)
from inference_models.entities import ImageDimensions
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import Detections
from inference_models.models.common.roboflow.model_packages import (
    PreProcessingMetadata,
    StaticCropOffset,
)
from inference_models.models.vitpose.vitpose_hf import (
    COCO_PERSON_KEYPOINT_NAMES,
    COCO_PERSON_SKELETON,
)


class _StubViTPoseHF:
    def __init__(self):
        self.class_names = ["person"]
        self.key_points_classes = [list(COCO_PERSON_KEYPOINT_NAMES)]
        self.skeletons = [list(COCO_PERSON_SKELETON)]
        self.last_forward_kwargs = {}

    def pre_process(self, images, **kwargs):
        metadata = [
            PreProcessingMetadata(
                pad_left=0,
                pad_top=0,
                pad_right=0,
                pad_bottom=0,
                original_size=ImageDimensions(
                    height=image.shape[0], width=image.shape[1]
                ),
                size_after_pre_processing=ImageDimensions(
                    height=image.shape[0], width=image.shape[1]
                ),
                inference_size=ImageDimensions(
                    height=image.shape[0], width=image.shape[1]
                ),
                scale_width=1.0,
                scale_height=1.0,
                static_crop_offset=StaticCropOffset(
                    offset_x=0,
                    offset_y=0,
                    crop_width=image.shape[1],
                    crop_height=image.shape[0],
                ),
            )
            for image in images
        ]
        return images, metadata

    def forward(self, pre_processed_images, **kwargs):
        self.last_forward_kwargs = dict(kwargs)
        kp_threshold = float(kwargs.get("key_points_threshold") or 0.0)
        keypoints_list = []
        detections_list = []
        for _ in pre_processed_images:
            xy = torch.tensor(
                [[[10.0 + i, 20.0 + i] for i in range(17)]],
                dtype=torch.float32,
            )
            conf = torch.tensor(
                [[0.9 if i % 2 == 0 else 0.2 for i in range(17)]],
                dtype=torch.float32,
            )
            if kp_threshold > 0.0:
                conf = torch.where(conf >= kp_threshold, conf, torch.zeros_like(conf))
            keypoints_list.append(
                KeyPoints(
                    xy=xy,
                    class_id=torch.tensor([0], dtype=torch.int64),
                    confidence=conf,
                    detection_confidence=torch.tensor([0.95], dtype=torch.float32),
                )
            )
            detections_list.append(
                Detections(
                    xyxy=torch.tensor(
                        [[10.0, 20.0, 110.0, 220.0]], dtype=torch.float32
                    ),
                    class_id=torch.tensor([0], dtype=torch.int64),
                    confidence=torch.tensor([0.95], dtype=torch.float32),
                )
            )
        return keypoints_list, detections_list

    def post_process(self, model_results, pre_processing_meta, **kwargs):
        return model_results

    def __call__(self, images, **kwargs):
        pre_processed, meta = self.pre_process(
            images if isinstance(images, list) else [images],
            **kwargs,
        )
        raw = self.forward(pre_processed, **kwargs)
        return self.post_process(raw, meta, **kwargs)


def _build_stubbed_vitpose(model_id: str = "vitpose/base-simple") -> ViTPose:
    stub = _StubViTPoseHF()
    with patch(
        "inference.models.vitpose.vitpose.ViTPoseHF.from_pretrained",
        return_value=stub,
    ):
        model = ViTPose(
            model_id=model_id,
            detector_model_id=None,
            device="cpu",
        )
    return model


def test_resolve_vitpose_checkpoint_variants() -> None:
    assert (
        resolve_vitpose_checkpoint("vitpose") == VITPOSE_MODEL_VARIANTS["base-simple"]
    )
    assert (
        resolve_vitpose_checkpoint("vitpose/plus-large")
        == "usyd-community/vitpose-plus-large"
    )
    assert (
        resolve_vitpose_checkpoint("custom-org/vitpose-custom")
        == "custom-org/vitpose-custom"
    )

    with pytest.raises(ValueError, match="Unknown ViTPose variant"):
        resolve_vitpose_checkpoint("vitpose/does-not-exist")


def test_get_model_type_resolves_vitpose_without_api_key() -> None:
    assert get_model_type("vitpose", api_key=None) == ("keypoint-detection", "vitpose")
    assert get_model_type("vitpose/plus-base", api_key=None) == (
        "keypoint-detection",
        "vitpose",
    )


def test_vitpose_infer_and_request_response_schema() -> None:
    model = _build_stubbed_vitpose()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    responses = model.infer(image, keypoint_confidence=0.5)

    assert len(responses) == 1
    response = responses[0]
    assert isinstance(response, KeypointsDetectionInferenceResponse)
    assert response.image.width == 320
    assert response.image.height == 240
    assert len(response.predictions) == 1

    pred = response.predictions[0]
    assert pred.class_name == "person"
    assert pred.x == 60.0
    assert pred.y == 120.0
    assert pred.width == 100.0
    assert pred.height == 200.0
    # Only the 9 even-indexed keypoints have confidence 0.9 >= 0.5.
    assert len(pred.keypoints) == 9
    assert pred.keypoints[0].class_name == "nose"

    request = KeypointsDetectionInferenceRequest(
        model_id="vitpose/base-simple",
        image={"type": "numpy_object", "value": image},
        keypoint_confidence=0.5,
    )
    request_response = model.infer_from_request(request)
    assert isinstance(request_response, KeypointsDetectionInferenceResponse)
    assert len(request_response.predictions[0].keypoints) == 9


def test_vitpose_tensor_native_inference() -> None:
    model = _build_stubbed_vitpose()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    keypoints_list, detections_list = model.run_tensor_native_inference(
        [image],
        keypoint_confidence=0.5,
    )

    assert len(keypoints_list) == 1
    assert len(detections_list) == 1
    assert keypoints_list[0].xy.shape == (1, 17, 2)
    assert detections_list[0].xyxy.shape == (1, 4)


def test_vitpose_loads_default_rfdetr_large_detector_via_auto_model() -> None:
    fake_detector = object()
    stub_pose = _StubViTPoseHF()

    with (
        patch(
            "inference.models.vitpose.vitpose.AutoModel.from_pretrained",
            return_value=fake_detector,
        ) as mock_auto_model,
        patch(
            "inference.models.vitpose.vitpose.ViTPoseHF.from_pretrained",
            return_value=stub_pose,
        ) as mock_vitpose_hf,
    ):
        model = ViTPose(model_id="vitpose/plus-base", device="cpu")

    assert model.task_type == "keypoint-detection"
    assert mock_auto_model.call_args.kwargs["model_id_or_path"] == "rfdetr-large"
    assert mock_vitpose_hf.call_args.args[0] == "usyd-community/vitpose-plus-base"
    assert mock_vitpose_hf.call_args.kwargs["detector_model"] is fake_detector
    assert mock_vitpose_hf.call_args.kwargs["detector_model_id"] is None


def test_vitpose_works_with_inference_pipeline_default_process_frame() -> None:
    model = _build_stubbed_vitpose()
    frame = VideoFrame(
        image=np.zeros((240, 320, 3), dtype=np.uint8),
        frame_id=1,
        frame_timestamp=datetime.now(),
        fps=30.0,
    )
    config = ModelConfig.init(confidence=0.4)

    serialized = default_process_frame(
        video_frame=[frame],
        model=model,
        inference_config=config,
    )

    assert len(serialized) == 1
    assert serialized[0]["image"] == {"width": 320, "height": 240}
    assert len(serialized[0]["predictions"]) == 1
    assert serialized[0]["predictions"][0]["class"] == "person"
    assert len(serialized[0]["predictions"][0]["keypoints"]) == 17
