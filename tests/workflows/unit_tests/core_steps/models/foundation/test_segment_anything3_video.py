"""Unit tests for the SAM3 Video Tracker workflow block."""

import sys
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import supervision as sv
import torch

from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.core_steps.models.foundation.segment_anything3_video import (
    v1 as sam3_video_module,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything3_video import (
    v1_tensor as sam3_video_tensor_module,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything3_video.v1 import (
    BlockManifest,
    SegmentAnything3VideoBlockV1,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything3_video.v1_tensor import (
    BlockManifest as TensorBlockManifest,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything3_video.v1_tensor import (
    SegmentAnything3VideoBlockV1 as TensorSegmentAnything3VideoBlockV1,
)
from inference.core.workflows.errors import RuntimeInputError
from inference.core.workflows.execution_engine.constants import CLASS_NAMES_KEY
from inference.core.workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)
from inference_models.models.base.object_detection import Detections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import coco_rle_masks_to_numpy_mask
from inference_models.models.sam3_tracker_video.sam3_tracker_video_hf import (
    SAM3TrackerVideo,
)
from inference_models.models.sam3_video.sam3_video_hf import SAM3Video
from tests.workflows.unit_tests.prototypes.platform_client_double import (
    RecordingPlatformClient,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frame(
    video_id: str = "stream-0",
    frame_number: int = 0,
    shape=(120, 160, 3),
    as_tensor: bool = False,
) -> WorkflowImageData:
    image = np.zeros(shape, dtype=np.uint8)
    metadata = VideoMetadata(
        video_identifier=video_id,
        frame_number=frame_number,
        fps=30,
        frame_timestamp=datetime(2024, 1, 1, 0, 0, frame_number % 60),
    )
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=f"{video_id}:{frame_number}"),
        numpy_image=None if as_tensor else image,
        tensor_image=torch.from_numpy(image).permute(2, 0, 1) if as_tensor else None,
        video_metadata=metadata,
    )


@dataclass(frozen=True)
class _FakeFrameResult:
    """Mirrors ``inference_models``' ``SAM3VideoFrameResult`` fields."""

    masks: np.ndarray
    object_ids: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray
    prompt_to_object_ids: Dict[str, List[int]]
    state_dict: dict


class _FakeConceptModel:
    """Stand-in for an ``inference_models.SAM3Video`` instance.

    Each registered concept yields one object with a descending score
    (0.9, 0.8, ...).  From the third processed frame of a session, a
    second instance of the first concept appears, emulating mid-stream
    detection without re-prompting.
    """

    def __init__(self):
        self.calls = []
        self._session_counter = 0

    def prompt(self, image, text, state_dict=None, clear_old_prompts=True):
        self._session_counter += 1
        session = {"id": self._session_counter, "prompts": list(text), "frames": 0}
        self.calls.append(
            (
                "prompt",
                {"text": list(text), "first_pixel": image[0, 0].tolist()},
            )
        )
        return self._step(image, session)

    def track(self, image, state_dict=None):
        assert state_dict is not None, "block must thread state into track"
        session = state_dict["session"]
        self.calls.append(("track", {"session_id": session["id"]}))
        return self._step(image, session)

    def _step(self, image, session) -> _FakeFrameResult:
        session["frames"] += 1
        prompts = session["prompts"]
        object_ids = list(range(len(prompts)))
        prompt_to_object_ids = {p: [i] for i, p in enumerate(prompts)}
        if session["frames"] >= 3 and prompts:
            new_id = len(object_ids)
            object_ids.append(new_id)
            prompt_to_object_ids[prompts[0]].append(new_id)
        n = len(object_ids)
        h, w = image.shape[:2]
        masks = np.zeros((n, h, w), dtype=bool)
        for i in range(n):
            masks[i, i, i] = True
        return _FakeFrameResult(
            masks=masks,
            object_ids=np.asarray(object_ids, dtype=np.int64),
            scores=np.asarray([0.9 - 0.1 * i for i in range(n)], dtype=np.float32),
            boxes=np.tile(
                np.asarray([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32), (n, 1)
            ),
            prompt_to_object_ids=prompt_to_object_ids,
            state_dict={"session": session},
        )


class _FakeVisualModel:
    """Stand-in for the point- and box-prompted SAM3 tracker.

    Like the real session, it numbers its own frames from 0 and emits no mask
    until it reaches the frame the prompt is attached to.
    """

    def __init__(self):
        self.calls = []
        self.frame_shapes = []

    def _result(self, image, object_count, local_frame, seed_frame):
        self.frame_shapes.append(image.shape)
        height, width = image.shape[-2:] if torch.is_tensor(image) else image.shape[:2]
        masks = np.zeros((object_count, height, width), dtype=bool)
        if local_frame >= seed_frame:
            for index in range(object_count):
                masks[index, index, index] = True
        return (
            masks,
            np.arange(object_count, dtype=np.int64),
            {
                "object_count": object_count,
                "local_frame": local_frame,
                "seed_frame": seed_frame,
            },
        )

    def prompt(
        self,
        image,
        bboxes,
        points,
        state_dict=None,
        clear_old_prompts=True,
        frame_idx=0,
        *,
        box=None,
        mask=None,
    ):
        self.calls.append(
            (
                "prompt",
                {
                    "bboxes": list(bboxes),
                    "box": box,
                    "mask": mask,
                    "points": list(points),
                    "frame_idx": frame_idx,
                    "had_prior_state": state_dict is not None,
                    "first_pixel": image[0, 0].tolist(),
                },
            )
        )
        object_count = len(bboxes) + int(
            bool(points) or box is not None or mask is not None
        )
        return self._result(
            image=image,
            object_count=object_count,
            local_frame=0,
            seed_frame=frame_idx,
        )

    def track(self, image, state_dict=None):
        assert state_dict is not None, "block must thread state into track"
        self.calls.append(("track", {"had_prior_state": True}))
        return self._result(
            image=image,
            object_count=state_dict["object_count"],
            local_frame=state_dict["local_frame"] + 1,
            seed_frame=state_dict["seed_frame"],
        )


def _make_block_with_fake_model():
    block = SegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeConceptModel()
    block._model = fake
    block._current_model_id = "sam3video"
    return block, fake


def _make_visual_block_with_fake_model():
    block = SegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeVisualModel()
    block._model = fake
    block._current_model_id = "sam3trackervideo"
    return block, fake


def _make_tensor_visual_block_with_fake_model():
    block = TensorSegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeVisualModel()
    block._model = fake
    block._current_model_id = "sam3trackervideo"
    return block, fake


def _make_box_detections() -> sv.Detections:
    detections = sv.Detections(
        xyxy=np.asarray([[10, 20, 80, 90]], dtype=np.float32),
        confidence=np.asarray([0.91], dtype=np.float32),
        class_id=np.asarray([0], dtype=int),
    )
    detections.data["class_name"] = np.asarray(["vehicle"], dtype=object)
    detections.data["detection_id"] = np.asarray(["det-0"], dtype=object)
    return detections


def _make_tensor_box_detections() -> Detections:
    return Detections(
        xyxy=torch.tensor([[10, 20, 80, 90]], dtype=torch.float32),
        class_id=torch.tensor([0], dtype=torch.int64),
        confidence=torch.tensor([0.91], dtype=torch.float32),
        image_metadata={CLASS_NAMES_KEY: {0: "vehicle"}},
        bboxes_metadata=[{"detection_id": "det-0"}],
    )


def _run_single(block, frame, class_names=("person",), threshold=0.0):
    return block.run(
        images=[frame],
        class_names=list(class_names),
        model_id="sam3video",
        threshold=threshold,
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_parses_valid_config():
    data = {
        "type": "roboflow_core/sam3_video@v1",
        "name": "sam3_video_step",
        "images": "$inputs.image",
        "class_names": ["person", "forklift"],
    }
    manifest = BlockManifest.model_validate(data)
    assert manifest.type == "roboflow_core/sam3_video@v1"
    assert manifest.model_id == "sam3video"
    assert manifest.visual_model_id == "sam3trackervideo"
    assert manifest.class_names == ["person", "forklift"]
    assert manifest.threshold == 0.5


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
def test_manifest_schema_keeps_mode_and_prompts_in_primary_fields(manifest_type):
    properties = manifest_type.model_json_schema()["properties"]

    assert properties["tracking_mode"]["always_visible"] is True
    assert properties["class_names"]["relevant_for"]["tracking_mode"] == {
        "values": ["concept"],
        "required": True,
    }
    for prompt_name in ("points", "boxes"):
        assert properties[prompt_name]["relevant_for"]["tracking_mode"] == {
            "values": ["visual"],
            "required": True,
        }


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
def test_manifest_schema_shows_mode_specific_model_id(manifest_type):
    properties = manifest_type.model_json_schema()["properties"]

    assert properties["model_id"]["title"] == "Model Id"
    assert properties["model_id"]["default"] == "sam3video"
    assert properties["model_id"]["relevant_for"] == {
        "tracking_mode": {"values": ["concept"]}
    }
    assert properties["visual_model_id"]["title"] == "Model Id"
    assert properties["visual_model_id"]["default"] == "sam3trackervideo"
    assert properties["visual_model_id"]["relevant_for"] == {
        "tracking_mode": {"values": ["visual"]}
    }


def test_manifest_requires_class_names():
    with pytest.raises(Exception):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/sam3_video@v1",
                "name": "sam3_video_step",
                "images": "$inputs.image",
            }
        )


def test_manifest_accepts_empty_class_names_for_backward_compatibility():
    data = {
        "type": "roboflow_core/sam3_video@v1",
        "name": "sam3_video_step",
        "images": "$inputs.image",
        "class_names": [],
    }
    manifest = BlockManifest.model_validate(data)
    tensor_manifest = TensorBlockManifest.model_validate(data)

    assert manifest.class_names == []
    assert tensor_manifest.class_names == []


def test_manifest_selects_visual_model_for_point_prompts():
    manifest = BlockManifest.model_validate(
        {
            "type": "roboflow_core/sam3_video@v1",
            "name": "sam3_video_step",
            "images": "$inputs.image",
            "tracking_mode": "visual",
            "points": [{"x": 10, "y": 20, "positive": True}],
        }
    )

    assert manifest.class_names is None
    assert manifest.model_id == "sam3video"
    assert manifest.visual_model_id == "sam3trackervideo"


def test_manifest_keeps_mode_specific_model_overrides():
    manifest = BlockManifest.model_validate(
        {
            "type": "roboflow_core/sam3_video@v1",
            "name": "sam3_video_step",
            "images": "$inputs.image",
            "tracking_mode": "visual",
            "boxes": "$steps.detector.predictions",
            "model_id": "custom-concept-model",
            "visual_model_id": "custom-visual-model",
        }
    )

    assert manifest.model_id == "custom-concept-model"
    assert manifest.visual_model_id == "custom-visual-model"


def test_manifest_requires_visual_prompts():
    with pytest.raises(Exception, match="Visual mode requires"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/sam3_video@v1",
                "name": "sam3_video_step",
                "images": "$inputs.image",
                "tracking_mode": "visual",
            }
        )


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
def test_manifest_rejects_malformed_visual_points(manifest_type):
    with pytest.raises(Exception, match="must define `x` and `y`"):
        manifest_type.model_validate(
            {
                "type": "roboflow_core/sam3_video@v1",
                "name": "sam3_video_step",
                "images": "$inputs.image",
                "tracking_mode": "visual",
                "points": [{"x": 10}],
            }
        )


def test_tensor_manifest_selects_visual_model_for_point_prompts():
    manifest = TensorBlockManifest.model_validate(
        {
            "type": "roboflow_core/sam3_video@v1",
            "name": "sam3_video_step",
            "images": "$inputs.image",
            "tracking_mode": "visual",
            "points": [{"x": 10, "y": 20, "positive": True}],
        }
    )

    assert manifest.model_id == "sam3video"
    assert manifest.visual_model_id == "sam3trackervideo"


# ---------------------------------------------------------------------------
# Remote execution mode
# ---------------------------------------------------------------------------


def test_block_accepts_remote_execution_mode_at_initialisation():
    block = SegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.REMOTE,
    )

    assert block._step_execution_mode is StepExecutionMode.REMOTE


def test_block_rejects_remote_execution_mode_at_runtime():
    block = SegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.REMOTE,
    )

    with pytest.raises(NotImplementedError, match="LOCAL workflow step execution"):
        block.run(
            images=[],
            class_names=[],
            model_id="sam3video",
            threshold=0.5,
        )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "block_class"),
    [
        (sam3_video_module, SegmentAnything3VideoBlockV1),
        (
            sam3_video_tensor_module,
            sam3_video_tensor_module.SegmentAnything3VideoBlockV1,
        ),
    ],
)
def test_model_loader_forwards_inference_owned_dependencies(
    monkeypatch, module, block_class
):
    from_pretrained = MagicMock(return_value=object())
    headers = {"x-temporary-auth-token": "token"}
    artifact_cache = MagicMock()
    model_manager = MagicMock(
        content_addressed_artifact_cache=artifact_cache,
    )
    monkeypatch.setitem(
        sys.modules,
        "inference_models",
        SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    client = RecordingPlatformClient(weights_headers=headers)
    block = block_class(
        model_manager=model_manager,
        api_key="rf-test",
        step_execution_mode=StepExecutionMode.LOCAL,
        platform_client=client,
    )

    block._get_model(model_id="sam3video")

    from_pretrained.assert_called_once_with(
        model_id_or_path="sam3video",
        api_key="rf-test",
        weights_provider_extra_headers=headers,
        content_addressed_artifact_cache=artifact_cache,
    )
    # `_get_model` calls the port with no arguments (sam2_video/v1.py:267).
    assert client.weights_calls == [(None, None)]


@pytest.mark.parametrize(
    "block_type", [SegmentAnything3VideoBlockV1, TensorSegmentAnything3VideoBlockV1]
)
def test_run_selects_model_id_for_tracking_mode(block_type):
    block = block_type(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    block._get_model = MagicMock(side_effect=[_FakeConceptModel(), _FakeVisualModel()])

    block.run(
        images=[_make_frame()],
        class_names=[],
        model_id="custom-concept-model",
        visual_model_id="custom-visual-model",
        threshold=0.5,
    )
    block.run(
        images=[_make_frame()],
        class_names=None,
        model_id="custom-concept-model",
        visual_model_id="custom-visual-model",
        threshold=0.5,
        tracking_mode="visual",
        points=[{"x": 10, "y": 20, "positive": True}],
    )

    assert block._get_model.call_args_list == [
        call(model_id="custom-concept-model"),
        call(model_id="custom-visual-model"),
    ]


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


def test_prompts_once_then_tracks():
    block, fake = _make_block_with_fake_model()

    for frame_number in range(3):
        _run_single(block, _make_frame(frame_number=frame_number))

    assert [c[0] for c in fake.calls] == ["prompt", "track", "track"]


def test_class_names_change_reseeds_session():
    block, fake = _make_block_with_fake_model()

    _run_single(block, _make_frame(frame_number=0), class_names=("person",))
    _run_single(block, _make_frame(frame_number=1), class_names=("person",))
    _run_single(block, _make_frame(frame_number=2), class_names=("person", "dog"))

    assert [c[0] for c in fake.calls] == ["prompt", "track", "prompt"]
    assert fake.calls[-1][1]["text"] == ["person", "dog"]


def test_frame_rollback_reseeds_session():
    block, fake = _make_block_with_fake_model()

    _run_single(block, _make_frame(frame_number=10))
    _run_single(block, _make_frame(frame_number=11))
    # Stream restarted from frame 0
    _run_single(block, _make_frame(frame_number=0))

    assert [c[0] for c in fake.calls] == ["prompt", "track", "prompt"]


def test_independent_sessions_per_video():
    block, fake = _make_block_with_fake_model()

    _run_single(block, _make_frame(video_id="cam-a", frame_number=0))
    _run_single(block, _make_frame(video_id="cam-b", frame_number=0))
    _run_single(block, _make_frame(video_id="cam-a", frame_number=1))
    _run_single(block, _make_frame(video_id="cam-b", frame_number=1))

    assert [c[0] for c in fake.calls] == ["prompt", "prompt", "track", "track"]
    # Each video keeps its own session
    track_sessions = {c[1]["session_id"] for c in fake.calls if c[0] == "track"}
    assert track_sessions == {1, 2}


def test_empty_class_names_yields_empty_predictions_without_model_calls():
    block, fake = _make_block_with_fake_model()

    result = block.run(
        images=[_make_frame()],
        class_names=[],
        model_id="sam3video",
        threshold=0.0,
    )

    assert fake.calls == []
    assert len(result[0]["predictions"]) == 0


# ---------------------------------------------------------------------------
# Output contents
# ---------------------------------------------------------------------------


def test_predictions_carry_class_labels_scores_and_tracker_ids():
    block, _ = _make_block_with_fake_model()

    result = _run_single(
        block, _make_frame(), class_names=("person", "dog"), threshold=0.0
    )
    predictions = result[0]["predictions"]

    assert len(predictions) == 2
    assert list(predictions.data["class_name"]) == ["person", "dog"]
    assert predictions.class_id.tolist() == [0, 1]
    assert predictions.tracker_id.tolist() == [0, 1]
    assert predictions.confidence.tolist() == pytest.approx([0.9, 0.8])
    assert predictions.mask.shape == (2, 120, 160)
    assert all(predictions.data["detection_id"])
    assert predictions.data["prediction_type"][0] == "instance-segmentation"


def test_objects_appearing_mid_stream_inherit_their_prompts_label():
    block, _ = _make_block_with_fake_model()

    _run_single(block, _make_frame(frame_number=0), class_names=("person", "dog"))
    _run_single(block, _make_frame(frame_number=1), class_names=("person", "dog"))
    # Fake adds a second "person" instance on the session's third frame.
    result = _run_single(
        block, _make_frame(frame_number=2), class_names=("person", "dog")
    )
    predictions = result[0]["predictions"]

    assert predictions.tracker_id.tolist() == [0, 1, 2]
    assert list(predictions.data["class_name"]) == ["person", "dog", "person"]
    assert predictions.class_id.tolist() == [0, 1, 0]


def test_threshold_filters_low_score_objects():
    block, _ = _make_block_with_fake_model()

    # Scores are 0.9 ("person") and 0.8 ("dog"); cut between them.
    result = _run_single(
        block, _make_frame(), class_names=("person", "dog"), threshold=0.85
    )
    predictions = result[0]["predictions"]

    assert len(predictions) == 1
    assert list(predictions.data["class_name"]) == ["person"]


def test_comma_separated_class_names_string_is_accepted():
    block, fake = _make_block_with_fake_model()

    block.run(
        images=[_make_frame()],
        class_names="person, dog",
        model_id="sam3video",
        threshold=0.0,
    )

    assert fake.calls[0][1]["text"] == ["person", "dog"]


def test_numpy_concept_and_visual_modes_convert_bgr_frames_to_rgb():
    concept_block, concept_model = _make_block_with_fake_model()
    visual_block, visual_model = _make_visual_block_with_fake_model()
    concept_frame = _make_frame(shape=(4, 4, 3))
    visual_frame = _make_frame(shape=(4, 4, 3))
    concept_frame.numpy_image[0, 0] = [10, 20, 30]
    visual_frame.numpy_image[0, 0] = [40, 50, 60]

    _run_single(concept_block, concept_frame)
    visual_block.run(
        images=[visual_frame],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=[{"x": 1, "y": 1, "positive": True}],
    )

    assert concept_model.calls[0][1]["first_pixel"] == [30, 20, 10]
    assert visual_model.calls[0][1]["first_pixel"] == [60, 50, 40]


# ---------------------------------------------------------------------------
# Visual tracking
# ---------------------------------------------------------------------------


def test_visual_points_prompt_once_then_track():
    block, fake = _make_visual_block_with_fake_model()
    points = [
        {"x": 10, "y": 12, "positive": True},
        {"x": 14, "y": 16, "positive": False},
    ]

    results = []
    for frame_number in range(3):
        results.append(
            block.run(
                images=[_make_frame(frame_number=frame_number)],
                class_names=None,
                model_id="sam3video",
                visual_model_id="sam3trackervideo",
                threshold=0.0,
                tracking_mode="visual",
                points=points,
            )
        )

    assert [call[0] for call in fake.calls] == ["prompt", "track", "track"]
    assert fake.calls[0][1]["points"] == [
        (10.0, 12.0, True),
        (14.0, 16.0, False),
    ]
    for result in results:
        predictions = result[0]["predictions"]
        assert len(predictions) == 1
        assert predictions.tracker_id.tolist() == [0]
        assert predictions.data["class_name"].tolist() == ["foreground"]


def test_numpy_visual_boxes_and_points_keep_class_zero_distinct_from_point_prompt():
    block, fake = _make_visual_block_with_fake_model()

    result = block.run(
        images=[_make_frame()],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=[{"x": 14, "y": 16, "positive": True}],
        boxes=[_make_box_detections()],
    )

    predictions = result[0]["predictions"]
    assert fake.calls[0][1]["bboxes"] == [(10.0, 20.0, 80.0, 90.0)]
    assert len(predictions) == 2
    assert predictions.tracker_id.tolist() == [0, 1]
    assert predictions.class_id.tolist() == [0, -1]
    assert predictions.confidence.tolist() == pytest.approx([0.91, 1.0])
    assert predictions.data["class_name"].tolist() == ["vehicle", "foreground"]


def test_visual_every_n_frames_mode_reprompts_after_interval():
    block, fake = _make_visual_block_with_fake_model()

    for frame_number in range(5):
        block.run(
            images=[_make_frame(frame_number=frame_number)],
            class_names=None,
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode="visual",
            points=[{"x": 10, "y": 12, "positive": True}],
            prompt_mode="every_n_frames",
            prompt_interval=2,
        )

    assert [call[0] for call in fake.calls] == [
        "prompt",
        "track",
        "track",
        "prompt",
        "track",
    ]
    assert [
        call[1]["had_prior_state"] for call in fake.calls if call[0] == "prompt"
    ] == [False, False]


@pytest.mark.parametrize(
    ("prompt_mode", "expected_calls"),
    [
        ("first_frame", ["prompt", "track", "track", "track", "track", "track"]),
        ("every_n_frames", ["prompt", "track", "track", "prompt", "track", "track"]),
        ("every_frame", ["prompt"] * 6),
    ],
)
@pytest.mark.parametrize(
    ("block_factory", "as_tensor", "frame_shape"),
    [
        (_make_visual_block_with_fake_model, False, (120, 160, 3)),
        (_make_tensor_visual_block_with_fake_model, False, (120, 160, 3)),
        (_make_tensor_visual_block_with_fake_model, True, (3, 120, 160)),
    ],
    ids=["numpy", "tensor", "tensor-image"],
)
def test_visual_prompt_seeds_the_frame_it_arrives_with(
    block_factory, as_tensor, frame_shape, prompt_mode, expected_calls
):
    block, fake = block_factory()
    # Video sources number their frames from 1.
    frames = [
        _make_frame(frame_number=number, as_tensor=as_tensor) for number in range(1, 7)
    ]

    results = [
        block.run(
            images=[frame],
            class_names=None,
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode="visual",
            points=[{"x": 10, "y": 12, "positive": True}],
            prompt_mode=prompt_mode,
            prompt_interval=2,
        )
        for frame in frames
    ]

    assert [call[0] for call in fake.calls] == expected_calls
    assert [len(result[0]["predictions"]) for result in results] == [1] * 6
    assert {tuple(shape) for shape in fake.frame_shapes} == {frame_shape}


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
    ids=["numpy", "tensor"],
)
def test_visual_stream_restart_reprompts(block_factory):
    block, fake = block_factory()

    for frame_number in [5, 6, 0]:
        block.run(
            images=[_make_frame(frame_number=frame_number)],
            class_names=None,
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode="visual",
            points=[{"x": 10, "y": 12, "positive": True}],
        )

    assert [call[0] for call in fake.calls] == ["prompt", "track", "prompt"]
    assert [call[1]["frame_idx"] for call in fake.calls if call[0] == "prompt"] == [
        0,
        0,
    ]
    assert [
        call[1]["had_prior_state"] for call in fake.calls if call[0] == "prompt"
    ] == [False, False]


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
    ids=["numpy", "tensor"],
)
def test_visual_every_frame_mode_prompts_each_frame(block_factory):
    block, fake = block_factory()

    for frame_number in range(3):
        block.run(
            images=[_make_frame(frame_number=frame_number)],
            class_names=None,
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode="visual",
            points=[{"x": 10, "y": 12, "positive": True}],
            prompt_mode="every_frame",
        )

    assert [call[0] for call in fake.calls] == ["prompt", "prompt", "prompt"]
    assert [call[1]["frame_idx"] for call in fake.calls] == [0, 0, 0]
    assert [call[1]["had_prior_state"] for call in fake.calls] == [False] * 3


@pytest.mark.parametrize(
    ("block_factory", "box_factory"),
    [
        (_make_visual_block_with_fake_model, _make_box_detections),
        (_make_tensor_visual_block_with_fake_model, _make_tensor_box_detections),
    ],
    ids=["numpy", "tensor"],
)
def test_visual_boxes_batch_accepts_none_entries(block_factory, box_factory):
    block, fake = block_factory()

    result = block.run(
        images=[
            _make_frame(video_id="without-box"),
            _make_frame(video_id="with-box"),
        ],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=None,
        boxes=[None, box_factory()],
    )

    assert len(result[0]["predictions"]) == 0
    assert len(result[1]["predictions"]) == 1
    assert [call[0] for call in fake.calls] == ["prompt"]
    assert fake.calls[0][1]["bboxes"] == [(10.0, 20.0, 80.0, 90.0)]


def test_tensor_visual_empty_path_does_not_prepare_model_frame(monkeypatch):
    block = TensorSegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeVisualModel()
    block._model = fake
    block._current_model_id = "sam3trackervideo"
    frame_for_model = MagicMock(side_effect=AssertionError("frame was prepared"))
    monkeypatch.setattr(
        sam3_video_tensor_module,
        "_frame_for_model",
        frame_for_model,
    )

    result = block.run(
        images=[_make_frame()],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=None,
        boxes=None,
    )

    assert len(result[0]["predictions"]) == 0
    frame_for_model.assert_not_called()


def test_tensor_visual_mode_emits_native_predictions():
    block = TensorSegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeVisualModel()
    block._model = fake
    block._current_model_id = "sam3trackervideo"

    result = block.run(
        images=[_make_frame()],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=[{"x": 10, "y": 12, "positive": True}],
        boxes=[
            Detections(
                xyxy=torch.tensor([[10, 20, 80, 90]], dtype=torch.float32),
                class_id=torch.tensor([7], dtype=torch.int64),
                confidence=torch.tensor([0.91], dtype=torch.float32),
                image_metadata={CLASS_NAMES_KEY: {7: "different-base-label"}},
                bboxes_metadata=[{"class": "vehicle", "detection_id": "det-0"}],
            )
        ],
    )

    predictions = result[0]["predictions"]
    assert len(predictions) == 2
    assert predictions.bboxes_metadata[0]["tracker_id"] == 0
    assert predictions.bboxes_metadata[0]["class"] == "vehicle"
    assert predictions.bboxes_metadata[1]["tracker_id"] == 1


def test_tensor_visual_boxes_and_points_keep_class_zero_distinct_from_point_prompt():
    block = TensorSegmentAnything3VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeVisualModel()
    block._model = fake
    block._current_model_id = "sam3trackervideo"

    result = block.run(
        images=[_make_frame()],
        class_names=None,
        model_id="sam3video",
        visual_model_id="sam3trackervideo",
        threshold=0.0,
        tracking_mode="visual",
        points=[{"x": 10, "y": 12, "positive": True}],
        boxes=[
            Detections(
                xyxy=torch.tensor([[10, 20, 80, 90]], dtype=torch.float32),
                class_id=torch.tensor([0], dtype=torch.int64),
                confidence=torch.tensor([0.91], dtype=torch.float32),
                image_metadata={CLASS_NAMES_KEY: {0: "vehicle"}},
                bboxes_metadata=[{"detection_id": "det-0"}],
            )
        ],
    )

    predictions = result[0]["predictions"]
    assert predictions.class_id.tolist() == [0, -1]
    assert [metadata["class"] for metadata in predictions.bboxes_metadata] == [
        "vehicle",
        "foreground",
    ]
    assert predictions.image_metadata[CLASS_NAMES_KEY] == {
        0: "vehicle",
        -1: "foreground",
    }


# ---------------------------------------------------------------------------
# Specks beside the object
# ---------------------------------------------------------------------------


class _FakeTransformersModel:
    config = SimpleNamespace(num_maskmem=1, max_object_pointers_in_encoder=1)

    def __call__(self, **_kwargs):
        return None


class _FakeTransformersProcessor:
    """What the model wrappers call on a processor, with the same mask every frame."""

    def __init__(self, mask: np.ndarray):
        self._mask = torch.from_numpy(mask)

    def __call__(self, images, device=None, return_tensors="pt"):
        return SimpleNamespace(pixel_values=[None], original_sizes=[images.shape[:2]])

    def init_video_session(self, **_kwargs):
        return SimpleNamespace(
            num_frames=1,
            processed_frames={},
            output_dict_per_obj={},
            frames_tracked_per_obj={},
        )

    def add_text_prompt(self, inference_session, text):
        return inference_session

    def add_inputs_to_inference_session(self, **_kwargs):
        pass

    def postprocess_outputs(self, session, model_outputs, original_sizes=None):
        return {
            "object_ids": torch.tensor([3]),
            "scores": torch.tensor([0.9]),
            "boxes": torch.tensor([[0.0, 2.0, 129.0, 79.0]]),
            "masks": self._mask[None],
            "prompt_to_obj_ids": {"player": [3]},
        }


@pytest.mark.parametrize(
    "block_type",
    [SegmentAnything3VideoBlockV1, TensorSegmentAnything3VideoBlockV1],
    ids=["numpy", "tensor"],
)
@pytest.mark.parametrize(
    ("tracking_mode", "model_type", "prompts"),
    [
        ("concept", SAM3Video, {"class_names": ["player"]}),
        (
            "visual",
            SAM3TrackerVideo,
            {"class_names": None, "points": [{"x": 110, "y": 50, "positive": True}]},
        ),
    ],
    ids=["concept", "visual"],
)
def test_specks_do_not_stretch_the_box(block_type, tracking_mode, model_type, prompts):
    player = np.zeros((120, 160), dtype=bool)
    player[40:80, 100:130] = True
    with_specks = player.copy()
    with_specks[2, 0:3] = True
    block = block_type(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    block._model = model_type(
        model=_FakeTransformersModel(),
        processor=_FakeTransformersProcessor(mask=with_specks),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    block._current_model_id = (
        "sam3video" if tracking_mode == "concept" else "sam3trackervideo"
    )

    # The first frame is prompted and the second one is tracked.
    for frame_number in range(2):
        result = block.run(
            images=[_make_frame(frame_number=frame_number)],
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode=tracking_mode,
            **prompts,
        )

        predictions = result[0]["predictions"]
        masks = predictions.mask
        if isinstance(masks, InstancesRLEMasks):
            masks = coco_rle_masks_to_numpy_mask(masks)
        assert predictions.xyxy.tolist() == [[100.0, 40.0, 129.0, 79.0]]
        assert np.array_equal(np.asarray(masks), player[None])


def _recorded_model_rows(run_block):
    """Run `run_block` and return the model-category rows the collector built."""
    from unittest.mock import patch

    from inference.usage_tracking import collector as collector_module
    from inference.usage_tracking.collector import usage_collector

    recorded = usage_collector.empty_usage_dict(exec_session_id="test-session")
    with patch.object(collector_module, "GCP_SERVERLESS", False), patch.object(
        usage_collector, "_usage", recorded
    ):
        run_block()
    return [
        row
        for per_key in recorded.values()
        for row in per_key.values()
        if row.get("category") == "model"
    ]


def test_sam3_concept_mode_row_is_attributed_to_the_concept_model():
    # given
    from inference.core.interfaces.workflows_execution_observer import (
        UsageTrackingExecutionObserver,
    )

    block, _ = _make_block_with_fake_model()
    block._api_key = "sam3-usage-key"
    block._execution_observer = UsageTrackingExecutionObserver()

    # when
    rows = _recorded_model_rows(
        lambda: block.run(
            images=[_make_frame()],
            class_names=["person"],
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
        )
    )

    # then
    assert len(rows) == 1, rows
    assert rows[0]["resource_id"] == "sam3video"


def test_sam3_visual_mode_row_is_attributed_to_the_visual_model():
    """`run()` swaps the model id before the observed call; the row must follow."""
    # given
    from inference.core.interfaces.workflows_execution_observer import (
        UsageTrackingExecutionObserver,
    )

    block, _ = _make_visual_block_with_fake_model()
    block._api_key = "sam3-usage-key"
    block._execution_observer = UsageTrackingExecutionObserver()

    # when
    rows = _recorded_model_rows(
        lambda: block.run(
            images=[_make_frame()],
            class_names=None,
            model_id="sam3video",
            visual_model_id="sam3trackervideo",
            threshold=0.0,
            tracking_mode="visual",
            points=[{"x": 10, "y": 12, "positive": True}],
        )
    )

    # then
    assert len(rows) == 1, rows
    assert rows[0]["resource_id"] == "sam3trackervideo"


def _visual_manifest(manifest_type, **seed):
    return manifest_type.model_validate(
        {
            "type": "roboflow_core/sam3_video@v1",
            "name": "track",
            "images": "$inputs.image",
            "tracking_mode": "visual",
            **seed,
        }
    )


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
@pytest.mark.parametrize(
    "field,value",
    [
        ("box", [1, 2.5, 4, 5]),
        ("box", "$inputs.box"),
        ("mask", {"size": [3, 4], "counts": [4, 3, 5]}),
        ("mask", {"size": [3, 4], "counts": "435"}),
        ("mask", "$inputs.mask"),
    ],
)
def test_visual_manifest_accepts_single_seed(manifest_type, field, value):
    manifest = _visual_manifest(manifest_type, **{field: value})

    assert getattr(manifest, field) == value


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
@pytest.mark.parametrize(
    "seed,error",
    [
        ({"mask": "$inputs.mask", "box": "$inputs.box"}, "mask.*cannot"),
        ({"mask": "$inputs.mask", "points": "$inputs.points"}, "mask.*cannot"),
        ({"mask": "$inputs.mask", "boxes": "$steps.det.predictions"}, "mask.*cannot"),
        ({"box": "$inputs.box", "boxes": "$steps.det.predictions"}, "box.*cannot"),
        ({"box": [1, 2, 3]}, "box"),
        ({"box": [0, 1, float("inf"), 4]}, "finite"),
        ({"box": [float("nan"), 1, 3, 4]}, "finite"),
        ({"box": [False, 1, 3, 4]}, "box"),
        ({"box": [1, 2, 3, 2]}, "box"),
        ({"box": [3, 2, 1, 4]}, "box"),
        ({"mask": {"size": [3, 4], "counts": [1, 3]}}, "counts"),
        ({"mask": {"size": [3, 4], "counts": "o"}}, "counts"),
    ],
)
def test_visual_manifest_rejects_invalid_single_seed(manifest_type, seed, error):
    with pytest.raises(ValueError, match=error):
        _visual_manifest(manifest_type, **seed)


@pytest.mark.parametrize("counts", [[4, 3, 5], "435"])
def test_seed_mask_decodes_in_column_order(counts):
    block, fake = _make_visual_block_with_fake_model()

    block.run(
        images=[_make_frame(shape=(3, 4, 3))],
        class_names=None,
        model_id="sam3video",
        threshold=0,
        tracking_mode="visual",
        mask={"size": [3, 4], "counts": counts},
    )

    mask = fake.calls[0][1]["mask"]
    np.testing.assert_array_equal(mask, [[0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0]])


@pytest.fixture(scope="module")
def reduced_sam3_tracker():
    hf = pytest.importorskip("transformers", minversion="5.10.0")
    from inference_models.models.sam3_tracker_video.sam3_tracker_video_hf import (
        SAM3TrackerVideo,
    )

    size = {"height": 56, "width": 56}
    config = hf.Sam3TrackerVideoConfig(
        image_size=56,
        vision_config={
            "backbone_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "image_size": 56,
                "window_size": 2,
                "global_attn_indexes": [1],
                "pretrain_image_size": 28,
            },
            "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
        },
    )
    with torch.random.fork_rng(devices=[]):
        model = hf.Sam3TrackerVideoModel(config).eval()
        with torch.no_grad():
            # Keep foreground and presence logits positive on untrained predictions.
            for parameter in model.parameters():
                parameter.zero_()
            decoder = model.mask_decoder
            decoder.pred_obj_score_head.proj_out.bias.fill_(1)
            decoder.upscale_conv2.bias.fill_(1)
            for head in decoder.output_hypernetworks_mlps:
                head.proj_out.bias.fill_(1)
    processor = hf.Sam3TrackerVideoProcessor(
        image_processor=hf.Sam2ImageProcessor(size=size),
        video_processor=hf.Sam2VideoVideoProcessor(size=size),
        target_size=56,
    )
    return SAM3TrackerVideo(
        model=model,
        processor=processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


@pytest.mark.parametrize(
    "block_type", [SegmentAnything3VideoBlockV1, TensorSegmentAnything3VideoBlockV1]
)
@pytest.mark.parametrize(
    "seed",
    [
        {"box": [12, 8, 35, 30]},
        {"box": [12, 8, 35, 30], "points": [{"x": 20, "y": 15, "positive": True}]},
        {"mask": {"size": [60, 80], "counts": [728, 22] + [38, 22] * 22 + [2730]}},
    ],
    ids=["box", "box-with-points", "mask"],
)
def test_single_seed_tracks_one_object_on_next_frame(
    block_type, seed, reduced_sam3_tracker
):
    block = block_type(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    block._model = reduced_sam3_tracker
    block._current_model_id = "sam3trackervideo"
    for index in range(2):
        frame = _make_frame(frame_number=index, shape=(60, 80, 3))
        result = block.run(
            images=[frame],
            class_names=None,
            model_id="sam3video",
            threshold=0,
            tracking_mode="visual",
            **seed,
        )[0]["predictions"]
        if isinstance(result, sv.Detections):
            assert result.tracker_id.tolist() == [0]
        else:
            assert [item["tracker_id"] for item in result.bboxes_metadata] == [0]
            result = result.to_supervision()
        if index == 0 and "mask" in seed:
            expected = np.zeros((60, 80), dtype=bool)
            expected[8:30, 12:35] = True
            iou = (result.mask[0] & expected).sum() / (result.mask[0] | expected).sum()
            assert iou > 0.9


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
@pytest.mark.parametrize("mode", ["every_frame", "every_n_frames"])
@pytest.mark.parametrize(
    "seed",
    [
        {"box": [0, 1, 3, 4]},
        {"mask": {"size": [2, 2], "counts": [0, 4]}},
        {"box": "$inputs.box"},
        {"mask": "$inputs.mask"},
    ],
    ids=["literal-box", "literal-mask", "box-selector", "mask-selector"],
)
def test_single_seed_requires_first_frame(manifest_type, mode, seed):
    with pytest.raises(ValueError, match="box or mask.*first_frame"):
        _visual_manifest(manifest_type, prompt_mode=mode, **seed)


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
@pytest.mark.parametrize("mode", ["every_frame", "every_n_frames"])
@pytest.mark.parametrize(
    "points", [[{"x": 1, "y": 2, "positive": True}], "$inputs.points"]
)
def test_points_allow_reprompt(manifest_type, mode, points):
    _visual_manifest(manifest_type, prompt_mode=mode, points=points)


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
@pytest.mark.parametrize(
    "seed", [{"box": [0, 1, 3, 4]}, {"mask": {"size": [2, 2], "counts": [0, 4]}}]
)
def test_single_object_seeds_require_visual_mode(manifest_type, seed):
    with pytest.raises(ValueError, match="visual"):
        _visual_manifest(
            manifest_type, tracking_mode="concept", class_names=["person"], **seed
        )


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
)
@pytest.mark.parametrize(
    "seed,error",
    [
        ({"mask": {"size": [4, 3], "counts": [4, 3, 5]}}, "mask.*size.*frame"),
        (
            {"box": [0, 0, 4, 3], "mask": {"size": [3, 4], "counts": [4, 3, 5]}},
            "mask.*cannot",
        ),
        ({"box": [5, 1, 7, 3]}, "box.*pixel"),
        ({"box": [-3, 1, -1, 3]}, "box.*pixel"),
        ({"box": [0, -2, 3, 0.5]}, "box.*pixel"),
        ({"box": [0.1, 0.1, 0.5, 0.5]}, "box.*normalized"),
        ({"box": [0, 0, 1, 1]}, "box.*normalized"),
        ({"mask": {"size": [3, 4], "counts": [12]}}, "mask.*foreground"),
        ({"mask": {"size": [3, 4], "counts": "<"}}, "mask.*foreground"),
    ],
)
def test_invalid_seed_precedes_model_load(block_factory, seed, error, monkeypatch):
    block, _ = block_factory()
    block._model = None
    monkeypatch.setattr(
        block, "_get_model", lambda **_: pytest.fail("loaded tracker for invalid seed")
    )

    with pytest.raises(RuntimeInputError, match=error):
        block.run(
            images=[_make_frame(shape=(3, 4, 3))],
            class_names=None,
            model_id="sam3video",
            threshold=0,
            tracking_mode="visual",
            **seed,
        )
    assert not block._visual_sessions


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
)
def test_partial_box_and_points_reach_tracker_together(block_factory):
    block, fake = block_factory()
    result = block.run(
        images=[_make_frame(shape=(3, 4, 3))],
        class_names=None,
        model_id="sam3video",
        threshold=0,
        tracking_mode="visual",
        box=[-2, 1, 1, 2],
        points=[{"x": 0, "y": 1, "positive": False}],
    )
    [(method, inputs)] = fake.calls
    assert method == "prompt"
    assert inputs["box"] == [-2, 1, 1, 2]
    assert inputs["points"] == [(0, 1, False)]
    assert len(inputs["bboxes"]) == 0
    assert len(result[0]["predictions"]) == 1


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
)
def test_rejected_seed_on_restart_drops_previous_stream(block_factory, monkeypatch):
    block, fake = block_factory()
    args = dict(
        class_names=None, model_id="sam3video", threshold=0, tracking_mode="visual"
    )
    seed = {"size": [3, 4], "counts": "435"}

    block.run(images=[_make_frame(frame_number=3, shape=(3, 4, 3))], mask=seed, **args)
    # The restarted stream has another resolution, so the seed no longer fits.
    with pytest.raises(RuntimeInputError, match="mask.*size.*frame"):
        block.run(images=[_make_frame(frame_number=0)], mask=seed, **args)
    assert "stream-0" not in block._visual_sessions

    with monkeypatch.context() as guard:
        guard.setattr(
            block, "_get_model", lambda **_: pytest.fail("invalid seed reached loader")
        )
        with pytest.raises(RuntimeInputError, match="mask.*size.*frame"):
            block.run(
                images=[_make_frame(frame_number=4)],
                mask=seed,
                visual_model_id="other",
                **args,
            )

    block.run(images=[_make_frame(frame_number=4, shape=(3, 4, 3))], mask=seed, **args)
    assert [name for name, _ in fake.calls] == ["prompt", "prompt"]
    assert [inputs["had_prior_state"] for _, inputs in fake.calls] == [False, False]


@pytest.mark.parametrize(
    "block_factory",
    [_make_visual_block_with_fake_model, _make_tensor_visual_block_with_fake_model],
    ids=["numpy", "tensor"],
)
@pytest.mark.parametrize(
    "seed",
    [{"points": [{"x": 10, "y": 12, "positive": True}]}, {"box": [10, 20, 80, 90]}],
    ids=["points", "box"],
)
def test_failed_prompt_on_restart_does_not_track_previous_stream(
    block_factory, seed, monkeypatch
):
    block, fake = block_factory()
    args = dict(
        class_names=None,
        model_id="sam3video",
        threshold=0,
        tracking_mode="visual",
        **seed,
    )
    for frame_number in (5, 6):
        block.run(images=[_make_frame(frame_number=frame_number)], **args)

    with monkeypatch.context() as failing:
        failing.setattr(
            fake, "prompt", MagicMock(side_effect=RuntimeError("tracker failed"))
        )
        with pytest.raises(RuntimeError, match="tracker failed"):
            block.run(images=[_make_frame(frame_number=0)], **args)

    # Frame 6 is not a rewind of the old session, so a kept session would track.
    block.run(images=[_make_frame(frame_number=6)], **args)

    assert [name for name, _ in fake.calls] == ["prompt", "track", "prompt"]
    assert fake.calls[-1][1]["had_prior_state"] is False
