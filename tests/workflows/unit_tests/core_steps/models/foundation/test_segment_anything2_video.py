"""Unit tests for the SAM2 Video Tracker workflow block.

The block fetches the actual model via ``inference_models.AutoModel``;
we inject a fake model on the instance so tests don't touch
``inference_models`` or the real SAM2 weights.
"""

import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import supervision as sv
import torch

from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.core_steps.models.foundation.segment_anything2_video import (
    v1 as sam2_video_module,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything2_video import (
    v1_tensor as sam2_video_tensor_module,
)
from inference.core.workflows.core_steps.models.foundation.segment_anything2_video.v1 import (
    BlockManifest,
    SegmentAnything2VideoBlockV1,
)
from inference.core.workflows.execution_engine.constants import CLASS_NAMES_KEY
from inference.core.workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)
from inference_models.models.base.object_detection import Detections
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


def _make_box_detections(
    xyxy=((10, 20, 80, 90),),
    class_names=("person",),
    class_ids=(0,),
    confidences=(0.95,),
) -> sv.Detections:
    detections = sv.Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
    )
    detections.data["class_name"] = np.array(class_names, dtype=object)
    detections.data["detection_id"] = np.array(
        [f"det-{i}" for i in range(len(xyxy))], dtype=object
    )
    return detections


class _FakeStreamingModel:
    """Stand-in for an ``inference_models.SAM2Video`` instance.

    Records each ``prompt`` / ``track`` call and returns deterministic
    masks + obj_ids so the block can build ``sv.Detections``.  The
    returned ``state_dict`` is a simple counter so tests can assert that
    state is threaded correctly across frames.

    Like the real session, it numbers its own frames from 0 and emits no mask
    until it reaches the frame the prompt is attached to.
    """

    def __init__(self):
        self.calls = []
        self.frame_shapes = []
        self._state_counter = 0
        self._local_frame = 0
        self._seed_frame = 0

    def _next_state(self) -> dict:
        self._state_counter += 1
        return {"_counter": self._state_counter}

    def prompt(
        self, image, bboxes, state_dict=None, clear_old_prompts=True, frame_idx=0
    ):
        self.calls.append(
            (
                "prompt",
                {
                    "num_boxes": len(bboxes),
                    "frame_idx": frame_idx,
                    "had_prior_state": state_dict is not None,
                },
            )
        )
        self._local_frame = 0
        self._seed_frame = frame_idx
        n = max(len(bboxes), 0)
        return self._masks(image, n), np.arange(n, dtype=np.int64), self._next_state()

    def track(self, image, state_dict=None):
        self.calls.append(("track", {"had_prior_state": state_dict is not None}))
        # Re-use the number of objects from the most recent prompt call.
        last_prompt_n = next(
            (c[1]["num_boxes"] for c in reversed(self.calls) if c[0] == "prompt"),
            0,
        )
        self._local_frame += 1
        obj_ids = np.arange(last_prompt_n, dtype=np.int64)
        return self._masks(image, last_prompt_n), obj_ids, self._next_state()

    def _masks(self, image, object_count: int) -> np.ndarray:
        self.frame_shapes.append(image.shape)
        h, w = image.shape[-2:] if torch.is_tensor(image) else image.shape[:2]
        masks = np.zeros((object_count, h, w), dtype=bool)
        if self._local_frame >= self._seed_frame:
            for i in range(object_count):
                masks[i, i, i] = True
        return masks


def _make_block_with_fake_model():
    block = SegmentAnything2VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeStreamingModel()
    block._model = fake
    block._current_model_id = "sam2video/small"
    return block, fake


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_parses_valid_config():
    data = {
        "type": "roboflow_core/segment_anything_2_video@v1",
        "name": "sam2_video_step",
        "images": "$inputs.image",
        "prompt_mode": "first_frame",
    }
    manifest = BlockManifest.model_validate(data)
    assert manifest.type == "roboflow_core/segment_anything_2_video@v1"
    assert manifest.model_id == "sam2video/small"
    assert manifest.prompt_mode == "first_frame"
    assert manifest.prompt_interval == 30


def test_manifest_rejects_unknown_prompt_mode():
    with pytest.raises(Exception):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/segment_anything_2_video@v1",
                "name": "sam2_video_step",
                "images": "$inputs.image",
                "prompt_mode": "nonsense",
            }
        )


# ---------------------------------------------------------------------------
# Remote execution mode
# ---------------------------------------------------------------------------


def test_block_accepts_remote_execution_mode_at_initialisation():
    block = SegmentAnything2VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.REMOTE,
    )

    assert block._step_execution_mode is StepExecutionMode.REMOTE


def test_block_rejects_remote_execution_mode_at_runtime():
    block = SegmentAnything2VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.REMOTE,
    )

    with pytest.raises(NotImplementedError, match="LOCAL workflow step execution"):
        block.run(
            images=[],
            boxes=None,
            model_id="sam2video/small",
            prompt_mode="first_frame",
            prompt_interval=30,
            threshold=0.0,
        )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "block_class"),
    [
        (sam2_video_module, SegmentAnything2VideoBlockV1),
        (
            sam2_video_tensor_module,
            sam2_video_tensor_module.SegmentAnything2VideoBlockV1,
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

    block._get_model(model_id="sam2video/small")

    from_pretrained.assert_called_once_with(
        model_id_or_path="sam2video/small",
        api_key="rf-test",
        weights_provider_extra_headers=headers,
        content_addressed_artifact_cache=artifact_cache,
    )
    # `_get_model` calls the port with no arguments (sam2_video/v1.py:267).
    assert client.weights_calls == [(None, None)]


# ---------------------------------------------------------------------------
# Per-frame decision logic
# ---------------------------------------------------------------------------


def test_first_frame_mode_prompts_once_then_tracks():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    results = []
    for frame_number in range(3):
        results.append(
            block.run(
                images=[_make_frame(frame_number=frame_number)],
                boxes=[boxes],
                model_id="sam2video/small",
                prompt_mode="first_frame",
                prompt_interval=30,
                threshold=0.0,
            )
        )

    kinds = [c[0] for c in fake.calls]
    assert kinds == ["prompt", "track", "track"]
    for out in results:
        dets = out[0]["predictions"]
        assert isinstance(dets, sv.Detections)
        assert len(dets) == 1
        assert dets.tracker_id.tolist() == [0]
        assert dets.data["class_name"].tolist() == ["person"]


def test_every_n_frames_mode_reprompts_after_interval():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    for frame_number in range(8):
        block.run(
            images=[_make_frame(frame_number=frame_number)],
            boxes=[boxes],
            model_id="sam2video/small",
            prompt_mode="every_n_frames",
            prompt_interval=3,
            threshold=0.0,
        )

    # prompt_interval=3 means "track 3 frames, then re-prompt".
    kinds = [c[0] for c in fake.calls]
    assert kinds == [
        "prompt",
        "track",
        "track",
        "track",
        "prompt",
        "track",
        "track",
        "track",
    ]


def _make_tensor_block_with_fake_model():
    block = sam2_video_tensor_module.SegmentAnything2VideoBlockV1(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    fake = _FakeStreamingModel()
    block._model = fake
    block._current_model_id = "sam2video/small"
    return block, fake


def _make_tensor_box_detections() -> Detections:
    return Detections(
        xyxy=torch.tensor([[10, 20, 80, 90]], dtype=torch.float32),
        class_id=torch.tensor([0], dtype=torch.int64),
        confidence=torch.tensor([0.95], dtype=torch.float32),
        image_metadata={CLASS_NAMES_KEY: {0: "person"}},
        bboxes_metadata=[{"detection_id": "det-0"}],
    )


@pytest.mark.parametrize(
    ("prompt_mode", "expected_calls"),
    [
        ("first_frame", ["prompt", "track", "track", "track", "track", "track"]),
        ("every_n_frames", ["prompt", "track", "track", "prompt", "track", "track"]),
        ("every_frame", ["prompt"] * 6),
    ],
)
@pytest.mark.parametrize(
    ("block_factory", "box_factory", "as_tensor", "frame_shape"),
    [
        (_make_block_with_fake_model, _make_box_detections, False, (120, 160, 3)),
        (
            _make_tensor_block_with_fake_model,
            _make_tensor_box_detections,
            False,
            (120, 160, 3),
        ),
        (
            _make_tensor_block_with_fake_model,
            _make_tensor_box_detections,
            True,
            (3, 120, 160),
        ),
    ],
    ids=["numpy", "tensor", "tensor-image"],
)
def test_prompt_seeds_the_frame_it_arrives_with(
    block_factory, box_factory, as_tensor, frame_shape, prompt_mode, expected_calls
):
    block, fake = block_factory()
    # Video sources number their frames from 1.
    frames = [
        _make_frame(frame_number=number, as_tensor=as_tensor) for number in range(1, 7)
    ]

    results = [
        block.run(
            images=[frame],
            boxes=[box_factory()],
            model_id="sam2video/small",
            prompt_mode=prompt_mode,
            prompt_interval=2,
            threshold=0.0,
        )
        for frame in frames
    ]

    assert [call[0] for call in fake.calls] == expected_calls
    assert [len(result[0]["predictions"]) for result in results] == [1] * 6
    assert {tuple(shape) for shape in fake.frame_shapes} == {frame_shape}


def test_every_frame_mode_reprompts_every_frame():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    for frame_number in range(3):
        block.run(
            images=[_make_frame(frame_number=frame_number)],
            boxes=[boxes],
            model_id="sam2video/small",
            prompt_mode="every_frame",
            prompt_interval=30,
            threshold=0.0,
        )

    assert [c[0] for c in fake.calls] == ["prompt", "prompt", "prompt"]


def test_stream_restart_triggers_session_reset():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    block.run(
        images=[_make_frame(frame_number=5)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    block.run(
        images=[_make_frame(frame_number=6)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    # Rollback to frame 0 — stream restart.
    block.run(
        images=[_make_frame(frame_number=0)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )

    kinds = [c[0] for c in fake.calls]
    # prompt (init), track, prompt (rollback — fresh session).
    assert kinds == ["prompt", "track", "prompt"]
    # After a reset, prior state must not leak into the next prompt call.
    assert fake.calls[0][1]["had_prior_state"] is False
    assert fake.calls[2][1]["had_prior_state"] is False


def test_state_dict_threaded_across_track_calls():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    block.run(
        images=[_make_frame(frame_number=0)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    block.run(
        images=[_make_frame(frame_number=1)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    block.run(
        images=[_make_frame(frame_number=2)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    # First prompt had no prior state; the following two track calls
    # must have received the state dict returned from the previous call.
    assert fake.calls[0][1]["had_prior_state"] is False
    assert fake.calls[1][1]["had_prior_state"] is True
    assert fake.calls[2][1]["had_prior_state"] is True


def test_multiple_video_streams_have_independent_sessions():
    block, fake = _make_block_with_fake_model()
    boxes = _make_box_detections()

    block.run(
        images=[_make_frame(video_id="A", frame_number=0)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    block.run(
        images=[_make_frame(video_id="B", frame_number=0)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )
    block.run(
        images=[_make_frame(video_id="A", frame_number=1)],
        boxes=[boxes],
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )

    kinds = [c[0] for c in fake.calls]
    # A prompts (fresh), B prompts (fresh — own session), A tracks.
    assert kinds == ["prompt", "prompt", "track"]


def test_no_boxes_and_no_session_emits_empty_detections():
    block, fake = _make_block_with_fake_model()

    result = block.run(
        images=[_make_frame(frame_number=0)],
        boxes=None,
        model_id="sam2video/small",
        prompt_mode="first_frame",
        prompt_interval=30,
        threshold=0.0,
    )

    dets = result[0]["predictions"]
    assert isinstance(dets, sv.Detections)
    assert len(dets) == 0
    assert fake.calls == []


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


def test_sam2_video_run_emits_a_model_row_for_the_model_it_ran():
    """The block loads AutoModel itself, so nothing else reports its usage."""
    # given
    from inference.core.interfaces.workflows_execution_observer import (
        UsageTrackingExecutionObserver,
    )

    block, _ = _make_block_with_fake_model()
    block._api_key = "sam2-usage-key"
    block._execution_observer = UsageTrackingExecutionObserver()
    boxes = _make_box_detections()

    # when
    rows = _recorded_model_rows(
        lambda: block.run(
            images=[_make_frame(frame_number=0), _make_frame(frame_number=1)],
            boxes=[boxes, boxes],
            model_id="sam2video/small",
            prompt_mode="first_frame",
            prompt_interval=30,
            threshold=0.0,
        )
    )

    # then
    assert len(rows) == 1, rows
    assert rows[0]["resource_id"] == "sam2video/small"
    assert rows[0]["processed_frames"] == 2


def test_sam2_video_remote_mode_rejection_is_billed_as_an_errored_model_row():
    """The rejection is raised inside the observed call, as it was inside the
    decorator - so it stays visible in per-model telemetry."""
    # given
    import json

    import pytest

    from inference.core.interfaces.workflows_execution_observer import (
        UsageTrackingExecutionObserver,
    )

    block = SegmentAnything2VideoBlockV1(
        model_manager=MagicMock(),
        api_key="sam2-usage-key",
        step_execution_mode=StepExecutionMode.REMOTE,
        execution_observer=UsageTrackingExecutionObserver(),
    )

    # when
    def run_block():
        with pytest.raises(NotImplementedError):
            block.run(
                images=[_make_frame()],
                boxes=None,
                model_id="sam2video/small",
                prompt_mode="first_frame",
                prompt_interval=30,
                threshold=0.0,
            )

    rows = _recorded_model_rows(run_block)

    # then
    assert len(rows) == 1, rows
    assert (
        json.loads(rows[0]["resource_details"])["error_type"] == "NotImplementedError"
    )
