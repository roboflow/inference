"""Version 3: new and completed action ranges derived from the merged timeline."""

import random
import threading
from unittest.mock import Mock

import pytest
from roboflow_workflows.core_steps.common.serializers import serialize_wildcard_kind
from roboflow_workflows.core_steps.models.roboflow.action_recognition import (
    v1 as v1_module,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    ActionRecognitionModelBlockV2,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    ActionRecognitionModelBlockV3,
    BlockManifest,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3_tensor import (
    ActionRecognitionModelBlockV3 as TensorActionRecognitionModelBlockV3,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3_tensor import (
    BlockManifest as TensorBlockManifest,
)
from roboflow_workflows.execution_engine.entities.types import (
    ACTION_RECOGNITION_PREDICTION_KIND,
    ACTION_RECOGNITION_RESULT_KIND,
)

from inference_models import (
    ActionRecognitionPrediction as ModelActionRecognitionPrediction,
)
from inference_models.models.base.action_recognition import ActionRecognitionContract

from .helpers import (
    _FakeActionRecognitionModel,
    _make_frame,
    _model_segment,
    _run,
    make_block,
)

CLASSES = ("walk", "run", "fall")
# Four source frames per second, two samples per second: samples sit two source
# frames apart, so two ranges of one class merge across a gap of two frames.
WINDOW = {"window_seconds": 2.0, "stride_seconds": 0.5, "class_filter": CLASSES}


def _ranges(entries):
    return [
        (entry.class_name, entry.start_frame_idx, entry.end_frame_idx)
        for entry in entries
    ]


def _make_block(responses=None, tensor=False, block_type=None):
    block_type = block_type or (
        TensorActionRecognitionModelBlockV3 if tensor else ActionRecognitionModelBlockV3
    )
    block, model = make_block(block_type, responses=responses)

    return block, model


def _drive(
    block, frame_numbers, *, total_frames=None, video_id="stream-0", fps=4.0, **kwargs
):
    outputs = []
    for frame_number in frame_numbers:
        frame = _make_frame(
            frame_number,
            video_id=video_id,
            fps=fps,
            comes_from_video_file=total_frames is not None,
            total_frames=total_frames,
        )
        outputs.append(_run(block, frame, **{**WINDOW, **kwargs}))

    return outputs


def _events_by_frame(frame_numbers, outputs, output_name):
    events = {
        frame_number: _ranges(output[output_name])
        for frame_number, output in zip(frame_numbers, outputs)
        if output[output_name]
    }

    return events


@pytest.mark.parametrize("manifest_type", [BlockManifest, TensorBlockManifest])
def test_manifest_adds_new_and_completed_actions_to_predictions(manifest_type):
    manifest = manifest_type.model_validate(
        {
            "type": "roboflow_core/roboflow_action_recognition_model@v3",
            "name": "actions",
            "images": "$inputs.image",
            "model_id": "cosmos-3-edge",
        }
    )

    outputs = {output.name: output.kind for output in manifest.describe_outputs()}

    assert outputs == {
        "predictions": [ACTION_RECOGNITION_RESULT_KIND],
        "new_actions": [ACTION_RECOGNITION_PREDICTION_KIND],
        "completed_actions": [ACTION_RECOGNITION_PREDICTION_KIND],
    }
    assert manifest_type.model_json_schema()["version"] == "v3"


@pytest.mark.parametrize("total_frames", [None, 24])
def test_predictions_match_v2_for_the_same_model_answers(total_frames):
    responses = [
        [],
        [_model_segment("walk", 1, 2)],
        [_model_segment("walk", 0, 3), _model_segment("run", 3, 3)],
        [],
        [_model_segment("fall", 2, 3)],
    ]
    frame_numbers = range(1, 25)
    v2_block, _ = _make_block(
        responses=list(responses), block_type=ActionRecognitionModelBlockV2
    )
    v3_block, _ = _make_block(responses=list(responses))

    v2_outputs = _drive(v2_block, frame_numbers, total_frames=total_frames)
    v3_outputs = _drive(v3_block, frame_numbers, total_frames=total_frames)

    for v2_output, v3_output in zip(v2_outputs, v3_outputs):
        v2_predictions = serialize_wildcard_kind(v2_output["predictions"])
        v3_predictions = serialize_wildcard_kind(v3_output["predictions"])
        v2_predictions.pop("stream_generation")
        v3_predictions.pop("stream_generation")
        assert v3_predictions == v2_predictions


def test_a_range_is_new_once_and_widening_does_not_report_it_again():
    # Calls fire on frames 3, 5, 7, ...; the second call widens the first range.
    block, _ = _make_block(
        responses=[[_model_segment("walk", 0, 1)], [_model_segment("walk", 0, 2)]]
    )
    frame_numbers = list(range(1, 10))

    outputs = _drive(block, frame_numbers)

    assert _ranges(outputs[4]["predictions"].timeline) == [("walk", 1, 5)]
    assert _events_by_frame(frame_numbers, outputs, "new_actions") == {
        3: [("walk", 1, 3)]
    }


def test_a_range_completes_when_every_later_window_starts_past_its_merge_gap():
    # The walk ends at frame 3. A window that starts at frame 5 can still merge
    # a span starting there (gap 2); the first window starting at 7 cannot.
    block, _ = _make_block(
        responses=[[_model_segment("walk", 0, 1)], [], [], [], [], [], []]
    )
    frame_numbers = list(range(1, 20))

    outputs = _drive(block, frame_numbers)

    window_starts = {
        frame_number: output["predictions"].analyzed_from_frame
        for frame_number, output in zip(frame_numbers, outputs)
    }
    assert (window_starts[11], window_starts[13]) == (5, 7)
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        13: [("walk", 1, 3)]
    }


@pytest.mark.parametrize(
    "start, end, half_open, declared, bounds, completion_frame",
    [
        pytest.param(0.5, 1.5, True, True, (5, 14), 50, id="continuous"),
        pytest.param(0.5, 2.0, True, True, (5, 19), 60, id="still-adjacent"),
        pytest.param(1, 2, False, False, (10, 20), 70, id="discrete"),
        pytest.param(0.5, 1.5, True, False, (5, 14), 60, id="undeclared"),
    ],
)
@pytest.mark.parametrize("proxy", [False, True])
def test_completion_uses_the_model_span_contract(
    start, end, half_open, declared, bounds, completion_frame, proxy
):
    # At 30 FPS sampled at 3 FPS, the first available sample advances to
    # 20 on frame 50. It can still extend 5–19, but cannot extend 5–14
    # unless the model may return discrete indices ten frames apart.
    segment = ModelActionRecognitionPrediction(
        start_frame_idx=start,
        end_frame_idx=end,
        class_name="walk",
        end_exclusive=half_open,
    )
    block, model = _make_block(responses=[[segment]])
    model.supports_observed_duration = half_open
    if proxy:
        model.action_recognition_contract = ActionRecognitionContract(
            class_names=None,
            video_sampling=model.video_sampling,
            supports_observed_duration=half_open,
            end_exclusive_spans=declared,
        )
    else:
        model.end_exclusive_spans = declared

    numbers = range(81)
    outputs = _drive(
        block, numbers, fps=30, sample_fps=3, window_seconds=4 / 3, stride_seconds=2 / 3
    )

    expected = [("walk", *bounds)]
    assert _ranges(outputs[-1]["predictions"].timeline) == expected
    assert _events_by_frame(numbers, outputs, "completed_actions") == {
        completion_frame: expected
    }


@pytest.mark.parametrize("change", ["span_convention", "resize"])
def test_proxy_contract_change_starts_a_generation_even_with_the_same_model_id(change):
    segment = ModelActionRecognitionPrediction(0.5, 1.5, "walk", end_exclusive=True)
    block, model = _make_block(responses=[[segment]])
    settings = dict(
        class_names=None,
        video_sampling=model.video_sampling,
        end_exclusive_spans=True,
    )
    model.action_recognition_contract = ActionRecognitionContract(**settings)
    (first,) = _drive(block, [1])

    # The proxy regularly refreshes route metadata. Equal values must
    # preserve the window and allow its first call to run.
    model.action_recognition_contract = ActionRecognitionContract(**settings)
    _, opened = _drive(block, [2, 3])
    assert opened["new_actions"]
    generation = first["predictions"].stream_generation
    assert opened["predictions"].stream_generation == generation

    if change == "span_convention":
        settings["end_exclusive_spans"] = False
    else:
        settings["frame_storage_transform"] = lambda frame: frame[:1, :1]
    model.action_recognition_contract = ActionRecognitionContract(**settings)
    (reset,) = _drive(block, [4])

    assert reset["predictions"].stream_generation != generation
    assert reset["predictions"].timeline == []
    assert reset["completed_actions"] == []


def test_a_later_window_can_still_extend_a_range_until_it_completes():
    # The third call fires on frame 7, covers frames 1-7 and extends the walk.
    block, _ = _make_block(
        responses=[
            [_model_segment("walk", 0, 1)],
            [],
            [_model_segment("walk", 0, 3)],
        ]
    )
    frame_numbers = list(range(1, 24))

    outputs = _drive(block, frame_numbers)

    assert _events_by_frame(frame_numbers, outputs, "new_actions") == {
        3: [("walk", 1, 3)]
    }
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        17: [("walk", 1, 7)]
    }


def test_fused_ranges_complete_once_as_the_range_they_became():
    # Two walks of one window sit six frames apart, so they stay separate until
    # the next window's walk bridges them.
    block, _ = _make_block(
        responses=[
            [],
            [],
            [_model_segment("walk", 0, 0), _model_segment("walk", 3, 3)],
            [_model_segment("walk", 0, 3)],
        ]
    )
    frame_numbers = list(range(1, 30))

    outputs = _drive(block, frame_numbers)

    assert _events_by_frame(frame_numbers, outputs, "new_actions") == {
        7: [("walk", 1, 1), ("walk", 7, 7)]
    }
    completed = _events_by_frame(frame_numbers, outputs, "completed_actions")
    assert list(completed.values()) == [[("walk", 1, 9)]]
    assert _ranges(outputs[-1]["predictions"].timeline) == [("walk", 1, 9)]


def test_the_last_file_frame_completes_every_open_range():
    block, _ = _make_block(responses=[[], [], [], [_model_segment("run", 2, 3)]])
    frame_numbers = list(range(1, 10))

    outputs = _drive(block, frame_numbers, total_frames=9)

    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        9: [("run", 7, 9)]
    }


def test_a_live_stream_keeps_a_recent_range_open():
    block, _ = _make_block(responses=[[], [], [], [_model_segment("run", 2, 3)]])
    frame_numbers = list(range(1, 10))

    outputs = _drive(block, frame_numbers)

    assert _ranges(outputs[-1]["predictions"].timeline) == [("run", 7, 9)]
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {}


def test_class_filter_keeps_other_classes_out_of_the_events():
    block, _ = _make_block(
        responses=[[_model_segment("walk", 0, 1), _model_segment("sit", 0, 1)]]
    )
    frame_numbers = list(range(1, 6))

    outputs = _drive(block, frame_numbers, total_frames=5, class_filter=("walk",))

    assert _events_by_frame(frame_numbers, outputs, "new_actions") == {
        3: [("walk", 1, 3)]
    }
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        5: [("walk", 1, 3)]
    }


def test_failed_windows_do_not_delay_completion():
    failure = RuntimeError("model unavailable")
    block, _ = _make_block(
        responses=[[_model_segment("walk", 0, 1)], failure, failure, failure, failure]
    )
    frame_numbers = list(range(1, 20))

    outputs = _drive(block, frame_numbers)

    assert outputs[4]["predictions"].error_status == "model unavailable"
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        13: [("walk", 1, 3)]
    }


def test_skipped_windows_do_not_delay_completion():
    # Frames 6 to 9 never arrive, so regular sampling misses samples and the
    # windows that need them are skipped.
    block, model = _make_block(responses=[[_model_segment("walk", 0, 1)]])
    frame_numbers = [1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17]

    outputs = _drive(block, frame_numbers, requires_regular_sampling=True)

    assert any(
        "Missing required samples" in output["predictions"].error_status
        for output in outputs
    )
    # Frame 13 is the first whose buffer starts past the walk's merge gap,
    # although its first samples are missing.
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        13: [("walk", 1, 3)]
    }


@pytest.mark.parametrize(
    "frame_number, changes",
    [
        pytest.param(2, {}, id="frame_number_goes_back"),
        pytest.param(9, {"class_filter": ("walk",)}, id="new_filter"),
        pytest.param(9, {"stride_seconds": 1.0}, id="new_stride"),
        pytest.param(9, {"confidence": 0.6}, id="new_confidence"),
        pytest.param(9, {"window_seconds": 3.0}, id="new_window"),
    ],
)
def test_reset_discards_open_ranges_of_the_old_generation(frame_number, changes):
    block, _ = _make_block(responses=[[], [], [_model_segment("walk", 2, 3)]])
    outputs = _drive(block, range(1, 9))
    assert _ranges(outputs[-1]["predictions"].timeline) == [("walk", 5, 7)]
    old_generation = outputs[-1]["predictions"].stream_generation

    reset, after_reset = _drive(block, [frame_number, frame_number + 1], **changes)

    assert reset["predictions"].stream_generation != old_generation
    assert reset["predictions"].timeline == []
    assert reset["new_actions"] == []
    assert reset["completed_actions"] == []
    assert after_reset["completed_actions"] == []


def test_model_change_discards_open_ranges_of_the_previous_model():
    block, _ = _make_block(responses=[[_model_segment("walk", 0, 1)]])
    previous = _drive(block, range(1, 4))[-1]
    assert _ranges(previous["new_actions"]) == [("walk", 1, 3)]
    block._model_manager = Mock()
    block._model_manager.load_action_recognition_model.return_value = (
        _FakeActionRecognitionModel()
    )

    (reset,) = block.run(images=[_make_frame(4)], model_id="other-model")

    assert (
        reset["predictions"].stream_generation
        != previous["predictions"].stream_generation
    )
    assert reset["predictions"].timeline == []
    assert reset["new_actions"] == []
    assert reset["completed_actions"] == []


def test_a_range_dropped_by_the_range_cap_completes_once(monkeypatch):
    monkeypatch.setattr(v1_module, "MAX_TIMELINE_ACTIONS", 1)
    block, _ = _make_block(
        responses=[[_model_segment("walk", 0, 0)], [_model_segment("run", 2, 2)]]
    )
    frame_numbers = list(range(1, 20))

    outputs = _drive(block, frame_numbers)

    assert _ranges(outputs[4]["predictions"].timeline) == [("run", 5, 5)]
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        5: [("walk", 1, 1)],
        15: [("run", 5, 5)],
    }


def test_frames_past_the_reported_count_do_not_complete_a_range_twice():
    # The container claims 9 frames, but 15 arrive. A later window widens the
    # run that the last reported frame already completed.
    block, _ = _make_block(
        responses=[
            [],
            [],
            [],
            [_model_segment("run", 2, 3)],
            [],
            [_model_segment("run", 0, 3)],
        ]
    )
    frame_numbers = list(range(1, 16))

    outputs = _drive(block, frame_numbers, total_frames=9)

    assert _ranges(outputs[-1]["predictions"].timeline) == [("run", 7, 13)]
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        9: [("run", 7, 9)]
    }


def test_events_are_copies_of_the_stream_state():
    block, _ = _make_block(responses=[[_model_segment("walk", 0, 1)]])
    frame_numbers = list(range(1, 16))
    outputs = _drive(block, frame_numbers[:3])

    outputs[-1]["new_actions"][0].end_frame_idx = 99
    outputs[-1]["new_actions"].clear()
    outputs += _drive(block, frame_numbers[3:])

    # An edited event would leak into the open range and stop its completion.
    assert _ranges(outputs[-1]["predictions"].timeline) == [("walk", 1, 3)]
    assert _events_by_frame(frame_numbers, outputs, "completed_actions") == {
        13: [("walk", 1, 3)]
    }


class _GatedActionRecognitionModel(_FakeActionRecognitionModel):
    """Holds each call until the test opens the gate, like a slow model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = threading.Event()

    def infer(self, frames, class_names=None, fps=None, **kwargs):
        assert self.gate.wait(timeout=5), "the test never opened the gate"
        result = super().infer(frames, class_names=class_names, fps=fps, **kwargs)
        return result


def test_a_running_background_call_holds_back_completion():
    # The first call (frame 3) reports a walk on frame 4, the frame that
    # collects it. The second call (frame 5) covers frames 1-5 and is held
    # while the buffer alone moves past the walk's merge gap.
    block, _ = _make_block()
    model = _GatedActionRecognitionModel(
        responses=[[_model_segment("walk", 0, 1)], [_model_segment("walk", 0, 2)]]
    )
    block._model = model
    outputs = {}
    try:
        for frame_number in range(1, 21):
            bookkeeping = block._video_bookkeeping.get("stream-0")
            pending = bookkeeping.pending if bookkeeping is not None else None
            if pending is not None and frame_number in (4, 15):
                model.gate.set()
                pending.future.exception(timeout=5)
                model.gate.clear()
            if frame_number == 14:
                buffer_start = bookkeeping.sampled[0].intended_frame_number
            (outputs[frame_number],) = _drive(
                block, [frame_number], background_inference=True
            )
    finally:
        model.gate.set()
        block.close()

    new = {n: _ranges(o["new_actions"]) for n, o in outputs.items() if o["new_actions"]}
    completed = {
        n: _ranges(o["completed_actions"])
        for n, o in outputs.items()
        if o["completed_actions"]
    }
    # Without the running call's bound, the walk would complete on frame 13.
    assert buffer_start > 3 + 2
    assert new == {4: [("walk", 1, 3)]}
    assert completed == {15: [("walk", 1, 5)]}
    assert _ranges(outputs[20]["predictions"].timeline) == [("walk", 1, 5)]


def _random_answers(seed, *, continuous, calls=60):
    rng = random.Random(seed)
    answers = []
    for _ in range(calls):
        segments = []
        for _ in range(rng.choice([0, 0, 1, 2, 3])):
            class_name = rng.choice(CLASSES)
            if continuous:
                start = rng.uniform(0, 4)
                segment = ModelActionRecognitionPrediction(
                    start_frame_idx=start,
                    end_frame_idx=rng.uniform(start, 4),
                    class_name=class_name,
                    end_exclusive=True,
                )
            else:
                start = rng.randrange(4)
                segment = _model_segment(class_name, start, rng.randrange(start, 4))
            segments.append(segment)
        answers.append(segments)

    return answers


# Continuous spans start from the floor of the intended sample frame, which a
# non-integer sampling stride (7 FPS sampled at 2 FPS) and regular sampling
# move away from the source frame.
GEOMETRIES = {
    "discrete": {"continuous": False, "fps": 4.0, "run": {}},
    "continuous": {
        "continuous": True,
        "fps": 7.0,
        "run": {"requires_regular_sampling": True, "max_sample_lateness_seconds": 0.2},
    },
}


@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("seed", range(12))
def test_completed_ranges_of_a_file_add_up_to_its_final_timeline(
    seed, geometry, tensor
):
    settings = GEOMETRIES[geometry]
    block, model = _make_block(
        responses=_random_answers(seed, continuous=settings["continuous"]),
        tensor=tensor,
    )
    model.supports_observed_duration = settings["continuous"]
    model.end_exclusive_spans = settings["continuous"]
    frame_numbers = list(range(1, 101))

    outputs = _drive(
        block,
        frame_numbers,
        total_frames=100,
        fps=settings["fps"],
        **settings["run"],
    )

    final_timeline = _ranges(outputs[-1]["predictions"].timeline)
    new_ranges = [entry for output in outputs for entry in output["new_actions"]]
    completed_ranges = [
        entry for output in outputs for entry in output["completed_actions"]
    ]
    assert sorted(_ranges(completed_ranges)) == sorted(final_timeline)
    # A completed range never changes afterwards.
    for index, output in enumerate(outputs):
        for entry in output["completed_actions"]:
            for later in outputs[index:]:
                assert entry in later["predictions"].timeline
    # Each new range grew into exactly one completed range of its class.
    for entry in new_ranges:
        owners = [
            final
            for final in completed_ranges
            if final.class_name == entry.class_name
            and final.start_frame_idx <= entry.start_frame_idx
            and entry.end_frame_idx <= final.end_frame_idx
        ]
        assert len(owners) == 1
    # A new range is part of the timeline of the frame that reports it.
    for output in outputs:
        for entry in output["new_actions"]:
            assert entry in output["predictions"].timeline
