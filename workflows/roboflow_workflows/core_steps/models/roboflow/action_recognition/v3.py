"""Action recognition block that also reports new and completed action ranges."""

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.models.roboflow.action_recognition.timeline_events import (
    TimelineEvents,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    LONG_DESCRIPTION as V2_LONG_DESCRIPTION,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    ActionRecognitionModelBlockV2,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    BlockManifest as V2Manifest,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    _ActionRecognitionBookkeeping as V2Bookkeeping,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    _is_last_file_frame,
    _WindowCall,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    ACTION_RECOGNITION_PREDICTION_KIND,
)
from roboflow_workflows.prototypes.block import WorkflowBlockManifest

from inference_models.models.base.action_recognition import (
    ActionRecognitionPrediction as ModelActionRecognitionPrediction,
)

LONG_DESCRIPTION = V2_LONG_DESCRIPTION + """
Two more outputs report changes of the timeline, so downstream blocks can act
once per range instead of once per frame. Both are lists of
action_recognition_prediction entries, the same entries as the timeline, and
both are empty on frames where nothing changed.

new_actions holds the ranges that first appear in the timeline on this frame.
Use it for alerts: a Continue If step that tests its class names fires once per
new range, not on every frame. The entry shows the range as the first merge
reported it. Later windows can widen the range or fuse it with a neighbor of
its class; such changes do not report the range again. Because two new ranges
can later fuse into one, one action can raise more than one alert. Count
actions with completed_actions instead.

completed_actions holds the ranges that no later window can change. Each range
of the timeline is completed exactly once, so the completed lists of a video
add up to its timeline. Use it to count actions or to read their final frames.
A range is completed when every later window starts after the range end plus
the merge gap (one sampling stride), which is about one window length after
the action ends. A failed or skipped window does not delay it. On a video file
that reports its frame count, the last frame completes every remaining range.
A live stream completes its last ranges only when its state resets, for example
when a window input changes. The ranges of the old state are then completed on
the first frame of the new one. A range that the 5000-range ceiling drops is
completed on that frame if it was not yet completed. A stream whose state is
dropped because the block tracks too many videos, or because model_id changes,
loses its open ranges. A video file that delivers frames past its reported
frame count can still widen a completed range. The block does not report that
range again, so counts stay correct, but its completed entry ends earlier than
the timeline range.
"""


@dataclass
class _ActionRecognitionBookkeeping(V2Bookkeeping):
    events: TimelineEvents = field(default_factory=TimelineEvents)


def _first_window_frame(bookkeeping: _ActionRecognitionBookkeeping) -> Optional[int]:
    """The lowest source frame that any later window can report.

    A window reports spans from its first sample on, and continuous spans from
    the floor of that sample's intended frame. The buffer only slides forward,
    so its first sample and a call still running bound every later window.
    """
    if not bookkeeping.sampled:
        return None

    first_samples = [bookkeeping.sampled[0]]
    if bookkeeping.pending is not None:
        first_samples.append(bookkeeping.pending.sampled[0])
    first_frame = math.floor(
        min(sample.intended_frame_number for sample in first_samples)
    )

    return first_frame


class BlockManifest(V2Manifest):
    # The workload audit reads hooks each manifest declares itself. v3 buffers
    # video and loads the same model as v2.
    discover_work_operations = V2Manifest.discover_work_operations
    discover_dependent_resources = V2Manifest.discover_dependent_resources
    get_actual_restrictions = V2Manifest.get_actual_restrictions

    model_config = ConfigDict(
        json_schema_extra={
            **V2Manifest.model_config["json_schema_extra"],
            "version": "v3",
            "long_description": LONG_DESCRIPTION,
        }
    )
    type: Literal["roboflow_core/roboflow_action_recognition_model@v3"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            *V2Manifest.describe_outputs(),
            OutputDefinition(
                name="new_actions",
                kind=[ACTION_RECOGNITION_PREDICTION_KIND],
            ),
            OutputDefinition(
                name="completed_actions",
                kind=[ACTION_RECOGNITION_PREDICTION_KIND],
            ),
        ]


class ActionRecognitionModelBlockV3(ActionRecognitionModelBlockV2):
    """Report the v2 result plus the action ranges that start or complete per frame."""

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def _create_bookkeeping(
        self, *, signature: tuple, background: bool
    ) -> _ActionRecognitionBookkeeping:
        return _ActionRecognitionBookkeeping(signature=signature, background=background)

    def _apply_call_result(
        self,
        bookkeeping: _ActionRecognitionBookkeeping,
        *,
        call: _WindowCall,
        segments: List[ModelActionRecognitionPrediction],
    ) -> None:
        # Diff the merged timeline, not the raw segments: overlapping windows
        # repeat and split one action.
        before = list(bookkeeping.timeline)
        super()._apply_call_result(
            bookkeeping=bookkeeping, call=call, segments=segments
        )
        bookkeeping.events.record_merge(
            before,
            bookkeeping.timeline,
            merge_gap=call.merge_stride(),
        )

    def _process_frame(self, model, image: WorkflowImageData, **kwargs) -> dict:
        video_id = image.video_metadata.video_identifier
        previous = self._video_bookkeeping.get(video_id)
        output = super()._process_frame(model=model, image=image, **kwargs)

        bookkeeping = self._video_bookkeeping[video_id]
        if previous is not None and previous is not bookkeeping:
            # A reset drops the old state, so its open ranges can no longer change.
            previous.events.complete_all()
            _, reset_completed = previous.events.take()
        else:
            reset_completed = []

        events = bookkeeping.events
        first_window_frame = _first_window_frame(bookkeeping)
        if _is_last_file_frame(image.video_metadata):
            events.complete_all()
        elif first_window_frame is not None:
            events.complete_before(first_window_frame)
        new_actions, completed_actions = events.take()

        output["new_actions"] = new_actions
        output["completed_actions"] = reset_completed + completed_actions

        return output
