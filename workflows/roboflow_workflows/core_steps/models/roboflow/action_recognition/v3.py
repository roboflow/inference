"""Action recognition block that also reports new and completed action ranges."""

import math
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Tuple, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.models.roboflow.action_recognition.frame_padding import (
    _pad_frames_to_uniform_size,
)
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
from roboflow_workflows.utils.action_recognition import CONTINUOUS_MERGE_GAP

from inference_models.models.base.action_recognition import ActionRecognitionContract
from inference_models.models.base.action_recognition import (
    ActionRecognitionPrediction as ModelActionRecognitionPrediction,
)

LONG_DESCRIPTION = V2_LONG_DESCRIPTION + """
Two additional outputs list action_recognition_prediction ranges. Each list
is empty on frames with no corresponding event.

Use new_actions for early alerts. It reports a range when it first appears
in the merged timeline. A later window can extend the range or join it to
another range of the same class without a new alert. Two ranges reported on
different frames can therefore trigger two alerts for one final action.

Use completed_actions to count merged ranges or read their final frames.
Completion usually comes about one model window after the action ends.
The buffer and any pending call must both start past the end plus the merge
gap. For continuous, half-open spans the gap is one source frame. For discrete
spans it is the sampling interval rounded up to a whole source frame. A slow
background call can add delay. Adjacent actions of the same class can merge
and count as one.

Use Dynamic Crop v3 after a tracker to classify each track independently.
The model's own resize runs before buffering. If sampled sizes still vary,
the block centers the frames on black canvases using the window's maximum
height and width rounded up to even dimensions. A disappearing track sends
no final frame, so its last window or completion may never arrive.

For a handoff alert, use ActionRecognitionPredictionsPropertyExtract to read
class_name from new_actions. Continue If can check for "handoff" and run a
Webhook Sink once per matching frame. In the sink's json_payload_operations,
apply ActionRecognitionPredictionsToDictionaries to the actions field.
One request can contain several ranges.
Set cooldown_seconds to 0 to allow consecutive requests. The default five
seconds can suppress a second handoff.

The last reported file frame completes all open ranges if it reaches the
block. Extra frames can extend or join completed ranges without revising
earlier events, so the count can differ from the final timeline if the file
understates its frame count. Stopping a live stream does not flush its tail.
Rewinding a stream or changing the class filter, stride, confidence, window
length or model starts a new stream generation. A changed server model
contract also starts a new generation. Both event lists belong to
the current generation. A reset or stream eviction discards open ranges.
The 5000-range timeline limit completes open ranges as it drops them.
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

    _gateway_contract: Optional[ActionRecognitionContract] = None
    _end_exclusive_spans = False

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def _create_bookkeeping(
        self, *, signature: tuple, background: bool
    ) -> _ActionRecognitionBookkeeping:
        return _ActionRecognitionBookkeeping(signature=signature, background=background)

    def _get_model(self, model_id: str):
        model = super()._get_model(model_id=model_id)
        # A proxy can refresh its metadata under the same model ID. Never
        # combine samples or pending results from different contracts.
        contract = getattr(model, "action_recognition_contract", None)
        half_open = getattr(contract or model, "end_exclusive_spans", False) is True
        if contract != self._gateway_contract or half_open != self._end_exclusive_spans:
            self._clear_streams()
            self._gateway_contract = contract
            self._end_exclusive_spans = half_open

        return model

    def _sample_frame(self, *, model, **kwargs) -> Tuple[float, float, int]:
        # Only v3 opts in to the proxy's pre-buffer transform. Local and
        # REMOTE models already expose it directly.
        sampling = super()._sample_frame(
            model=self._gateway_contract or model, **kwargs
        )

        return sampling

    @classmethod
    def _prepare_frames_for_model(cls, frames: List[Any]) -> List[Any]:
        normalized = super()._prepare_frames_for_model(frames)
        padded = _pad_frames_to_uniform_size(normalized)

        return padded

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
        # Only a declared half-open contract guarantees that *future*
        # segments can join a range by at most one source frame. A single
        # continuous result is insufficient evidence for an unknown model.
        merge_gap = (
            CONTINUOUS_MERGE_GAP if self._end_exclusive_spans else call.merge_stride()
        )
        bookkeeping.events.record_merge(
            before,
            bookkeeping.timeline,
            merge_gap=merge_gap,
        )

    def _process_frame(self, model, image: WorkflowImageData, **kwargs) -> dict:
        output = super()._process_frame(model=model, image=image, **kwargs)

        # A reset replaces the bookkeeping. Only the current generation can
        # trigger downstream work on this frame.
        bookkeeping = self._video_bookkeeping[image.video_metadata.video_identifier]
        events = bookkeeping.events
        first_window_frame = _first_window_frame(bookkeeping)
        if _is_last_file_frame(image.video_metadata):
            events.complete_all()
        elif first_window_frame is not None:
            events.complete_before(first_window_frame)
        new_actions, completed_actions = events.take()

        output["new_actions"] = new_actions
        output["completed_actions"] = completed_actions

        return output
