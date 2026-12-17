"""Expand matching action ranges into individual sink inputs."""

import json
from collections import OrderedDict
from hashlib import sha256
from itertools import repeat
from typing import List, Literal, Optional, Type

from pydantic import Field, model_validator
from roboflow_workflows.core_steps.analytics.action_events.common import (
    _ActionConsumer,
    _schema,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import (
    ACTION_RECOGNITION_PREDICTION_KIND,
    FLOAT_KIND,
    INTEGER_KIND,
    STRING_KIND,
    VIDEO_CLIP_ANCHOR_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
)


class ForEachActionManifest(_ActionConsumer):
    """Select final records or early notifications from one scene model."""

    model_config = _schema(
        "For Each Action",
        "Send each matching action to a webhook or Vision Events. Use completed actions for records. Early alerts can merge.",
    )
    type: Literal["roboflow_core/for_each_action@v1"]
    actions: Selector(kind=[ACTION_RECOGNITION_PREDICTION_KIND]) = Field(
        description="Choose completed actions for final records or new actions for early cues.",
        examples=["$steps.ar.completed_actions", "$steps.ar.new_actions"],
    )
    class_filter: Optional[List[str]] = Field(
        default=None,
        description="Only send matching labels. Leave empty to send all actions.",
        examples=[["handoff"]],
    )
    anchor: Optional[Selector(kind=[VIDEO_CLIP_ANCHOR_KIND])] = Field(
        default=None,
        description="Optional Video Clip Recorder anchor from the original frame for Vision Events.",
        examples=["$steps.recorder.anchor"],
    )

    @model_validator(mode="after")
    def _validate(self):
        self._check_source(self.actions, outputs={"new_actions", "completed_actions"})
        return self

    @classmethod
    def get_parameters_accepting_batches(cls):
        """Return aligned video inputs."""
        return ["image", "actions", "predictions", "anchor"]

    @classmethod
    def describe_outputs(cls):
        """Return one set of fields for each matching range."""
        return [
            OutputDefinition(name=name, kind=[kind])
            for name, kind in (
                ("class_name", STRING_KIND),
                ("event_key", STRING_KIND),
                ("start_frame_idx", INTEGER_KIND),
                ("end_frame_idx", INTEGER_KIND),
                ("source_fps", FLOAT_KIND),
                ("anchor", VIDEO_CLIP_ANCHOR_KIND),
            )
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        """Return the work performed across frames."""
        return [WorkOperation.DATA_AGGREGATION, WorkOperation.TEMPORAL_BUFFERING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Describe the restrictions at this workflow step.

        Args:
            ignore_environment_restrictions (bool): Ignore host-specific restrictions.

        Returns:
            Restrictions for this step.
        """
        restrictions = actual_restrictions_of(
            declared=list(STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS),
            node_id=f"$steps.{self.name}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )
        return restrictions

    def discover_dependent_resources(self) -> List[DependentResource]:
        """Return an empty list since the model runs upstream."""
        return []


class ForEachActionBlockV1(WorkflowBlock):
    """Route one row per range without retaining video."""

    def __init__(self):
        self._streams = OrderedDict()

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the action routing configuration."""
        return ForEachActionManifest

    def run(
        self, image, actions, predictions, class_filter=None, anchor=None
    ) -> BlockResult:
        """Expand action ranges in input order.

        Args:
            image (Batch): Original frames.
            actions (Batch): Early or final ranges.
            predictions (Batch): Corresponding model metadata.
            class_filter (list): Optional allowed class names.
            anchor (Batch): Optional recorder anchors.

        Returns:
            One list of matching rows per frame.
        """
        results = []
        anchors = repeat(None) if anchor is None else anchor
        for frame, ranges, context, clip in zip(image, actions, predictions, anchors):
            rows = []
            results.append(rows)
            meta = frame.video_metadata
            video = meta.video_identifier
            generation = context.stream_generation
            previous = self._streams.pop(video, None)
            self._streams[video] = (generation, meta.frame_number)
            if len(self._streams) > 256:
                self._streams.popitem(last=False)

            # A reset frame can mix old and new completions without provenance.
            if previous and (
                previous[0] != generation or previous[1] > meta.frame_number
            ):
                continue

            if clip is not None and (
                clip.video_identifier != video
                or clip.frame_number != meta.frame_number
                or clip.frame_timestamp != meta.frame_timestamp
            ):
                raise ValueError("Connect the recorder to the same video frame.")

            for action in ranges:
                if class_filter and action.class_name not in class_filter:
                    continue

                start, end = action.start_frame_idx, action.end_frame_idx
                identity = json.dumps(
                    [video, generation, action.class_name, start, end]
                )
                rows.append(
                    dict(
                        class_name=action.class_name,
                        event_key=sha256(identity.encode()).hexdigest(),
                        start_frame_idx=start,
                        end_frame_idx=end,
                        source_fps=context.source_fps,
                        anchor=clip,
                    )
                )
        return results
