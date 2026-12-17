"""Check completed action ranges against a procedure per video stream."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from itertools import groupby, repeat
from typing import List, Literal, Type, Union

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
    BOOLEAN_KIND,
    DICTIONARY_KIND,
    LIST_OF_VALUES_KIND,
    STRING_KIND,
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


class BlockManifest(_ActionConsumer):
    """Configure one procedure with distinct opening and closing steps."""

    model_config = _schema(
        "Action Sequence Validator",
        "Check for missing or misplaced steps once per cycle. Incomplete coverage sends a cycle to review without a violation.",
    )
    type: Literal["roboflow_core/action_sequence_validator@v1"]
    completed_actions: Selector(kind=[ACTION_RECOGNITION_PREDICTION_KIND]) = Field(
        description="Final ranges from the same model. Early actions can merge.",
        examples=["$steps.ar.completed_actions"],
    )
    expected_sequence: List[str] = Field(
        min_length=2,
        max_length=64,
        description="Ordered class names. The first opens a cycle and the last closes it. Each boundary must occur once.",
        examples=[["pick", "insert", "inspect", "seal"]],
    )
    strict_order: bool = Field(
        default=True, description="Require steps in order. Extra retries are allowed."
    )
    max_cycle_duration_seconds: float = Field(
        default=300,
        gt=0,
        allow_inf_nan=False,
        description="Review unfinished cycles past this video duration when another action completes.",
        examples=[45],
    )
    reset: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=False,
        description="Discard this stream's partial cycle and ignore actions starting through this frame.",
    )

    @model_validator(mode="after")
    def _validate(self):
        self._check_source(self.completed_actions, outputs={"completed_actions"})
        labels = self.expected_sequence
        if any(not label.strip() for label in labels) or any(
            a == b for a, b in zip(labels, labels[1:])
        ):
            raise ValueError("Use nonblank steps without adjacent duplicates.")
        if labels.count(labels[0]) != 1 or labels.count(labels[-1]) != 1:
            raise ValueError("Use unique start and end steps.")
        return self

    @classmethod
    def get_parameters_accepting_batches(cls):
        """Return the aligned frame inputs."""
        return ["image", "completed_actions", "predictions"]

    @classmethod
    def get_parameters_accepting_batches_and_scalars(cls):
        """Allow one reset flag or a flag for each frame."""
        return ["reset"]

    @classmethod
    def describe_outputs(cls):
        """Return one verdict row per closure or one quiet row."""
        return [
            OutputDefinition(name=name, kind=[kind])
            for name, kind in (
                ("has_violation", BOOLEAN_KIND),
                ("cycle_completed", BOOLEAN_KIND),
                ("missing_steps", LIST_OF_VALUES_KIND),
                ("out_of_order_steps", LIST_OF_VALUES_KIND),
                ("summary", STRING_KIND),
                ("cycle_record", DICTIONARY_KIND),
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


def _diagnose(expected, observed, *, strict):
    absent = Counter(expected) - Counter(observed)
    missing = []
    for label in expected:
        if absent[label]:
            missing.append(label)
            absent[label] -= 1
    if not strict:
        return missing, []

    # Longest common subsequence. Prefer the earliest required slots on ties.
    best = [()] * (len(expected) + 1)
    for label in observed:
        previous = best
        best = [()]
        for i, required in enumerate(expected):
            if required == label:
                candidate = previous[i] + (i,)
            else:
                candidate = best[i]
            best.append(
                min((candidate, previous[i + 1]), key=lambda path: (-len(path), path))
            )
    unmatched = Counter(missing)
    displaced = []
    for i, label in enumerate(expected):
        if i in best[-1]:
            continue
        if unmatched[label]:
            unmatched[label] -= 1
        else:
            displaced.append(label)
    return missing, displaced


@dataclass
class _Stream:
    video: str
    generation: str
    fps: float
    frame: int
    cutoff: int = -1
    last_end: int = -1
    number: int = 0
    steps: list = field(default_factory=list)
    issue: str = ""
    ended: bool = False

    def _close(self, expected, *, end, strict=True, reason=""):
        self.number += 1
        observed = [step.class_name for step in self.steps]
        start = self.steps[0].start_frame_idx
        reason = reason or self.issue
        missing, displaced = (
            ([], []) if reason else _diagnose(expected, observed, strict=strict)
        )
        failed = bool(missing or displaced)
        status = "review" if reason else "violation" if failed else "pass"
        record = dict(
            video_identifier=self.video,
            stream_generation=self.generation,
            cycle_id=self.number,
            status=status,
            reason=reason,
            expected_sequence=list(expected),
            observed_steps=observed,
            missing_steps=missing,
            out_of_order_steps=displaced,
            start_frame_idx=start,
            end_frame_idx=end,
            source_fps=self.fps,
            duration_seconds=(end - start + 1) / self.fps,
            step_durations_seconds=[
                (s.end_frame_idx - s.start_frame_idx + 1) / self.fps for s in self.steps
            ],
        )
        summary = f"Cycle {self.number} {status}"
        if reason:
            summary += f" ({reason})"
        if missing:
            summary += ", missing " + ", ".join(missing)
        if displaced:
            summary += ", out of order " + ", ".join(displaced)
        self.steps.clear()
        self.issue = ""
        return dict(
            has_violation=failed,
            cycle_completed=True,
            missing_steps=missing,
            out_of_order_steps=displaced,
            summary=summary,
            cycle_record=record,
        )

    def _consume(self, actions, *, expected, strict, seconds, coverage, final):
        rows = []
        budget = max(1, int(seconds * self.fps))
        ordered = sorted(
            actions, key=lambda a: (a.end_frame_idx, a.start_frame_idx, a.class_name)
        )
        for end, group in groupby(ordered, key=lambda a: a.end_frame_idx):
            if self.steps and end >= self.steps[0].start_frame_idx + budget:
                rows.append(
                    self._close(
                        expected,
                        end=self.steps[0].start_frame_idx + budget - 1,
                        reason="timeout",
                    )
                )

            relevant = [
                a
                for a in group
                if a.class_name in expected and a.start_frame_idx > self.cutoff
            ]
            if not relevant:
                continue

            ambiguous = (
                end <= self.last_end or len({a.class_name for a in relevant}) > 1
            )
            self.last_end = max(end, self.last_end)
            for action in relevant:
                if action.class_name == expected[0]:
                    if self.steps:
                        rows.append(
                            self._close(
                                expected,
                                end=max(
                                    self.steps[-1].end_frame_idx,
                                    action.start_frame_idx - 1,
                                ),
                                reason="new start",
                            )
                        )
                elif not self.steps:
                    continue

                if len(self.steps) < 256:
                    self.steps.append(action)
                else:
                    self.issue = "too many steps"

                start = self.steps[0].start_frame_idx
                if ambiguous or action.start_frame_idx < start:
                    self.issue = "ambiguous order"
                if end >= start + budget:
                    rows.append(
                        self._close(expected, end=start + budget - 1, reason="timeout")
                    )
                elif action.class_name == expected[-1]:
                    covered = any(lo <= start and hi >= end for lo, hi in coverage)
                    rows.append(
                        self._close(
                            expected,
                            end=max(start, end),
                            strict=strict,
                            reason="" if covered else "coverage gap",
                        )
                    )

        if final and not self.ended:
            self.ended = True
            if self.steps:
                rows.append(self._close(expected, end=self.frame, reason="file ended"))
        return rows


class ActionSequenceValidatorBlockV1(WorkflowBlock):
    """Keep bounded cycle evidence per video without retaining images."""

    def __init__(self):
        self._streams = OrderedDict()

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the validator configuration."""
        return BlockManifest

    def run(
        self,
        image,
        completed_actions,
        predictions,
        expected_sequence,
        strict_order,
        max_cycle_duration_seconds,
        reset,
    ) -> BlockResult:
        """Validate completed events in source-frame finish order.

        Args:
            image (Batch): Original video frames.
            completed_actions (Batch): Final ranges per frame.
            predictions (Batch): Coverage and generation per frame.
            expected_sequence (list): Required labels.
            strict_order (bool): Check relative order.
            max_cycle_duration_seconds (float): Video time limit.
            reset (bool or Batch): Clear open state for selected streams.

        Returns:
            One list of cycle rows per frame.
        """
        flags = repeat(reset) if isinstance(reset, bool) else reset
        results = []
        for frame, actions, context, clear in zip(
            image, completed_actions, predictions, flags
        ):
            meta = frame.video_metadata
            video = meta.video_identifier
            state = self._streams.pop(video, None)
            changed = state is not None and (
                state.generation != context.stream_generation
                or meta.frame_number < state.frame
            )
            rows = []
            if changed and state.steps and not clear:
                rows.append(
                    state._close(
                        expected_sequence, end=state.frame, reason="stream reset"
                    )
                )

            if state is None or changed or clear:
                state = _Stream(
                    video,
                    context.stream_generation,
                    context.source_fps or 30,
                    meta.frame_number,
                )
            state.frame = meta.frame_number
            self._streams[video] = state
            if len(self._streams) > 256:
                self._streams.popitem(last=False)

            if clear:
                state.cutoff = state.frame
            elif not changed:
                final = getattr(meta, "is_last_frame", None)
                if final is None:
                    final = (
                        meta.comes_from_video_file
                        and meta.total_frames
                        and meta.frame_number >= meta.total_frames
                    )
                rows.extend(
                    state._consume(
                        actions,
                        expected=expected_sequence,
                        strict=strict_order,
                        seconds=max_cycle_duration_seconds,
                        coverage=context.covered_frame_ranges or (),
                        final=final,
                    )
                )
            results.append(
                rows
                or [
                    dict(
                        has_violation=False,
                        cycle_completed=False,
                        missing_steps=[],
                        out_of_order_steps=[],
                        summary="",
                        cycle_record={},
                    )
                ]
            )
        return results
