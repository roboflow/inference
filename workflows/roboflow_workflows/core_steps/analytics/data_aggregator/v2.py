"""Per-video reports over observations emitted by upstream workflow steps."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Dict, List, Literal, Optional, Type

from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.analytics.data_aggregator import v1
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    AllOperationsType,
)
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    build_operations_chain,
)
from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    DICTIONARY_KIND,
    FLOAT_KIND,
    IMAGE_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    WILDCARD_KIND,
    Selector,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    WorkflowBlock,
    WorkflowBlockManifest,
)

_Mode = Literal[v1.AggregationType, "collect", "last"]
_Unit = Literal["seconds", "minutes", "hours", "runs", "end_of_video"]
_MAX_ITEMS = 10000
_MAX_BYTES = 8 * 1024 * 1024
_TIME_FIELDS = ("start_s", "end_s", "duration_s")
_DESCRIPTION = """
Report once per recorded video or periodically. Connect video_reference_image to
the original image. Use end_of_video for files, and runs or elapsed wall time
for streams. Leave interval unset for end_of_video. Until a report is due,
each output is null. The report includes the triggering frame.

Pass only new observations on each frame. For Action Recognition Model v3 use
completed_actions. Group by class and choose duration_s for per-class totals
and means. Times use inclusive source frame ranges and the source FPS.
Collect keeps individual ranges in start order, up to 10,000 entries or
8 MiB of JSON per output. Last keeps the latest non-null value as a whole.
Select individual report fields in the workflow outputs to use sparse JSONL.
"""


class BlockManifest(v1.BlockManifest):
    """Configure per-video grouping, projections and report timing."""

    discover_work_operations = v1.BlockManifest.discover_work_operations
    discover_dependent_resources = v1.BlockManifest.discover_dependent_resources
    get_actual_restrictions = v1.BlockManifest.get_actual_restrictions

    model_config = ConfigDict(
        json_schema_extra={
            **v1.BlockManifest.model_config["json_schema_extra"],
            "version": "v2",
            "short_description": "Summarize events by group at the end of a video or at intervals.",
            "long_description": _DESCRIPTION,
        }
    )
    type: Literal["roboflow_core/data_aggregator@v2"]
    video_reference_image: Optional[Selector(kind=[IMAGE_KIND])] = Field(
        default=None,
        description="Original frame carrying the stream identifier, frame number and source FPS. Required for end_of_video.",
        examples=["$inputs.image"],
    )
    interval_unit: _Unit = Field(
        default="seconds",
        description="Report after a number of runs, elapsed wall time or the last frame of a video file.",
        examples=["end_of_video"],
        json_schema_extra={"always_visible": True},
    )
    interval: Optional[int] = Field(
        default=None,
        gt=0,
        description="Positive interval for periodic reports. Omit for end_of_video.",
        examples=[10],
        json_schema_extra={
            "relevant_for": {
                "interval_unit": {
                    "values": ["runs", "seconds", "minutes", "hours"],
                    "required": True,
                }
            }
        },
    )
    group_by: Dict[str, str] = Field(
        default_factory=dict,
        description="Field of each record to group by. Each grouped output maps group names to statistics.",
        examples=[{"seconds": "class"}],
        json_schema_extra={"keys_bound_in": "data"},
    )
    value_field: Dict[str, str] = Field(
        default_factory=dict,
        description="Field to aggregate from each record after operations. Action ranges support duration_s, start_s and end_s. Model results support has_error (0 or 1).",
        examples=[{"seconds": "duration_s"}],
        json_schema_extra={"keys_bound_in": "data"},
    )
    aggregation_mode: Dict[str, List[_Mode]] = Field(
        description="Statistics by variable. Count counts records, collect appends each item and last keeps the latest non-null value.",
        examples=[{"seconds": ["count", "sum", "avg"], "events": ["collect"]}],
        json_schema_extra={"keys_bound_in": "data"},
    )

    @model_validator(mode="after")
    def _validate_interval(self):
        if self.interval_unit == "end_of_video":
            if self.video_reference_image is None or self.interval is not None:
                raise ValueError(
                    "end_of_video requires video_reference_image and no interval"
                )
        elif self.interval is None:
            raise ValueError("Periodic reports require interval")

        if not self.data or self.data.keys() != self.aggregation_mode.keys():
            raise ValueError("Choose aggregation modes for each data variable")

        for mapping in (self.data_operations, self.group_by, self.value_field):
            if mapping.keys() - self.data.keys():
                raise ValueError("Unknown data variable in aggregation settings")

        if not all(self.group_by.values()) or not all(self.value_field.values()):
            raise ValueError("Projection and group field names must be nonempty")

        for name, modes in self.aggregation_mode.items():
            if not modes:
                raise ValueError(f"Choose at least one mode for {name}")
            if name in self.group_by and {"last", "collect"}.intersection(modes):
                raise ValueError(
                    "Use a separate ungrouped variable for last or collect"
                )
            if (
                self.value_field.get(name) in _TIME_FIELDS
                and self.video_reference_image is None
            ):
                raise ValueError("Action times require video_reference_image")

        names = [output.name for output in self.get_actual_outputs()]
        if len(set(names)) != len(names):
            raise ValueError("Aggregation output names must be unique")

        return self

    @classmethod
    def accepts_empty_values(cls) -> bool:
        """Allow a quiet final frame to trigger a report.

        Returns:
            True to include frames with missing upstream observations.
        """
        return True

    def get_actual_outputs(self) -> List[OutputDefinition]:
        """Describe the configured outputs.

        Returns:
            One field per variable and aggregation mode.
        """
        outputs = []
        for name, modes in self.aggregation_mode.items():
            for mode in modes:
                if name in self.group_by or mode == "values_counts":
                    kind = [DICTIONARY_KIND]
                elif mode in {"collect", "distinct"}:
                    kind = [LIST_OF_VALUES_KIND]
                elif mode == "last" and self.value_field.get(name) in {
                    "analyzed_until_frame",
                    "analyzed_from_frame",
                    "has_error",
                }:
                    kind = [INTEGER_KIND]
                elif mode == "last":
                    kind = [WILDCARD_KIND]
                else:
                    kind = [FLOAT_KIND, INTEGER_KIND]
                outputs.append(OutputDefinition(name=f"{name}_{mode}", kind=kind))

        return outputs


def _is_action(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and {"start_frame_idx", "end_frame_idx", "class"} <= record.keys()
    )


def _record_field(record: Any, name: str, *, fps: Optional[float]) -> Any:
    if isinstance(record, ActionRecognitionResult):
        if name == "has_error":
            return int(bool(record.error_status))
        if name in ActionRecognitionResult.model_fields:
            return getattr(record, name)
    if isinstance(record, ActionRecognitionPrediction):
        record = record.model_dump(by_alias=True)
    if isinstance(record, dict):
        if name in record:
            return record[name]
        if name == "has_error" and "error_status" in record:
            return int(bool(record["error_status"]))
        if name in _TIME_FIELDS and _is_action(record):
            if fps is None or fps <= 0 or not math.isfinite(fps):
                raise ValueError("Action times require a positive finite source FPS")
            start, end = record["start_frame_idx"], record["end_frame_idx"]
            if start < 1 or end < start:
                raise ValueError("Invalid one-based action frame range")
            frames = {"duration_s": end - start + 1, "start_s": start - 1, "end_s": end}
            return frames[name] / fps

    raise ValueError(f"Missing aggregation field '{name}'")


def _encode_action(value: Any) -> dict:
    if isinstance(value, (ActionRecognitionPrediction, ActionRecognitionResult)):
        return value.model_dump(mode="json", by_alias=True)

    raise TypeError("Expected a JSON value or an action recognition result")


def _validate_scalar(value: Any, *, mode: _Mode) -> None:
    if mode in {"distinct", "count_distinct", "values_counts"}:
        if not isinstance(value, (str, int, float)):
            raise ValueError(f"{mode} requires scalar values")
    elif not isinstance(value, (int, float)):
        raise ValueError(f"{mode} requires numeric values")

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{mode} requires finite values")


def _snapshot(value: Any) -> tuple[Any, int]:
    try:
        encoded = json.dumps(value, allow_nan=False, default=_encode_action)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Only finite JSON values can be retained in a report"
        ) from error

    if len(encoded) > _MAX_BYTES:
        raise ValueError("Report exceeds the JSON byte limit")

    return json.loads(encoded), len(encoded)


@dataclass
class _Last:
    value: Any = None

    def get_result(self) -> Any:
        return self.value


@dataclass
class _Collection:
    items: list = field(default_factory=list)
    size: int = 2

    def append(self, record: Any, *, fps: Optional[float]) -> None:
        if _is_action(record):
            record = {
                **record,
                **{key: _record_field(record, key, fps=fps) for key in _TIME_FIELDS},
            }

        item, size = _snapshot(record)
        size += self.size + (2 if self.items else 0)
        if len(self.items) >= _MAX_ITEMS or size > _MAX_BYTES:
            raise ValueError("Collected report exceeds the item or JSON byte limit")

        self.items.append(item)
        self.size = size

    def get_result(self) -> list:
        if all(_is_action(item) for item in self.items):
            self.items.sort(
                key=lambda item: (
                    item["start_frame_idx"],
                    item["end_frame_idx"],
                    item["class"],
                )
            )
        return self.items


@dataclass
class _Window:
    fps: Optional[float]
    started: float = field(default_factory=monotonic)
    runs: int = 0
    frame: int = -1
    generations: Dict[str, str] = field(default_factory=dict)
    states: dict = field(default_factory=dict)

    def update(
        self,
        value: Any,
        *,
        name: str,
        modes: List[_Mode],
        group_by: Optional[str],
        value_field: Optional[str],
        operations: List[AllOperationsType],
    ) -> None:
        # A projection can discard the generation along with the rest of the result.
        generation = None
        if isinstance(value, ActionRecognitionResult):
            generation = value.stream_generation
        elif isinstance(value, dict) and "timeline" in value:
            generation = value.get("stream_generation")
        if generation:
            if self.generations.setdefault(name, generation) != generation:
                raise ValueError("Action recognition restarted during the report")

        if value is not None and operations:
            transform = build_operations_chain(operations=operations)
            value = transform(value, global_parameters={})

        if "last" in modes:
            latest = value
            if value_field and value is not None:
                if isinstance(value, (list, tuple)):
                    latest = [
                        _record_field(item, value_field, fps=self.fps) for item in value
                    ]
                else:
                    latest = _record_field(value, value_field, fps=self.fps)
            state = self.states.setdefault(f"{name}_last", _Last())
            if latest is not None:
                state.value, _ = _snapshot(latest)

        reducers = {}
        for mode in modes:
            if mode == "last":
                continue

            key = f"{name}_{mode}"
            if key not in self.states:
                if group_by:
                    self.states[key] = defaultdict(v1.STATE_INITIALIZERS[mode])
                elif mode == "collect":
                    self.states[key] = _Collection()
                else:
                    self.states[key] = v1.STATE_INITIALIZERS[mode]()
            reducers[mode] = self.states[key]

        if not reducers:
            return

        records = value if isinstance(value, (list, tuple)) else [value]
        for record in records:
            if record is None:
                continue

            if isinstance(record, ActionRecognitionPrediction):
                record = record.model_dump(by_alias=True)

            if group_by:
                group = _record_field(record, group_by, fps=self.fps)
                if not isinstance(group, str):
                    raise ValueError("Group names must be strings")

            item = record
            if value_field:
                item = _record_field(record, value_field, fps=self.fps)

            for mode, reducer in reducers.items():
                state = reducer[group] if group_by else reducer
                if mode == "collect":
                    state.append(item, fps=self.fps)
                elif mode == "count":
                    # Count records once, including dictionaries and strings.
                    state.on_data(value=1)
                else:
                    _validate_scalar(item, mode=mode)
                    state.on_data(value=item)

    def report(self) -> dict:
        result = {}
        for name, state in self.states.items():
            if isinstance(state, dict):
                result[name] = {k: v.get_result() for k, v in state.items()}
            else:
                result[name] = state.get_result()

        return result


class DataAggregatorBlockV2(WorkflowBlock):
    """Aggregate records independently for each source."""

    def __init__(self):
        self._windows: Dict[Optional[str], Optional[_Window]] = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the report configuration.

        Returns:
            The Data Aggregator v2 manifest.
        """
        return BlockManifest

    def close(self) -> None:
        """Discard incomplete reports when the workflow stops."""
        self._windows.clear()

    def run(
        self,
        data: Dict[str, Any],
        data_operations: Dict[str, List[AllOperationsType]],
        aggregation_mode: Dict[str, List[_Mode]],
        interval_unit: _Unit,
        interval: Optional[int],
        group_by: Dict[str, str],
        value_field: Dict[str, str],
        video_reference_image: Optional[WorkflowImageData] = None,
    ) -> BlockResult:
        """Ingest one frame and return a report when due.

        Args:
            data (dict): Current observations.
            data_operations (dict): Transformations before projection.
            aggregation_mode (dict): Statistics for each variable.
            interval_unit (str): Report trigger.
            interval (int, optional): Period for periodic reports.
            group_by (dict): Grouping fields by variable.
            value_field (dict): Value fields by variable.
            video_reference_image (WorkflowImageData, optional): Source frame.

        Returns:
            Configured outputs, all null between reports.

        Raises:
            ValueError: If the frame or data cannot be aggregated.
        """
        metadata = (
            video_reference_image.video_metadata
            if video_reference_image is not None
            else None
        )
        stream = metadata.video_identifier if metadata is not None else None
        if interval_unit == "end_of_video":
            if metadata is None or not metadata.comes_from_video_file:
                raise ValueError(
                    "end_of_video requires a video file. Use a periodic interval for live streams."
                )
            if (
                not metadata.total_frames
                or not 1 <= metadata.frame_number <= metadata.total_frames
            ):
                raise ValueError("end_of_video requires an accurate frame count")

        if stream in self._windows:
            window = self._windows[stream]
            if window is None:
                raise ValueError(
                    "This report ended or failed. Use a fresh workflow or video identifier."
                )
        else:
            window = _Window(fps=metadata.fps if metadata else None)

        # A failed frame must not leave a partial report that can be emitted later.
        self._windows[stream] = None
        if metadata is not None:
            if metadata.frame_number <= window.frame:
                raise ValueError(
                    "A video report requires strictly increasing frame numbers"
                )
            window.frame = metadata.frame_number

        for name, modes in aggregation_mode.items():
            window.update(
                data.get(name),
                name=name,
                modes=modes,
                group_by=group_by.get(name),
                value_field=value_field.get(name),
                operations=data_operations.get(name, []),
            )

        window.runs += 1
        if interval_unit == "end_of_video":
            due = metadata.frame_number == metadata.total_frames
        elif interval_unit == "runs":
            due = window.runs >= interval
        else:
            due = (
                monotonic() - window.started
                >= interval * v1.INTERVAL_UNIT_TO_SECONDS[interval_unit]
            )

        if not due:
            self._windows[stream] = window
            return {key: None for key in window.states}

        result = window.report()
        if interval_unit != "end_of_video":
            del self._windows[stream]

        return result
