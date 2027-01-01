from abc import ABC, abstractmethod
from collections import defaultdict
from copy import copy
from datetime import datetime
from typing import Annotated, Any, Dict, Iterable, List, Literal, Optional, Type, Union

from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    AllOperationsType,
)
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    build_operations_chain,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    DICTIONARY_KIND,
    FLOAT_KIND,
    IMAGE_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
)

LONG_DESCRIPTION = """
Aggregate workflow data periodically or display running totals on every video frame.

## Cumulative mode

Set `interval_unit` to `cumulative` and `video_reference_image` to the original
stream image (`$inputs.image`). Each crop from Dynamic Crop has its own identifier.
For per-crop results, use Dimension Collapse to group them by frame and pass
its `output` to `data` while keeping the original image as the reference.

Use `count` on a list of new events per frame. An empty list keeps the previous
total (initially zero). Two events add two, even when their labels match.
Pass only the events emitted on this frame. With raw detections, the same
object counts again on every frame where it appears. To count each track once,
use ByteTrack's `new_instances` output (for example, `$steps.tracker.new_instances`).
A growing timeline repeats old events and a sequence length is a single number.

Each video identifier has its own state. A lower frame number starts a new
sequence. Start a fresh workflow engine for a new run when reusing identifiers.
There is no periodic reset. Use stable stream identifiers because each one
retains its own statistics. Cumulative mode supports `count`, `sum`, `avg`,
`min`, `max` and `values_difference`. Use an interval for `distinct`,
`count_distinct` and `values_counts` because they retain every unique value.

## Interval mode (default)

1. Receives data inputs from other workflow steps (via `data` field mapping variable names to workflow step outputs)
2. Optionally applies UQL (Query Language) operations to transform the data before aggregation (e.g., extract class names from detections, calculate sequence lengths, filter or transform values) using `data_operations` for each input variable
3. Accumulates data into internal aggregation states based on the specified `aggregation_mode` for each variable
4. Tracks time elapsed or number of runs based on `interval_unit` (seconds, minutes, hours, or runs)
5. Most of the time, returns empty outputs (terminating downstream processing) while collecting data internally
6. When the interval threshold is reached (based on time elapsed or run count), computes and outputs aggregated statistics
7. Flushes internal state after outputting aggregated results and starts collecting data for the next interval
8. Produces output fields dynamically named as `{variable_name}_{aggregation_mode}` (e.g., `predictions_avg`, `classes_distinct`, `count_values_counts`)

The block supports multiple aggregation modes for numeric data (`sum`, `avg`, `max`, `min`, `values_difference`), counting operations (`count`, `count_distinct`), and value analysis (`distinct`, `values_counts`). For list-like data, operations automatically process each element (e.g., `count` adds list length, `distinct` adds each element to the distinct set). The interval can be time-based (useful for video streams where wall-clock time matters) or run-based (useful for video file processing where frame count matters more than elapsed time).

## Common Use Cases

- **Video Stream Analytics**: Aggregate detection results over time intervals from live video streams (e.g., calculate average object counts per minute, track distinct classes seen per hour, compute min/max detection counts over 30-second windows), enabling real-time analytics and monitoring for continuous video processing workflows
- **Batch Video Processing**: Aggregate statistics across video frames using run-based intervals (e.g., calculate average detections per 100 frames, count distinct objects across 500-frame windows, sum total detections per batch), enabling meaningful analytics for pre-recorded video files where frame count matters more than elapsed time
- **Time-Series Metrics Collection**: Collect and summarize workflow metrics over time (e.g., aggregate detection counts, calculate average confidence scores, track distinct class occurrences, compute value distributions), enabling statistical analysis and reporting for production workflows
- **Model Performance Analysis**: Analyze model predictions across multiple inputs (e.g., calculate average prediction counts, track distinct predicted classes, compute min/max confidence scores, count occurrences of each class), enabling comprehensive model performance evaluation and insights
- **Data Stream Summarization**: Summarize high-frequency data streams into periodic reports (e.g., aggregate every 60 seconds of detections into summary statistics, compute hourly averages, generate per-run summaries), enabling efficient data reduction and analysis for high-volume workflows
- **Multi-Model Comparison**: Aggregate results from multiple models for comparison (e.g., compare average detection counts across models, track distinct classes per model, compute aggregate statistics for model ensembles), enabling comparative analytics across different inference pipelines

## Connecting to Other Blocks

This block receives data from workflow steps and outputs aggregated statistics periodically:

- **After detection or analysis blocks** (e.g., Object Detection, Instance Segmentation, Classification) to aggregate prediction results over time or across frames, enabling statistical analysis of model outputs and detection patterns
- **After data processing blocks** (e.g., Expression, Property Definition, Detections Filter) that produce numeric or list outputs to aggregate computed values, metrics, or transformed data over intervals
- **Before sink blocks** (e.g., CSV Formatter, Local File Sink, Webhook Sink) to save periodic aggregated reports, enabling efficient storage and export of summarized analytics data instead of individual data points
- **In video processing workflows** to generate time-based or frame-based analytics reports, enabling comprehensive video analysis with periodic statistical summaries rather than per-frame outputs
- **Before visualization or reporting blocks** that need aggregated data to create dashboards, charts, or summaries from time-series data, enabling visualization of trends and statistics
- **In analytics pipelines** where high-frequency data needs to be reduced to periodic summaries, enabling efficient downstream processing and storage of statistical insights rather than raw high-volume data streams
"""


IntervalUnit = Literal["seconds", "cumulative", "minutes", "hours", "runs"]

AggregationType = Literal[
    "sum",
    "avg",
    "max",
    "min",
    "count",
    "distinct",
    "count_distinct",
    "values_counts",
    "values_difference",
]


def _validate_cumulative_modes(
    aggregation_mode: Dict[str, List[AggregationType]],
) -> None:
    for name, modes in aggregation_mode.items():
        for mode in modes:
            if mode in {"distinct", "count_distinct", "values_counts"}:
                raise ValueError(
                    f"'{mode}' for '{name}' requires a periodic interval. "
                    "Choose seconds, minutes, hours or runs."
                )


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Data Aggregator",
            "version": "v1",
            "short_description": "Report periodic statistics or running video totals.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "analytics",
            "ui_manifest": {
                "section": "data_storage",
                "icon": "fal fa-database",
                "blockPriority": 4,
                "popular": True,
            },
        }
    )
    type: Literal["roboflow_core/data_aggregator@v1"]
    data: Dict[str, Selector()] = Field(
        description=(
            "Use new_instances to count each track once. Map each variable name "
            "to a step output, such as $steps.tracker.new_instances from ByteTrack "
            "or $steps.model.predictions for all detections."
        ),
        examples=[
            {
                "predictions": "$steps.model.predictions",
                "reference": "$inputs.reference_class_names",
            }
        ],
    )
    data_operations: Dict[str, List[AllOperationsType]] = Field(
        description="Optional dictionary mapping variable names (from data) to UQL (Query Language) operation chains that transform data before aggregation. Operations are applied in sequence to extract, filter, or transform values (e.g., extract class names from detections using DetectionsPropertyExtract, calculate sequence length using SequenceLength, filter values, perform calculations). Keys must match variable names in data. Leave empty or omit variables that don't need transformation. Example: {'predictions': [{'type': 'DetectionsPropertyExtract', 'property_name': 'class_name'}]}.",
        examples=[
            {
                "predictions": [
                    {"type": "DetectionsPropertyExtract", "property_name": "class_name"}
                ]
            }
        ],
        default_factory=lambda: {},
        json_schema_extra={
            "uses_uql": True,
            "keys_bound_in": "data",
        },
    )
    aggregation_mode: Dict[str, List[AggregationType]] = Field(
        description=(
            "count includes repeats across frames. Map each variable to statistics. "
            "Each output is named "
            "'{variable_name}_{aggregation_mode}'. Use count for list items, or "
            "sum, avg, min, max and values_difference for numeric inputs. "
            "Only periodic reports support distinct, count_distinct and values_counts."
        ),
        examples=[{"predictions": ["count"]}],
        json_schema_extra={
            "keys_bound_in": "data",
            "values_metadata": {
                "sum": {
                    "name": "Sum",
                    "description": "Sums values in aggregation interval (requires data to be numeric)",
                },
                "avg": {
                    "name": "Average",
                    "description": "Averages out values in aggregation interval (requires data to be numeric)",
                },
                "max": {
                    "name": "Take Maximum Value",
                    "description": "Takes maximum value encountered in aggregation interval "
                    "(requires data to be numeric)",
                },
                "min": {
                    "name": "Take Minimum Value",
                    "description": "Takes minimum value encountered in aggregation interval "
                    "(requires data to be numeric)",
                },
                "count": {
                    "name": "Count Values",
                    "description": "Adds the number of items on each frame. Use ByteTrack's "
                    "new_instances to count each track once.",
                },
                "distinct": {
                    "name": "Take Distinct Values",
                    "description": "Provides list of unique values encountered - for list-like data, "
                    "operation will add each value from the list into aggregated state",
                },
                "count_distinct": {
                    "name": "Number Of Distinct Values",
                    "description": "Provides the number of distinct values encountered - for list-like data, "
                    "operation will add each value from the list into aggregated state",
                },
                "values_counts": {
                    "name": "Count Distinct Values Occurrences",
                    "description": "Counts occurrences of each unique value encountered - for list-like data,"
                    "operation will add each element of the list into aggregated state.",
                },
                "values_difference": {
                    "name": "Observed Values Difference",
                    "description": "Calculate difference between max and min value observed.",
                },
            },
        },
    )
    interval_unit: IntervalUnit = Field(
        default="seconds",
        description=(
            "Cumulative reports every frame. Other units report and reset after "
            "a number of runs or a period of wall-clock time, independent of video timestamps."
        ),
        examples=["seconds", "hours"],
        json_schema_extra={
            "always_visible": True,
            "values_metadata": {
                "cumulative": {
                    "name": "Cumulative",
                    "description": "Running totals per video. Use new_instances to count each track once.",
                },
                "seconds": {
                    "name": "Seconds",
                    "description": "Measure wall-clock time in seconds.",
                },
                "minutes": {
                    "name": "Minutes",
                    "description": "Measure wall-clock time in minutes.",
                },
                "hours": {
                    "name": "Hours",
                    "description": "Measure wall-clock time in hours.",
                },
                "runs": {
                    "name": "Step runs",
                    "description": "Interval based on number of data elements flowing though the "
                    "step (for example: number of processed video frames).",
                },
            },
        },
    )
    # Keep examples on the integer type so the editor leaves an unset interval blank.
    interval: Optional[Annotated[int, Field(gt=0, examples=[10, 100])]] = Field(
        default=None,
        description=(
            "Required. Enter a positive whole number of time units or runs "
            "between periodic reports. Cumulative ignores this field."
        ),
        json_schema_extra={
            "relevant_for": {
                "interval_unit": {
                    "values": ["seconds", "minutes", "hours", "runs"],
                    "required": True,
                }
            }
        },
    )
    video_reference_image: Optional[Selector(kind=[IMAGE_KIND])] = Field(
        default=None,
        description=(
            "Required for Cumulative. Use the original stream image ($inputs.image). "
            "Crops are unsupported as a reference. Use Dimension Collapse to group "
            "per-crop results by frame before passing them to Data."
        ),
        examples=["$inputs.image"],
        json_schema_extra={
            "relevant_for": {
                "interval_unit": {"values": ["cumulative"], "required": True}
            }
        },
    )

    @model_validator(mode="after")
    def _validate_interval(self):
        if self.interval_unit == "cumulative":
            if self.video_reference_image is None:
                raise ValueError(
                    "Cumulative aggregation requires video_reference_image"
                )

            _validate_cumulative_modes(self.aggregation_mode)
            names = [output.name for output in self.get_actual_outputs()]
            if len(names) != len(set(names)):
                raise ValueError("Cumulative aggregation requires unique output names")
        else:
            if self.interval is None:
                raise ValueError("Periodic aggregation requires interval")
            if self.video_reference_image is not None:
                raise ValueError(
                    "Periodic aggregation does not accept video_reference_image"
                )

        return self

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [OutputDefinition(name="*")]

    def get_actual_outputs(self) -> List[OutputDefinition]:
        result = []
        for variable_name in self.data.keys():
            for aggregation_mode in self.aggregation_mode.get(variable_name, []):
                if aggregation_mode == "distinct":
                    kind = [LIST_OF_VALUES_KIND]
                elif aggregation_mode == "values_counts":
                    kind = [DICTIONARY_KIND]
                else:
                    kind = [FLOAT_KIND, INTEGER_KIND]
                result.append(
                    OutputDefinition(
                        name=f"{variable_name}_{aggregation_mode}", kind=kind
                    )
                )
        return result

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        return [
            STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
            STILL_IMAGE_INPUT_SOFT_RESTRICTION,
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.DATA_AGGREGATION, WorkOperation.TEMPORAL_BUFFERING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=list(STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS),
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


INTERVAL_UNIT_TO_SECONDS = {
    "seconds": 1,
    "minutes": 60,
    "hours": 60 * 60,
}


class DataAggregatorBlockV1(WorkflowBlock):

    def __init__(self):
        self._aggregation_cache: Dict[str, AggregationState] = {}
        self._aggregation_start_timestamp = datetime.now()
        self._runs = 0
        self._streams: Dict[str, tuple[int, Dict[str, AggregationState]]] = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def _run_cumulative(
        self,
        image: WorkflowImageData,
        *,
        data: Dict[str, Any],
        aggregation_mode: Dict[str, List[AggregationType]],
    ) -> BlockResult:
        # Only scalar reducers are allowed. Commit their copies after every result succeeds.
        _validate_cumulative_modes(aggregation_mode)

        has_metadata = image.has_video_metadata()
        if has_metadata:
            metadata = image.video_metadata
            stream = metadata.video_identifier
            frame = metadata.frame_number
            previous_frame, cache = self._streams.get(stream, (frame, {}))
            if frame < previous_frame:
                cache = {}
        else:
            cache = {}

        updated = {}
        result = {}
        for name, value in data.items():
            for mode in aggregation_mode.get(name, []):
                key = generate_state_key(field_name=name, aggregation_mode=mode)
                state = copy(cache[key]) if key in cache else STATE_INITIALIZERS[mode]()
                state.on_data(value=value)
                result[key] = state.get_result()
                updated[key] = state

        if has_metadata:
            self._streams[stream] = (frame, updated)

        return result

    def run(
        self,
        data: Dict[str, Any],
        data_operations: Dict[str, List[AllOperationsType]],
        aggregation_mode: Dict[str, List[AggregationType]],
        interval_unit: IntervalUnit,
        interval: Optional[int] = None,
        video_reference_image: Optional[WorkflowImageData] = None,
    ) -> BlockResult:
        """Update statistics and emit the current report when due.

        Args:
            data (dict): Current observations by variable.
            data_operations (dict): Transformations to apply before aggregation.
            aggregation_mode (dict): Statistics requested for each variable.
            interval_unit (str): Periodic unit or cumulative reporting.
            interval (int, optional): Period length for periodic reports.
            video_reference_image (WorkflowImageData, optional): Stream and frame reference.

        Returns:
            Output values by statistic, or null fields between periodic reports.
        """
        if interval_unit != "cumulative":
            ensure_states_initialised(
                aggregation_cache=self._aggregation_cache,
                data_names=data.keys(),
                aggregation_mode=aggregation_mode,
            )
            self._runs += 1

        data = copy(data)
        for variable_name, operations in data_operations.items():
            operations_chain = build_operations_chain(operations=operations)
            data[variable_name] = operations_chain(
                data[variable_name], global_parameters={}
            )

        if interval_unit == "cumulative":
            result = self._run_cumulative(
                video_reference_image, data=data, aggregation_mode=aggregation_mode
            )
            return result

        for variable_name, value in data.items():
            for mode in aggregation_mode.get(variable_name, []):
                state_key = generate_state_key(
                    field_name=variable_name, aggregation_mode=mode
                )
                self._aggregation_cache[state_key].on_data(value=value)

        seconds_since_last_dump = (
            datetime.now() - self._aggregation_start_timestamp
        ).total_seconds()
        if interval_unit == "runs":
            it_is_time_to_flush = self._runs >= interval
        else:
            interval_seconds = interval * INTERVAL_UNIT_TO_SECONDS[interval_unit]
            it_is_time_to_flush = seconds_since_last_dump >= interval_seconds
        if not it_is_time_to_flush:
            return {k: None for k in self._aggregation_cache.keys()}
        result = {k: v.get_result() for k, v in self._aggregation_cache.items()}
        self._aggregation_cache = {}
        self._runs = 0
        self._aggregation_start_timestamp = datetime.now()
        return result


class AggregationState(ABC):

    @abstractmethod
    def on_data(self, value: Any) -> None:
        pass

    @abstractmethod
    def get_result(self) -> Any:
        pass


class SumState(AggregationState):

    def __init__(self):
        self._sum = 0

    def on_data(self, value: Any) -> None:
        self._sum = self._sum + value

    def get_result(self) -> Any:
        return self._sum


class AVGState(AggregationState):

    def __init__(self):
        self._sum = 0
        self._n_items = 0

    def on_data(self, value: Any) -> None:
        self._sum = self._sum + value
        self._n_items += 1

    def get_result(self) -> Any:
        if self._n_items > 0:
            return self._sum / self._n_items
        return None


class MaxState(AggregationState):

    def __init__(self):
        self._max: Optional[int] = None

    def on_data(self, value: Any) -> None:
        if self._max is None:
            self._max = value
        else:
            self._max = max(self._max, value)

    def get_result(self) -> Any:
        return self._max


class MinState(AggregationState):

    def __init__(self):
        self._min: Optional[int] = None

    def on_data(self, value: Any) -> None:
        if self._min is None:
            self._min = value
        else:
            self._min = min(self._min, value)

    def get_result(self) -> Any:
        return self._min


class CountState(AggregationState):

    def __init__(self):
        self._count = 0

    def on_data(self, value: Any) -> None:
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            self._count += len(value)
        else:
            self._count += 1

    def get_result(self) -> Any:
        return self._count


class DistinctState(AggregationState):

    def __init__(self):
        self._distinct = set()

    def on_data(self, value: Any) -> None:
        if (
            isinstance(value, list)
            or isinstance(value, set)
            or isinstance(value, tuple)
        ):
            for v in value:
                self._distinct.add(v)
            return None
        self._distinct.add(value)

    def get_result(self) -> Any:
        return list(self._distinct)


class CountDistinctState(AggregationState):

    def __init__(self):
        self._distinct = set()

    def on_data(self, value: Any) -> None:
        if (
            isinstance(value, list)
            or isinstance(value, set)
            or isinstance(value, tuple)
        ):
            for v in value:
                self._distinct.add(v)
            return None
        self._distinct.add(value)

    def get_result(self) -> Any:
        return len(self._distinct)


class ValuesCountState(AggregationState):

    def __init__(self):
        self._counts = defaultdict(int)

    def on_data(self, value: Any) -> None:
        if isinstance(value, (list, set, tuple)):
            for v in value:
                self._counts[v] += 1
            return None
        self._counts[value] += 1

    def get_result(self) -> Any:
        return dict(self._counts)


class ValuesDifferenceState(AggregationState):

    def __init__(self):
        self._min_value: Optional[Union[int, float]] = None
        self._max_value: Optional[Union[int, float]] = None

    def on_data(self, value: Any) -> None:
        if self._min_value is None:
            self._min_value = value
            self._max_value = value
            return None
        self._min_value = min(self._min_value, value)
        self._max_value = max(self._max_value, value)

    def get_result(self) -> Any:
        if self._min_value is None:
            return None
        return self._max_value - self._min_value


STATE_INITIALIZERS = {
    "sum": SumState,
    "avg": AVGState,
    "max": MaxState,
    "min": MinState,
    "count": CountState,
    "distinct": DistinctState,
    "count_distinct": CountDistinctState,
    "values_counts": ValuesCountState,
    "values_difference": ValuesDifferenceState,
}


def ensure_states_initialised(
    aggregation_cache: Dict[str, AggregationState],
    data_names: Iterable[str],
    aggregation_mode: Dict[str, List[AggregationType]],
) -> Dict[str, AggregationState]:
    for data_name in data_names:
        for mode in aggregation_mode.get(data_name, []):
            state_key = generate_state_key(field_name=data_name, aggregation_mode=mode)
            if state_key in aggregation_cache:
                continue
            state = STATE_INITIALIZERS[mode]()
            aggregation_cache[f"{data_name}_{mode}"] = state
    return aggregation_cache


def generate_state_key(field_name: str, aggregation_mode: str) -> str:
    return f"{field_name}_{aggregation_mode}"
