import hashlib
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import is_native_obb
from roboflow_workflows.core_steps.common.tensor_native import (
    KeyPointPrediction,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.sinks.noop import disabled_sink_response
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAMES_KEY,
    INFERENCE_ID_KEY,
    PREDICTION_TYPE_KEY,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    ROBOFLOW_MODEL_ID_KIND,
    STRING_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.background_tasks import BackgroundTaskScheduler
from roboflow_workflows.prototypes.block import (
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
    AirGappedAvailability,
    BlockResult,
    DependentResource,
    ModelRequiredAction,
    Runtime,
    RuntimeInputMode,
    Severity,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.cache import WorkflowsCache
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
    resolve_platform_blocks_client,
)

from inference_models.models.base.classification import (
    ClassificationPrediction,
    MultiLabelClassificationPrediction,
)
from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

# The aggregation buffer lives in the block instance while the reporting
# interval is tracked in the shared cache, so a fresh instance per request
# splits one reporting window. Declared as plain data: the condition describes
# the TARGET deployment, never the host answering the introspection call.
# Intentionally separate from get_restrictions() to preserve the editor
# contract. Actual restrictions describe state loss independently of model
# execution mode.
AGGREGATION_BUFFER_HTTP_SOFT_RESTRICTION = RuntimeRestriction(
    code="aggregation_buffer_resets_on_stateless_http",
    severity=Severity.SOFT,
    note=(
        "Aggregation buffers are kept in the workflow block instance while the "
        "reporting interval is tracked in cache. An HTTP workflow request that "
        "builds a fresh workflow / block instance starts with an empty buffer, "
        "even on the same CPU worker, while the cached interval keeps running, "
        "so reports can under-collect or flush partial aggregation windows. "
        "Running models locally or remotely does not change this. Stable video "
        "aggregation needs a target that preserves this step's state for the "
        "same video stream; reusing some engine or process does not guarantee "
        "that by itself."
    ),
    applies_to_runtimes=[Runtime.HOSTED_SERVERLESS, Runtime.DEDICATED_DEPLOYMENT],
    applies_to_input_modes=[RuntimeInputMode.VIDEO],
)

TensorNativePrediction = Union[
    Detections,
    InstanceDetections,
    KeyPointPrediction,
    ClassificationPrediction,
    MultiLabelClassificationPrediction,
]

# Key the classification model producers attach to `image_metadata` carrying the
# resolved confidence threshold. Defined locally (mirroring the other `_tensor`
# classification blocks) so this file stays self-contained. Flag-OFF the numpy
# classification response was already cut at this threshold before model monitoring
# ever saw it, so the tensor sink must apply the same cut here.
CLASSIFICATION_CONFIDENCE_THRESHOLD_KEY = "classification_confidence_threshold"

SHORT_DESCRIPTION = "Periodically report an aggregated sample of inference results to Roboflow Model Monitoring."

LONG_DESCRIPTION = """
Periodically aggregate and report a curated sample of inference predictions to Roboflow Model Monitoring by collecting predictions in memory, grouping by class, selecting the most confident prediction per class, and sending aggregated results at configurable intervals to enable efficient video processing monitoring, production analytics, and model performance tracking workflows with minimal performance overhead.

## How This Block Works

This block aggregates predictions over time and sends representative samples to Roboflow Model Monitoring at regular intervals, reducing API calls and maintaining video processing performance. The block:

1. Receives predictions and configuration:
   - Takes predictions from any supported model type (object detection, instance segmentation, keypoint detection, or classification)
   - Receives model ID for identification in Model Monitoring
   - Accepts frequency parameter specifying reporting interval in seconds
   - Receives execution mode flag (fire-and-forget)
2. Validates Roboflow API key:
   - Checks that a valid Roboflow API key is available (required for API access)
   - Raises an error if API key is missing with instructions on how to retrieve one
3. Collects predictions in memory:
   - Stores predictions in an in-memory aggregator organized by model ID
   - Accumulates predictions between reporting intervals
   - Maintains state for the duration of the workflow execution session
4. Checks reporting interval:
   - Uses cache to track last report time based on unique aggregator key
   - Calculates time elapsed since last report
   - Compares elapsed time to configured frequency threshold
   - Skips reporting if interval has not been reached (returns status message)
5. Consolidates predictions when reporting:
   - Formats all collected predictions for Model Monitoring
   - Groups predictions by class name across all collected data
   - For each class, sorts predictions by confidence (highest first)
   - Selects the most confident prediction per class as representative sample
   - Creates a curated set of predictions (one per class with highest confidence)
6. Retrieves workspace information:
   - Gets workspace ID from Roboflow API using the provided API key
   - Uses caching (15-minute expiration) to avoid repeated API calls
   - Caches workspace name using MD5 hash of API key as cache key
7. Sends aggregated data to Model Monitoring:
   - Constructs inference data payload with timestamp, source info, device ID, and server version
   - Includes system information (if available) for monitoring context
   - Sends aggregated predictions (one per class) to Roboflow Model Monitoring API
   - Flushes in-memory aggregator after sending (starts fresh collection)
   - Updates last report time in cache
8. Executes synchronously or asynchronously:
   - **Asynchronous mode (fire_and_forget=True)**: Submits task to background thread pool or FastAPI background tasks, allowing workflow to continue without waiting for API call to complete
   - **Synchronous mode (fire_and_forget=False)**: Waits for API call to complete and returns immediate status, useful for debugging and error handling
9. Returns status information:
   - Outputs error_status indicating success (False) or failure (True)
   - Outputs message with reporting status or error details
   - Provides feedback on whether aggregation was sent or skipped

The block is optimized for video processing workflows where sending every prediction would create excessive API calls and impact performance. By aggregating predictions and selecting representative samples (most confident per class), the block provides meaningful monitoring data while minimizing overhead. The interval-based reporting ensures regular updates to Model Monitoring without constant API calls.

## Common Use Cases

#### 🔍 Why Use This Block?

This block is a game-changer for projects relying on video processing in Workflows. 
With its aggregation process, it identifies the most confident predictions across classes and sends 
them at regular intervals in small messages to Roboflow backend - ensuring that video processing 
performance is impacted to the least extent.

Perfect for:

* Monitoring production line performance in real-time 🏭.

* Debugging and validating your model’s performance over time ⏱️.

* Providing actionable insights from inference workflows with minimal overhead 🔧.

#### 🚨 Limitations

* The block is should not be relied on when running Workflow in `inference` server or via HTTP request to Roboflow 
hosted platform, as the internal state is not persisted in a memory that would be accessible for all requests to
the server, causing aggregation to **only have a scope of single request**. We will solve that problem in future 
releases if proven to be serious limitation for clients.

## Connecting to Other Blocks

This block receives predictions and outputs status information:

- **After model blocks** (Object Detection Model, Instance Segmentation Model, Classification Model, Keypoint Detection Model) to aggregate and report predictions to Model Monitoring (e.g., aggregate detection results, report classification outputs, monitor model predictions), enabling model-to-monitoring workflows
- **After filtering or analytics blocks** (DetectionsFilter, ContinueIf, OverlapFilter) to aggregate filtered or analyzed results for monitoring (e.g., aggregate filtered detections, report analytics results, monitor processed predictions), enabling analysis-to-monitoring workflows
- **In video processing workflows** to efficiently monitor video analysis with minimal performance impact (e.g., aggregate video frame detections, report video processing results, monitor video analysis performance), enabling video monitoring workflows
- **After preprocessing or transformation blocks** to monitor transformed predictions (e.g., aggregate transformed detections, report processed results, monitor transformation outputs), enabling transformation-to-monitoring workflows
- **In production deployment workflows** to track model performance in production environments (e.g., monitor production inference, track deployment performance, report production metrics), enabling production monitoring workflows
- **As a sink block** to send aggregated monitoring data without blocking workflow execution (e.g., background monitoring reporting, non-blocking analytics, efficient data collection), enabling sink-to-monitoring workflows

## Requirements

This block requires a valid Roboflow API key configured in the environment or workflow configuration. The API key is required to authenticate with Roboflow API and access Model Monitoring features. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to retrieve an API key. The block maintains in-memory state for aggregation, which means it works best for long-running workflows (like video processing with InferencePipeline). The block should not be relied upon when running workflows in inference server or via HTTP requests to Roboflow hosted platform, as the internal state is only accessible for single requests and aggregation scope is limited to single request execution. The block aggregates data for all video feeds connected to a single InferencePipeline process (cannot separate aggregations per video feed). The frequency parameter must be at least 1 second.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Model Monitoring Inference Aggregator",
            "version": "v1",
            "deprecated": True,
            "deprecation_message": "Deprecated: Roboflow Model Monitoring is being removed. Use the Roboflow Vision Events block to record predictions with custom metadata.",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "sink",
            "ui_manifest": {
                "section": "advanced",
                "icon": "fal fa-chart-line",
                "blockPriority": 8.5,
                "requires_rf_key": True,
            },
        }
    )
    type: Literal["roboflow_core/model_monitoring_inference_aggregator@v1"]
    predictions: Selector(
        kind=[
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
            TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Model predictions (object detection, instance segmentation, keypoint detection, or classification) to aggregate and report to Roboflow Model Monitoring. Predictions are collected in memory, grouped by class name, and the most confident prediction per class is selected as a representative sample. Predictions accumulate between reporting intervals based on the frequency setting. Supported prediction types: supervision Detections objects or classification prediction dictionaries.",
        examples=[
            "$steps.object_detection.predictions",
            "$steps.classification.predictions",
            "$steps.instance_segmentation.predictions",
        ],
    )
    model_id: Selector(kind=[ROBOFLOW_MODEL_ID_KIND]) = Field(
        description="Roboflow model ID (format: 'project/version') to associate with the predictions in Model Monitoring. This identifies which model generated the predictions being reported. The model ID is included in the monitoring data sent to Roboflow, allowing you to track performance per model in the Model Monitoring dashboard.",
        examples=["my_project/3", "production_model/1", "detection_model/5"],
    )
    frequency: Union[
        int,
        Selector(kind=[STRING_KIND]),
    ] = Field(
        default=5,
        description="Reporting frequency in seconds. Specifies how often aggregated predictions are sent to Roboflow Model Monitoring. For example, if set to 5, the block collects predictions for 5 seconds, then sends the aggregated sample (one most confident prediction per class) to Model Monitoring. Must be at least 1 second. Lower values provide more frequent updates but increase API calls. Higher values reduce API calls but provide less frequent updates. Default: 5 seconds. Works well for video processing where you want regular but not excessive reporting.",
        examples=[3, 5, 10, 30, 60],
    )
    unique_aggregator_key: str = Field(
        description="Unique key used internally to track the aggregation session and cache last report time. This key must be unique for each instance of this block in your workflow. The key is used to create cache entries that track when the last report was sent, enabling interval-based reporting. This field is automatically generated and hidden in the UI.",
        examples=["session-1v73kdhfse"],
        json_schema_extra={"hidden": True},
    )
    fire_and_forget: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=True,
        description="Execution mode flag. When True (default), the block runs asynchronously in the background, allowing the workflow to continue processing without waiting for the API call to complete. This provides faster workflow execution but errors are not immediately available. When False, the block runs synchronously and waits for the API call to complete, returning immediate status and error information. Use False for debugging and error handling, True for production workflows where performance is prioritized.",
        examples=[True, False],
    )

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @field_validator("frequency")
    @classmethod
    def ensure_frequency_is_correct(cls, value: Any) -> Any:
        if isinstance(value, int) and value < 1:
            raise ValueError("`frequency` cannot be lower than 1.")
        return value

    @field_validator("model_id")
    @classmethod
    def ensure_model_id_is_correct(cls, value: Any) -> Any:
        if isinstance(value, str) and value == "":
            raise ValueError("`model_id` cannot be empty.")
        return value

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="message", kind=[STRING_KIND]),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        # References the platform model entity for monitoring; no weights are pulled.
        return [
            roboflow_platform_model(
                model_id=self.model_id,
                required_action=ModelRequiredAction.ACCESS,
            )
        ]

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the legacy editor restrictions of this block.

        Returns:
            Restrictions for the workflow editor. Each shares its code with
            the same caveat in ``get_actual_restrictions()``.
        """
        restriction = RuntimeRestriction(
            code="aggregation_buffer_resets_on_stateless_http",
            severity=Severity.SOFT,
            note=(
                "Aggregation buffers are stored in process memory while the "
                "reporting interval is tracked in cache. With remote step "
                "execution on stateless or multi-replica HTTP runtimes, "
                "predictions may be collected by different worker processes, "
                "so reports can under-collect or flush partial aggregation "
                "windows. Use local step execution in an InferencePipeline "
                "for stable video aggregation."
            ),
            applies_to_runtimes=[
                Runtime.HOSTED_SERVERLESS,
                Runtime.DEDICATED_DEPLOYMENT,
            ],
            applies_to_step_execution_modes=[StepExecutionMode.REMOTE],
            applies_to_input_modes=[RuntimeInputMode.VIDEO],
        )
        return [restriction, STILL_IMAGE_INPUT_SOFT_RESTRICTION]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [
            WorkOperation.DATA_AGGREGATION,
            WorkOperation.EXTERNAL_REQUEST,
            WorkOperation.TEMPORAL_BUFFERING,
        ]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=[
                AGGREGATION_BUFFER_HTTP_SOFT_RESTRICTION,
                STILL_IMAGE_INPUT_SOFT_RESTRICTION,
            ],
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )


class ParsedPrediction(BaseModel):
    model_config = ConfigDict(
        protected_namespaces=(),
    )

    model_id: str
    class_name: str
    confidence: float
    inference_id: str
    model_type: str


class PredictionsAggregator(object):

    def __init__(self):
        self._raw_predictions: dict[str, List[TensorNativePrediction]] = {}

    def collect(self, value: TensorNativePrediction, model_id: str) -> None:
        # TODO: push into global state, otherwise for HTTP server use,
        #   state would at most have 1 prediction!!!
        if model_id not in self._raw_predictions:
            self._raw_predictions[model_id] = []
        self._raw_predictions[model_id].append(value)

    def get_and_flush(self) -> List[ParsedPrediction]:
        predictions = self._consolidate()
        self._raw_predictions = {}
        return predictions

    def _consolidate(self) -> List[ParsedPrediction]:
        formatted_predictions = []
        for model_id, predictions in self._raw_predictions.items():
            formatted_predictions.extend(
                format_predictions_for_model_monitoring(predictions, model_id)
            )
        class_groups: Dict[str, List[ParsedPrediction]] = defaultdict(list)
        for prediction in formatted_predictions:
            class_name = prediction.class_name
            class_groups[class_name].append(prediction)
        representative_predictions = []
        for class_name, predictions in class_groups.items():
            predictions.sort(key=lambda x: x.confidence, reverse=True)
            representative_predictions.append(predictions[0])
        return representative_predictions


class ModelMonitoringInferenceAggregatorBlockV1(WorkflowBlock):

    def __init__(
        self,
        cache: WorkflowsCache,
        api_key: Optional[str],
        background_tasks: Optional[BackgroundTaskScheduler],
        thread_pool_executor: Optional[ThreadPoolExecutor],
        disable_sinks: bool = False,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        if api_key is None and not disable_sinks:
            raise ValueError(
                "ModelMonitoringInferenceAggregator block cannot run without Roboflow API key. "
                "If you do not know how to get API key - visit "
                "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to "
                "retrieve one."
            )
        self._api_key = api_key
        self._cache = cache
        self._background_tasks = background_tasks
        self._thread_pool_executor = thread_pool_executor
        self._disable_sinks = disable_sinks
        self._platform_client = resolve_platform_blocks_client(platform_client)
        self._predictions_aggregator = PredictionsAggregator()

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return [
            "api_key",
            "cache",
            "background_tasks",
            "thread_pool_executor",
            "disable_sinks",
            "platform_client",
        ]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        fire_and_forget: bool,
        predictions: TensorNativePrediction,
        frequency: int,
        unique_aggregator_key: str,
        model_id: str,
    ) -> BlockResult:
        if self._disable_sinks:
            return disabled_sink_response()
        self._last_report_time_cache_key = f"workflows:steps_cache:roboflow_core/model_monitoring_inference_aggregator@v1:{unique_aggregator_key}:last_report_time"
        if predictions:
            self._predictions_aggregator.collect(predictions, model_id)
        if not self._is_in_reporting_range(frequency):
            return {
                "error_status": False,
                "message": "Not in reporting range, skipping report. (Ok)",
            }
        preds = self._predictions_aggregator.get_and_flush()
        registration_task = partial(
            send_to_model_monitoring_request,
            cache=self._cache,
            platform_client=self._platform_client,
            last_report_time_cache_key=self._last_report_time_cache_key,
            api_key=self._api_key,
            predictions=preds,
        )
        error_status = False
        message = "Reporting happens in the background task"
        if fire_and_forget and self._background_tasks:
            self._background_tasks.add_task(registration_task)
        elif fire_and_forget and self._thread_pool_executor:
            self._thread_pool_executor.submit(registration_task)
        else:
            error_status, message = registration_task()
        self._cache.set(self._last_report_time_cache_key, datetime.now().isoformat())
        return {
            "error_status": error_status,
            "message": message,
        }

    def _is_in_reporting_range(self, frequency: int) -> bool:
        now = datetime.now()
        last_report_time_str = self._cache.get(self._last_report_time_cache_key)
        if last_report_time_str is None:
            self._cache.set(self._last_report_time_cache_key, now.isoformat())
            v = self._cache.get(self._last_report_time_cache_key)
            last_report_time = now
        else:
            last_report_time = datetime.fromisoformat(last_report_time_str)
        time_elapsed = int((now - last_report_time).total_seconds())
        return time_elapsed >= int(frequency)


# TODO: maybe make this a helper or decorator, it's used in multiple places
def get_workspace_name(
    api_key: str,
    cache: WorkflowsCache,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> str:
    # codeql[py/weak-sensitive-data-hashing]: MD5 cache fingerprint; not crypto storage.
    platform_client = resolve_platform_blocks_client(platform_client)
    api_key_hash = hashlib.md5(api_key.encode("utf-8")).hexdigest()
    cache_key = f"workflows:api_key_to_workspace:{api_key_hash}"
    cached_workspace_name = cache.get(cache_key)
    if cached_workspace_name:
        return cached_workspace_name
    workspace_name_from_api = platform_client.get_roboflow_workspace(api_key=api_key)
    cache.set(key=cache_key, value=workspace_name_from_api, expire=900)
    return workspace_name_from_api


def send_to_model_monitoring_request(
    cache: WorkflowsCache,
    last_report_time_cache_key: str,
    api_key: str,
    predictions: List[ParsedPrediction],
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Tuple[bool, str]:
    platform_client = resolve_platform_blocks_client(platform_client)
    workspace_id = get_workspace_name(
        api_key=api_key, cache=cache, platform_client=platform_client
    )
    try:
        inference_data = {
            "timestamp": datetime.now().isoformat(),
            "source": "workflow",
            "source_info": "ModelMonitoringInferenceAggregatorBlockV1",
            "inference_results": [],
            "device_id": platform_client.get_device_id(),
            "inference_server_version": platform_client.get_server_version(),
        }
        system_info = platform_client.get_system_info()
        if system_info:
            for key, value in system_info.items():
                inference_data[key] = value
        inference_data["inference_results"] = [p.model_dump() for p in predictions]
        platform_client.send_inference_results_to_model_monitoring(
            api_key, workspace_id, inference_data
        )
        cache.set(last_report_time_cache_key, datetime.now().isoformat())
        return (
            False,
            "Data sent successfully",
        )
    except Exception as error:
        logging.warning(f"Could not upload inference data. Reason: {error}")
        return (
            True,
            f"Error while uploading inference data. Error type: {type(error)}. Details: {error}",
        )


def format_predictions_for_model_monitoring(
    predictions_list: List[TensorNativePrediction],
    model_id: str,
) -> List[ParsedPrediction]:
    results = []
    for predictions in predictions_list:
        if isinstance(predictions, ClassificationPrediction):
            # Tensor-native single-label classification: `confidence` is the full
            # softmax distribution `(bs, num_classes)` and class names live in
            # `images_metadata[i][CLASS_NAMES_KEY]`. The numpy sibling iterated the
            # `predictions` list (one entry per class) of the serialised dict, so we
            # emit one `ParsedPrediction` per class with its distribution confidence.
            images_metadata = predictions.images_metadata or []
            class_ids = predictions.class_id.detach().cpu().tolist()
            for image_index in range(len(class_ids)):
                image_metadata = (
                    images_metadata[image_index]
                    if image_index < len(images_metadata)
                    else {}
                )
                class_names = image_metadata.get(CLASS_NAMES_KEY) or {}
                prediction_type = image_metadata.get(PREDICTION_TYPE_KEY, "")
                inference_id = image_metadata.get(INFERENCE_ID_KEY, "")
                image_confidence = predictions.confidence[image_index].detach().cpu()
                confidence_threshold = image_metadata.get(
                    CLASSIFICATION_CONFIDENCE_THRESHOLD_KEY
                )
                # Mirror the numpy `prepare_classification_response` /
                # `_serialise_classification_model_style` semantics that flag-OFF
                # produced the serialised `predictions` list model monitoring then
                # iterated: drop classes whose (raw) softmax score is below the
                # confidence threshold when the producer attached one, round each
                # surviving score to 4 dp, and sort descending by confidence. Without
                # this the sink emitted one entry per class of the FULL class map
                # (e.g. 1000 for a 1000-class model) with raw softmax scores, diverging
                # from the few above-threshold, rounded entries flag-OFF reports.
                per_class_predictions = []
                for class_id in sorted(class_names):
                    class_score = float(image_confidence[class_id])
                    if (
                        confidence_threshold is not None
                        and class_score < confidence_threshold
                    ):
                        continue
                    per_class_predictions.append(
                        (class_names[class_id], round(class_score, 4))
                    )
                per_class_predictions.sort(key=lambda item: item[1], reverse=True)
                for class_name, class_confidence in per_class_predictions:
                    pred_instance = ParsedPrediction(
                        class_name=class_name,
                        confidence=class_confidence,
                        inference_id=inference_id,
                        model_type=prediction_type,
                        model_id=model_id,
                    )
                    results.append(pred_instance)
        elif isinstance(predictions, MultiLabelClassificationPrediction):
            # Tensor-native multi-label classification: `confidence` is the full
            # sigmoid distribution `(num_classes,)` and class names live in
            # `image_metadata[CLASS_NAMES_KEY]`. The numpy sibling iterated the
            # `predictions` dict (one entry per class) of the serialised dict.
            image_metadata = predictions.image_metadata or {}
            class_names = image_metadata.get(CLASS_NAMES_KEY) or {}
            prediction_type = image_metadata.get(PREDICTION_TYPE_KEY, "")
            inference_id = image_metadata.get(INFERENCE_ID_KEY, "")
            confidence = predictions.confidence.detach().cpu()
            confidence_threshold = image_metadata.get(
                CLASSIFICATION_CONFIDENCE_THRESHOLD_KEY
            )
            # Mirror the numpy multi-label serialisation model monitoring consumed
            # flag-OFF (`prepare_multi_label_classification_response` /
            # `_serialise_classification_model_style`): the `predictions` dict keeps
            # every class whose (raw, UNROUNDED) sigmoid score clears the confidence
            # threshold when the producer attached one (e.g. visual_search_classifier
            # gap-fills a dense vector and attaches it); plain model predictions attach
            # no threshold and keep every class. Unlike single-label, numpy does NOT
            # round or sort the multi-label dict, so neither do we.
            for class_id in sorted(class_names):
                class_score = float(confidence[class_id])
                if (
                    confidence_threshold is not None
                    and class_score < confidence_threshold
                ):
                    continue
                pred_instance = ParsedPrediction(
                    class_name=class_names[class_id],
                    confidence=class_score,
                    inference_id=inference_id,
                    model_type=prediction_type,
                    model_id=model_id,
                )
                results.append(pred_instance)
        else:
            # Detections / InstanceDetections / keypoint-detection tuple. Iterate the
            # native 7-tuple; the numpy sibling read per-detection `class_name`,
            # `confidence`, `inference_id` and `prediction_type` from
            # `sv.Detections.data[...]`. Tensor-native keeps the class-id -> name map,
            # `inference_id` and `prediction_type` per-image in `image_metadata`, so we
            # resolve `class_name` via that mapping and confidence from the tensor.
            _key_points, detections = split_key_point_prediction(predictions)
            image_metadata = detections.image_metadata or {}
            class_names = image_metadata.get(CLASS_NAMES_KEY) or {}
            inference_id = image_metadata.get(INFERENCE_ID_KEY, "")
            prediction_type = image_metadata.get(PREDICTION_TYPE_KEY, "")
            # Oriented detections state the inference id in every row, as the
            # numpy sibling's `sv.Detections.data[INFERENCE_ID_KEY]` does: after
            # Detections Combine the rows come from several model runs, and the
            # header keeps the id of a row that a filter may have removed. A row
            # without an id takes the header one.
            oriented = is_native_obb(detections)
            for (
                _xyxy,
                _mask,
                class_id,
                confidence,
                _tracker_id,
                data,
                _meta,
            ) in detections:
                class_id_int = int(class_id)
                class_name = class_names.get(class_id_int, "")
                prediction = ParsedPrediction(
                    class_name=class_name,
                    confidence=(float(confidence) if confidence is not None else 0.0),
                    inference_id=(
                        str((data or {}).get(INFERENCE_ID_KEY, inference_id))
                        if oriented
                        else inference_id
                    ),
                    model_type=prediction_type,
                    model_id=model_id,
                )
                results.append(prediction)
    return results
