import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import List, Literal, Optional, Tuple, Type, Union

from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import is_native_obb
from roboflow_workflows.core_steps.common.tensor_native import (
    KeyPointPrediction,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.sinks.noop import disabled_sink_response
from roboflow_workflows.execution_engine.constants import INFERENCE_ID_KEY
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
    AirGappedAvailability,
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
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

SHORT_DESCRIPTION = "Add custom metadata to the Roboflow Model Monitoring dashboard."

LONG_DESCRIPTION = """
Attach custom metadata fields to inference results in the Roboflow Model Monitoring dashboard by extracting inference IDs from predictions and adding name-value pairs that enable filtering, analysis, and organization of inference data for monitoring workflows, production analytics, and model performance tracking.

## How This Block Works

This block adds custom metadata to inference results stored in Roboflow Model Monitoring, allowing you to attach contextual information to predictions for filtering and analysis. The block:

1. Receives model predictions and metadata configuration:
   - Takes predictions from any supported model type (object detection, instance segmentation, keypoint detection, or classification)
   - Receives field name and field value for the custom metadata to attach
   - Accepts fire-and-forget flag for execution mode
2. Validates Roboflow API key:
   - Checks that a valid Roboflow API key is available (required for API access)
   - Raises an error if API key is missing with instructions on how to retrieve one
3. Extracts inference IDs from predictions:
   - For supervision Detections objects: extracts inference IDs from the data dictionary
   - For classification predictions: extracts inference ID from the prediction dictionary
   - Collects all unique inference IDs that need metadata attached
   - Handles cases where no inference IDs are found (returns error message)
4. Retrieves workspace information:
   - Gets workspace ID from Roboflow API using the provided API key
   - Uses caching (15-minute expiration) to avoid repeated API calls for workspace lookup
   - Caches workspace name using MD5 hash of API key as cache key
5. Adds custom metadata via API:
   - Calls Roboflow API to attach custom metadata field to each inference ID
   - Associates the field name and field value with the inference results
   - Metadata becomes available in the Model Monitoring dashboard for filtering and analysis
6. Executes synchronously or asynchronously:
   - **Asynchronous mode (fire_and_forget=True)**: Submits task to background thread pool or FastAPI background tasks, allowing workflow to continue without waiting for API call to complete
   - **Synchronous mode (fire_and_forget=False)**: Waits for API call to complete and returns immediate status, useful for debugging and error handling
7. Returns status information:
   - Outputs error_status indicating success (False) or failure (True)
   - Outputs message with upload status or error details
   - Provides feedback on whether metadata was successfully attached

The block enables attaching custom metadata to inference results, making it easier to filter and analyze predictions in the Model Monitoring dashboard. For example, you can attach location labels, quality scores, processing flags, or any other contextual information that helps organize and analyze your inference data.

## Common Use Cases

- **Location-Based Filtering**: Attach location metadata to inferences for geographic analysis and filtering (e.g., tag inferences with location labels like "toronto", "warehouse_a", "production_line_1"), enabling location-based monitoring workflows
- **Quality Control Tagging**: Attach quality or validation metadata to inferences for quality tracking (e.g., tag inferences as "pass", "fail", "requires_review", "approved"), enabling quality control workflows
- **Contextual Annotation**: Add contextual information to inferences for better organization and analysis (e.g., tag with camera ID, time period, batch number, operator ID, environmental conditions), enabling contextual analysis workflows
- **Classification Enhancement**: Attach custom labels or categories to inference results beyond model predictions (e.g., tag with business logic outcomes, workflow decisions, user feedback, manual corrections), enabling enhanced classification workflows
- **Production Analytics**: Track production metrics by attaching metadata that represents operational context (e.g., tag with shift information, production batch, equipment status, performance metrics), enabling production analytics workflows
- **Filtering and Segmentation**: Enable advanced filtering in Model Monitoring dashboard by attaching metadata that represents data segments (e.g., tag with customer segment, product category, use case type, deployment environment), enabling segmentation workflows

## Connecting to Other Blocks

This block receives predictions and outputs status information:

- **After model blocks** (Object Detection Model, Instance Segmentation Model, Classification Model, Keypoint Detection Model) to attach metadata to inference results (e.g., add location tags to detections, attach quality labels to classifications, tag keypoint detections with context), enabling model-to-metadata workflows
- **After filtering or analytics blocks** (DetectionsFilter, ContinueIf, OverlapFilter) to tag filtered or analyzed results with metadata (e.g., tag filtered detections with filter criteria, attach analytics results as metadata, label processed results with workflow state), enabling analysis-to-metadata workflows
- **After conditional execution blocks** (ContinueIf, Expression) to attach metadata based on workflow decisions (e.g., tag with decision outcomes, attach conditional branch labels, mark results based on conditions), enabling conditional-to-metadata workflows
- **In parallel with other sink blocks** to combine metadata tagging with other data storage operations (e.g., tag while uploading to dataset, attach metadata while logging, combine with webhook notifications), enabling parallel sink workflows
- **Before or after visualization blocks** to ensure metadata is attached before or after visualization operations (e.g., tag visualizations with context, attach metadata to visualized results), enabling visualization workflows with metadata
- **At workflow endpoints** to ensure all inference results are tagged with metadata before workflow completion (e.g., final metadata attachment, comprehensive result tagging, complete metadata coverage), enabling end-to-end metadata workflows

## Requirements

This block requires a valid Roboflow API key configured in the environment or workflow configuration. The API key is required to authenticate with Roboflow API and access Model Monitoring features. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to retrieve an API key. The block requires predictions that contain inference IDs (predictions must have been generated by models that include inference IDs). Supported prediction types: object detection, instance segmentation, keypoint detection, and classification. The block uses workspace caching (15-minute expiration) to optimize API calls.
"""

WORKSPACE_NAME_CACHE_EXPIRE = 900  # 15 min


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Roboflow Custom Metadata",
            "version": "v1",
            "deprecated": True,
            "deprecation_message": "Deprecated: Roboflow Model Monitoring is being removed. Use the Roboflow Vision Events block to record predictions with custom metadata.",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "sink",
            "ui_manifest": {
                "section": "advanced",
                "icon": "fal fa-analytics",
                "blockPriority": 8,
                "requires_rf_key": True,
            },
        }
    )
    type: Literal["roboflow_core/roboflow_custom_metadata@v1", "RoboflowCustomMetadata"]
    predictions: Selector(
        kind=[
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
            TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Model predictions (object detection, instance segmentation, keypoint detection, or classification) to attach custom metadata to. The predictions must contain inference IDs that are used to associate metadata with specific inference results in Roboflow Model Monitoring. Inference IDs are automatically extracted from supervision Detections objects or classification prediction dictionaries. The metadata will be attached to all inference IDs found in the predictions.",
        examples=[
            "$steps.object_detection.predictions",
            "$steps.classification.predictions",
            "$steps.instance_segmentation.predictions",
        ],
    )
    field_name: str = Field(
        description="Name of the custom metadata field to create in Roboflow Model Monitoring. This becomes the field name that can be used for filtering and analysis in the Model Monitoring dashboard. Field names should be descriptive and represent the type of metadata being attached (e.g., 'location', 'quality', 'camera_id', 'batch_number'). The field name is used to organize and categorize metadata values.",
        examples=[
            "location",
            "quality",
            "camera_id",
            "batch_number",
            "shift",
            "operator",
        ],
    )
    field_value: Union[
        str,
        Selector(kind=[STRING_KIND]),
        Selector(kind=[STRING_KIND]),
    ] = Field(
        description="Value to assign to the custom metadata field. This is the actual data that will be attached to inference results and can be used for filtering and analysis in the Model Monitoring dashboard. Can be a string literal or a selector that references workflow outputs. Common values: location identifiers (e.g., 'toronto', 'warehouse_a'), quality labels (e.g., 'pass', 'fail', 'review'), identifiers (e.g., camera IDs, batch numbers), or any other contextual information relevant to your use case.",
        examples=[
            "toronto",
            "pass",
            "fail",
            "warehouse_a",
            "camera_01",
            "$steps.expression.output",
        ],
    )
    fire_and_forget: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=True,
        description="Execution mode flag. When True (default), the block runs asynchronously in the background, allowing the workflow to continue processing without waiting for the API call to complete. This provides faster workflow execution but errors are not immediately available. When False, the block runs synchronously and waits for the API call to complete, returning immediate status and error information. Use False for debugging and error handling, True for production workflows where performance is prioritized.",
        examples=[True, False],
    )

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="message", kind=[STRING_KIND]),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.EXTERNAL_REQUEST]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        # Attaches metadata to inference ids inside the api key's own workspace -
        # no Roboflow model, no Roboflow project, no third-party model.
        return []


class RoboflowCustomMetadataBlockV1(WorkflowBlock):

    def __init__(
        self,
        cache: WorkflowsCache,
        api_key: Optional[str],
        background_tasks: Optional[BackgroundTaskScheduler],
        thread_pool_executor: Optional[ThreadPoolExecutor],
        disable_sinks: bool = False,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._api_key = api_key
        self._cache = cache
        self._background_tasks = background_tasks
        self._thread_pool_executor = thread_pool_executor
        self._disable_sinks = disable_sinks
        self._platform_client = resolve_platform_blocks_client(platform_client)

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
        field_name: str,
        field_value: str,
        predictions: Union[
            Detections,
            InstanceDetections,
            KeyPointPrediction,
            ClassificationPrediction,
            MultiLabelClassificationPrediction,
        ],
    ) -> BlockResult:
        if self._disable_sinks:
            return disabled_sink_response()
        if self._api_key is None:
            raise ValueError(
                "RoboflowCustomMetadata block cannot run without Roboflow API key. "
                "If you do not know how to get API key - visit "
                "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to "
                "retrieve one."
            )
        inference_ids: List[str] = _extract_inference_ids(predictions)
        if len(inference_ids) == 0:
            return {
                "error_status": True,
                "message": "Custom metadata upload failed because no inference_ids were received. "
                "This is known bug (https://github.com/roboflow/inference/issues/567). "
                "Please provide a report for the problem under mentioned issue.",
            }
        inference_ids: List[str] = list(set(inference_ids))
        registration_task = partial(
            add_custom_metadata_request,
            cache=self._cache,
            platform_client=self._platform_client,
            api_key=self._api_key,
            inference_ids=inference_ids,
            field_name=field_name,
            field_value=field_value,
        )
        error_status = False
        message = "Registration happens in the background task"
        if fire_and_forget and self._background_tasks:
            self._background_tasks.add_task(registration_task)
        elif fire_and_forget and self._thread_pool_executor:
            self._thread_pool_executor.submit(registration_task)
        else:
            error_status, message = registration_task()
        return {
            "error_status": error_status,
            "message": message,
        }


def _extract_inference_ids(
    predictions: Union[
        Detections,
        InstanceDetections,
        KeyPointPrediction,
        ClassificationPrediction,
        MultiLabelClassificationPrediction,
    ],
) -> List[str]:
    # Tensor-native predictions keep the inference_id as a single per-image value in
    # `image_metadata` (detections / keypoints) or in the classification prediction's
    # metadata, rather than the per-detection `sv.Detections.data[INFERENCE_ID_KEY]`
    # array the numpy sibling read from.
    if isinstance(predictions, ClassificationPrediction):
        images_metadata = predictions.images_metadata or [{}]
        image_metadata = images_metadata[0] if images_metadata else {}
    elif isinstance(predictions, MultiLabelClassificationPrediction):
        image_metadata = predictions.image_metadata or {}
    else:
        _key_points, detections = split_key_point_prediction(predictions)
        image_metadata = detections.image_metadata or {}
        if is_native_obb(detections):
            # Oriented detections state the inference id in every row, as the
            # numpy sibling's `sv.Detections.data[INFERENCE_ID_KEY]` does: after
            # Detections Combine the rows come from several model runs, and the
            # header keeps the id of a row that a filter may have removed. A row
            # without an id takes the header one; no row means no id.
            header_inference_id = image_metadata.get(INFERENCE_ID_KEY)
            inference_ids = [
                (row or {}).get(INFERENCE_ID_KEY, header_inference_id)
                for row in detections.bboxes_metadata or []
            ]
            return [str(value) for value in inference_ids if value is not None]
    inference_id = image_metadata.get(INFERENCE_ID_KEY)
    if inference_id is None:
        return []
    return [inference_id]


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
    cache.set(
        key=cache_key, value=workspace_name_from_api, expire=WORKSPACE_NAME_CACHE_EXPIRE
    )
    return workspace_name_from_api


def add_custom_metadata_request(
    cache: WorkflowsCache,
    api_key: str,
    inference_ids: List[str],
    field_name: str,
    field_value: str,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Tuple[bool, str]:
    platform_client = resolve_platform_blocks_client(platform_client)
    workspace_id = get_workspace_name(
        api_key=api_key, cache=cache, platform_client=platform_client
    )
    try:
        platform_client.add_custom_metadata(
            api_key=api_key,
            workspace_id=workspace_id,
            inference_ids=inference_ids,
            field_name=field_name,
            field_value=field_value,
        )
        return (
            False,
            "Custom metadata upload was successful",
        )
    except Exception as error:
        logging.warning(
            f"Could not add custom metadata for inference IDs: {inference_ids}. Reason: {error}"
        )
        return (
            True,
            f"Error while custom metadata registration. Error type: {type(error)}. Details: {error}",
        )
