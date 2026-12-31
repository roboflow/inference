"""
*****************************************************************
*                           WARNING!                            *
*****************************************************************
This module contains the utility functions used by
RoboflowDatasetUploadBlockV2.

We do not recommend making multiple blocks dependent on the same code,
but the change between v1 and v2 was basically the default value of
some parameter - hence we decided not to replicate the code.

If you need to modify this module beware that you may introduce
change to RoboflowDatasetUploadBlockV2! If that happens,
probably that's the time to disentangle those blocks and copy the
code.
"""

import hashlib
import json
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
import supervision as sv
import torch
from pydantic import AliasChoices, ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import is_native_obb
from roboflow_workflows.core_steps.common.query_language.operations.classification_results.base import (
    extract_top_class_tensor_native,
)
from roboflow_workflows.core_steps.common.serializers_tensor import (
    serialise_sv_detections,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    KeyPointPrediction,
    TensorNativeDetections,
    instance_mask_to_numpy,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.sinks.noop import disabled_sink_message
from roboflow_workflows.core_steps.sinks.roboflow.dataset_upload.active_learning import (
    ImageDimensions,
    StrategyLimit,
    StrategyLimitType,
    prepare_image_to_registration_with_metadata,
    return_strategy_credit,
    use_credit_of_matching_strategy,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    IMAGE_DIMENSIONS_KEY,
    INFERENCE_ID_KEY,
    KEYPOINTS_XY_KEY_IN_SV_DETECTIONS,
    POLYGON_KEY_IN_SV_DETECTIONS,
    SCALING_RELATIVE_TO_PARENT_KEY,
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    IMAGE_KIND,
    LIST_OF_VALUES_KIND,
    ROBOFLOW_PROJECT_KIND,
    STRING_KIND,
    ImageInputField,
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
    roboflow_platform_project,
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
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import Detections
from inference_models.models.base.types import InstancesRLEMasks

# A tensor-native prediction may be a classification result, a detection-shaped
# prediction (object detection / instance segmentation), or a keypoint tuple.
TensorNativePrediction = Union[
    Detections,
    InstanceDetections,
    KeyPointPrediction,
    ClassificationPrediction,
    MultiLabelClassificationPrediction,
]

SHORT_DESCRIPTION = "Save images and predictions to your Roboflow Dataset."

LONG_DESCRIPTION = """
Upload images and model predictions to a Roboflow dataset for active learning, model improvement, and data collection, with configurable usage quotas, batch organization, image compression, and optional annotation persistence.

## How This Block Works

This block uploads workflow images and predictions to your Roboflow dataset for storage, labeling, and model training. The block:

1. Takes images and optional model predictions (object detection, instance segmentation, keypoint detection, or classification) as input
2. Validates the Roboflow API key is available (required for uploading)
3. Checks usage quotas (minutely, hourly, daily limits) to ensure uploads stay within configured rate limits for active learning strategies
4. Prepares images by resizing if they exceed maximum size (maintaining aspect ratio) and compressing to specified quality level
5. Generates labeling batch names based on the prefix and batch creation frequency (never, daily, weekly, or monthly), organizing uploaded data into batches
6. Optionally persists model predictions as annotations if `persist_predictions` is enabled, allowing predictions to serve as pre-labels for review and correction
7. Attaches registration tags to images for organization and filtering in the Roboflow platform
8. Registers the image (and annotations if enabled) to the specified Roboflow project via the Roboflow API
9. Executes synchronously or asynchronously based on `fire_and_forget` setting, allowing non-blocking uploads for faster workflow execution
10. Returns error status and messages indicating upload success or failure

The block supports active learning workflows by implementing usage quotas that prevent excessive data collection, helping focus on collecting valuable training data within rate limits. Images are organized into labeling batches that can be automatically recreated on a schedule (daily, weekly, monthly), making it easier to manage and review collected data over time. The block can operate in fire-and-forget mode for asynchronous execution, allowing workflows to continue processing without waiting for uploads to complete, or synchronously for debugging and error handling.

## Requirements

**API Key Required**: This block requires a valid Roboflow API key to upload data. The API key must be configured in your environment or workflow configuration. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to retrieve an API key.

## Common Use Cases

- **Active Learning Data Collection**: Collect images and predictions from production environments where models struggle or are uncertain (e.g., low-confidence detections, edge cases), enabling iterative model improvement by gathering challenging examples for retraining
- **Production Data Logging**: Continuously upload production inference data to Roboflow datasets for monitoring, analysis, and future model training, creating a growing dataset from real-world deployments
- **Pre-Labeled Data Collection**: Upload images with model predictions as pre-labels (when `persist_predictions` is enabled), accelerating annotation workflows by providing initial labels that can be reviewed and corrected rather than starting from scratch
- **Stratified Data Sampling**: Use rate limiting and quotas to selectively collect data based on specific criteria (e.g., combine with Rate Limiter or Continue If blocks), ensuring diverse and balanced dataset collection without overwhelming storage or annotation resources
- **Batch-Based Labeling Workflows**: Organize uploaded data into batches with automatic recreation schedules (daily, weekly, monthly), making it easier to manage labeling tasks, track progress, and organize data collection efforts over time
- **Tagged Data Organization**: Attach metadata tags to uploaded images (e.g., location, camera ID, time period, model version), enabling filtering and organization of collected data in Roboflow for better dataset management and analysis

## Connecting to Other Blocks

This block receives data from workflow steps and uploads it to Roboflow:

- **After detection or analysis blocks** (e.g., Object Detection Model, Instance Segmentation Model, Classification Model, Keypoint Detection Model) to upload images along with their predictions, enabling active learning by collecting inference data with model outputs for annotation and retraining
- **After filtering or analytics blocks** (e.g., Detections Filter, Continue If, Overlap Filter) to selectively upload only specific types of data (e.g., low-confidence detections, overlapping objects, specific classes), focusing data collection on valuable edge cases or interesting scenarios
- **After rate limiter blocks** (e.g., Rate Limiter) to throttle upload frequency and stay within usage quotas, ensuring controlled data collection that respects rate limits and prevents excessive storage usage
- **Image inputs or preprocessing blocks** to upload raw images or processed images (e.g., crops, transformed images) without predictions, enabling collection of image data for future labeling or analysis
- **Conditional workflows** using flow control blocks (e.g., Continue If) to upload data only when certain conditions are met (e.g., upload only when detection count exceeds threshold, upload only errors or failures), enabling selective data collection based on workflow state
- **Batch processing workflows** where multiple images or predictions are generated, allowing bulk upload of workflow outputs to Roboflow datasets for organized data collection and management
"""

WORKSPACE_NAME_CACHE_EXPIRE = 900  # 15 min
TIMESTAMP_FORMAT = "%Y_%m_%d"
DUPLICATED_STATUS = "Duplicated image"
BatchCreationFrequency = Literal["never", "daily", "weekly", "monthly"]


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Roboflow Dataset Upload",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "sink",
            "ui_manifest": {
                "section": "data_storage",
                "icon": "fal fa-upload",
                "blockPriority": 0,
                "popular": True,
                "requires_rf_key": True,
            },
        }
    )
    type: Literal["roboflow_core/roboflow_dataset_upload@v1", "RoboflowDatasetUpload"]
    images: Selector(kind=[IMAGE_KIND]) = Field(
        title="Input Image",
        description="Image(s) to upload to the Roboflow dataset. Can be a single image or batch of images from workflow inputs or processing steps. Images are resized if they exceed max_image_size and compressed before uploading. Supports batch processing.",
        examples=["$inputs.image", "$steps.cropping.crops"],
        validation_alias=AliasChoices("images", "image"),
    )
    predictions: Optional[
        Selector(
            kind=[
                TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
                TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
            ]
        )
    ] = Field(
        default=None,
        description="Optional model predictions to upload alongside images. Predictions are saved as annotations (pre-labels) in the Roboflow dataset when persist_predictions is enabled, allowing predictions to serve as starting points for annotation review and correction. Supports object detection, instance segmentation, keypoint detection, and classification predictions. If None, only images are uploaded.",
        examples=["$steps.object_detection_model.predictions"],
    )
    target_project: Union[Selector(kind=[ROBOFLOW_PROJECT_KIND]), str] = Field(
        description="Roboflow project identifier where uploaded images and annotations will be saved. Must be a valid project in your Roboflow workspace. The project name can be specified directly or referenced from workflow inputs.",
        examples=["my_project", "$inputs.target_project"],
    )
    minutely_usage_limit: int = Field(
        default=10,
        description="Maximum number of image uploads allowed per minute for this quota. Part of the usage quota system that enforces rate limits for active learning data collection. Uploads exceeding this limit are skipped to prevent excessive data collection. Works together with hourly_usage_limit and daily_usage_limit to provide multi-level rate limiting.",
        examples=[10, 60],
    )
    hourly_usage_limit: int = Field(
        default=100,
        description="Maximum number of image uploads allowed per hour for this quota. Part of the usage quota system that enforces rate limits for active learning data collection. Uploads exceeding this limit are skipped to prevent excessive data collection. Works together with minutely_usage_limit and daily_usage_limit to provide multi-level rate limiting.",
        examples=[10, 60],
    )
    daily_usage_limit: int = Field(
        default=1000,
        description="Maximum number of image uploads allowed per day for this quota. Part of the usage quota system that enforces rate limits for active learning data collection. Uploads exceeding this limit are skipped to prevent excessive data collection. Works together with minutely_usage_limit and hourly_usage_limit to provide multi-level rate limiting.",
        examples=[10, 60],
    )
    usage_quota_name: str = Field(
        description="Unique identifier for tracking usage quotas (minutely, hourly, daily limits). Used internally to manage rate limiting across multiple upload operations. Each unique quota name maintains separate counters, allowing different upload strategies or data collection workflows to have independent rate limits.",
        examples=["quota-for-data-sampling-1"],
        json_schema_extra={"hidden": True},
    )
    max_image_size: Tuple[int, int] = Field(
        default=(512, 512),
        description="Maximum dimensions (width, height) for uploaded images. Images exceeding these dimensions are automatically resized while preserving aspect ratio before uploading. Smaller sizes reduce storage and bandwidth but may lose image quality. Use larger sizes (e.g., (1920, 1080)) for high-resolution data collection, or smaller sizes (e.g., (512, 512)) for efficient storage and faster uploads.",
        examples=[(512, 512), (1920, 1080)],
    )
    compression_level: int = Field(
        default=75,
        gt=0,
        le=100,
        description="JPEG compression quality level for uploaded images, ranging from 1 (highest compression, smallest file size, lower quality) to 100 (no compression, largest file size, highest quality). Higher values preserve more image quality but increase storage and bandwidth usage. Typical values range from 70-90 for balanced quality and size. Default of 75 provides good quality with reasonable file sizes.",
        examples=[75],
    )
    registration_tags: Union[
        List[Union[Selector(kind=[STRING_KIND]), str]],
        Selector(kind=[LIST_OF_VALUES_KIND]),
    ] = Field(
        default_factory=list,
        description="List of tags to attach to uploaded images for organization and filtering in Roboflow. Tags can be static strings (e.g., 'location-florida', 'camera-1') or dynamic values from workflow inputs. Tags help organize collected data, filter images in Roboflow, and add metadata for dataset management. Can be an empty list if no tags are needed.",
        examples=[
            ["location-florida", "factory-name", "$inputs.dynamic_tag"],
            "$inputs.tags",
        ],
    )
    persist_predictions: bool = Field(
        default=True,
        description="If True, model predictions are saved as annotations (pre-labels) in the Roboflow dataset alongside images. This enables predictions to serve as starting points for annotation, allowing reviewers to correct or approve labels rather than creating them from scratch. If False, only images are uploaded without annotations. Enabling this accelerates annotation workflows by providing initial labels.",
        examples=[True, False],
    )
    disable_sink: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=False,
        description="If True, the block execution is disabled and no uploads occur. This allows temporarily disabling data collection without removing the block from workflows, useful for testing, debugging, or conditional data collection. When disabled, returns a message indicating the sink was disabled. Default is False (uploads enabled).",
        examples=[True, "$inputs.disable_active_learning"],
    )
    fire_and_forget: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=True,
        description="If True, uploads execute asynchronously (fire-and-forget mode), allowing the workflow to continue immediately without waiting for upload completion. This improves workflow performance but prevents error handling. If False, uploads execute synchronously, blocking workflow execution until completion and allowing proper error handling and status reporting. Use async mode (True) for production workflows where speed is prioritized, and sync mode (False) for debugging or when error handling is critical.",
        examples=[True],
    )
    labeling_batch_prefix: Union[str, Selector(kind=[STRING_KIND])] = Field(
        default="workflows_data_collector",
        description="Prefix used to generate labeling batch names for organizing uploaded images in Roboflow. Combined with the batch recreation frequency and timestamps to create batch names like 'workflows_data_collector_2024_01_15'. Batches help organize collected data for labeling, making it easier to manage and review uploaded images in groups. Can be customized to match your organization scheme.",
        examples=["my_labeling_batch_name"],
    )
    labeling_batches_recreation_frequency: BatchCreationFrequency = Field(
        default="never",
        description="Frequency at which new labeling batches are automatically created for uploaded images. Options: 'never' (all images go to the same batch), 'daily' (new batch each day), 'weekly' (new batch each week), 'monthly' (new batch each month). Batch timestamps are appended to the labeling_batch_prefix to create unique batch names. Automatically organizing uploads into time-based batches simplifies dataset management and makes it easier to track and review collected data over time.",
        examples=["never", "daily"],
    )
    image_name: Optional[Union[str, Selector(kind=[STRING_KIND])]] = Field(
        default=None,
        description="Optional custom name for the uploaded image. If provided, this name will be used instead of an auto-generated UUID. This is useful when you want to preserve the original filename or use a meaningful identifier (e.g., serial number, timestamp) for the image in the Roboflow dataset. The name should not include file extension. If not provided, a UUID will be generated automatically.",
        examples=["serial_12345", "camera1_frame_001", "$inputs.filename"],
    )

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images", "predictions", "image_name"]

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
        if self.disable_sink is True:
            # Sink literally disabled — execution returns before the target
            # project is ever accessed.
            return []
        return [roboflow_platform_project(project_url=self.target_project)]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.EXTERNAL_REQUEST, WorkOperation.IMAGE_ENCODING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


class RoboflowDatasetUploadBlockV1(WorkflowBlock):

    def __init__(
        self,
        cache: WorkflowsCache,
        api_key: Optional[str],
        background_tasks: Optional[BackgroundTaskScheduler],
        thread_pool_executor: Optional[ThreadPoolExecutor],
        disable_sinks: bool = False,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._cache = cache
        self._api_key = api_key
        self._background_tasks = background_tasks
        self._thread_pool_executor = thread_pool_executor
        self._disable_sinks = disable_sinks
        self._platform_client = resolve_platform_blocks_client(platform_client)

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return [
            "cache",
            "api_key",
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
        images: Batch[WorkflowImageData],
        predictions: Optional[Batch[TensorNativePrediction]],
        target_project: str,
        usage_quota_name: str,
        minutely_usage_limit: int,
        persist_predictions: bool,
        hourly_usage_limit: int,
        daily_usage_limit: int,
        max_image_size: Tuple[int, int],
        compression_level: int,
        registration_tags: List[str],
        disable_sink: bool,
        fire_and_forget: bool,
        labeling_batch_prefix: str,
        labeling_batches_recreation_frequency: BatchCreationFrequency,
        image_name: Optional[Batch[Optional[str]]] = None,
    ) -> BlockResult:
        if self._disable_sinks:
            return [
                {
                    "error_status": False,
                    "message": disabled_sink_message(disabled_by_execution_policy=True),
                }
                for _ in range(len(images))
            ]
        if self._api_key is None:
            raise ValueError(
                "RoboflowDataCollector block cannot run without Roboflow API key. "
                "If you do not know how to get API key - visit "
                "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key to learn how to "
                "retrieve one."
            )
        if disable_sink:
            return [
                {
                    "error_status": False,
                    "message": disabled_sink_message(
                        disabled_by_execution_policy=False
                    ),
                }
                for _ in range(len(images))
            ]
        result = []
        predictions = [None] * len(images) if predictions is None else predictions
        image_names = [None] * len(images) if image_name is None else image_name
        granted = reject_batch_with_downscaled_oriented_prediction(
            images=images,
            predictions=predictions,
            selected=None,
            target_project=target_project,
            usage_quota_name=usage_quota_name,
            persist_predictions=persist_predictions,
            minutely_usage_limit=minutely_usage_limit,
            hourly_usage_limit=hourly_usage_limit,
            daily_usage_limit=daily_usage_limit,
            max_image_size=max_image_size,
            fire_and_forget=fire_and_forget,
            cache=self._cache,
            background_tasks=self._background_tasks,
            thread_pool_executor=self._thread_pool_executor,
            api_key=self._api_key,
            platform_client=self._platform_client,
        )
        for position, (image, prediction, img_name) in enumerate(
            zip(images, predictions, image_names)
        ):
            if (
                granted is not None
                and position >= granted
                and is_downscaled_oriented_prediction(
                    image=image,
                    prediction=prediction,
                    persist_predictions=persist_predictions,
                    max_image_size=max_image_size,
                )
            ):
                # The batch check found no credit for this item, so it did not
                # check it. A credit given back since then must not let it
                # through. Any other item follows the usual quota flow.
                result.append({"error_status": False, "message": QUOTA_SKIP_MESSAGE})
                continue
            error_status, message = register_datapoint_at_roboflow(
                image=image,
                prediction=prediction,
                target_project=target_project,
                usage_quota_name=usage_quota_name,
                persist_predictions=persist_predictions,
                minutely_usage_limit=minutely_usage_limit,
                hourly_usage_limit=hourly_usage_limit,
                daily_usage_limit=daily_usage_limit,
                max_image_size=max_image_size,
                compression_level=compression_level,
                registration_tags=registration_tags,
                fire_and_forget=fire_and_forget,
                labeling_batch_prefix=labeling_batch_prefix,
                new_labeling_batch_frequency=labeling_batches_recreation_frequency,
                cache=self._cache,
                background_tasks=self._background_tasks,
                thread_pool_executor=self._thread_pool_executor,
                api_key=self._api_key,
                platform_client=self._platform_client,
                image_name=img_name,
            )
            result.append({"error_status": error_status, "message": message})
        return result


QUOTA_SKIP_MESSAGE = "Registration skipped due to usage quota exceeded"


def is_downscaled_oriented_prediction(
    image: WorkflowImageData,
    prediction: Optional[TensorNativePrediction],
    persist_predictions: bool,
    max_image_size: Tuple[int, int],
) -> bool:
    """Tell whether the block would upload oriented detections for a downscaled image.

    Args:
        image: Image to register.
        prediction: Prediction of that image.
        persist_predictions: Whether the block uploads the prediction.
        max_image_size: `(width, height)` an uploaded image must fit within.

    Returns:
        bool: True for a non-empty oriented prediction that would be uploaded
        for an image larger than `max_image_size`.
    """
    if not persist_predictions:
        return False
    if not is_native_obb(prediction) or len(prediction) == 0:
        return False
    height, width = image.get_height_and_width()
    return width > max_image_size[0] or height > max_image_size[1]


def reject_downscaled_oriented_prediction(
    image: WorkflowImageData,
    prediction: Optional[TensorNativePrediction],
    persist_predictions: bool,
    max_image_size: Tuple[int, int],
) -> None:
    """Reject oriented detections whose image is downscaled before the upload.

    `scale_tensor_native_prediction` scales `xyxy` and the image size, but not
    the corners of oriented boxes. The uploaded annotation would state the
    downscaled image size and keep the boxes in the coordinates of the
    original image.

    Args:
        image: Image to register.
        prediction: Prediction of that image.
        persist_predictions: Whether the block uploads the prediction.
        max_image_size: `(width, height)` an uploaded image must fit within.

    Raises:
        RuntimeInputError: If a non-empty oriented prediction would be uploaded
            for an image larger than `max_image_size`.
    """
    if not is_downscaled_oriented_prediction(
        image=image,
        prediction=prediction,
        persist_predictions=persist_predictions,
        max_image_size=max_image_size,
    ):
        return
    height, width = image.get_height_and_width()
    raise RuntimeInputError(
        public_message="The Roboflow Dataset Upload block cannot upload "
        f"oriented detections for an image of size {width}x{height}, "
        f"larger than `max_image_size` {tuple(max_image_size)}, when the "
        "tensor data representation is enabled: the image would be "
        "downscaled and the oriented boxes would not, so the annotation "
        "would not match the stored image. Raise `max_image_size` to "
        "the image size or set `persist_predictions` to False.",
        context="workflow_execution | step_execution",
    )


def reject_batch_with_downscaled_oriented_prediction(
    images: Batch[WorkflowImageData],
    predictions: List[Optional[TensorNativePrediction]],
    selected: Optional[List[bool]],
    target_project: str,
    usage_quota_name: str,
    persist_predictions: bool,
    minutely_usage_limit: int,
    hourly_usage_limit: int,
    daily_usage_limit: int,
    max_image_size: Tuple[int, int],
    fire_and_forget: bool,
    cache: WorkflowsCache,
    background_tasks: Optional[BackgroundTaskScheduler],
    thread_pool_executor: Optional[ThreadPoolExecutor],
    api_key: str,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Optional[int]:
    """Reject the whole batch before the first item of it is registered.

    Applies `reject_downscaled_oriented_prediction` to every item the block is
    about to upload, before any of them is registered or scheduled, so a
    rejected batch leaves nothing behind. A batch with no such item is left to
    the per-item flow and nothing is read or written here.

    When the registration runs inside the step, an item is uploaded only if
    the usage quota has a credit for it. The credits are taken in the order of
    the batch and all given back before returning, so an item the quota would
    skip is not rejected.

    Args:
        images: Images of the batch.
        predictions: Prediction of each image.
        selected: Whether each item passed sampling. `None` selects all.
        target_project: Target project.
        usage_quota_name: Name of the usage quota.
        persist_predictions: Whether the block uploads the predictions.
        minutely_usage_limit: Limit of the quota per minute.
        hourly_usage_limit: Limit of the quota per hour.
        daily_usage_limit: Limit of the quota per day.
        max_image_size: `(width, height)` an uploaded image must fit within.
        fire_and_forget: Whether the registration is to run in the background.
        cache: Cache that holds the usage counters.
        background_tasks: Background tasks scheduler, if any.
        thread_pool_executor: Thread pool executor, if any.
        api_key: Roboflow API key.
        platform_client: Client of the Roboflow platform.

    Returns:
        Optional[int]: The number of selected items, counted from the start of
        the batch, that the usage quota had a credit for. The caller must skip
        the downscaled oriented uploads among the selected items after them,
        since a credit given back during the upload would let such an item
        through that was not checked here. The other items after them follow
        the usual quota flow. `None`
        when the quota was not read: no item of the batch is a downscaled
        oriented upload, or the registration runs in the background.

    Raises:
        RuntimeInputError: If the block would upload oriented detections for
            an image larger than `max_image_size`.
    """
    selected = [True] * len(images) if selected is None else selected
    items = [
        (image, prediction)
        for image, prediction, chosen in zip(images, predictions, selected)
        if chosen
    ]
    if not any(
        is_downscaled_oriented_prediction(
            image=image,
            prediction=prediction,
            persist_predictions=persist_predictions,
            max_image_size=max_image_size,
        )
        for image, prediction in items
    ):
        return None
    in_background = fire_and_forget and (background_tasks or thread_pool_executor)
    matching_strategies_limits = OrderedDict(
        {
            usage_quota_name: [
                StrategyLimit(
                    limit_type=StrategyLimitType.MINUTELY, value=minutely_usage_limit
                ),
                StrategyLimit(
                    limit_type=StrategyLimitType.HOURLY, value=hourly_usage_limit
                ),
                StrategyLimit(
                    limit_type=StrategyLimitType.DAILY, value=daily_usage_limit
                ),
            ]
        }
    )
    workspace_name = None
    taken_credits = []
    try:
        for image, prediction in items:
            if not in_background:
                if workspace_name is None:
                    workspace_name = get_workspace_name(
                        api_key=api_key, cache=cache, platform_client=platform_client
                    )
                strategy_with_spare_credit = use_credit_of_matching_strategy(
                    cache=cache,
                    workspace=workspace_name,
                    project=target_project,
                    matching_strategies_limits=matching_strategies_limits,
                )
                if strategy_with_spare_credit is None:
                    return len(taken_credits)
                taken_credits.append(strategy_with_spare_credit)
            reject_downscaled_oriented_prediction(
                image=image,
                prediction=prediction,
                persist_predictions=persist_predictions,
                max_image_size=max_image_size,
            )
    finally:
        for strategy_name in taken_credits:
            return_strategy_credit(
                cache=cache,
                workspace=workspace_name,
                project=target_project,
                strategy_name=strategy_name,
            )
    return None if in_background else len(taken_credits)


def register_datapoint_at_roboflow(
    image: WorkflowImageData,
    prediction: Optional[TensorNativePrediction],
    target_project: str,
    usage_quota_name: str,
    persist_predictions: bool,
    minutely_usage_limit: int,
    hourly_usage_limit: int,
    daily_usage_limit: int,
    max_image_size: Tuple[int, int],
    compression_level: int,
    registration_tags: List[str],
    fire_and_forget: bool,
    labeling_batch_prefix: str,
    new_labeling_batch_frequency: BatchCreationFrequency,
    cache: WorkflowsCache,
    background_tasks: Optional[BackgroundTaskScheduler],
    thread_pool_executor: Optional[ThreadPoolExecutor],
    api_key: str,
    image_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Tuple[bool, str]:
    registration_task = partial(
        execute_registration,
        image=image,
        prediction=prediction,
        target_project=target_project,
        usage_quota_name=usage_quota_name,
        persist_predictions=persist_predictions,
        minutely_usage_limit=minutely_usage_limit,
        hourly_usage_limit=hourly_usage_limit,
        daily_usage_limit=daily_usage_limit,
        max_image_size=max_image_size,
        compression_level=compression_level,
        registration_tags=registration_tags,
        labeling_batch_prefix=labeling_batch_prefix,
        new_labeling_batch_frequency=new_labeling_batch_frequency,
        cache=cache,
        api_key=api_key,
        platform_client=platform_client,
        image_name=image_name,
        metadata=metadata,
    )
    if fire_and_forget and (background_tasks or thread_pool_executor):
        # An error raised inside the background task would not reach the step.
        reject_downscaled_oriented_prediction(
            image=image,
            prediction=prediction,
            persist_predictions=persist_predictions,
            max_image_size=max_image_size,
        )
    if fire_and_forget and background_tasks:
        background_tasks.add_task(registration_task)
        return False, "Element registration happens in the background task"
    if fire_and_forget and thread_pool_executor:
        thread_pool_executor.submit(registration_task)
        return False, "Element registration happens in the background task"
    return registration_task()


def execute_registration(
    image: WorkflowImageData,
    prediction: Optional[TensorNativePrediction],
    target_project: str,
    persist_predictions: bool,
    usage_quota_name: str,
    minutely_usage_limit: int,
    hourly_usage_limit: int,
    daily_usage_limit: int,
    max_image_size: Tuple[int, int],
    compression_level: int,
    registration_tags: List[str],
    labeling_batch_prefix: str,
    new_labeling_batch_frequency: BatchCreationFrequency,
    cache: WorkflowsCache,
    api_key: str,
    image_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Tuple[bool, str]:
    matching_strategies_limits = OrderedDict(
        {
            usage_quota_name: [
                StrategyLimit(
                    limit_type=StrategyLimitType.MINUTELY, value=minutely_usage_limit
                ),
                StrategyLimit(
                    limit_type=StrategyLimitType.HOURLY, value=hourly_usage_limit
                ),
                StrategyLimit(
                    limit_type=StrategyLimitType.DAILY, value=daily_usage_limit
                ),
            ]
        }
    )
    workspace_name = get_workspace_name(
        api_key=api_key, cache=cache, platform_client=platform_client
    )
    strategy_with_spare_credit = use_credit_of_matching_strategy(
        cache=cache,
        workspace=workspace_name,
        project=target_project,
        matching_strategies_limits=matching_strategies_limits,
    )
    if strategy_with_spare_credit is None:
        return False, "Registration skipped due to usage quota exceeded"
    try:
        reject_downscaled_oriented_prediction(
            image=image,
            prediction=prediction,
            persist_predictions=persist_predictions,
            max_image_size=max_image_size,
        )
    except RuntimeInputError:
        return_strategy_credit(
            cache=cache,
            workspace=workspace_name,
            project=target_project,
            strategy_name=strategy_with_spare_credit,
        )
        raise
    credit_to_be_returned = False
    try:
        local_image_id = image_name if image_name else str(uuid4())
        # Scale annotations to the exact JPEG canvas that will be stored. Aspect-
        # preserving resize can produce different X/Y factors after int truncation;
        # a single height scale leaves edge detections off-canvas and clipped.
        prepared_image = prepare_image_to_registration_with_metadata(
            image=image.numpy_image,
            desired_size=ImageDimensions(
                width=max_image_size[0], height=max_image_size[1]
            ),
            jpeg_compression_level=compression_level,
        )
        encoded_image = prepared_image.encoded_image
        batch_name = generate_batch_name(
            labeling_batch_prefix=labeling_batch_prefix,
            new_labeling_batch_frequency=new_labeling_batch_frequency,
        )
        if _is_tensor_native_detection_prediction(prediction):
            prediction = scale_tensor_native_prediction(
                prediction=prediction,
                scale=(prepared_image.scale_x, prepared_image.scale_y),
                target_size_wh=prepared_image.final_size_wh,
                update_scaling_metadata=False,
            )
        status = register_datapoint(
            target_project=target_project,
            encoded_image=encoded_image,
            local_image_id=local_image_id,
            prediction=prediction if persist_predictions else None,
            api_key=api_key,
            platform_client=platform_client,
            batch_name=batch_name,
            tags=registration_tags,
            metadata=metadata,
        )
        if status == DUPLICATED_STATUS:
            credit_to_be_returned = True
        return False, status
    except Exception as error:
        credit_to_be_returned = True
        logging.exception("Failed to register datapoint on the Roboflow platform")
        return (
            True,
            f"Error while registration. Error type: {type(error)}. Details: {error}",
        )
    finally:
        if credit_to_be_returned:
            return_strategy_credit(
                cache=cache,
                workspace=workspace_name,
                project=target_project,
                strategy_name=strategy_with_spare_credit,
            )


def get_workspace_name(
    api_key: str,
    cache: WorkflowsCache,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> str:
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


def generate_batch_name(
    labeling_batch_prefix: str,
    new_labeling_batch_frequency: BatchCreationFrequency,
) -> str:
    if new_labeling_batch_frequency == "never":
        return labeling_batch_prefix
    timestamp_generator = RECREATION_INTERVAL2TIMESTAMP_GENERATOR[
        new_labeling_batch_frequency
    ]
    timestamp = timestamp_generator()
    return f"{labeling_batch_prefix}_{timestamp}"


def generate_today_timestamp() -> str:
    return datetime.today().strftime(TIMESTAMP_FORMAT)


def generate_start_timestamp_for_this_week() -> str:
    today = datetime.today()
    return (today - timedelta(days=today.weekday())).strftime(TIMESTAMP_FORMAT)


def generate_start_timestamp_for_this_month() -> str:
    return datetime.today().replace(day=1).strftime(TIMESTAMP_FORMAT)


RECREATION_INTERVAL2TIMESTAMP_GENERATOR = {
    "daily": generate_today_timestamp,
    "weekly": generate_start_timestamp_for_this_week,
    "monthly": generate_start_timestamp_for_this_month,
}


def register_datapoint(
    target_project: str,
    encoded_image: bytes,
    local_image_id: str,
    prediction: Optional[TensorNativePrediction],
    api_key: str,
    batch_name: str,
    tags: List[str],
    metadata: Optional[Dict[str, Any]] = None,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> str:
    platform_client = resolve_platform_blocks_client(platform_client)
    inference_id = None
    if _is_tensor_native_classification_prediction(prediction):
        inference_id = _read_classification_inference_id(prediction=prediction)
    if _is_tensor_native_detection_prediction(prediction):
        # TODO: Lack of inference ID for empty prediction -
        #  dependent on https://github.com/roboflow/inference/issues/567
        _key_points, detections = split_key_point_prediction(prediction)
        if len(detections) > 0:
            image_metadata = detections.image_metadata or {}
            inference_id = image_metadata.get(INFERENCE_ID_KEY)
            if is_native_obb(detections):
                # Oriented detections state the inference id in every row; the
                # numpy sibling reads the first row. After Detections Combine
                # and a filter the header keeps the id of a removed row. A row
                # without an id takes the header one.
                first_row = (detections.bboxes_metadata or [None])[0] or {}
                row_inference_id = first_row.get(INFERENCE_ID_KEY)
                if row_inference_id is not None:
                    inference_id = str(row_inference_id)
    annotation_follows = not is_prediction_registration_forbidden(prediction=prediction)
    roboflow_image_id = safe_register_image_at_roboflow(
        target_project=target_project,
        encoded_image=encoded_image,
        local_image_id=local_image_id,
        api_key=api_key,
        platform_client=platform_client,
        batch_name=batch_name,
        tags=tags,
        inference_id=inference_id,
        metadata=metadata,
        annotation_follows=annotation_follows,
    )
    if roboflow_image_id is None:
        return DUPLICATED_STATUS
    if not annotation_follows:
        return "Successfully registered image"
    encoded_prediction, prediction_format = encode_prediction(prediction=prediction)
    _ = platform_client.annotate_image_at_roboflow(
        api_key=api_key,
        dataset_id=target_project,
        local_image_id=local_image_id,
        roboflow_image_id=roboflow_image_id,
        annotation_content=encoded_prediction,
        annotation_file_type=prediction_format,
        is_prediction=True,
    )
    return "Successfully registered image and annotation"


def safe_register_image_at_roboflow(
    target_project: str,
    encoded_image: bytes,
    local_image_id: str,
    api_key: str,
    batch_name: str,
    tags: List[str],
    inference_id: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
    annotation_follows: bool = False,
    platform_client: Optional[RoboflowPlatformClient] = None,
) -> Optional[str]:
    platform_client = resolve_platform_blocks_client(platform_client)
    registration_response = platform_client.register_image_at_roboflow(
        api_key=api_key,
        dataset_id=target_project,
        local_image_id=local_image_id,
        image_bytes=encoded_image,
        batch_name=batch_name,
        tags=tags,
        inference_id=inference_id,
        metadata=metadata,
        annotation_follows=annotation_follows,
    )
    image_duplicated = registration_response.get("duplicate", False)
    if image_duplicated:
        logging.warning(f"Image duplication detected: {registration_response}.")
        return None
    return registration_response["id"]


def is_prediction_registration_forbidden(
    prediction: Optional[TensorNativePrediction],
) -> bool:
    if prediction is None:
        return True
    if _is_tensor_native_detection_prediction(prediction):
        _key_points, detections = split_key_point_prediction(prediction)
        if len(detections) == 0:
            return True
    return False


def encode_prediction(
    prediction: TensorNativePrediction,
) -> Tuple[str, str]:
    if _is_tensor_native_classification_prediction(prediction):
        top_classes = extract_top_class_tensor_native(prediction=prediction)
        if isinstance(top_classes, list):
            return ",".join(top_classes), "txt"
        return top_classes, "txt"
    _key_points, detections = split_key_point_prediction(prediction)
    detections_in_inference_format = serialise_sv_detections(detections=detections)
    return json.dumps(detections_in_inference_format), "json"


def _is_tensor_native_classification_prediction(
    prediction: Optional[TensorNativePrediction],
) -> bool:
    return isinstance(
        prediction, (ClassificationPrediction, MultiLabelClassificationPrediction)
    )


def _is_tensor_native_detection_prediction(
    prediction: Optional[TensorNativePrediction],
) -> bool:
    if isinstance(prediction, (Detections, InstanceDetections)):
        return True
    # Keypoint workflow kind: Tuple[KeyPoints, Optional[Detections]].
    if isinstance(prediction, tuple):
        return len(prediction) == 2 and isinstance(prediction[0], KeyPoints)
    return False


def _read_classification_inference_id(
    prediction: Union[ClassificationPrediction, MultiLabelClassificationPrediction],
) -> Optional[str]:
    # Tensor-native classification keeps the inference_id as a single per-image value
    # in the prediction's metadata, rather than the per-detection
    # `sv.Detections.data[INFERENCE_ID_KEY]` array the numpy sibling read from.
    if isinstance(prediction, ClassificationPrediction):
        images_metadata = prediction.images_metadata or [{}]
        image_metadata = images_metadata[0] if images_metadata else {}
    else:
        image_metadata = prediction.image_metadata or {}
    return image_metadata.get(INFERENCE_ID_KEY)


def scale_tensor_native_prediction(
    prediction: Union[TensorNativeDetections, KeyPointPrediction],
    scale: Union[float, Tuple[float, float]],
    target_size_wh: Optional[Tuple[int, int]] = None,
    update_scaling_metadata: bool = True,
) -> Union[TensorNativeDetections, KeyPointPrediction]:
    """Scale a tensor-native detection-shaped prediction to match a resized
    uploaded image, building a new native prediction (no sv round-trip).

    Mirrors ``scale_sv_detections``: scales ``xyxy``, per-image
    ``image_dimensions``, per-detection ``keypoints_xy`` / ``polygon`` /
    ``scaling_relative_to_*`` metadata, and resizes dense instance masks onto
    the destination canvas. For the keypoint tuple, both the ``KeyPoints`` and
    the bbox ``Detections`` components are scaled consistently.

    Args:
        prediction: Tensor-native prediction in the source image frame.
        scale: Isotropic factor, or ``(scale_x, scale_y)`` for aspect-preserving
            resizes where integer truncation makes the axes differ.
        target_size_wh: Optional exact ``(width, height)`` of the destination
            image (e.g. the JPEG that will be uploaded). When set, dense masks
            and ``image_dimensions`` are forced to this canvas so annotations
            stay intact relative to the stored image.
        update_scaling_metadata: Whether to update the scalar workflow coordinate
            lineage metadata. Set to ``False`` for terminal consumers, such as
            Dataset Upload, when using different X/Y scales. An anisotropic
            transform cannot be represented by the existing scalar metadata.
    """
    scale_x, scale_y = _resolve_scale_xy(scale)
    _validate_scaling_metadata_request(
        scale_x=scale_x,
        scale_y=scale_y,
        update_scaling_metadata=update_scaling_metadata,
    )
    key_points, detections = split_key_point_prediction(prediction)
    scaled_detections = _scale_tensor_native_detections(
        detections=detections,
        scale_x=scale_x,
        scale_y=scale_y,
        target_size_wh=target_size_wh,
        update_scaling_metadata=update_scaling_metadata,
    )
    if key_points is None:
        return scaled_detections
    scaled_xy = key_points.xy.to(torch.float32).clone()
    scaled_xy[..., 0] *= scale_x
    scaled_xy[..., 1] *= scale_y
    scaled_key_points = KeyPoints(
        xy=scaled_xy.round(),
        class_id=key_points.class_id,
        confidence=key_points.confidence,
        image_metadata=_scale_image_metadata(
            image_metadata=key_points.image_metadata,
            scale_x=scale_x,
            scale_y=scale_y,
            target_size_wh=target_size_wh,
        ),
        key_points_metadata=key_points.key_points_metadata,
    )
    return scaled_key_points, scaled_detections


def _resolve_scale_xy(
    scale: Union[float, Tuple[float, float]],
) -> Tuple[float, float]:
    if isinstance(scale, (tuple, list)):
        return float(scale[0]), float(scale[1])
    return float(scale), float(scale)


def _validate_scaling_metadata_request(
    scale_x: float,
    scale_y: float,
    update_scaling_metadata: bool,
) -> None:
    scales_are_isotropic = abs(scale_x - scale_y) < 1e-9
    if update_scaling_metadata and not scales_are_isotropic:
        raise ValueError(
            "Anisotropic scaling cannot be represented by scalar workflow "
            "coordinate metadata. Set update_scaling_metadata=False for a "
            "terminal result that will not undergo root-coordinate recovery."
        )


def _scale_tensor_native_detections(
    detections: TensorNativeDetections,
    scale_x: float,
    scale_y: float,
    target_size_wh: Optional[Tuple[int, int]],
    update_scaling_metadata: bool,
) -> TensorNativeDetections:
    if len(detections) == 0:
        return detections
    scaled_xyxy = detections.xyxy.to(torch.float64).clone()
    scaled_xyxy[:, [0, 2]] *= scale_x
    scaled_xyxy[:, [1, 3]] *= scale_y
    scaled_xyxy = scaled_xyxy.round()
    scaled_image_metadata = _scale_image_metadata(
        image_metadata=detections.image_metadata,
        scale_x=scale_x,
        scale_y=scale_y,
        target_size_wh=target_size_wh,
    )
    scaled_bboxes_metadata = _scale_bboxes_metadata(
        bboxes_metadata=detections.bboxes_metadata,
        detections_number=len(detections),
        scale_x=scale_x,
        scale_y=scale_y,
        update_scaling_metadata=update_scaling_metadata,
    )
    if isinstance(detections, InstanceDetections):
        scaled_mask = _scale_instance_masks(
            detections=detections,
            scale_x=scale_x,
            scale_y=scale_y,
            target_size_wh=target_size_wh,
        )
        return InstanceDetections(
            xyxy=scaled_xyxy,
            class_id=detections.class_id,
            confidence=detections.confidence,
            mask=scaled_mask,
            image_metadata=scaled_image_metadata,
            bboxes_metadata=scaled_bboxes_metadata,
        )
    return Detections(
        xyxy=scaled_xyxy,
        class_id=detections.class_id,
        confidence=detections.confidence,
        image_metadata=scaled_image_metadata,
        bboxes_metadata=scaled_bboxes_metadata,
    )


def _scale_image_metadata(
    image_metadata: Optional[dict],
    scale_x: float,
    scale_y: float,
    target_size_wh: Optional[Tuple[int, int]],
) -> Optional[dict]:
    if image_metadata is None:
        return None
    scaled = dict(image_metadata)
    image_dimensions = scaled.get(IMAGE_DIMENSIONS_KEY)
    if target_size_wh is not None:
        target_w, target_h = int(target_size_wh[0]), int(target_size_wh[1])
        scaled[IMAGE_DIMENSIONS_KEY] = np.array([float(target_h), float(target_w)])
    elif image_dimensions is not None:
        # native image_metadata carries `[height, width]`
        scaled_dimensions = np.asarray(image_dimensions).astype(float).copy()
        scaled_dimensions[0] *= scale_y
        scaled_dimensions[1] *= scale_x
        scaled[IMAGE_DIMENSIONS_KEY] = scaled_dimensions.round()
    return scaled


def _scale_bboxes_metadata(
    bboxes_metadata: Optional[List[dict]],
    detections_number: int,
    scale_x: float,
    scale_y: float,
    update_scaling_metadata: bool,
) -> List[dict]:
    if bboxes_metadata is None:
        bboxes_metadata = [{} for _ in range(detections_number)]
    scaled_bboxes_metadata = []
    for data in bboxes_metadata:
        scaled_data = dict(data)
        if KEYPOINTS_XY_KEY_IN_SV_DETECTIONS in scaled_data:
            keypoints = np.asarray(
                scaled_data[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS]
            ).astype(np.float32)
            if len(keypoints) > 0:
                scaled_keypoints = keypoints.copy()
                scaled_keypoints[..., 0] *= scale_x
                scaled_keypoints[..., 1] *= scale_y
                scaled_data[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS] = (
                    scaled_keypoints.round()
                )
        if POLYGON_KEY_IN_SV_DETECTIONS in scaled_data:
            scaled_polygon = np.asarray(
                scaled_data[POLYGON_KEY_IN_SV_DETECTIONS], dtype=np.float64
            ).copy()
            scaled_polygon[..., 0] *= scale_x
            scaled_polygon[..., 1] *= scale_y
            scaled_data[POLYGON_KEY_IN_SV_DETECTIONS] = scaled_polygon.round().astype(
                np.int32
            )
        if update_scaling_metadata:
            if SCALING_RELATIVE_TO_PARENT_KEY in scaled_data:
                scaled_data[SCALING_RELATIVE_TO_PARENT_KEY] = (
                    scaled_data[SCALING_RELATIVE_TO_PARENT_KEY] * scale_x
                )
            else:
                scaled_data[SCALING_RELATIVE_TO_PARENT_KEY] = scale_x
            if SCALING_RELATIVE_TO_ROOT_PARENT_KEY in scaled_data:
                scaled_data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = (
                    scaled_data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] * scale_x
                )
            else:
                scaled_data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = scale_x
        scaled_bboxes_metadata.append(scaled_data)
    return scaled_bboxes_metadata


def _scale_instance_masks(
    detections: InstanceDetections,
    scale_x: float,
    scale_y: float,
    target_size_wh: Optional[Tuple[int, int]],
) -> Union[torch.Tensor, InstancesRLEMasks]:
    # RLE-carried masks are intentionally passed through untouched, matching the
    # numpy sibling's treatment of RLE-only predictions (`mask=None` with the
    # `rle_mask` data key): no stock workflow routes them through a resize, and
    # decoding full-resolution RLE just to resize it is expensive. Their RLE
    # stays sized to the source canvas after scaling - callers needing scaled
    # RLE must densify first.
    if isinstance(detections.mask, InstancesRLEMasks):
        return detections.mask
    detections_number = len(detections)
    sample_mask = instance_mask_to_numpy(detections, 0)
    original_h, original_w = sample_mask.shape[:2]
    if target_size_wh is not None:
        scaled_w, scaled_h = int(target_size_wh[0]), int(target_size_wh[1])
    else:
        scaled_w = int(round(original_w * scale_x))
        scaled_h = int(round(original_h * scale_y))
    scaled_w = max(1, scaled_w)
    scaled_h = max(1, scaled_h)
    if (scaled_w, scaled_h) == (original_w, original_h):
        return detections.mask
    # Resize dense masks directly onto the destination canvas. Polygon ->
    # scale -> raster round-trips fragment edge-touching masks; combined with
    # mask_to_polygon that used to take contours[0], Dataset Upload persisted
    # speckles instead of the real instance.
    scaled_masks = []
    for index in range(detections_number):
        detection_mask = instance_mask_to_numpy(detections, index).astype(np.uint8)
        scaled_masks.append(
            cv2.resize(
                detection_mask,
                (scaled_w, scaled_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        )
    return torch.from_numpy(np.array(scaled_masks)).to(torch.bool)
