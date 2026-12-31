"""SAM2 Video Tracker workflow block.

Wraps ``inference_models``'s ``SAM2Video`` (the HuggingFace streaming
tracker) so it can be driven from a workflow powered by
``InferencePipeline``.  The pipeline delivers one frame at a time with
``WorkflowImageData.video_metadata``; this block keeps one state_dict
per ``video_identifier`` and either re-prompts or propagates existing
tracks on each frame.

Prompt modes (see ``prompt_mode``):

``first_frame``
    Consume ``boxes`` once per session, then track silently.
``every_n_frames``
    Re-seed every ``prompt_interval`` frames (counted from the last
    prompt).
``every_frame``
    Re-seed on every frame — effectively turns the block into a
    per-frame detector→mask adapter with SAM-stable tracker ids.

``boxes`` is ignored on frames where we only propagate.
"""

from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_batch_of_sv_detections,
    attach_prediction_type_info_to_sv_detections_batch,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_ACTUAL_RESTRICTION,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    VideoMaskFormat,
    VideoMaskFormatField,
    VideoMaskManifest,
    VideoSessionBookkeeping,
    build_obj_id_metadata_from_boxes,
    decide_prompt_vs_track,
    extract_box_prompts,
    masks_to_sv_detections,
    prepare_rle_output,
)
from roboflow_workflows.core_steps.models.workload_presets import (
    REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
    REQUIRES_GPU_FOR_LOCAL_EXECUTION,
    STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
)
from roboflow_workflows.execution_engine.entities.base import Batch, WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    IMAGE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    INTEGER_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ROBOFLOW_MODEL_ID_KIND,
    STRING_KIND,
    ImageInputField,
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
    ModelExecutionLocation,
    ModelRequiredAction,
    Runtime,
    Severity,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider
from roboflow_workflows.prototypes.observer import (
    NULL_EXECUTION_OBSERVER,
    ExecutionObserver,
)
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)
from roboflow_workflows.utils.image_encoding import convert_gray_image_to_bgr

PromptMode = Literal["first_frame", "every_n_frames", "every_frame"]

SHORT_DESCRIPTION = (
    "Segment and track objects across video frames with SAM2's streaming "
    "camera predictor."
)

LONG_DESCRIPTION = """
Run Segment Anything 2 on a live video stream frame by frame, keeping
per-video temporal memory so object identities are preserved across
frames.

Feed box detections from an upstream detector (e.g. a YOLO block) as
prompts.  The block multiplexes a single SAM2 camera predictor across
many video streams by keying state on `video_metadata.video_identifier`;
depending on `prompt_mode`, it either re-seeds the prompts periodically
or simply propagates existing tracks.

Intended for use with `InferencePipeline`, which delivers one frame at
a time and tags each frame with video metadata.
"""


class BlockManifest(VideoMaskManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "SAM2 Video Tracker",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "SAM2",
                "segment anything",
                "video",
                "tracking",
                "META",
            ],
            "ui_manifest": {
                "section": "video",
                "icon": "fa-brands fa-meta",
                "blockPriority": 9.4,
                "needsGPU": True,
                "inference": True,
                "trackers": True,
            },
        },
        protected_namespaces=(),
    )

    type: Literal["roboflow_core/segment_anything_2_video@v1"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    boxes: Optional[
        Selector(
            kind=[
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ]
        )
    ] = Field(
        description=(
            "Bounding boxes to use as SAM2 prompts.  Only read on frames "
            "where the block re-prompts (see `prompt_mode`)."
        ),
        examples=["$steps.object_detection_model.predictions"],
        default=None,
        json_schema_extra={"always_visible": True},
    )
    model_id: Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND]), str] = Field(
        default="sam2video/small",
        description=(
            "Streaming video tracker model id resolved by `inference_models`.  "
            "The `sam2video` family ships four Hiera backbone sizes; "
            "`small` is the default trade-off between speed and quality.  "
            "`sam3trackervideo` is SAM3's visually prompted tracker — the "
            "same prompt contract with a larger backbone, markedly better "
            "at identity retention on long videos and crowded scenes, at "
            "higher compute cost."
        ),
        examples=[
            "sam2video/tiny",
            "sam2video/small",
            "sam2video/base-plus",
            "sam2video/large",
            "sam3trackervideo",
        ],
    )
    prompt_mode: Literal["first_frame", "every_n_frames", "every_frame"] = Field(
        default="first_frame",
        description=(
            "When to consume `boxes` as SAM2 prompts.  `first_frame` "
            "prompts once per session and then tracks; `every_n_frames` "
            "re-seeds every `prompt_interval` frames; `every_frame` "
            "re-seeds every frame.  On frames where re-seeding does not "
            "happen, `boxes` is ignored and the block simply propagates."
        ),
    )
    prompt_interval: Union[int, Selector(kind=[INTEGER_KIND])] = Field(
        default=30,
        description="For `prompt_mode=every_n_frames`: re-prompt every N frames.",
        examples=[30],
    )
    threshold: Union[
        Selector(kind=[FLOAT_KIND]),
        float,
    ] = Field(
        default=0.0,
        description="Minimum confidence for emitted masks.",
        examples=[0.0],
    )
    output_format: VideoMaskFormat = VideoMaskFormatField

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images", "boxes"]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the block's coarse execution restrictions.

        Returns:
            Restrictions that apply on this host, each with a stable ``code``.
        """
        return [
            STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
            RuntimeRestriction(
                code="requires_gpu_for_local_execution",
                severity=Severity.HARD,
                note="Requires a GPU; the streaming SAM2 video model needs CUDA.",
                applies_to_runtimes=[Runtime.SELF_HOSTED_CPU],
                applies_to_step_execution_modes=[StepExecutionMode.LOCAL],
            ),
            STILL_IMAGE_INPUT_SOFT_RESTRICTION,
            REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
        ]

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        return [
            "sam2video/small",
            "sam2video/tiny",
            "sam2video/base-plus",
            "sam2video/large",
            "sam3trackervideo",
        ]

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        """Declare the streaming tracker model of the block's local run path.

        The block supports LOCAL step execution only (its run path rejects any
        other mode) and owns its model loading: it calls
        `AutoModel.from_pretrained()` itself, sharing the model provider's
        artifact cache, rather than the generic `add_model()` registration.
        The declared dependency describes that supported execution path, so it
        is LOCAL and kept away from the generic preloader. The configured id is
        returned verbatim, selector included.

        Returns:
            The configured SAM2 video model.
        """
        return [
            roboflow_platform_model(
                self.model_id,
                required_action=ModelRequiredAction.EXECUTION,
                execution_location=ModelExecutionLocation.LOCAL,
                preloadable=False,
            )
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [
            WorkOperation.MODEL_INFERENCE,
            WorkOperation.TRACKING,
        ]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Declare the REMOTE, GPU, cross-frame state-loss and still-image caveats.

        Args:
            ignore_environment_restrictions: If True, return every declaration
                with its condition intact (the portable view). If False,
                evaluate configuration predicates against this host and drop
                entries that definitively do not apply here.

        Returns:
            The step's restrictions. In the host view the discovery is
            incomplete when a configuration predicate cannot be evaluated.
        """
        return actual_restrictions_of(
            declared=[
                STATEFUL_VIDEO_ACTUAL_RESTRICTION,
                REQUIRES_GPU_FOR_LOCAL_EXECUTION,
                STILL_IMAGE_INPUT_SOFT_RESTRICTION,
                REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
            ],
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )


class SegmentAnything2VideoBlockV1(WorkflowBlock):
    """Stateful SAM2 streaming video tracking block."""

    _REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE = (
        "SAM2 Video Tracker only supports LOCAL workflow step "
        "execution.  Remote execution would ship each frame to a "
        "separate process and break the per-video SAM2 session "
        "that holds the temporal memory.  Set "
        "WORKFLOWS_STEP_EXECUTION_MODE=local (or run on a "
        "dedicated deployment) to use this block."
    )

    def __init__(
        self,
        model_manager: ModelsProvider,
        api_key: Optional[str],
        step_execution_mode: StepExecutionMode,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
        execution_observer: Optional[ExecutionObserver] = None,
    ):
        self._model_manager = model_manager
        self._api_key = api_key
        self._step_execution_mode = step_execution_mode
        self._model = None  # lazily loaded
        self._current_model_id: Optional[str] = None
        self._sessions: Dict[str, VideoSessionBookkeeping] = {}
        self._platform_client = platform_client
        self._execution_observer = (
            execution_observer
            if execution_observer is not None
            else NULL_EXECUTION_OBSERVER
        )

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return [
            "model_manager",
            "api_key",
            "step_execution_mode",
            "platform_client",
            "execution_observer",
        ]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def _get_model(self, model_id: str):
        if self._model is None or self._current_model_id != model_id:
            from inference_models import AutoModel

            extra_weights_provider_headers = (
                self._platform_client.build_weights_provider_headers()
            )
            self._model = AutoModel.from_pretrained(
                model_id_or_path=model_id,
                api_key=self._api_key,
                weights_provider_extra_headers=extra_weights_provider_headers,
                content_addressed_artifact_cache=(
                    self._model_manager.content_addressed_artifact_cache
                ),
            )
            self._current_model_id = model_id
            # Switching model invalidates every session we held.
            self._sessions.clear()
        return self._model

    def run(
        self,
        images: Batch[WorkflowImageData],
        boxes: Optional[Batch[sv.Detections]],
        model_id: str,
        prompt_mode: PromptMode,
        prompt_interval: int,
        threshold: float,
        output_format: VideoMaskFormat = "polygons",
    ) -> BlockResult:
        """Track objects across input frames and format the output masks.

        Args:
            images: Video frames with identifiers and frame numbers.
            boxes: Bounding box prompts aligned with the frames.
            model_id: Model identifier for the SAM2 tracker.
            prompt_mode: When to seed or refresh the visual tracks.
            prompt_interval: Number of frames between periodic prompts.
            threshold: Minimum prompt confidence.
            output_format: Polygon points or full COCO RLE masks in serialized results.

        Returns:
            Instance predictions aligned with the input frames.

        Raises:
            NotImplementedError: If remote step execution is requested.
        """
        # The remote-mode rejection stays *inside* the observed call: today it
        # is raised under the usage decorator, so it is reported as an errored
        # model row, and hoisting it here would silently stop reporting it.
        results = self._execution_observer.observe_model_run(
            block=self,
            model_id=model_id,
            images=images,
            run=partial(
                self._tracked_run,
                images=images,
                boxes=boxes,
                model_id=model_id,
                prompt_mode=prompt_mode,
                prompt_interval=prompt_interval,
                threshold=threshold,
            ),
        )

        if output_format == "rle":
            for result in results:
                prepare_rle_output(result["predictions"])
        return results

    def _tracked_run(
        self,
        images: Batch[WorkflowImageData],
        boxes: Optional[Batch[sv.Detections]],
        model_id: str,
        prompt_mode: PromptMode,
        prompt_interval: int,
        threshold: float,
    ) -> BlockResult:
        if self._step_execution_mode is not StepExecutionMode.LOCAL:
            raise NotImplementedError(self._REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE)
        model = self._get_model(model_id=model_id)
        if boxes is None:
            boxes = [None] * len(images)

        batch_detections: List[sv.Detections] = []
        for single_image, boxes_for_image in zip(images, boxes):
            metadata = single_image.video_metadata
            video_id = metadata.video_identifier
            frame_number = metadata.frame_number or 0

            session = self._sessions.setdefault(video_id, VideoSessionBookkeeping())
            has_box_prompts = boxes_for_image is not None and len(boxes_for_image) > 0
            should_reset, should_prompt = decide_prompt_vs_track(
                session=session,
                frame_number=frame_number,
                prompt_mode=prompt_mode,
                prompt_interval=prompt_interval,
                has_prompts=has_box_prompts,
            )
            if should_reset:
                session.state_dict = None
                session.obj_id_metadata = {}
                session.frames_since_prompt = 0

            frame_np = convert_gray_image_to_bgr(single_image.numpy_image)

            if should_prompt:
                boxes_xyxy, per_box_meta = extract_box_prompts(boxes_for_image)
                masks, obj_ids, new_state = model.prompt(
                    image=frame_np,
                    bboxes=boxes_xyxy,
                    state_dict=session.state_dict,
                    # clear old points is implied by our own reset gating
                    clear_old_prompts=True,
                )
                session.obj_id_metadata = build_obj_id_metadata_from_boxes(
                    obj_ids=obj_ids, box_metas=per_box_meta
                )
                session.state_dict = new_state
                session.frames_since_prompt = 0
            elif session.state_dict is not None:
                masks, obj_ids, new_state = model.track(
                    image=frame_np, state_dict=session.state_dict
                )
                session.state_dict = new_state
                session.frames_since_prompt += 1
            else:
                import numpy as np

                masks = np.zeros((0, frame_np.shape[0], frame_np.shape[1]), dtype=bool)
                obj_ids = np.zeros((0,), dtype=np.int64)

            session.last_frame_number = frame_number

            batch_detections.append(
                masks_to_sv_detections(
                    masks=masks,
                    obj_ids=obj_ids,
                    image=single_image,
                    obj_id_metadata=session.obj_id_metadata,
                    threshold=threshold,
                )
            )

        batch_detections = attach_prediction_type_info_to_sv_detections_batch(
            predictions=batch_detections,
            prediction_type="instance-segmentation",
        )
        batch_detections = attach_parents_coordinates_to_batch_of_sv_detections(
            images=images,
            predictions=batch_detections,
        )
        return [{"predictions": pred} for pred in batch_detections]
