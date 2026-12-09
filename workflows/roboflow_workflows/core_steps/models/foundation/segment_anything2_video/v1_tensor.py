"""Tensor-native sibling of `roboflow_core/segment_anything_2_video@v1`.

SAM2 Video Tracker is a STATEFUL, LOCAL-only streaming instance-segmentation
producer. It differs from the SAM2 image block:

- No remote path (per-video session state cannot be shipped per-frame).
- The model is loaded directly via AutoModel (inference_models). Its HF
  Sam2VideoProcessor expects HWC RGB; the model's `_ensure_numpy_image`
  (hf_streaming_video.py) now permutes a CHW tensor to HWC before the host
  transfer, so the block passes `WorkflowImageData.tensor_image` (CHW RGB)
  tensor-natively — which also feeds the processor correct RGB (v1's numpy_image
  was HWC BGR).

The tensor-native surface is the IMAGE (CHW RGB tensor), the INPUT boxes
(tensor-native prediction prompts), and the OUTPUT
(inference_models.InstanceDetections with tracker ids), plus the RLE-by-default
mask carriage (an execution-level choice driven by the
WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION env variable — NOT a manifest field,
so the manifest stays identical to the numpy sibling; GCP_SERVERLESS forces
"rle"). This sibling does not decorate ``run()`` with
``@usage_collector("model")``, so flag-on deployments emit no model-category
usage row for SAM2 video. The layout-agnostic session/state helpers
(VideoSessionBookkeeping, decide_prompt_vs_track, build_obj_id_metadata_from_boxes,
BoxPromptMetadata) are shared with the NumPy sibling. Tensor-native prompt
extraction and prediction assembly live in
``segment_anything_common.streaming_video_tensor``.
"""

from typing import Dict, List, Literal, Optional, Type, Union

import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_ACTUAL_RESTRICTION,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    VideoMaskFormat,
    VideoMaskFormatField,
    VideoSessionBookkeeping,
    build_obj_id_metadata_from_boxes,
    decide_prompt_vs_track,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video_tensor import (
    TensorVideoMaskManifest,
    extract_box_prompts_tensor,
    masks_to_instance_detections,
    prepare_rle_output,
)
from roboflow_workflows.core_steps.models.workload_presets import (
    REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
    REQUIRES_GPU_FOR_LOCAL_EXECUTION,
    STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
)
from roboflow_workflows.environment import (
    GCP_SERVERLESS,
    WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION,
)
from roboflow_workflows.execution_engine.entities.base import Batch, WorkflowImageData
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    IMAGE_KIND,
    INTEGER_KIND,
    ROBOFLOW_MODEL_ID_KIND,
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
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)

PromptMode = Literal["first_frame", "every_n_frames", "every_frame"]


def _resolve_mask_representation() -> str:
    """Execution-level selection of the instance-mask carrier ("rle"/"dense").

    Deliberately NOT a manifest field: the numpy sibling has no such knob and
    manifests must stay identical across the flag swap. Driven by the
    ``WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION`` env variable ("rle" default);
    ``GCP_SERVERLESS`` forces the compact RLE carrier regardless.
    """
    if GCP_SERVERLESS:
        return "rle"
    return WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION


SHORT_DESCRIPTION = (
    "Segment and track objects across video frames with SAM2's streaming "
    "camera predictor."
)
LONG_DESCRIPTION = """
Run Segment Anything 2 on a live video stream frame by frame, keeping
per-video temporal memory so object identities are preserved across
frames.
"""


class BlockManifest(TensorVideoMaskManifest):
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
                TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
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
        description="Streaming SAM2 model id resolved by `inference_models`.",
        examples=[
            "sam2video/tiny",
            "sam2video/small",
            "sam2video/base-plus",
            "sam2video/large",
        ],
    )
    prompt_mode: PromptMode = Field(
        default="first_frame",
        description=(
            "When to consume `boxes` as SAM2 prompts.  `first_frame` prompts "
            "once per session and then tracks; `every_n_frames` re-seeds every "
            "`prompt_interval` frames; `every_frame` re-seeds every frame."
        ),
    )
    prompt_interval: Union[int, Selector(kind=[INTEGER_KIND])] = Field(
        default=30,
        description="For `prompt_mode=every_n_frames`: re-prompt every N frames.",
        examples=[30],
    )
    threshold: Union[Selector(kind=[FLOAT_KIND]), float] = Field(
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
    """Stateful SAM2 streaming video tracking block (tensor-native output)."""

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
    ):
        self._model_manager = model_manager
        self._api_key = api_key
        self._step_execution_mode = step_execution_mode
        self._model = None  # lazily loaded
        self._current_model_id: Optional[str] = None
        self._sessions: Dict[str, VideoSessionBookkeeping] = {}
        self._platform_client = platform_client

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["model_manager", "api_key", "step_execution_mode", "platform_client"]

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
            self._sessions.clear()
        return self._model

    # No @usage_collector("model") here: the numpy sibling decorates run(),
    # but this tensor-native path is left without a model-category usage row.
    def run(
        self,
        images: Batch[WorkflowImageData],
        boxes: Optional[Batch],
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
        if self._step_execution_mode is not StepExecutionMode.LOCAL:
            raise NotImplementedError(self._REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE)
        mask_representation = _resolve_mask_representation()
        model = self._get_model(model_id=model_id)
        boxes_iter = boxes if boxes is not None else [None] * len(images)

        results: List[dict] = []
        for single_image, boxes_for_image in zip(images, boxes_iter):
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

            # CROSS-REPO CONTRACT (intentional divergence from the numpy sibling):
            #   - This block forwards the tensor-native CHW *RGB* frame.
            #   - inference_models hf_streaming_video._ensure_numpy_image is
            #     contracted to permute CHW->HWC WITHOUT reinterpreting channel
            #     order, so the HF Sam2VideoProcessor receives HWC RGB.
            #   - The numpy v1 sibling fed HWC *BGR* (numpy_image); the HF
            #     processor expects RGB, so the tensor path is the correct one.
            # This correctness now hinges on _ensure_numpy_image NOT swapping
            # channels: a regression there silently corrupts every mask. The
            # `frame.dim() == 3` guard below catches a layout regression (a
            # non-CHW frame) early instead of letting a malformed tensor reach
            # the model. Channel-order parity itself is pinned by a focused test
            # in inference_models (see hf_streaming_video tests); it cannot be
            # asserted from a workflow block without materialising the frame.
            # Use the tensor when already materialised, otherwise hand the model an RGB
            # host frame: _ensure_numpy_image permutes CHW->HWC WITHOUT swapping channels
            # and the HF processor expects RGB, so the BGR numpy frame is flipped here
            # (avoids a forced CHW transpose + H2D the model would undo anyway).
            if single_image.is_tensor_materialised():
                frame = single_image.tensor_image
                if frame.dim() != 3:
                    raise ValueError(
                        "SAM2 video tracker expects a CHW (3-D) RGB frame tensor; got "
                        f"a tensor with {frame.dim()} dim(s). The model's "
                        "_ensure_numpy_image permutes CHW->HWC and assumes this layout."
                    )
            else:
                frame = np.ascontiguousarray(single_image.numpy_image[:, :, ::-1])

            if should_prompt:
                boxes_xyxy, per_box_meta = extract_box_prompts_tensor(boxes_for_image)
                masks, obj_ids, new_state = model.prompt(
                    image=frame,
                    bboxes=boxes_xyxy,
                    state_dict=session.state_dict,
                    clear_old_prompts=True,
                    frame_idx=frame_number,
                )
                session.obj_id_metadata = build_obj_id_metadata_from_boxes(
                    obj_ids=obj_ids, box_metas=per_box_meta
                )
                session.state_dict = new_state
                session.frames_since_prompt = 0
            elif session.state_dict is not None:
                masks, obj_ids, new_state = model.track(
                    image=frame, state_dict=session.state_dict
                )
                session.state_dict = new_state
                session.frames_since_prompt += 1
            else:
                height, width = single_image._read_shape_without_materialization()
                masks = np.zeros((0, height, width), dtype=bool)
                obj_ids = np.zeros((0,), dtype=np.int64)

            session.last_frame_number = frame_number

            results.append(
                {
                    "predictions": masks_to_instance_detections(
                        masks=masks,
                        obj_ids=obj_ids,
                        image=single_image,
                        obj_id_metadata=session.obj_id_metadata,
                        threshold=threshold,
                        mask_representation=mask_representation,
                    )
                }
            )

        if output_format == "rle":
            for result in results:
                prepare_rle_output(result["predictions"])
        return results
