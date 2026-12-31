"""Tensor-native sibling of ``roboflow_core/sam3_video@v1``.

The block supports SAM3 concept tracking and visual tracking from points,
boxes or a mask. It keeps the same manifest and session behavior as the NumPy
sibling. Only image and prediction representations differ:

- INPUT frame: when the workflow image is tensor-materialised the block
  forwards ``WorkflowImageData.tensor_image`` (CHW RGB) directly —
  ``SAM3Video``'s ``_ensure_numpy_image`` permutes CHW->HWC WITHOUT
  reinterpreting channel order, so the HF processor receives HWC RGB.
  Non-materialised inputs are converted from BGR to RGB on the host, matching
  the NumPy sibling.
- OUTPUT: native ``inference_models.InstanceDetections`` instead of
  ``sv.Detections``. Masks are carried as compact ``InstancesRLEMasks`` by
  default; the carrier is an execution-level choice driven by the
  ``WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION`` env variable ("rle"/"dense",
  same convention as the SAM2 video sibling; GCP_SERVERLESS forces "rle") —
  NOT a manifest field, so the manifest stays identical to the numpy
  sibling. This sibling does not decorate ``run()`` / ``_tracked_run()``
  with ``@usage_collector("model")``, so flag-on deployments emit no
  model-category usage row for SAM3 video. Per-box
  ``bboxes_metadata`` carries ``detection_id`` / ``class`` / ``tracker_id``;
  ``image_metadata`` is built via ``build_native_image_metadata`` with the
  full prompt-position ``class_id -> name`` map (``class_id`` is the
  prompt's index in ``class_names``, exactly like the NumPy sibling), which
  replaces ``attach_prediction_type_info_to_sv_detections_batch`` and
  ``attach_parents_coordinates_to_batch_of_sv_detections``.
- In visual mode, objects whose ID maps to no registered prompt use the point-
  prompt fallback: ``class_id=-1`` and class name ``"foreground"``.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import torch
from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.tensor_native import (
    build_native_image_metadata,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_ACTUAL_RESTRICTION,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3_video.visual_seed import (
    BoxInput,
    MaskInput,
    _prepare_visual_frame,
    _seed_input_errors,
    _single_object_prompt,
    _validate_single_object_seed,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    SAM3_CONCEPT_VIDEO_MODEL_ID,
    SAM3_VISUAL_VIDEO_MODEL_ID,
    VideoMaskFormat,
    VideoMaskFormatField,
    VideoSessionBookkeeping,
    build_obj_id_metadata_from_visual_prompts,
    normalise_class_names,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video_tensor import (
    VIDEO_PREDICTION_TYPES,
    TensorVideoMaskManifest,
    extract_box_prompts_tensor,
    masks_to_instance_detections,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.visual_prompt import (
    SYNTHETIC_POINT_PROMPT_CLASS_ID,
    SYNTHETIC_POINT_PROMPT_CLASS_NAME,
    normalise_labeled_points,
)
from roboflow_workflows.core_steps.models.workload_presets import (
    REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
    REQUIRES_GPU_FOR_LOCAL_EXECUTION,
    STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
)
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.environment import (
    GCP_SERVERLESS,
    WORKFLOWS_IMAGE_TENSOR_DEVICE,
    WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION,
)
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAME_KEY,
    DETECTION_ID_KEY,
    TRACKER_ID_KEY,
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
    LABELED_POINTS_KIND,
    LIST_OF_VALUES_KIND,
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
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import torch_mask_to_coco_rle

PromptMode = Literal["first_frame", "every_n_frames", "every_frame"]
TrackingMode = Literal["concept", "visual"]


def _frame_for_model(single_image: WorkflowImageData):
    """Return a CHW RGB tensor or an HWC RGB NumPy frame."""
    if single_image.is_tensor_materialised():
        frame = single_image.tensor_image
        if frame.dim() != 3:
            raise ValueError(
                "SAM3 video tracker expects a CHW (3-D) RGB frame tensor; got "
                f"a tensor with {frame.dim()} dimensions."
            )
        return ensure_color_image(single_image).tensor_image

    color_image = ensure_color_image(single_image)

    return np.ascontiguousarray(color_image.numpy_image[:, :, ::-1])


def _resolve_mask_representation(output_format: VideoMaskFormat) -> str:
    """Use compact masks for RLE output and serverless execution."""
    if output_format == "rle" or GCP_SERVERLESS:
        return "rle"
    return WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION


SHORT_DESCRIPTION = "Track concepts or visually prompted objects across video frames."

LONG_DESCRIPTION = """
Run Segment Anything 3 on a live video stream frame by frame, keeping
per-video temporal memory so object identities are preserved across
frames.

Use `concept` mode to track text concepts. SAM3 detects matching objects
on every frame and assigns tracker IDs to objects that enter the scene.

Use `visual` mode to track objects from points, boxes or a COCO RLE mask.
A single `box` and any `points` seed the same object. A `mask` seeds one
object on its own. Each detection in `boxes` seeds a separate object. The block reads
the visual prompts according to `prompt_mode`, then keeps temporal state
between prompts. Each re-prompt starts a new session and restarts tracker IDs.

The block multiplexes a single SAM3 streaming model across many video
streams by keying state on `video_metadata.video_identifier`. The block
uses `sam3video` for concept mode and `sam3trackervideo` for visual mode.

Intended for use with `InferencePipeline`, which delivers one frame at
a time and tags each frame with video metadata.
"""


@dataclass
class _ConceptSessionBookkeeping:
    """Per-video session state for the concept tracker.

    ``prompt_signature`` records the exact concept set the live session
    was seeded with, so a change in ``class_names`` (e.g. driven by a
    workflow parameter) re-seeds instead of silently tracking stale
    concepts.
    """

    state_dict: Optional[dict] = None
    last_frame_number: int = -1
    prompt_signature: Tuple[str, ...] = field(default_factory=tuple)


class BlockManifest(TensorVideoMaskManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "SAM3 Video Tracker",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "SAM3",
                "segment anything 3",
                "video",
                "tracking",
                "open vocabulary",
                "visual tracking",
                "point prompt",
                "box prompt",
                "PVS",
                "META",
            ],
            "ui_manifest": {
                "section": "video",
                "icon": "fa-brands fa-meta",
                "blockPriority": 9.39,
                "needsGPU": True,
                "inference": True,
                "trackers": True,
            },
        },
        protected_namespaces=(),
    )

    type: Literal["roboflow_core/sam3_video@v1"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    tracking_mode: TrackingMode = Field(
        default="concept",
        title="Tracking Mode",
        description="Use `concept` for text prompts. Use `visual` for point, box or mask prompts.",
        json_schema_extra={"always_visible": True},
    )
    class_names: Optional[
        Union[List[str], str, Selector(kind=[LIST_OF_VALUES_KIND, STRING_KIND])]
    ] = Field(
        default=None,
        description=(
            "Concepts to segment and track, as a list of phrases (or a "
            "single comma-separated string).  Each emitted mask carries "
            "the concept it matched as its class name."
        ),
        examples=[["person", "forklift"]],
        json_schema_extra={
            "always_visible": True,
            "relevant_for": {
                "tracking_mode": {"values": ["concept"], "required": True}
            },
        },
    )
    points: Optional[Union[List[Any], Selector(kind=[LABELED_POINTS_KIND])]] = Field(
        default=None,
        title="Point Prompts",
        description=(
            "Labeled points for one object. Positive points include regions. "
            "Negative points exclude regions."
        ),
        examples=[
            [{"x": 320, "y": 240, "positive": True}],
            "$inputs.points",
        ],
        json_schema_extra={
            "always_visible": True,
            "relevant_for": {"tracking_mode": {"values": ["visual"], "required": True}},
        },
    )
    box: BoxInput = None
    mask: MaskInput = None
    boxes: Optional[
        Selector(
            kind=[
                TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
            ]
        )
    ] = Field(
        default=None,
        description=(
            "Bounding boxes for visual tracking. The block tracks one object "
            "for each box."
        ),
        examples=["$steps.object_detection_model.predictions"],
        json_schema_extra={
            "always_visible": True,
            "relevant_for": {"tracking_mode": {"values": ["visual"], "required": True}},
        },
    )
    model_id: Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND]), str] = Field(
        default=SAM3_CONCEPT_VIDEO_MODEL_ID,
        title="Model Id",
        description="Streaming SAM3 model ID for concept tracking.",
        examples=[SAM3_CONCEPT_VIDEO_MODEL_ID],
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["concept"]}}},
    )
    visual_model_id: Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND]), str] = Field(
        default=SAM3_VISUAL_VIDEO_MODEL_ID,
        title="Model Id",
        description="Streaming SAM3 model ID for visual tracking.",
        examples=[SAM3_VISUAL_VIDEO_MODEL_ID],
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["visual"]}}},
    )
    prompt_mode: PromptMode = Field(
        default="first_frame",
        description=(
            "When visual mode reads its prompts. `first_frame` reads prompts "
            "once. `every_n_frames` reads them at the selected interval. "
            "`every_frame` reads them on each frame. Each re-prompt starts a "
            "new session and restarts tracker IDs. Literal points reuse the same "
            "pixel coordinates."
        ),
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["visual"]}}},
    )
    prompt_interval: Union[int, Selector(kind=[INTEGER_KIND])] = Field(
        default=30,
        description=(
            "The visual prompt interval for `every_n_frames` mode. A scheduled "
            "re-prompt starts a new session."
        ),
        examples=[30],
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["visual"]}}},
    )
    threshold: Union[
        Selector(kind=[FLOAT_KIND]),
        float,
    ] = Field(
        default=0.5,
        description=(
            "Minimum confidence for emitted masks. Concept mode uses the "
            "SAM3 detection score. Visual mode uses prompt confidence."
        ),
        examples=[0.5],
    )
    output_format: VideoMaskFormat = VideoMaskFormatField

    @model_validator(mode="after")
    def _validate_tracking_mode(self) -> "BlockManifest":
        _validate_single_object_seed(
            tracking_mode=self.tracking_mode,
            prompt_mode=self.prompt_mode,
            box=self.box,
            mask=self.mask,
            boxes=self.boxes,
            points=self.points,
        )
        if self.tracking_mode == "concept" and self.class_names is None:
            raise ValueError("Concept mode requires `class_names`.")
        if (
            self.tracking_mode == "visual"
            and self.points is None
            and self.boxes is None
            and self.box is None
            and self.mask is None
        ):
            raise ValueError(
                "Visual mode requires `points`, `boxes`, `box`, or `mask`."
            )
        if isinstance(self.points, list):
            normalise_labeled_points(self.points)
        return self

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
                note="Requires a GPU; the streaming SAM3 video model needs CUDA.",
                applies_to_runtimes=[Runtime.SELF_HOSTED_CPU],
                applies_to_step_execution_modes=[StepExecutionMode.LOCAL],
            ),
            STILL_IMAGE_INPUT_SOFT_RESTRICTION,
            REMOTE_STEP_EXECUTION_NOT_SUPPORTED,
        ]

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        return [SAM3_CONCEPT_VIDEO_MODEL_ID, SAM3_VISUAL_VIDEO_MODEL_ID]

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        """Declare the streaming SAM3 model of the block's local run path.

        The block supports LOCAL step execution only (its run path rejects any
        other mode) and owns its model loading: it calls
        `AutoModel.from_pretrained()` itself, sharing the model provider's
        artifact cache, rather than the generic `add_model()` registration.
        The declared dependency describes that supported execution path, so it
        is LOCAL and kept away from the generic preloader. Only the
        model the literal `tracking_mode` selects is declared: `model_id` for
        `concept`, `visual_model_id` for `visual`. The id is returned verbatim,
        selector included.

        Returns:
            The SAM3 video model selected by `tracking_mode`.
        """
        selected_model_id = (
            self.visual_model_id if self.tracking_mode == "visual" else self.model_id
        )
        return [
            roboflow_platform_model(
                selected_model_id,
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


class SegmentAnything3VideoBlockV1(WorkflowBlock):
    """Stateful SAM3 concept and visual tracking block."""

    _REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE = (
        "SAM3 Video Tracker only supports LOCAL workflow step "
        "execution.  Remote execution would ship each frame to a "
        "separate process and break the per-video SAM3 session "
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
        self._concept_sessions: Dict[str, _ConceptSessionBookkeeping] = {}
        self._visual_sessions: Dict[str, VideoSessionBookkeeping] = {}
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
            # Switching model invalidates every session we held.
            self._concept_sessions.clear()
            self._visual_sessions.clear()
        return self._model

    # No @usage_collector("model") here: the numpy sibling attributes usage
    # via decorated _tracked_run(); this tensor-native path is left without
    # a model-category usage row.
    def run(
        self,
        images: Batch[WorkflowImageData],
        class_names: Optional[Union[List[str], str]],
        model_id: str,
        threshold: float,
        tracking_mode: TrackingMode = "concept",
        visual_model_id: str = SAM3_VISUAL_VIDEO_MODEL_ID,
        points: Optional[List[Any]] = None,
        boxes: Optional[Batch] = None,
        prompt_mode: PromptMode = "first_frame",
        prompt_interval: int = 30,
        box: Optional[List[float]] = None,
        mask: Optional[dict] = None,
        output_format: VideoMaskFormat = "polygons",
    ) -> BlockResult:
        """Track objects across input frames and format the output masks.

        Args:
            images: Video frames with identifiers and frame numbers.
            boxes: Bounding box prompts aligned with the frames.
            model_id: Model identifier for concept tracking.
            prompt_mode: When to seed or refresh the visual tracks.
            prompt_interval: Number of frames between periodic prompts.
            threshold: Minimum prompt confidence in visual mode or detection score in concept mode.
            class_names: Text prompts for concept tracking.
            tracking_mode: Choose concept or visual tracking.
            visual_model_id: Visual tracker model identifier.
            points: Labeled points for one visual track.
            box: Single XYXY pixel box to seed tracking on the first frame.
            mask: Single COCO RLE mask to seed tracking on the first frame.
            output_format: Polygon points or full COCO RLE masks in serialized results.

        Returns:
            Instance predictions aligned with the input frames.

        Raises:
            NotImplementedError: If remote step execution is requested.
            RuntimeInputError: If the box or mask is invalid for the input frame.
        """
        if self._step_execution_mode is not StepExecutionMode.LOCAL:
            raise NotImplementedError(self._REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE)

        with _seed_input_errors():
            _validate_single_object_seed(
                tracking_mode=tracking_mode,
                prompt_mode=prompt_mode,
                box=box,
                mask=mask,
                boxes=boxes,
                points=points,
            )
        if tracking_mode == "visual":
            return self._run_visual(
                model_id=visual_model_id,
                images=images,
                points=points,
                boxes=boxes,
                box=box,
                mask=mask,
                prompt_mode=prompt_mode,
                prompt_interval=prompt_interval,
                threshold=threshold,
                output_format=output_format,
            )
        return self._run_concept(
            model=self._get_model(model_id=model_id),
            images=images,
            class_names=class_names,
            threshold=threshold,
            output_format=output_format,
        )

    def _run_concept(
        self,
        model,
        images: Batch[WorkflowImageData],
        class_names: Optional[Union[List[str], str]],
        threshold: float,
        output_format: VideoMaskFormat,
    ) -> BlockResult:
        class_list = normalise_class_names(class_names)
        prompt_signature = tuple(class_list)

        batch_predictions: List[InstanceDetections] = []
        for single_image in images:
            metadata = single_image.video_metadata
            video_id = metadata.video_identifier
            frame_number = metadata.frame_number or 0

            session = self._concept_sessions.setdefault(
                video_id, _ConceptSessionBookkeeping()
            )
            stream_restarted = (
                session.last_frame_number >= 0
                and frame_number < session.last_frame_number
            )
            if stream_restarted or session.prompt_signature != prompt_signature:
                session.state_dict = None

            frame = _frame_for_model(single_image)

            if not class_list:
                predictions = _empty_instance_detections(
                    image=single_image,
                    class_names=class_list,
                    output_format=output_format,
                )
            else:
                if session.state_dict is None:
                    result = model.prompt(
                        image=frame,
                        text=class_list,
                        clear_old_prompts=True,
                    )
                    session.prompt_signature = prompt_signature
                else:
                    result = model.track(image=frame, state_dict=session.state_dict)
                session.state_dict = result.state_dict
                predictions = _concept_frame_to_instance_detections(
                    masks=result.masks,
                    object_ids=result.object_ids,
                    scores=result.scores,
                    boxes=result.boxes,
                    prompt_to_object_ids=result.prompt_to_object_ids,
                    class_names=class_list,
                    image=single_image,
                    threshold=threshold,
                    output_format=output_format,
                )

            session.last_frame_number = frame_number
            batch_predictions.append(predictions)

        return [{"predictions": predictions} for predictions in batch_predictions]

    def _run_visual(
        self,
        model_id: str,
        images: Batch[WorkflowImageData],
        points: Optional[List[Any]],
        boxes: Optional[Batch],
        box: Optional[List[float]],
        mask: Optional[dict],
        prompt_mode: PromptMode,
        prompt_interval: int,
        threshold: float,
        output_format: VideoMaskFormat,
    ) -> BlockResult:
        mask_representation = _resolve_mask_representation(output_format)
        point_prompts = normalise_labeled_points(points)
        boxes_iter = boxes if boxes is not None else [None] * len(images)
        results: List[dict] = []

        for single_image, boxes_for_image in zip(images, boxes_iter):
            metadata = single_image.video_metadata
            video_id = metadata.video_identifier
            frame_number = metadata.frame_number or 0
            stored_session = (
                self._visual_sessions.get(video_id)
                if self._current_model_id == model_id
                else None
            )
            session, should_prompt = _prepare_visual_frame(
                single_image,
                session=stored_session,
                prompt_mode=prompt_mode,
                prompt_interval=prompt_interval,
                has_prompts=bool(point_prompts)
                or (boxes_for_image is not None and len(boxes_for_image) > 0)
                or box is not None
                or mask is not None,
            )
            if session is not stored_session:
                # A restart that fails below must not leave the previous
                # stream's memory for later frames to track from.
                self._visual_sessions.pop(video_id, None)
            prompt_kwargs = (
                _single_object_prompt(box=box, mask=mask, image=single_image)
                if should_prompt
                else None
            )
            model = self._get_model(model_id=model_id)
            if prompt_kwargs is not None:
                frame = _frame_for_model(single_image)
                boxes_xyxy, per_box_meta = extract_box_prompts_tensor(boxes_for_image)
                masks, obj_ids, new_state = model.prompt(
                    image=frame,
                    bboxes=boxes_xyxy,
                    points=point_prompts,
                    clear_old_prompts=True,
                    **prompt_kwargs,
                )
                session.obj_id_metadata = build_obj_id_metadata_from_visual_prompts(
                    obj_ids=obj_ids,
                    box_metas=per_box_meta,
                    has_point_prompt=bool(point_prompts),
                )
                session.state_dict = new_state
                session.frames_since_prompt = 0
            elif session.state_dict is not None:
                frame = _frame_for_model(single_image)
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
            self._visual_sessions[video_id] = session
            results.append(
                {
                    "predictions": masks_to_instance_detections(
                        masks=masks,
                        obj_ids=obj_ids,
                        image=single_image,
                        obj_id_metadata=session.obj_id_metadata,
                        threshold=threshold,
                        mask_representation=mask_representation,
                        output_format=output_format,
                        fallback_class_id=SYNTHETIC_POINT_PROMPT_CLASS_ID,
                        fallback_class_name=SYNTHETIC_POINT_PROMPT_CLASS_NAME,
                    )
                }
            )
        return results


def _concept_frame_to_instance_detections(
    masks: np.ndarray,
    object_ids: np.ndarray,
    scores: np.ndarray,
    boxes: np.ndarray,
    prompt_to_object_ids: Dict[str, List[int]],
    class_names: List[str],
    image: WorkflowImageData,
    threshold: float,
    output_format: VideoMaskFormat,
) -> InstanceDetections:
    """Tensor-native equivalent of ``concept_frame_to_sv_detections``: assemble one
    ``InstanceDetections`` from one SAM3 concept-tracker frame.

    Class labels and confidences are rebuilt every frame from
    ``prompt_to_object_ids`` / ``scores`` (mid-stream objects get labelled
    correctly); ``class_id`` is the prompt's position in ``class_names``. Masks
    with no positive pixels, or whose score < ``threshold``, are dropped. Kept
    masks are carried as compact ``InstancesRLEMasks``.
    """
    if masks.shape[0] == 0:
        return _empty_instance_detections(
            image=image, class_names=class_names, output_format=output_format
        )

    object_id_to_prompt = {
        int(obj_id): prompt
        for prompt, obj_ids in prompt_to_object_ids.items()
        for obj_id in obj_ids
    }

    xyxy: List[List[float]] = []
    confidences: List[float] = []
    class_ids: List[int] = []
    bboxes_metadata: List[dict] = []
    kept_masks: List[np.ndarray] = []

    for mask, obj_id, score, box in zip(
        masks, object_ids.tolist(), scores.tolist(), boxes.tolist()
    ):
        if score < threshold:
            continue
        if not mask.any():
            continue
        prompt = object_id_to_prompt.get(int(obj_id), "foreground")
        try:
            class_id = class_names.index(prompt)
        except ValueError:
            class_id = 0
        xyxy.append([float(v) for v in box[:4]])
        confidences.append(float(score))
        class_ids.append(class_id)
        bboxes_metadata.append(
            {
                DETECTION_ID_KEY: str(uuid.uuid4()),
                CLASS_NAME_KEY: prompt,
                TRACKER_ID_KEY: int(obj_id),
            }
        )
        kept_masks.append(mask.astype(bool))

    if not kept_masks:
        return _empty_instance_detections(
            image=image, class_names=class_names, output_format=output_format
        )

    height, width = image._read_shape_without_materialization()
    if _resolve_mask_representation(output_format) == "rle":
        rle_dicts = [torch_mask_to_coco_rle(torch.from_numpy(m)) for m in kept_masks]
        mask = InstancesRLEMasks.from_coco_rle_masks(
            image_size=(height, width), masks=rle_dicts
        )
    else:
        mask = torch.from_numpy(np.stack(kept_masks, axis=0)).to(
            WORKFLOWS_IMAGE_TENSOR_DEVICE
        )
    detections = InstanceDetections(
        xyxy=torch.tensor(xyxy, dtype=torch.float32).to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        class_id=torch.tensor(class_ids, dtype=torch.int64).to(
            WORKFLOWS_IMAGE_TENSOR_DEVICE
        ),
        confidence=torch.tensor(confidences, dtype=torch.float32).to(
            WORKFLOWS_IMAGE_TENSOR_DEVICE
        ),
        mask=mask,
    )
    detections.image_metadata = build_native_image_metadata(
        image=image,
        class_names=_prompt_class_names_map(class_names),
        prediction_type=VIDEO_PREDICTION_TYPES[output_format],
    )
    detections.bboxes_metadata = bboxes_metadata
    return detections


def _empty_instance_detections(
    image: WorkflowImageData,
    class_names: List[str],
    output_format: VideoMaskFormat,
) -> InstanceDetections:
    height, width = image._read_shape_without_materialization()
    if _resolve_mask_representation(output_format) == "rle":
        mask = InstancesRLEMasks(image_size=(height, width), masks=[])
    else:
        mask = torch.zeros((0, height, width), dtype=torch.bool).to(
            WORKFLOWS_IMAGE_TENSOR_DEVICE
        )
    detections = InstanceDetections(
        xyxy=torch.zeros((0, 4), dtype=torch.float32).to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        class_id=torch.zeros((0,), dtype=torch.int64).to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        confidence=torch.zeros((0,), dtype=torch.float32).to(
            WORKFLOWS_IMAGE_TENSOR_DEVICE
        ),
        mask=mask,
    )
    detections.image_metadata = build_native_image_metadata(
        image=image,
        class_names=_prompt_class_names_map(class_names),
        prediction_type=VIDEO_PREDICTION_TYPES[output_format],
    )
    detections.bboxes_metadata = None
    return detections


def _prompt_class_names_map(class_names: List[str]) -> Dict[int, str]:
    """``class_id -> name`` over the FULL prompt list (ids are prompt positions,
    stable for a given prompt set). Unmatched-prompt objects fall back to
    ``class_id=0`` with a per-box ``"foreground"`` label, which wins over this map
    at serialization (C1 convention)."""
    return {class_id: class_name for class_id, class_name in enumerate(class_names)}
