"""Opt-in self-hosted Workflows V2 boundary shared by HTTP and active sessions."""

from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import cv2
from fastapi import HTTPException
from roboflow_workflows.http_contract.entities import WorkflowInferenceResponse
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.models.cache import ModelCache
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine import Catalogue, compile_workflow
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    StepExecutionError,
    WorkflowInputError,
)

from inference_models.errors import BaseInferenceModelsError
from inference_server.errors import PayloadTooLargeError, ServerBusyError
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.usage.observer import request_observer
from inference_server.workflows.compatibility import serialize_row
from inference_server.workflows.host import GUARDED_IMAGE_CODEC

# Only stateless, local operations on request data and gateway-backed models.
# Never import caller-provided modules or enable local code/recording via JSON.
_MODELS = {
    "roboflow_object_detection_model@v3",
    "roboflow_instance_segmentation_model@v4",
    "roboflow_classification_model@v3",
    "roboflow_multi_label_classification_model@v3",
    "roboflow_keypoint_detection_model@v3",
}
_ALLOWED = _MODELS | {
    "absolute_static_crop@v1",
    "auto_rotate_on_edges@v1",
    "background_color_visualization@v1",
    "blur_visualization@v1",
    "bounding_box_visualization@v1",
    "bounding_rect@v1",
    "camera_focus@v2",
    "circle_visualization@v1",
    "classification_label_visualization@v1",
    "color_visualization@v1",
    "contours_detection@v1",
    "contrast_enhancement@v1",
    "contrast_equalization@v1",
    "convert_grayscale@v1",
    "corner_visualization@v1",
    "crop_visualization@v1",
    "detection_offset@v1",
    "detection_visualization@v1",
    "detections_classes_replacement@v1",
    "detections_combine@v1",
    "detections_consensus@v1",
    "detections_difference@v1",
    "detections_merge@v1",
    "detections_stitch@v1",
    "detections_transformation@v1",
    "dominant_color@v1",
    "dot_visualization@v1",
    "dynamic_crop@v1",
    "ellipse_visualization@v1",
    "image_blur@v1",
    "image_copy@v1",
    "image_preprocessing@v1",
    "keypoint_visualization@v1",
    "label_visualization@v2",
    "mask_visualization@v1",
    "model_comparison_visualization@v1",
    "morphological_transformation@v2",
    "per_class_confidence_filter@v1",
    "pixel_color_count@v1",
    "pixelate_visualization@v1",
    "polygon_visualization@v2",
    "polygon_zone_visualization@v1",
    "property_definition@v1",
    "reference_path_visualization@v1",
    "relative_statoic_crop@v1",
    "string_template@v1",
    "switch_case@v1",
    "threshold@v1",
    "trackers_bytetrack@v1",
    "triangle_visualization@v1",
}


class _GatewayModel:
    """Bind the native model interface to a whole-action gateway call.

    V2 resolves NMS and mask options at post_process. Carry the batch through
    the earlier phases without holding mutable per-call state. The gateway
    owns preprocessing, inference and postprocessing together on both backends.
    """

    def __init__(self, request, *, provider):
        if request.model_package_id is not None:
            raise HTTPException(
                422, "Explicit model packages require a native model owner."
            )
        self.provider = provider
        self.model_id = request.model_id
        self.class_names = provider.get_class_names(request.model_id)
        task = provider.task_type(request.model_id)
        self._classification = task in ("classification", "multi-label-classification")
        if task == "keypoint-detection":
            self.key_points_classes = provider.get_keypoints_classes(request.model_id)

    def pre_process(self, images, *, input_color_format):
        if input_color_format != "rgb":
            raise ValueError("Expected RGB images")
        return images if self._classification else (images, None)

    def forward(self, batch):
        return batch

    def post_process(
        self,
        images,
        metadata=None,
        *,
        confidence=None,
        iou_threshold=None,
        max_detections=None,
        class_agnostic_nms=None,
        mask_format=None,
        key_points_threshold=None,
    ):
        started = perf_counter() if self._classification else None
        result = self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            input_color_format="rgb",
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            class_agnostic_nms=class_agnostic_nms,
            enforce_dense_masks_in_inference_models=mask_format == "dense",
            key_points_threshold=key_points_threshold,
        )

        if self._classification:
            elapsed = perf_counter() - started
            resolved = self.provider.resolved_model(self.model_id)

            def enrich(original):
                return {
                    **(original or {}),
                    "time": elapsed,
                    "inference_id": str(uuid4()),
                    "resolved_model": resolved,
                }

            if isinstance(result, list):
                for member in result:
                    member.image_metadata = enrich(member.image_metadata)
            else:
                result.images_metadata = [
                    enrich(item)
                    for item in (result.images_metadata or [None] * len(images))
                ]
        return result


@lru_cache(maxsize=2)
def _catalogue(video):
    base = create_catalogue()
    if not video:
        return base
    return Catalogue.merge(base, Catalogue.from_modules(["streamvision.workflows_v2"]))


def prepare(definition, *, video=False):
    """Compile a supported graph without constructing blocks or loading models.

    Args:
        definition: Resolved workflow JSON.
        video: Whether the caller owns an active run.

    Returns:
        The validated plan.
    """
    if definition.get("version") != "2.0":
        raise HTTPException(422, "Expected workflow version 2.0.")
    allowed = {"version", "inputs", "steps", "outputs", "dynamic_blocks_definitions"}
    if video:
        allowed.update(("sources", "operators"))
    if set(definition) - allowed or definition.get("dynamic_blocks_definitions"):
        raise HTTPException(422, "Unsupported V2 workflow features for this endpoint.")
    steps = definition.get("steps", [])
    if not isinstance(steps, list):
        raise HTTPException(422, "Expected a list of steps.")
    for step in steps:
        kind = step.get("type") if isinstance(step, dict) else None
        if (
            not isinstance(kind, str)
            or not kind.startswith("roboflow_core/")
            or kind.split("/", 1)[1] not in _ALLOWED
        ):
            raise HTTPException(422, "Unsupported V2 server block.")
        if step.get("model_package_id") is not None:
            raise HTTPException(
                422, "Explicit model packages are unavailable through the gateway."
            )
    try:
        plan = compile_workflow(definition, catalogue=_catalogue(video))
    except (ValueError, ContractError, TypeError) as error:
        raise HTTPException(
            422, f"Invalid V2 workflow ({type(error).__name__})."
        ) from error
    if plan.is_active != video:
        raise HTTPException(422, "Active workflows require the inference pipeline API.")
    return plan


def resources(provider):
    """Bind a fresh model cache to the caller's gateway and credential scope.

    Args:
        provider: Server gateway provider for this session.

    Returns:
        Session resources without ownership of loaded model weights.
    """
    return {
        "models": ModelCache(
            load=lambda request: _GatewayModel(request, provider=provider)
        )
    }


def _image(value, *, name):
    if isinstance(value, dict) and value.get("type") == "file":
        raise HTTPException(422, "Local image paths are disabled.")
    bgr, _ = GUARDED_IMAGE_CODEC.load_image(value)
    return ImageData.from_numpy_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), image_id=name)


def execute(definition, *, payload, provider):
    """Run a passive graph in a request-owned session.

    Args:
        definition: Inline or resolved saved graph.
        payload: HTTP inference options and inputs.
        provider: Authorized model gateway adapter.

    Returns:
        The existing Workflows response envelope.
    """
    if payload.debug or payload.enable_profiling:
        raise HTTPException(422, "V2 debug and profiling are unavailable.")
    plan = prepare(definition)
    inputs = dict(payload.inputs)
    for name, port in plan.inputs.items():
        if port.declared_type == "WorkflowImage" and name in inputs:
            values = inputs[name]
            inputs[name] = [
                _image(value, name=name)
                for value in (values if isinstance(values, list) else [values])
            ]
    try:
        with plan.create_session(resources=resources(provider)) as session:
            rows = request_observer().observe_workflow_run(
                workflow=SimpleNamespace(workflow_json=definition),
                runtime_parameters=inputs,
                workflow_id=payload.workflow_id,
                fps=0.0,
                is_preview=getattr(payload, "is_preview", False),
                run=lambda: session.run(inputs).rows(),
            )
    except StepExecutionError as error:
        cause = error.__cause__
        seen = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(
                cause,
                (
                    LegacyHTTPError,
                    HTTPException,
                    BaseInferenceModelsError,
                    PayloadTooLargeError,
                    ServerBusyError,
                ),
            ):
                raise cause
            cause = cause.__cause__
        raise HTTPException(
            422,
            f"V2 step {'/'.join(error.step_path)} failed ({type(error.__cause__).__name__}).",
        ) from error
    except (WorkflowInputError, ContractError) as error:
        raise HTTPException(422, "Invalid V2 input or output contract.") from error
    outputs = [
        serialize_row(row, excluded_fields=payload.excluded_fields) for row in rows
    ]
    return WorkflowInferenceResponse(outputs=outputs)


def describe_interface(definition):
    """Describe passive inputs and outputs without loading models.

    Args:
        definition: A resolved V2 definition.

    Returns:
        Kind names grouped by input and output.
    """
    from roboflow_workflows.http_contract.entities import DescribeInterfaceResponse
    from roboflow_workflows.v2.engine.plan import InputPort, StepPort

    plan = prepare(definition)
    outputs = {}
    for output in plan.outputs:
        port = output.source
        if isinstance(port, InputPort):
            outputs[output.name] = list(plan.inputs[port.name].kinds)
        elif isinstance(port, StepPort):
            fields = plan.step(port.step).outputs
            if port.output == "*":
                outputs[output.name] = {k: list(v.kinds) for k, v in fields.items()}
            else:
                outputs[output.name] = list(fields[port.output].kinds)
        else:
            raise HTTPException(422, "Unsupported output selector.")
    return DescribeInterfaceResponse(
        inputs={k: list(v.kinds) for k, v in plan.inputs.items()},
        outputs=outputs,
        typing_hints={},
        kinds_schemas={},
    )
