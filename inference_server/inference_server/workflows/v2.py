"""Opt-in self-hosted Workflows V2 boundary shared by HTTP and active sessions."""

from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import cv2
from fastapi import HTTPException
from inference_models.errors import BaseInferenceModelsError
from roboflow_workflows.http_contract.entities import WorkflowInferenceResponse
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.models.cache import ModelCache
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine import Catalogue, compile_workflow
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    StepExecutionError,
    WorkflowCompileError,
    WorkflowInputError,
)
from roboflow_workflows.v2.engine.introspection import (
    describe_catalogue,
    discover_connections,
)

from inference_server import configuration
from inference_server.errors import PayloadTooLargeError, ServerBusyError
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.usage.observer import request_observer
from inference_server.workflows.compatibility import serialize_row
from inference_server.workflows.host import GUARDED_IMAGE_CODEC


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


def _missing(resources, *, available):
    return sorted(
        item["name"]
        for item in resources
        if item["required"] and item["name"] not in available
    )


def catalogue_description(*, video: bool) -> dict:
    """Describe installed declarations and resource bindings without opening a session.

    Args:
        video: Include active source declarations and video resources.

    Returns:
        Versioned catalogue with per-implementation resource diagnostics.
    """
    catalogue = _catalogue(video)
    document = describe_catalogue(catalogue)
    bindings = {"models", "disable_sinks", "managed_state"}
    if video:
        bindings.add("video_source_control")
    document["catalogue_version"] = "1.0"
    document["deployment"] = {"video": video, "resources": sorted(bindings)}
    for entry in [*document["blocks"], *document["sources"]]:
        available = bindings.union(catalogue.providers.get(entry["namespace"], {}))
        implementations = entry.get("implementations", [entry])
        for impl in implementations:
            impl["missing_required_resources"] = _missing(
                impl["resources"], available=available
            )
        entry["resources_satisfied"] = any(
            not impl["missing_required_resources"] for impl in implementations
        )
    return document


def dynamic_outputs(manifest: dict) -> dict:
    """Resolve configured output ports for one step without compiling its upstream graph.

    Args:
        manifest: Block identity and parameters, optionally including a step name.

    Returns:
        Port descriptions keyed by configured output name.

    Raises:
        HTTPException: The block or configuration is invalid.
    """
    params = dict(manifest)
    identity = params.pop("type", None)
    name = params.pop("name", "step")
    entry = _catalogue(False).find(identity) if isinstance(identity, str) else None
    if (
        entry is None
        or not isinstance(name, str)
        or params.get("model_package_id") is not None
    ):
        raise HTTPException(422, "Invalid V2 step.")
    try:
        values = entry.spec.validate_params(params, step_path=(name,))
        outputs = entry.spec.resolve_outputs(values)
    except (ValueError, TypeError, ContractError) as error:
        raise HTTPException(422, "Invalid V2 block configuration.") from error
    return {key: value.describe() for key, value in outputs.items()}


def inspect_plan(definition: dict):
    """Compile a submitted graph for discovery without connecting to any source.

    Args:
        definition: Workflow JSON with optional pipeline-bound video references.

    Returns:
        A passive or active plan.

    Raises:
        HTTPException: Video is disabled or the graph cannot be served.
    """
    sources = definition.get("sources")
    if not sources:
        return prepare(definition)

    if not (
        configuration.ENABLE_STREAM_API and configuration.ENABLE_WORKFLOWS_V2_VIDEO
    ):
        raise HTTPException(422, "V2 video is disabled.")
    groups = definition.get("outputs")
    if not (
        isinstance(sources, list)
        and len(sources) == 1
        and isinstance(sources[0], dict)
        and isinstance(groups, list)
        and len(groups) == 1
        and isinstance(groups[0], dict)
        and groups[0].get("type") == "OutputGroup"
    ):
        raise HTTPException(422, "Expected one video source and one output group.")

    source = dict(sources[0])
    if source.get("type") == "video/stream@v1":
        source.setdefault("reference", 0)
    elif source.get("type") == "video/stream_set@v1":
        source.setdefault("references", [0])
    plan = prepare(dict(definition, sources=[source]), video=True)
    return plan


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
    if definition.get("dynamic_blocks_definitions") or any(
        field in definition for field in ("recording", "retrospective")
    ):
        raise HTTPException(422, "Dynamic code and recording are unavailable.")
    steps = definition.get("steps", [])
    if not isinstance(steps, list):
        raise HTTPException(422, "Expected a list of steps.")
    for step in steps:
        if isinstance(step, dict) and step.get("model_package_id") is not None:
            raise HTTPException(
                422, "Explicit model packages are unavailable through the gateway."
            )
    try:
        plan = compile_workflow(definition, catalogue=_catalogue(video))
    except WorkflowCompileError as error:
        raise HTTPException(
            422,
            {
                "error": type(error).__name__,
                "step_path": list(error.step_path),
                "field_path": list(error.field_path),
            },
        ) from error
    except (ValueError, ContractError, TypeError) as error:
        raise HTTPException(
            422, f"Invalid V2 workflow ({type(error).__name__})."
        ) from error
    if plan.is_active != video:
        raise HTTPException(422, "Active workflows require the inference pipeline API.")
    return plan


def resources(provider, *, disable_sinks: bool):
    """Bind a fresh model cache to the caller's gateway and credential scope.

    Args:
        provider: Server gateway provider for this session.
        disable_sinks: Apply the request policy to V2 sink blocks.

    Returns:
        Session resources without ownership of loaded model weights.
    """
    return {
        "disable_sinks": disable_sinks,
        "models": ModelCache(
            load=lambda request: _GatewayModel(request, provider=provider)
        ),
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
        with plan.create_session(
            resources=resources(provider, disable_sinks=payload.disable_sinks)
        ) as session:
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


def _output_kinds(port, *, plan):
    from roboflow_workflows.v2.engine.plan import InputPort, SourcePort, StepPort

    origin = plan.origin(port)
    if isinstance(origin, InputPort):
        return list(plan.inputs[origin.name].kinds)
    if isinstance(origin, SourcePort):
        return list(plan.source_port(origin).kinds)
    if isinstance(origin, StepPort):
        fields = plan.step(origin.step).outputs
        if origin.output == "*":
            return {k: list(v.kinds) for k, v in fields.items()}
        return list(fields[origin.output].kinds)
    return ["*"]


def describe_interface(definition):
    """Describe resolved ports and connectivity without echoing configured literals.

    Args:
        definition: A resolved V2 definition.

    Returns:
        The V1 wire interface enriched with V2 graph metadata.
    """
    from roboflow_workflows.execution_engine.v1.introspection.types_discovery import (
        discover_kinds_schemas,
        discover_kinds_typing_hints,
    )

    from inference_server.workflows.discovery import V2Interface

    plan = inspect_plan(definition)
    inputs = {k: list(v.kinds) for k, v in plan.inputs.items()}
    outputs = {out.name: _output_kinds(out.source, plan=plan) for out in plan.outputs}
    groups = {
        group.name: {
            out.name: _output_kinds(out.source, plan=plan) for out in group.outputs
        }
        for group in plan.output_groups
    }
    kinds = {kind for names in inputs.values() for kind in names}
    for fields in [outputs, *groups.values()]:
        for value in fields.values():
            for names in (value.values() if isinstance(value, dict) else [value]):
                kinds.update(names)
    result = V2Interface(
        inputs=inputs,
        outputs=outputs,
        typing_hints=discover_kinds_typing_hints(kinds_names=kinds),
        kinds_schemas=discover_kinds_schemas(kinds_names=kinds),
        output_groups=groups,
        step_outputs={
            "/".join(step.path): {k: v.describe() for k, v in step.outputs.items()}
            for step in plan.steps
        },
        connections=[edge.describe() for edge in discover_connections(plan)],
        warnings=list(plan.warnings),
    )
    return result
