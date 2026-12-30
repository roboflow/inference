"""Opt-in self-hosted Workflows V2 boundary shared by HTTP and active sessions."""

import logging
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace

from fastapi import HTTPException
from roboflow_workflows.core_steps.common.deserializers import deserialize_image_kind
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.http_contract.entities import WorkflowInferenceResponse
from roboflow_workflows.prototypes.platform_errors import (
    FeatureDeprecatedError,
    RoboflowAPIRequestError,
)
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks._native_state import AnonymousSource
from roboflow_workflows.v2.blocks.models.cache import ModelCache
from roboflow_workflows.v2.blocks.models.vision_language_models.chat import (
    ChatRequestError,
)
from roboflow_workflows.v2.blocks.sinks.runtime import BackgroundEffects
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import restore_serialized_provenance
from roboflow_workflows.v2.data.rle import decode_rle_tensor
from roboflow_workflows.v2.engine import (
    Catalogue,
    CompileOptions,
    PipelineOptions,
    compile_workflow,
)
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    EngineCompatibilityError,
    ResolvedParameterError,
    StepExecutionError,
    WorkflowCompileError,
    WorkflowExecutionError,
    WorkflowInputError,
)
from roboflow_workflows.v2.engine.introspection import (
    describe_catalogue,
    discover_connections,
)

from inference_models.errors import BaseInferenceModelsError
from inference_server import configuration
from inference_server.errors import PayloadTooLargeError, ServerBusyError
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.usage.observer import request_observer
from inference_server.workflows import host, v2_models, v2_services
from inference_server.workflows.compatibility import serialize_row
from inference_server.workflows.host import GUARDED_IMAGE_CODEC

logger = logging.getLogger(__name__)


def _failure(error, *, status, message):
    # Never echo exception strings. Third-party validators and gateway
    # exceptions may include literal parameters, prompts and credentials.
    detail = {
        "error": type(error).__name__,
        "message": message,
        "step_path": list(getattr(error, "step_path", ())),
        "field_path": list(getattr(error, "field_path", ())),
    }
    if status >= 500:
        logger.error(
            "Workflow V2 failed (%s), step=%r, cause=%s",
            detail["error"],
            detail["step_path"],
            type(error.__cause__).__name__,
        )

    return HTTPException(status, detail)


_COMPILE_MESSAGES = {
    "UnknownBlockError": "The block is unavailable on this server. Check the block type and version.",
    "ParamsValidationError": "Invalid block parameters. Check the field against the block schema.",
    "SelectorError": "Invalid selector. Check the input, step and output names.",
    "KindMismatchError": "The connected ports expect incompatible kinds.",
    "CycleError": "The workflow contains a dependency cycle.",
    "NestedWorkflowError": "Invalid inner workflow. Check its bindings and nesting limits.",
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
        backend = getattr(provider, "model_class_name", None)
        capabilities = getattr(provider, "post_process_capabilities", None)
        reported = capabilities(request.model_id) if callable(capabilities) else None
        if isinstance(reported, dict) and isinstance(reported.get("parameters"), list):
            self.post_process_parameters = frozenset(reported["parameters"])
            self.post_process_method = reported.get("method")
            if (
                task == "instance-segmentation"
                and "mask_format" in self.post_process_parameters
            ):
                self.supported_mask_formats = frozenset(
                    reported.get("mask_formats", ())
                )
        elif backend and backend(request.model_id) == "YOLONasForObjectDetectionTRT":
            # Compatibility for older workers without capability metadata.
            # The library checks the callable signature before executing
            # any step. This backend names class_agnostic_nms but ignores it.
            self.post_process = self._post_process_yolonas_trt
        if task == "keypoint-detection":
            self.key_points_classes = provider.get_keypoints_classes(request.model_id)

    def pre_process(self, images, *, input_color_format):
        if input_color_format != "rgb":
            raise ValueError("Expected RGB images")
        return images if self._classification else (images, None)

    def forward(self, batch):
        return batch

    def _post_process_yolonas_trt(
        self,
        images,
        metadata=None,
        *,
        confidence=None,
        iou_threshold=None,
        max_detections=None,
    ):
        return _GatewayModel.post_process(
            self,
            images,
            metadata,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )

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
        compact = (
            mask_format == "dense"
            and getattr(self.provider, "prefers_encoded_masks", False) is True
        )
        result = self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            output_device=images[0].device,
            input_color_format="rgb",
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            class_agnostic_nms=class_agnostic_nms,
            mask_format=mask_format,
            enforce_dense_masks_in_inference_models=mask_format == "dense"
            and not compact,
            key_points_threshold=key_points_threshold,
        )

        if compact:
            # MMP negotiates RLE with models that support it. Restore the
            # block's dense contract after crossing the transport boundary.
            from inference_models.models.base.types import InstancesRLEMasks

            for index, member in enumerate(result):
                if isinstance(member.mask, InstancesRLEMasks):
                    if len(member.mask.masks) != len(member.xyxy):
                        raise ValueError("Mask count does not match detection count")
                    result[index] = replace(
                        member,
                        mask=decode_rle_tensor(member.mask, device=member.xyxy.device),
                    )

        if self._classification:
            elapsed = perf_counter() - started
            resolved = self.provider.resolved_model(self.model_id)

            def enrich(original):
                return {
                    **(original or {}),
                    "time": elapsed,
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


# Every admitted model must have its action interface in the authenticated
# gateway. Stateful SAM videos and interactive embedding handles are excluded.
_GATEWAY_BLOCKS = {
    "roboflow_core/roboflow_semantic_segmentation_model@v2",
    "roboflow_core/roboflow_action_recognition_model@v1",
    "roboflow_core/clip@v1",
    "roboflow_core/clip_comparison@v2",
    "roboflow_core/perception_encoder@v1",
    "roboflow_core/easy_ocr@v1",
    "roboflow_core/ocr_model@v1",
    "roboflow_core/pp_ocr@v1",
    "roboflow_core/glm_ocr@v1",
    "roboflow_core/moondream2@v1",
    "roboflow_core/cosmos3_edge@v1",
    "roboflow_core/qwen_vlm@v4",
    "roboflow_core/qwen3_5vl@v2",
    "roboflow_core/smolvlm2@v1",
    "roboflow_core/florence_2@v2",
    "roboflow_core/sam3@v3",
    "roboflow_core/roboflow_object_detection_model@v3",
    "roboflow_core/roboflow_oriented_object_detection_model@v1",
    "roboflow_core/roboflow_classification_model@v3",
    "roboflow_core/roboflow_multi_label_classification_model@v3",
    "roboflow_core/roboflow_keypoint_detection_model@v3",
    "roboflow_core/roboflow_instance_segmentation_model@v4",
}
# Optional constructor arguments can also represent unavailable services
# (e.g. managed VLM credentials). Admit only known local defaults and ports.
_LOCAL_RESOURCES = {
    "aggregation_clock",
    "disable_sinks",
    "sink_effects",
    "managed_state",
    "object_cache",
    "wall_clock",
}
# These primitives and separately installed blocks have no matching
# manifest in the V1 core registry to supply a category.
_V2_CATEGORIES = {
    "roboflow_core/postgresql_sink@v1": "sink",
    "roboflow_core/crop@v1": "transformation",
    "roboflow_core/static_crop@v1": "transformation",
    "roboflow_core/resize@v1": "transformation",
    "roboflow_core/invert@v1": "transformation",
    "roboflow_core/mosaic@v1": "transformation",
    "roboflow_core/image_copy@v1": "transformation",
    "roboflow_core/has_brightness@v1": "classical_computer_vision",
    "roboflow_core/continue_if_boolean@v1": "flow_control",
    "roboflow_core/best_frame@v1": "analytics",
    "roboflow_core/top_k_brightest@v1": "analytics",
    "roboflow_core/state_get@v1": "state",
    "roboflow_core/state_set@v1": "state",
    "roboflow_core/state_increment@v1": "state",
    "roboflow_core/state_compare_and_set@v1": "state",
    "roboflow_core/state_machine_set@v1": "state",
    "roboflow_core/semantic_segmentation_visualization@v1": "visualization",
    "roboflow_core/detection_visualization@v1": "visualization",
}
_INNER = "roboflow_core/inner_workflow@v1"


@lru_cache(maxsize=2)
def _disabled(types, patterns):
    if not types and not patterns:
        return frozenset()

    from roboflow_workflows.core_steps.loader import disabled_block_identities

    return frozenset(
        disabled_block_identities(disabled_types=types, disabled_patterns=patterns)
    )


def _allowed(spec, *, disabled, patterns, types, available):
    identities = (*spec.identities, spec.metadata.get("port_of", ""))
    if disabled.intersection(identities):
        return False

    cls = spec.block_class
    names = (*identities, cls.__name__, cls.__module__, spec.metadata.get("name", ""))
    if any(pattern in name.lower() for pattern in patterns for name in names):
        return False

    if _V2_CATEGORIES.get(spec.type) in types:
        return False

    resources = {
        resource.name
        for implementation in spec.implementations
        for resource in implementation.resources
    }
    if spec.type in _GATEWAY_BLOCKS:
        resources.discard("models")

    return resources <= available


def _policy():
    engine = host.SERVER_WORKFLOWS_CONFIGURATION.engine
    types = tuple(name.lower() for name in engine.disabled_block_types)
    patterns = tuple(value.lower() for value in engine.disabled_block_patterns)
    return types, patterns


def _catalogue(video):
    return _deployment(video)[0]


def _deployment(video):
    types, patterns = _policy()
    available = _LOCAL_RESOURCES.union(v2_services.service_bindings())
    if v2_services.external_enabled():
        available.update(v2_services.EXTERNAL_DEFAULTS)

    return _compose(
        video=video,
        types=types,
        patterns=patterns,
        available=frozenset(available),
        enterprise=v2_services.enterprise_enabled(),
        plugins=configuration.ENABLE_WORKFLOWS_V2_PLUGINS,
    )


@lru_cache(maxsize=2)
def _compose(*, video, types, patterns, available, enterprise, plugins):
    core = create_catalogue()
    if enterprise:
        core = Catalogue.merge(core, Catalogue.from_modules(["workflows_enterprise"]))
    disabled = _disabled(types, patterns)
    specs = (core.entry(identity).spec for identity in core.block_types)
    base = Catalogue(
        [
            spec.block_class
            for spec in specs
            if _allowed(
                spec,
                disabled=disabled,
                patterns=patterns,
                types=types,
                available=available,
            )
        ],
        operators=[
            core.resolve_operator(identity).spec.operator_class
            for identity in core.operator_types
            if video
        ],
        kinds=core.kinds.values(),
        codecs=core.codecs.values(),
        providers=core.providers.get("", {}),
    )
    if enterprise:
        base = Catalogue.merge(base, core.exclusions_only())
    if video:
        base = Catalogue.merge(
            base, Catalogue.from_modules(["streamvision.workflows_v2"])
        )
    if not plugins:
        return base, None

    # Activate after filtering so a plugin cannot revive a disabled block.
    from workflows_plugins import activate

    activation = activate(base)

    return activation.catalogue, activation


def _missing(resources, *, available):
    return sorted(
        item["name"]
        for item in resources
        if item["required"] and item["name"] not in available
    )


def _allow_nested():
    engine = host.SERVER_WORKFLOWS_CONFIGURATION.engine
    types, patterns = _policy()
    return (
        engine.max_inner_workflow_depth > 0
        and engine.max_inner_workflow_count > 0
        and _INNER not in _disabled(types, patterns)
        and not any(pattern in _INNER for pattern in patterns)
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
    bindings = {"models", "disable_sinks", "managed_state", "sink_effects"}
    bindings.update(v2_services.service_bindings())
    if configuration.ENABLE_WORKFLOWS_V2_PLUGINS:
        bindings.update(_deployment(video)[1].session_resources())
    if video:
        bindings.add("video_source_control")
    document["catalogue_version"] = "1.0"
    document["deployment"] = {
        "video": video,
        "resources": sorted(bindings),
        "nested_workflows": _allow_nested(),
    }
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


def _check_destination(step):
    kind = step.get("type")
    for block, field in (
        ("roboflow_core/email_notification@v2", "email_provider"),
        ("roboflow_core/twilio_sms_notification@v2", "sms_provider"),
    ):
        if (
            kind == block
            and step.get(field, "Roboflow Managed API Key")
            != "Roboflow Managed API Key"
        ):
            raise HTTPException(
                422, "Only managed notification providers are available."
            )
    if (
        kind in ("roboflow_core/roboflow_vision_events@v1", "RoboflowVisionEvents")
        and step.get("write_to_event_store", False) is not False
    ):
        raise HTTPException(422, "Local event store destinations are unavailable.")


def _explicit_package(step):
    return any(
        step.get(key) is not None
        for key in (
            "model_package_id",
            "text_detection_package_id",
            "text_recognition_package_id",
        )
    )


def dynamic_outputs(manifest: dict) -> dict:
    """Resolve configured output ports for one step without compiling its upstream graph.

    Args:
        manifest: Block identity and parameters, optionally including a step name.

    Returns:
        Port descriptions keyed by configured output name.

    Raises:
        HTTPException: The block or configuration is invalid.
    """
    _check_destination(manifest)
    params = dict(manifest)
    identity = params.pop("type", None)
    name = params.pop("name", "step")
    entry = _catalogue(False).find(identity) if isinstance(identity, str) else None
    if entry is None or not isinstance(name, str) or _explicit_package(params):
        raise HTTPException(422, "Invalid V2 step.")
    try:
        values = entry.spec.validate_params(params, step_path=(name,))
        outputs = entry.spec.resolve_outputs(values)
    except (ValueError, TypeError, ContractError) as error:
        raise HTTPException(422, "Invalid V2 block configuration.") from error
    return {key: value.describe() for key, value in outputs.items()}


def inspect_plan(definition: dict, *, api_key=None):
    """Compile a submitted graph for discovery without connecting to any source.

    Args:
        definition: Workflow JSON with optional pipeline-bound video references.
        api_key: Request credential for resolving saved child workflows.

    Returns:
        A passive or active plan.

    Raises:
        HTTPException: Video is disabled or the graph cannot be served.
    """
    sources = definition.get("sources")
    if not sources:
        return prepare(definition, api_key=api_key)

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
    plan = prepare(dict(definition, sources=[source]), video=True, api_key=api_key)
    return plan


def _check_graph(definition, *, video):
    pending = [definition]
    while pending:
        graph = pending.pop()
        if not video and (graph.get("operators") or graph.get("state_machines")):
            raise HTTPException(
                422, "Operators and state machines require an active video pipeline."
            )

        if graph.get("dynamic_blocks_definitions") or any(
            field in graph for field in ("recording", "retrospective")
        ):
            raise HTTPException(422, "Dynamic code and recording are unavailable.")

        handlers = graph.get("handlers", [])
        if isinstance(handlers, list):
            pending.extend(
                handler["workflow"]
                for handler in handlers
                if isinstance(handler, dict)
                and isinstance(handler.get("workflow"), dict)
            )

        steps = graph.get("steps", [])
        if not isinstance(steps, list):
            raise HTTPException(422, "Expected a list of steps.")

        for step in steps:
            if not isinstance(step, dict):
                continue

            _check_destination(step)
            if _explicit_package(step):
                raise HTTPException(
                    422, "Explicit model packages are unavailable through the gateway."
                )

            if step.get("type") in (_INNER, "inner_workflow"):
                if not _allow_nested():
                    raise HTTPException(422, "Inner workflows are disabled.")

                child = step.get("workflow_definition")
                if isinstance(child, dict):
                    pending.append(child)


def prepare(definition, *, video=False, api_key=None, excluded_fields=None):
    """Compile a supported graph without constructing blocks or loading models.

    Args:
        definition: Resolved workflow JSON.
        video: Whether the caller owns an active run.
        api_key: Request credential for resolving saved child workflows.
        excluded_fields: Flat HTTP output names omitted by the caller.

    Returns:
        The validated plan.
    """
    if definition.get("version") == "2.0.0":
        definition = dict(definition, version="2.0")
    if definition.get("version") != "2.0":
        raise HTTPException(422, "Expected workflow version 2.0.")
    engine = host.SERVER_WORKFLOWS_CONFIGURATION.engine
    _check_graph(definition, video=video)

    def resolve_child(reference):
        child = host.inner_workflow_spec_resolver(
            workspace_id=reference.workspace_id,
            workflow_id=reference.workflow_id,
            workflow_version_id=reference.version_id,
            init_parameters={"workflows_core.api_key": api_key},
        )
        _check_graph(child, video=video)

        return child

    catalogue, activation = _deployment(video)
    options = CompileOptions(
        max_nested_depth=engine.max_inner_workflow_depth,
        max_nested_count=engine.max_inner_workflow_count,
    )
    outputs = definition.get("outputs")
    if (
        excluded_fields
        and isinstance(outputs, list)
        and all(
            isinstance(field, dict)
            and isinstance(field.get("name"), str)
            and field.get("type") != "OutputGroup"
            for field in outputs
        )
    ):
        requested = tuple(
            field["name"] for field in outputs if field["name"] not in excluded_fields
        )
        if len(set(requested)) == len(requested):
            options = replace(options, requested_outputs=requested)
    if activation is not None:
        options = replace(options, target=activation.target)
    try:
        plan = compile_workflow(
            definition,
            catalogue=catalogue,
            reference_resolver=resolve_child,
            options=options,
        )
    except WorkflowCompileError as error:
        message = _COMPILE_MESSAGES.get(
            type(error).__name__, "Invalid workflow definition."
        )
        if isinstance(error, EngineCompatibilityError):
            # Only expose diagnostics from the installed catalogue.
            message = (
                catalogue.exclusion_reason(error.category, error.identity) or message
            )
        raise _failure(error, status=400, message=message) from None
    except (ValueError, ContractError, TypeError) as error:
        raise _failure(
            error, status=400, message="Invalid workflow definition."
        ) from None

    if plan.is_active != video:
        raise HTTPException(422, "Active workflows require the inference pipeline API.")
    _check_outputs(plan)
    return plan


def _check_outputs(plan):
    outputs = [
        *plan.outputs,
        *(out for group in plan.output_groups for out in group.outputs),
    ]
    for output in outputs:
        kinds = _output_kinds(output.source, plan=plan)
        ports = kinds.values() if isinstance(kinds, dict) else [kinds]
        for names in ports:
            if {
                "secret",
                "roboflow_api_key",
                "ROBOFLOW_MANAGED_KEY",
                "semantic_segmentation_prediction",
                "native_semantic_segmentation",
                "instance_segmentation_view",
            }.intersection(names):
                raise HTTPException(
                    422,
                    "Output cannot be serialized. Select a public prediction or visualization port.",
                )


def resources(provider, *, disable_sinks: bool, video=False):
    """Bind a fresh model cache to the caller's gateway and credential scope.

    Args:
        provider: Server gateway provider for this session.
        disable_sinks: Apply the request policy to V2 sink blocks.
        video: Select resources from the active deployment.

    Returns:
        Session resources without ownership of loaded model weights.
    """
    services = v2_services.service_bindings(api_key=getattr(provider, "api_key", None))
    if configuration.ENABLE_WORKFLOWS_V2_PLUGINS:
        services.update(_deployment(video)[1].session_resources())
    return {
        **services,
        "disable_sinks": disable_sinks,
        "models": ModelCache(
            load=lambda request: v2_models.load_model(
                request, provider=provider, phased=_GatewayModel
            )
        ),
    }


def _image(value, *, name):
    if isinstance(value, dict) and value.get("type") == "file":
        raise HTTPException(400, "Local image paths are disabled.")

    try:
        if isinstance(value, dict) and value.get("video_metadata") is None:
            value = {
                key: item for key, item in value.items() if key != "video_metadata"
            }

        decoded = deserialize_image_kind(
            parameter=name,
            image=value,
            prevent_local_images_loading=True,
            image_codec=GUARDED_IMAGE_CODEC,
        )
        if isinstance(value, dict) and "image_id" in value:
            image = restore_serialized_provenance(decoded.numpy_image, serialized=value)
        else:
            image = ImageData.from_workflow_image_data(decoded)

        if image.video_metadata is None:
            # Match V1's still-image convention (frame 0 at 30 fps).
            image = replace(
                image,
                video_metadata=decoded.video_metadata.model_copy(
                    update={"video_identifier": AnonymousSource(image.image_id)}
                ),
            )

        return image
    except (RuntimeInputError, ContractError, KeyError, ValueError, TypeError) as error:
        raise _failure(
            error, status=400, message="Invalid image input or metadata."
        ) from None


def _images(value, *, name):
    if isinstance(value, list):
        return [
            _images(member, name=f"{name}-{index}")
            for index, member in enumerate(value)
        ]

    return _image(value, name=name)


def _run(session, *, inputs, step_count):
    workers = min(configuration.WORKFLOWS_MAX_CONCURRENT_STEPS, step_count)
    if workers <= 1:
        return session.run(inputs).rows()

    options = PipelineOptions(max_in_flight=1, max_workflow_parallelism=workers)
    with session.pipeline(options=options) as pipeline:
        result = pipeline.submit(inputs).result()

    return result.rows()


def execute(definition, *, payload, provider, background_tasks=None):
    """Run a passive graph in a request-owned session.

    Args:
        definition: Inline or resolved saved graph.
        payload: HTTP inference options and inputs.
        provider: Authorized model gateway adapter.
        background_tasks: HTTP response cleanup tasks, if available.

    Returns:
        The existing Workflows response envelope.
    """
    effects = BackgroundEffects(max_workers=4, when_full="reject")
    try:
        result = _execute(
            definition, payload=payload, provider=provider, effects=effects
        )
        if background_tasks is not None:
            background_tasks.add_task(effects.close, timeout=30)
    except BaseException:
        # A failed request never runs its response's background tasks.
        effects.close(timeout=0)
        raise

    if background_tasks is None:
        effects.close()

    return result


def _execute(definition, *, payload, provider, effects):
    if payload.debug or payload.enable_profiling:
        raise HTTPException(422, "V2 debug and profiling are unavailable.")
    plan = prepare(
        definition,
        api_key=getattr(provider, "api_key", None),
        excluded_fields=payload.excluded_fields,
    )
    inputs = dict(payload.inputs)
    for name, port in plan.inputs.items():
        if port.kinds != ("image",) or name not in inputs:
            continue

        values = inputs[name]
        if port.layout.axis_ids and not isinstance(values, list):
            values = [values]
        inputs[name] = _images(values, name=name)

    try:
        bindings = resources(provider, disable_sinks=payload.disable_sinks)
        bindings["reuse_label_sprites"] = False
        bindings["sink_effects"] = effects
        with plan.create_session(resources=bindings) as session:

            def run_and_serialize():
                rows = _run(session, inputs=inputs, step_count=len(plan.steps))
                outputs = [
                    serialize_row(
                        row, excluded_fields=payload.excluded_fields, stream=False
                    )
                    for row in rows
                ]
                return WorkflowInferenceResponse(outputs=outputs)

            return request_observer().observe_workflow_run(
                workflow=SimpleNamespace(workflow_json=definition),
                runtime_parameters=inputs,
                workflow_id=payload.workflow_id,
                fps=0.0,
                is_preview=getattr(payload, "is_preview", False),
                run=run_and_serialize,
            )
    except StepExecutionError as error:
        cause = error.__cause__
        seen = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(cause, ChatRequestError) and cause.platform_error is not None:
                # Chat requests deliberately sever the raw exception chain.
                # Only the class survives, never the upstream text or request.
                for status, (kind, message) in host._PLATFORM_API_ERRORS.items():
                    if cause.platform_error is kind:
                        raise _failure(error, status=status, message=message) from None
                status = {
                    host.RoboflowAPITimeoutError: 504,
                    host.RoboflowAPIConnectionError: 503,
                }.get(cause.platform_error, 502)
                raise _failure(
                    error, status=status, message="Platform request failed."
                ) from None
            if isinstance(
                cause,
                (
                    LegacyHTTPError,
                    FeatureDeprecatedError,
                    RoboflowAPIRequestError,
                    HTTPException,
                    BaseInferenceModelsError,
                    PayloadTooLargeError,
                    ServerBusyError,
                ),
            ):
                raise cause
            if isinstance(cause, ResolvedParameterError):
                raise _failure(
                    error, status=400, message="Invalid runtime step parameters."
                ) from None
            cause = cause.__cause__

        raise _failure(
            error, status=500, message="Workflow step execution failed."
        ) from None
    except WorkflowInputError as error:
        # Use the compiled contract, never an exception message or caller data.
        controlled = plan.controls.controlled_inputs
        missing = sorted(
            name
            for name, port in plan.inputs.items()
            if port.required and name not in inputs and name not in controlled
        )
        extra = len(inputs.keys() - plan.inputs.keys())
        message = "Invalid workflow inputs."
        if missing:
            message += f" Missing required inputs: {', '.join(missing)}."
        if extra:
            message += f" Remove {extra} undeclared input(s)."
        if not missing and not extra:
            message += " Check the declared input kinds and batch dimensions."
        raise _failure(error, status=400, message=message) from None
    except (ContractError, WorkflowExecutionError) as error:
        raise _failure(
            error, status=500, message="Workflow execution failed."
        ) from None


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


def describe_interface(definition, *, api_key=None):
    """Describe resolved ports and connectivity without echoing configured literals.

    Args:
        definition: A resolved V2 definition.
        api_key: Request credential for resolving saved child workflows.

    Returns:
        The V1 wire interface enriched with V2 graph metadata.
    """
    from roboflow_workflows.execution_engine.v1.introspection.types_discovery import (
        discover_kinds_schemas,
        discover_kinds_typing_hints,
    )

    from inference_server.workflows.discovery import V2Interface

    plan = inspect_plan(definition, api_key=api_key)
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
            for names in value.values() if isinstance(value, dict) else [value]:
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
