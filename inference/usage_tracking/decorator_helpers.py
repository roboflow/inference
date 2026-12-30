import json
import re
from contextvars import ContextVar, Token
from typing import Any, Callable, Dict, List, Optional, Tuple

from inference.core.env import SAM3_EXEC_MODE
from inference.core.logger import logger
from inference.core.roboflow_api import service_secret_is_valid
from inference.core.workflows.execution_engine.entities.base import Batch
from inference.core.workflows.execution_engine.v1.compiler.entities import (
    CompiledWorkflow,
)
from inference.usage_tracking.block_execution import (
    BLOCK_DURATION_SOURCE_DECORATOR_WALL_CLOCK,
    EXECUTION_MODE_BY_DURATION_SOURCE,
    consume_measured_block_execution,
)
from inference.usage_tracking.megapixel_buckets import (
    build_megapixel_buckets,
    clear_measured_model_input,
    consume_measured_model_input,
    count_inference_images,
    get_fixed_model_input_hw,
    record_measured_model_hw,
    resolve_model_input_hw,
)
from inference.usage_tracking.model_types import (
    ModelDescriptor,
    get_recorded_model_descriptor,
)
from inference.usage_tracking.utils import (
    coerce_optional_bool,
    collect_func_params,
    get_signature,
)

# Whether usage rows recorded in the current execution context must be marked
# non-billable. Bound by the `usage_collector` wrappers from the arguments the
# decorated call was made with, and inherited by everything that runs inside
# them: nested decorators, and Execution Engine steps, whose thread pool
# re-enters the caller's context in every worker.
usage_billing_suppressed: ContextVar[bool] = ContextVar(
    "usage_billing_suppressed", default=False
)

EXTERNAL_SOURCE_SENTINEL = "external"

# Source tags (`source` / `source_info`) the current request-level call
# carried, resolved once by the `usage_collector` wrappers and inherited the
# same way as billing suppression - so a nested model decorator, which is
# handed only the typed request, can attribute its row to the caller. The
# default is never mutated, only replaced by `set()`.
try:
    from inference_sdk.config import usage_source_tags
except ImportError:
    # Older SDK releases retain in-process attribution until they are upgraded.
    usage_source_tags: ContextVar[Dict[str, str]] = ContextVar(
        "usage_source_tags", default={}
    )

# Whether the current workflow run is a builder/editor preview. Bound by the
# `usage_collector` wrapper from `usage_workflow_preview` on `run_workflow`,
# and inherited by nested `workflow_block` rows the same way billing
# suppression is. Preview is independent of `billable`: a preview run is
# still counted unless the caller also opted out.
#
# In-process only, unlike suppression: billing intent crosses into the SDK via
# `inference_sdk.config.outbound_service_secret`, which
# `InferenceConfiguration.to_billing_query_parameters()` reads at send time.
# There is no `is_preview` anywhere in `inference_sdk`, so rows a *remote*
# server records during a preview run do not carry the flag.
usage_workflow_is_preview: ContextVar[bool] = ContextVar(
    "usage_workflow_is_preview", default=False
)

# Gives the status a failed call's row reports when its error carries none of
# its own. A route binds the function that tells which status it answers an
# error with around the calls whose rows should report it, so the platform can
# leave a server error out of billing. Unbound, those rows report no status.
usage_failure_status: ContextVar[Optional[Callable[[BaseException], Optional[int]]]] = (
    ContextVar("usage_failure_status", default=None)
)


def _meaningful_source(value: Any) -> Optional[str]:
    """A source tag worth recording, or None.

    ``"external"`` is the placeholder the HTTP layer fills in when the caller
    said nothing, so it identifies no one and is dropped rather than recorded as
    a bucket of its own.
    """
    if not isinstance(value, str) or not value:
        return None
    if value == EXTERNAL_SOURCE_SENTINEL:
        return None

    return value


def _lookup_in_func_kwargs(func_kwargs: Dict[str, Any], key: str) -> Any:
    """Read a named parameter that may have landed in a catch-all ``**kwargs``."""
    if func_kwargs.get(key) is not None:
        return func_kwargs[key]
    nested_kwargs = func_kwargs.get("kwargs")
    if isinstance(nested_kwargs, dict):
        return nested_kwargs.get(key)

    return None


def _source_tag_bound_to_handler(
    func_kwargs: Dict[str, Any],
    key: str,
) -> Optional[str]:
    """Resolve a source tag from a handler's arguments, however it was declared.

    Handlers spell these three ways. The legacy route declares them plainly. Two
    SAM3 routes use ``request_``-prefixed names, deliberately, so
    that the raw names stay out of ``func_kwargs`` where ``source_info`` would
    displace ``roboflow_service_name``. Every other route declares nothing at
    all, leaving the value reachable only through the request's query string.
    """
    for candidate in (func_kwargs.get(f"request_{key}"), func_kwargs.get(key)):
        tag = _meaningful_source(candidate)
        if tag is not None:
            return tag
    query_params = getattr(func_kwargs.get("request"), "query_params", None)
    if query_params is None:
        return None

    return _meaningful_source(query_params.get(key))


def _source_tag_on_bound_requests(
    func_kwargs: Dict[str, Any],
    key: str,
) -> Optional[str]:
    """Read a source tag persisted on a bound request payload."""
    for request_key in ("inference_request", "request", "workflow_request"):
        tag = _meaningful_source(getattr(func_kwargs.get(request_key), key, None))
        if tag is not None:
            return tag

    return None


def read_source_tags_bound_to_call(
    func: Callable[..., Any],
    args: Any,
    kwargs: Dict[str, Any],
) -> Dict[str, str]:
    """Source tags the decorated call carries, however the handler declares them.

    Gated the same way as the billing intent: only request-level handlers
    declare ``countinference``, so the model hot path never binds its call.
    A handler's explicit declaration wins over what the request payload already
    carries, matching how the tags used to be stamped onto the payload.

    Usage tracking must never break inference, so binding failures are swallowed
    the same way the surrounding recording calls swallow theirs.
    """
    try:
        if "countinference" not in get_signature(func).parameters:
            return {}
        func_kwargs = collect_func_params(func, args, kwargs)
        tags = {}
        for key in ("source", "source_info"):
            tag = _source_tag_bound_to_handler(
                func_kwargs, key
            ) or _source_tag_on_bound_requests(func_kwargs, key)
            if tag is not None:
                tags[key] = tag
        return tags
    except Exception as exc:
        logger.debug("Failed to read source tags from call - %s", exc)
        return {}


def non_billable_intent_is_authenticated(
    countinference: Any,
    service_secret: Any,
) -> bool:
    """Whether a caller both asked to skip billing and proved it may.

    ``countinference=false`` is an internal-services affordance, not a public
    one. It is honoured only alongside a valid service secret, matching the gate
    applied in ``roboflow_api`` before contacting the platform and in the
    serverless authorization middleware. An unauthenticated request to skip
    billing is ignored rather than rejected, so this stays a telemetry decision
    and never turns an otherwise valid inference into an error.

    Args:
        countinference: Raw per-request flag, as a bool or a string.
        service_secret: Shared secret supplied alongside the flag.

    Returns:
        True when billing should be suppressed for this call.
    """
    if coerce_optional_bool(countinference) is not False:
        return False
    if not service_secret_is_valid(service_secret):
        logger.debug("Ignoring countinference=false - service secret is not valid")
        return False

    return True


def call_carries_authenticated_non_billable_intent(
    func: Callable[..., Any],
    args: Any,
    kwargs: Dict[str, Any],
) -> bool:
    """Whether the call bound to a usage decorator opted out of billing, provably.

    The HTTP handler owns the query string; everything nested beneath it - the
    workflow, the models it runs - is handed nothing about billing at all. So
    the intent is read once, here, from the arguments the decorated call was
    actually made with, and published as context for the rest of the call.

    Handlers that cannot carry the intent are answered from the cached signature
    rather than by binding the call: the model hot path goes through the same
    decorator.

    Usage tracking must never break inference, so binding failures are swallowed
    the same way the surrounding recording calls swallow theirs.

    Args:
        func: The decorated function.
        args: Positional arguments it was called with.
        kwargs: Keyword arguments it was called with.

    Returns:
        True when the call carries an authenticated ``countinference=false``.
    """
    try:
        if "countinference" not in get_signature(func).parameters:
            return False
        func_kwargs = collect_func_params(func, args, kwargs)
        return non_billable_intent_is_authenticated(
            func_kwargs.get("countinference"),
            func_kwargs.get("service_secret"),
        )
    except Exception as exc:
        logger.debug("Failed to read billing intent from call - %s", exc)
        return False


def bind_billing_suppression(
    authenticated_opt_out: bool,
    usage_billable: bool,
) -> Optional[Token[bool]]:
    """Suppress billing for the current call, unless it already is suppressed.

    Suppression is downgrade-only: an inherited one is left alone, so nothing
    nested can restore billing for a caller who opted out - and nothing has to
    be reset that this call did not set.

    Args:
        authenticated_opt_out: Whether the call proved an intent to skip billing.
        usage_billable: The decorator argument the call was made with.

    Returns:
        The token to reset once the call is recorded, or None when this call
        bound nothing.
    """
    if usage_billing_suppressed.get():
        return None
    if usage_billable and not authenticated_opt_out:
        return None

    return usage_billing_suppressed.set(True)


def bind_workflow_preview(usage_workflow_preview: bool) -> Optional[Token[bool]]:
    """Publish preview for nested usage rows, unless it already is published.

    Once a parent marked the run as preview, a nested decorator cannot clear
    it. A call that is not itself a preview leaves an inherited flag alone.

    Args:
        usage_workflow_preview: The decorator argument the call was made with.

    Returns:
        The token to reset once the call is recorded, or None when this call
        bound nothing.
    """
    if usage_workflow_is_preview.get():
        return None
    if not usage_workflow_preview:
        return None

    return usage_workflow_is_preview.set(True)


def _non_empty_model_id(value: Any) -> Optional[str]:
    if value is None:
        return None
    model_id = str(value).strip()
    if not model_id:
        return None
    return model_id


def get_model_id_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    """Resolve the usage ``resource_id``.

    Caller-supplied ids (request / kwargs) beat ``self.model_id``. Some classes
    store a de-aliased or rewritten id on the instance (vLLM Qwen, TrOCR);
    promoting that field would split usage history at upgrade.
    """
    if "self" in func_kwargs:
        _self = func_kwargs["self"]
        dataset_id = getattr(_self, "dataset_id", None)
        if dataset_id:
            model_id = str(dataset_id)
            version_id = getattr(_self, "version_id", None)
            if version_id:
                model_id += f"/{version_id}"
            return model_id
    model_id = _non_empty_model_id(func_kwargs.get("model_id"))
    if model_id:
        return model_id
    nested_kwargs = func_kwargs.get("kwargs")
    if isinstance(nested_kwargs, dict):
        model_id = _non_empty_model_id(nested_kwargs.get("model_id"))
        if model_id:
            return model_id
    for request_key in ("inference_request", "request", "workflow_request"):
        request = func_kwargs.get(request_key)
        model_id = _non_empty_model_id(getattr(request, "model_id", None))
        if model_id:
            return model_id
    if "self" in func_kwargs:
        return _non_empty_model_id(getattr(func_kwargs["self"], "model_id", None))
    return None


def get_model_api_key_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    api_key = func_kwargs.get("api_key")
    if api_key:
        return api_key
    nested_kwargs = func_kwargs.get("kwargs")
    if isinstance(nested_kwargs, dict) and nested_kwargs.get("api_key"):
        return nested_kwargs["api_key"]
    for request_key in ("inference_request", "request", "workflow_request"):
        request = func_kwargs.get(request_key)
        api_key = getattr(request, "api_key", None)
        if api_key:
            return api_key
    if "self" in func_kwargs:
        _self = func_kwargs["self"]
        api_key = getattr(_self, "api_key", None) or getattr(_self, "_api_key", None)
        if api_key:
            return api_key
    return None


def get_model_descriptor_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Optional[ModelDescriptor]:
    """Resolve the Roboflow architecture / variant / task behind a model call.

    Prefer the labels bound onto the instance at load time. Fall back to the
    process-local map keyed by model id. Asking the model registry would be a
    network call on the inference hot path. A model whose descriptor was never
    recorded is reported without one.
    """
    model = func_kwargs.get("self")
    if model is not None:
        architecture = getattr(model, "model_architecture", None)
        if architecture:
            variant = getattr(model, "model_variant", None)
            task_type = getattr(model, "task_type", None)
            return ModelDescriptor(
                architecture=str(architecture),
                variant=str(variant) if variant else None,
                task_type=str(task_type) if task_type else None,
                latency_ms=getattr(model, "model_latency_ms", None),
            )

    return get_recorded_model_descriptor(get_model_id_from_kwargs(func_kwargs))


def get_model_resource_details_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve model metadata with request-origin usage attribution.

    Args:
        func_kwargs (Dict[str, Any]): Bound model call arguments and request payload.

    Returns:
        Dict[str, Any]: Model metadata using the caller's source when available,
        falling back to the model call's source outside a tagged request.
    """
    resource_details = {}
    # A model decorator nested under an HTTP handler never sees the query
    # string, so a tag that arrived there reaches it only as request context.
    source = (
        usage_source_tags.get().get("source")
        or _meaningful_source(_lookup_in_func_kwargs(func_kwargs, "source"))
        or _source_tag_on_bound_requests(func_kwargs, "source")
    )
    if source is not None:
        resource_details["source"] = source
    model = func_kwargs.get("self")
    task_type = getattr(model, "task_type", None) if model is not None else None
    model_descriptor = get_model_descriptor_from_kwargs(func_kwargs)
    if model_descriptor:
        resource_details["model_architecture"] = model_descriptor.architecture
        if model_descriptor.latency_ms is not None:
            resource_details["model_latency_ms"] = float(model_descriptor.latency_ms)
        if model_descriptor.variant:
            resource_details["model_variant"] = model_descriptor.variant
        if not task_type:
            task_type = model_descriptor.task_type

    if task_type:
        resource_details["task_type"] = str(task_type)
    # Only the configured canvas, never the observed one. Rows aggregate over
    # calls that may each see a different upload, and resource details merge
    # last-write-wins, so a size that varies per call would be attributed to
    # every frame in the row. Per-call size is reported as megapixel buckets.
    fixed_input_hw = get_fixed_model_input_hw(func_kwargs.get("self"))
    if fixed_input_hw:
        resource_details["model_input_height"] = fixed_input_hw[0]
        resource_details["model_input_width"] = fixed_input_hw[1]
    return resource_details


def _as_image_sequence(value: Any) -> Any:
    """Normalize a workflow Batch of images to a list for frame counting.

    ``Batch`` is sized and iterable but is not a list/tuple, so
    ``count_inference_images`` would otherwise treat a multi-image batch as
    a single frame.
    """
    if isinstance(value, Batch):
        return list(value)
    return value


def _compare_request_images(request: Any) -> Optional[List[Any]]:
    """Imagery carried by a CLIP/PE compare request, which has no ``image``.

    Compare requests hold their images under ``subject`` / ``prompt``; each
    side participates only when its ``*_type`` says it is an image.
    """
    images = []
    if getattr(request, "subject_type", None) == "image":
        subject = getattr(request, "subject", None)
        if subject is not None:
            images.append(subject)
    if getattr(request, "prompt_type", None) == "image":
        prompt = getattr(request, "prompt", None)
        if isinstance(prompt, dict):
            images.extend(prompt.values())
        elif isinstance(prompt, (list, tuple)):
            images.extend(prompt)
        elif prompt is not None:
            images.append(prompt)
    return images or None


def get_model_image_from_kwargs(func_kwargs: Dict[str, Any]) -> Any:
    if "image" in func_kwargs:
        return _as_image_sequence(func_kwargs["image"])
    if "images" in func_kwargs:
        return _as_image_sequence(func_kwargs["images"])
    nested_kwargs = func_kwargs.get("kwargs")
    if isinstance(nested_kwargs, dict) and "image" in nested_kwargs:
        return _as_image_sequence(nested_kwargs["image"])
    if isinstance(nested_kwargs, dict) and "images" in nested_kwargs:
        return _as_image_sequence(nested_kwargs["images"])
    for request_key in ("inference_request", "request"):
        request = func_kwargs.get(request_key)
        image = getattr(request, "image", None)
        if image is not None:
            return image
        compare_images = _compare_request_images(request)
        if compare_images is not None:
            return compare_images
    return None


def get_model_frames_and_input_hw(
    func_kwargs: Dict[str, Any],
) -> Tuple[int, Optional[Tuple[int, int]]]:
    """Frames recorded for one model call, and the input resolution to attribute
    them to.

    The frame count comes from the request rather than from the preprocessed
    tensor: preprocessing pads the batch dimension up to a fixed model batch size
    when ``FIX_BATCH_SIZE`` is set, and that padding is not part of what the
    caller asked for. The tensor batch size is only a fallback for calls whose
    images are not introspectable.
    """
    model = func_kwargs.get("self")
    measured_hw, measured_frames = consume_measured_model_input()

    frames = count_inference_images(get_model_image_from_kwargs(func_kwargs))
    if frames <= 0 and measured_frames:
        frames = measured_frames
    if frames <= 0:
        # No imagery anywhere in the call (text-only embeds). One frame is
        # still billed, but crediting the model's visual canvas to it would
        # fabricate image-resolution telemetry — leave the bucket unknown
        # unless the call explicitly published a size (SAM2/SAM3 cache-hit
        # embed_image with image=None).
        if measured_hw is None:
            return 1, None

        return 1, resolve_model_input_hw(model, measured_hw=measured_hw)

    return frames, resolve_model_input_hw(model, measured_hw=measured_hw)


def get_model_megapixel_buckets(
    *,
    frames: int,
    input_hw: Optional[Tuple[int, int]],
    execution_duration: float,
    inference_test_run: bool = False,
) -> Dict[str, Dict[str, Any]]:
    if inference_test_run:
        return {}
    height, width = input_hw if input_hw else (None, None)
    return build_megapixel_buckets(
        height=height,
        width=width,
        frames=frames,
        execution_duration=execution_duration,
    )


def record_fixed_model_input_for_request(model: Any, request: Any = None) -> None:
    """Publish a model's fixed input size for usage telemetry on a request call.

    Use this for entrypoints that decorate ``infer_from_request`` (rather than
    ``BaseInference.infer``), so they never hit the preprocess hook that normally
    records measured tensor size. The model's configured/fixed size is preferred
    over native upload resolution.
    """
    clear_measured_model_input()
    input_hw = resolve_model_input_hw(model)
    if input_hw is None:
        return
    record_measured_model_hw(
        height=input_hw[0],
        width=input_hw[1],
        frames=count_inference_images(getattr(request, "image", None)),
    )


def get_source_info_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    # source_info can arrive as a direct kwarg (request-category HTTP handlers),
    # nested under the catch-all kwargs of a model's infer(self, image, **kwargs),
    # or as an attribute of the request object passed to infer_from_request.
    source_info = None
    if "source_info" in func_kwargs:
        source_info = func_kwargs["source_info"]
    elif "kwargs" in func_kwargs and isinstance(func_kwargs["kwargs"], dict):
        source_info = func_kwargs["kwargs"].get("source_info")
    if not source_info:
        for request_key in ("inference_request", "request", "workflow_request"):
            request = func_kwargs.get(request_key)
            if request is not None and hasattr(request, "source_info"):
                source_info = request.source_info
                if source_info:
                    break
    return _meaningful_source(source_info) or usage_source_tags.get().get("source_info")


def get_resource_details_from_workflow_json(
    workflow_json: Dict[str, Any],
) -> List[str]:
    return [
        f"{step.get('type', 'unknown')}:{step.get('name', 'unknown')}"
        for step in workflow_json.get("steps", [])
        if isinstance(step, dict)
    ]


def get_workflow_resource_details_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    if "workflow" not in func_kwargs:
        return {}

    workflow: CompiledWorkflow = func_kwargs["workflow"]
    if not hasattr(workflow, "workflow_json"):
        return {}
    if not isinstance(workflow.workflow_json, dict):
        logger.debug("Got non-dict workflow JSON, '%s'", workflow.workflow_json)
        return {}

    return {
        "steps": get_resource_details_from_workflow_json(
            workflow_json=workflow.workflow_json,
        )
    }


def get_workflow_api_key_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    if "workflow" not in func_kwargs:
        return None

    workflow: CompiledWorkflow = func_kwargs["workflow"]
    if not hasattr(workflow, "init_parameters"):
        return None
    if not isinstance(workflow.init_parameters, dict):
        logger.debug(
            "Got non-dict workflow init parameters, '%s'", workflow.init_parameters
        )
        return None

    return workflow.init_parameters.get("workflows_core.api_key")


def get_workflow_block_resource_id_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Optional[str]:
    """Billing identity the block published for itself when it was assembled.

    Blocks own this because only they know what makes two invocations the same
    resource - a custom Python block keys on its code, not on the step or the
    author-chosen block type.
    """
    block = func_kwargs.get("self")
    if block is None:
        return None
    resource_id = getattr(block, "_usage_resource_id", None)
    if not resource_id:
        return None
    return str(resource_id)


def get_workflow_block_api_key_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Optional[str]:
    """API key the block was constructed with.

    Blocks receive the workflow's key as an init parameter, so there is no
    per-call key that could be more current than it.
    """
    block = func_kwargs.get("self")
    if block is None:
        return None
    api_key = getattr(block, "_api_key", None)
    if not api_key:
        return None
    return str(api_key)


def get_workflow_block_resource_details_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Describe the block behind a ``workflow_block`` row.

    ``step_name`` and ``block_type`` are metadata, not part of the identity:
    rows aggregate by resource id, so for a snippet used by several steps only
    the most recently recorded pair is kept.
    """
    block = func_kwargs.get("self")
    if block is None:
        return {}

    resource_details = {}
    block_kind = getattr(block, "_usage_block_kind", None)
    if block_kind:
        resource_details["block_kind"] = str(block_kind)
    block_type = getattr(block, "_workflow_step_type", None) or getattr(
        block, "_usage_block_type", None
    )
    if block_type:
        resource_details["block_type"] = str(block_type)
    step_name = getattr(block, "_workflow_step_name", None)
    if step_name:
        resource_details["step_name"] = str(step_name)

    return resource_details


def _count_batch_elements(value: Any) -> int:
    """Leaf elements of a possibly nested ``Batch``.

    A block running at dimensionality >= 2 (say, downstream of a crop) receives
    a ``Batch`` of ``Batch``, so the outer length is the number of parent
    elements, not the number of items the block was handed.
    """
    if not isinstance(value, Batch):
        return 1
    return sum(_count_batch_elements(element) for element in value)


def get_workflow_block_frames_from_kwargs(func_kwargs: Dict[str, Any]) -> int:
    """Batch elements handed to one ``run()`` call.

    Batch-oriented blocks are given the whole batch in a single call, so
    counting invocations would under-report them against blocks the engine
    calls once per element.
    """
    block_kwargs = func_kwargs.get("block_kwargs")
    if not isinstance(block_kwargs, dict):
        return 1

    batch_sizes = [
        _count_batch_elements(value)
        for value in block_kwargs.values()
        if isinstance(value, Batch)
    ]
    if not batch_sizes:
        return 1

    return max(max(batch_sizes), 1)


def resolve_workflow_block_execution(
    execution_duration: float,
) -> Tuple[float, Dict[str, Any]]:
    """Prefer the duration the block measured over the decorator's wall clock.

    A block executed in a remote sandbox spends part of the decorated call on
    input serialization and the network round trip, which is not time the block
    itself ran. Where the number came from is reported alongside it so the
    usage API can tell a measured runtime from a fallback estimate.

    Args:
        execution_duration: Wall clock measured by the usage decorator.

    Returns:
        Duration to bill, and resource details describing its origin.
    """
    measured_execution = consume_measured_block_execution()
    if measured_execution is None:
        fallback_details = {
            "duration_source": BLOCK_DURATION_SOURCE_DECORATOR_WALL_CLOCK,
        }
        return execution_duration, fallback_details

    execution_details = {"duration_source": measured_execution.source}
    execution_mode = EXECUTION_MODE_BY_DURATION_SOURCE.get(measured_execution.source)
    if execution_mode:
        execution_details["execution_mode"] = execution_mode

    return measured_execution.duration, execution_details


def get_request_api_key_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    if "inference_request" in func_kwargs:
        inference_request = func_kwargs["inference_request"]
        if hasattr(inference_request, "api_key"):
            return inference_request.api_key
    if "api_key" in func_kwargs:
        return func_kwargs["api_key"]
    if "workflow_request" in func_kwargs:
        workflow_request = func_kwargs["workflow_request"]
        if hasattr(workflow_request, "api_key"):
            return workflow_request.api_key
    return None


def get_request_resource_id_from_kwargs(func_kwargs: Dict[str, Any]) -> Optional[str]:
    if "inference_request" in func_kwargs:
        inference_request = func_kwargs["inference_request"]
        if hasattr(inference_request, "dataset_id") and hasattr(
            inference_request, "version_id"
        ):
            dataset_id = inference_request.dataset_id
            version_id = inference_request.version_id
            if version_id:
                return f"{dataset_id}/{version_id}"
            return str(dataset_id)
        if hasattr(inference_request, "model_id"):
            return str(inference_request.model_id)
    if "request" in func_kwargs:
        request = func_kwargs["request"]
        if hasattr(request, "model_id"):
            return str(request.model_id)
    if "dataset_id" in func_kwargs and "version_id" in func_kwargs:
        dataset_id = func_kwargs["dataset_id"]
        version_id = func_kwargs["version_id"]
        if version_id:
            return f"{dataset_id}/{version_id}"
        return str(dataset_id)
    if "workflow_id" in func_kwargs and func_kwargs["workflow_id"]:
        return str(func_kwargs["workflow_id"])
    if "workflow_request" in func_kwargs:
        workflow_request = func_kwargs["workflow_request"]
        if hasattr(workflow_request, "workflow_id"):
            return str(workflow_request.workflow_id)
    if "self" in func_kwargs:
        _self = func_kwargs["self"]
        if hasattr(_self, "dataset_id") and hasattr(_self, "version_id"):
            dataset_id = _self.dataset_id
            version_id = _self.version_id
            if version_id:
                return f"{dataset_id}/{version_id}"
            return str(dataset_id)
        if hasattr(_self, "model_id"):
            return str(_self.model_id)
        if hasattr(_self, "endpoint"):
            return str(_self.endpoint)
    return None


def get_request_resource_details_from_kwargs(
    func_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    resource_details = {}
    if "workflow_request" in func_kwargs:
        workflow_request = func_kwargs["workflow_request"]
        if hasattr(workflow_request, "specification") and isinstance(
            workflow_request.specification, dict
        ):
            resource_details["steps"] = get_resource_details_from_workflow_json(
                workflow_json=workflow_request.specification,
            )
    source = _source_tag_bound_to_handler(
        func_kwargs, "source"
    ) or _source_tag_on_bound_requests(func_kwargs, "source")
    if source is not None:
        resource_details["source"] = source
    model_id = getattr(func_kwargs.get("inference_request"), "model_id", None)
    if isinstance(model_id, str) and model_id.startswith("sam3/"):
        resource_details["execution_mode"] = SAM3_EXEC_MODE
    return resource_details


# Same shape the batch service validates; the id is copied into usage rows.
BATCH_BILLING_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")

usage_batch_billing_context: ContextVar[Optional[str]] = ContextVar(
    "usage_batch_billing_context", default=None
)

# Raw ``billing_context`` query value of the current HTTP request. Set by the
# HTTP middleware so handlers that do not bind ``request`` (workflow and
# ``/infer/*`` routes) still see it; trusted only after the secret check below.
request_billing_context_query: ContextVar[Optional[str]] = ContextVar(
    "request_billing_context_query", default=None
)


def read_batch_billing_context(
    func: Callable[..., Any], args: Any, kwargs: Dict[str, Any]
) -> Optional[str]:
    """Read a batch rate authenticated by the internal service secret.

    The context is read from the bound ``request`` query parameters when the
    handler binds ``request``, and otherwise from the raw query value the HTTP
    middleware captured, so every usage-reported route honours it.

    Args:
        func: Decorated request handler.
        args: Positional handler arguments.
        kwargs: Keyword handler arguments.

    Returns:
        Canonical JSON context, or None for ordinary or unauthenticated calls.

    Raises:
        ValueError: The authenticated context is not a ``batch-v1`` context
            with an image or video media, a multiplier in (0, 1] and, when
            present, a well-formed ``jobId``.
    """
    if "countinference" not in get_signature(func).parameters:
        return None

    bound = collect_func_params(func, args, kwargs)
    if not service_secret_is_valid(bound.get("service_secret")):
        return None

    request = bound.get("request")
    query = getattr(request, "query_params", None)
    if query is not None:
        raw = query.get("billing_context")
    else:
        raw = request_billing_context_query.get()
    if raw is None:
        return None

    try:
        context = json.loads(raw)
        multiplier = context["multiplier"]
        valid = (
            context.get("version") == "batch-v1"
            and context.get("media") in ("image", "video")
            and type(multiplier) in (int, float)
            # Comparisons reject NaN and infinities without converting huge ints.
            and 0 < multiplier <= 1
        )
        job_id = context.get("jobId")
        job_id_valid = job_id is None or (
            isinstance(job_id, str)
            and BATCH_BILLING_JOB_ID.fullmatch(job_id) is not None
        )
        if not valid or not job_id_valid:
            raise ValueError("Invalid batch billing context")

        fields = {
            "version": "batch-v1",
            "media": context["media"],
            "multiplier": multiplier,
        }
        if job_id is not None:
            # Usage is aggregated per context, so the id keeps each job's usage apart.
            fields["jobId"] = job_id

        canonical = json.dumps(fields, sort_keys=True)
        return canonical
    except (ValueError, TypeError, KeyError):
        raise ValueError("Invalid authenticated batch billing context") from None
