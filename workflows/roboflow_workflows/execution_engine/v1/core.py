import inspect
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Set, Union

from packaging.version import Version
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.configuration import ensure_process_configuration_matches
from roboflow_workflows.environment import WORKFLOWS_STEP_EXECUTION_MODE
from roboflow_workflows.errors import (
    RuntimeInputError,
    WorkflowEnvironmentConfigurationError,
)
from roboflow_workflows.execution_engine.entities.engine import BaseExecutionEngine
from roboflow_workflows.execution_engine.entities.types import IMAGE_KIND
from roboflow_workflows.execution_engine.profiling.core import (
    NullWorkflowsProfiler,
    WorkflowsProfiler,
)
from roboflow_workflows.execution_engine.v1.compiler.core import (
    compile_workflow,
    get_effective_custom_python_sandbox,
)
from roboflow_workflows.execution_engine.v1.compiler.entities import CompiledWorkflow
from roboflow_workflows.execution_engine.v1.compiler.utils import (
    deduce_blocks_dependencies,
    get_last_chunk_of_selector,
    is_input_selector,
)
from roboflow_workflows.execution_engine.v1.executor.core import (
    close_workflow_blocks,
    flush_stream_pipeline_workflow,
    prepare_close_workflow_blocks,
    run_workflow,
)
from roboflow_workflows.execution_engine.v1.executor.runtime_input_assembler import (
    assemble_runtime_parameters,
)
from roboflow_workflows.execution_engine.v1.executor.runtime_input_validator import (
    validate_runtime_input,
)
from roboflow_workflows.execution_engine.v1.step_error_handlers import (
    legacy_step_error_handler,
)
from roboflow_workflows.prototypes.block import (
    DependentResource,
    DependentResourceType,
    ModelExecutionLocation,
    ModelRequiredAction,
    StepExecutionMode,
    is_workflow_selector,
)
from roboflow_workflows.prototypes.image_codec import ImageCodec
from roboflow_workflows.prototypes.model_registration import model_registration_key
from roboflow_workflows.prototypes.models_provider import ModelsProvider
from roboflow_workflows.prototypes.observer import (
    NULL_EXECUTION_OBSERVER,
    ExecutionObserver,
)
from roboflow_workflows.prototypes.workspace_resolver import NULL_WORKSPACE_RESOLVER

logger = get_logger(__name__)

EXECUTION_ENGINE_V1_VERSION = Version("1.21.0")

DEFAULT_WORKFLOWS_STEP_ERROR_HANDLER = os.getenv(
    "DEFAULT_WORKFLOWS_STEP_ERROR_HANDLER", "legacy"
)

REGISTERED_STEP_ERROR_HANDLERS = {
    "legacy": legacy_step_error_handler,
}


class _OmittedStepErrorHandler:
    """Sentinel type: caller did not pass a ``step_error_handler`` argument.

    Distinct from ``None`` (explicit "no handler"), any string or callable.
    A host bind hook uses it to distinguish "omitted" from "explicit" and
    substitute its own default; if no hook fires it collapses to
    ``DEFAULT_WORKFLOWS_STEP_ERROR_HANDLER``.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "OMITTED_STEP_ERROR_HANDLER"


OMITTED_STEP_ERROR_HANDLER = _OmittedStepErrorHandler()


# The ONLY key the process-consistency check looks at. Deliberately NOT
# `_retrieve_init_parameter`, which falls back to the BARE name and invokes
# callables: a plugin's own `configuration` init parameter - bare, or under
# its own namespace such as `my_plugin.configuration` or
# `dynamic_workflows_blocks.configuration` - is a supported, pre-existing path
# (`steps_initialiser.py:124-133`; a plugin picks its BLOCKS_SOURCE freely,
# `blocks_loader.py:297`) and must pass through untouched. Generated dynamic
# blocks request only `block_scaffolding.DYNAMIC_BLOCK_INIT_PARAMETERS`, so no
# dynamic-block key is reserved either (round-2 defect 1, round-3 defect 4).
CONFIGURATION_INIT_PARAMETER_KEY = "workflows_core.configuration"

PRE_INIT_SUPPORTED_DEPENDENCIES = {DependentResourceType.ROBOFLOW_PLATFORM_MODEL}


def _parse_dependencies_pre_init(
    dependencies_pre_init: List[str],
) -> Set[DependentResourceType]:
    supported_values = [t.value for t in PRE_INIT_SUPPORTED_DEPENDENCIES]
    parsed = set()
    for raw_value in dependencies_pre_init:
        try:
            resource_type = DependentResourceType(str(raw_value).replace("-", "_"))
        except ValueError:
            raise WorkflowEnvironmentConfigurationError(
                public_message=f"`dependencies_pre_init` contains unrecognised value "
                f"'{raw_value}'. Supported values: {supported_values}.",
                context="workflow_compilation | engine_initialisation",
            )
        if resource_type not in PRE_INIT_SUPPORTED_DEPENDENCIES:
            raise WorkflowEnvironmentConfigurationError(
                public_message=f"`dependencies_pre_init` value '{raw_value}' is not "
                f"supported for pre-loading. Supported values: {supported_values}.",
                context="workflow_compilation | engine_initialisation",
            )
        parsed.add(resource_type)
    return parsed


def _retrieve_init_parameter(
    init_parameters: Dict[str, Any], parameter_name: str
) -> Optional[Any]:
    for key in (f"workflows_core.{parameter_name}", parameter_name):
        if key in init_parameters:
            value = init_parameters[key]
            return value() if callable(value) else value
    return None


def _retrieve_step_execution_mode(
    init_parameters: Dict[str, Any],
) -> StepExecutionMode:
    # Mirrors what blocks receive from the steps initialiser: an explicit
    # init parameter wins, otherwise the environment default applies.
    value = _retrieve_init_parameter(
        init_parameters=init_parameters, parameter_name="step_execution_mode"
    )
    if value is None:
        value = WORKFLOWS_STEP_EXECUTION_MODE
    if isinstance(value, StepExecutionMode):
        return value
    return StepExecutionMode(value)


def _resolve_execution_observer(
    init_parameters: Dict[str, Any],
) -> ExecutionObserver:
    """Resolve the observer once and republish it for every consumer.

    Three lookup rules have to agree and, left alone, do not:

    * ``_retrieve_init_parameter`` accepts ``workflows_core.execution_observer``
      *or* the bare name, and calls the value when it is callable - so a host
      may legitimately bind a factory, or bind without a namespace.
    * ``retrieve_init_parameter_values`` gives a block whatever object is under
      ``<block source>.execution_observer``, without calling it.
    * ``REGISTERED_INITIALIZERS`` defaults are namespaced to ``workflows_core.*``
      by ``load_core_blocks_initializers``, which is a different namespace from
      ``dynamic_workflows_blocks`` - not a fallback for it.

    So a bare binding would leave dynamic blocks with the null observer, and a
    factory would hand them the function itself. Resolving here and writing the
    resolved object back under both namespaced keys makes all three agree, and
    calls a factory exactly once per engine.

    ``init_parameters`` is the engine's PRIVATE copy (see ``init``), never the
    caller's dictionary: writing a resolved factory result into a dictionary
    the caller reuses would hand every later engine this one's observer.

    A host that deliberately wants a *different* observer for custom-Python
    blocks keeps that: an explicit ``dynamic_workflows_blocks.execution_observer``
    is resolved separately and wins for those blocks.
    """
    dynamic_key = "dynamic_workflows_blocks.execution_observer"
    dynamic_override = init_parameters.get(dynamic_key)
    if callable(dynamic_override):
        dynamic_override = dynamic_override()
    observer = _retrieve_init_parameter(
        init_parameters=init_parameters, parameter_name="execution_observer"
    )
    if observer is None:
        observer = NULL_EXECUTION_OBSERVER
    init_parameters["workflows_core.execution_observer"] = observer
    init_parameters[dynamic_key] = (
        dynamic_override if dynamic_override is not None else observer
    )
    return observer


def _is_eligible_for_generic_preloading(
    dependency: DependentResource,
    step_execution_mode: StepExecutionMode,
) -> bool:
    """True for declarations the generic model-manager preloader may register.

    Excludes non-model resources, declarations marked `preloadable=False`
    (blocks that load and own their model in-process), ACCESS-only usage,
    remote-only execution, and `ENVIRONMENT_DEFINED` execution when the
    effective step execution mode is not LOCAL. Checked before any input is
    resolved, so an ineligible declaration never reaches the model manager.
    """
    if dependency.resource_type is not DependentResourceType.ROBOFLOW_PLATFORM_MODEL:
        return False
    metadata = dependency.metadata
    if not metadata.preloadable:
        return False
    if metadata.required_action is not ModelRequiredAction.EXECUTION:
        return False
    if metadata.execution_location is ModelExecutionLocation.REMOTE:
        return False
    if (
        metadata.execution_location is ModelExecutionLocation.ENVIRONMENT_DEFINED
        and step_execution_mode is not StepExecutionMode.LOCAL
    ):
        return False
    return True


def _verify_pre_loaded_models_presence(
    model_manager: ModelsProvider, expected_model_ids: Set[str]
) -> None:
    # Registration happens sequentially without capacity reservation — a
    # size/memory-bounded model manager may evict earlier entries while
    # loading later ones. Eviction is not an error (models lazily re-load at
    # execution time), but it silently defeats the purpose of pre-loading, so
    # it deserves a warning.
    missing_model_ids = [
        model_id
        for model_id in sorted(expected_model_ids)
        if model_id not in model_manager
    ]
    if missing_model_ids:
        logger.warning(
            "Pre-loading of workflow dependencies registered models %s, but they "
            "are no longer present in the model manager — most likely evicted by "
            "the manager's size or memory limits while subsequent models were "
            "loading. The workflow will lazily re-load them at execution time.",
            missing_model_ids,
        )


def _pre_load_roboflow_platform_models(
    dependencies: List[DependentResource],
    model_manager: ModelsProvider,
    api_key: Optional[str],
    step_execution_mode: StepExecutionMode,
) -> List[DependentResource]:
    """Registers concrete Roboflow platform models in the model manager.

    Returns dependencies whose model id is an `$inputs.<name>` selector — they
    can only be resolved on the first run, once runtime parameters are known.
    `$steps.<name>.<property>` references are dropped (never statically
    resolvable) and so are declarations the generic preloader must not
    register (see `_is_eligible_for_generic_preloading`).
    """
    pending, loaded_model_ids = [], set()
    for dependency in dependencies:
        if not _is_eligible_for_generic_preloading(
            dependency=dependency, step_execution_mode=step_execution_mode
        ):
            continue
        metadata = dependency.metadata
        if metadata.requires_runtime_resolution():
            if is_input_selector(selector_or_value=metadata.model_id):
                pending.append(dependency)
            continue
        registration_kwargs = metadata.model_registration_kwargs or {}
        registration_key = model_registration_key(
            metadata.model_id,
            required_capabilities=registration_kwargs.get("required_capabilities"),
            output_type=registration_kwargs.get("output_type", "feature_vector"),
        )
        if registration_key in loaded_model_ids:
            continue

        loaded_model_ids.add(registration_key)
        model_manager.add_model(
            model_id=metadata.model_id,
            api_key=api_key,
            **registration_kwargs,
        )
    if loaded_model_ids:
        _verify_pre_loaded_models_presence(
            model_manager=model_manager, expected_model_ids=loaded_model_ids
        )
    return pending


def _resolve_and_pre_load_runtime_dependencies(
    pending_dependencies: List[DependentResource],
    runtime_parameters: Dict[str, Any],
    model_manager: ModelsProvider,
    api_key: Optional[str],
    step_execution_mode: StepExecutionMode,
) -> None:
    loaded_model_ids = set()
    for dependency in pending_dependencies:
        if not _is_eligible_for_generic_preloading(
            dependency=dependency, step_execution_mode=step_execution_mode
        ):
            continue
        if not is_input_selector(selector_or_value=dependency.metadata.model_id):
            # Safeguard: only `$inputs.<name>` references are resolvable here.
            # Without it, a `$steps.<name>.<property>` entry would take its
            # last chunk and could accidentally match an unrelated input.
            continue
        input_name = get_last_chunk_of_selector(selector=dependency.metadata.model_id)
        resolved_value = runtime_parameters.get(input_name)
        if not isinstance(resolved_value, str) or not resolved_value:
            continue
        if is_workflow_selector(resolved_value):
            continue
        model_id_resolver = dependency.metadata.model_id_resolver
        if model_id_resolver is not None:
            # Declarations of synthesized ids (e.g. `clip/<version>`) attach a
            # resolver turning the substituted input value into the final id.
            try:
                resolved_value = model_id_resolver(resolved_value)
            except Exception as error:
                raise RuntimeInputError(
                    public_message=f"Could not resolve model id of dependent resource "
                    f"declared as `{dependency.metadata.model_id}` while pre-loading "
                    f"workflow dependencies - value `{resolved_value}` submitted for "
                    f"input `{input_name}` is invalid. Details: {error}",
                    context="workflow_execution | runtime_input_validation",
                    inner_error=error,
                ) from error
            if resolved_value is None:
                # Resolver declared the value statically unresolvable (the
                # final id depends on more than this one input) — skip
                # pre-loading and let execution resolve it.
                continue
        registration_kwargs = dependency.metadata.model_registration_kwargs or {}
        registration_key = model_registration_key(
            resolved_value,
            required_capabilities=registration_kwargs.get("required_capabilities"),
            output_type=registration_kwargs.get("output_type", "feature_vector"),
        )
        if registration_key in loaded_model_ids:
            continue

        loaded_model_ids.add(registration_key)
        model_manager.add_model(
            model_id=resolved_value,
            api_key=api_key,
            **registration_kwargs,
        )
    if loaded_model_ids:
        _verify_pre_loaded_models_presence(
            model_manager=model_manager, expected_model_ids=loaded_model_ids
        )


def _mirror_dynamic_block_parameters(
    init_parameters: Dict[str, Union[Any, Callable[[None], Any]]],
) -> None:
    """Copy the init parameters dynamic blocks need into their own namespace.

    Generated blocks carry `block_source = "dynamic_workflows_blocks"`
    (`dynamic_blocks/entities.BLOCK_SOURCE`), and
    `retrieve_init_parameter_values` does NOT fall back from a plugin namespace
    to `workflows_core.*` - `load_core_blocks_initializers` registers the core
    defaults only under `workflows_core.`. Anything a dynamic block declares in
    `get_init_parameters()` has to be mirrored here, which is why `api_key`
    already was. Operates on the engine's PRIVATE copy of init_parameters (see
    `init`), never on a caller's dictionary.
    """
    init_parameters["dynamic_workflows_blocks.api_key"] = init_parameters.get(
        "dynamic_workflows_blocks.api_key",
        init_parameters.get("workflows_core.api_key"),
    )
    init_parameters["dynamic_workflows_blocks.workspace_resolver"] = (
        init_parameters.get(
            "dynamic_workflows_blocks.workspace_resolver",
            init_parameters.get(
                "workflows_core.workspace_resolver", NULL_WORKSPACE_RESOLVER
            ),
        )
    )
    init_parameters["dynamic_workflows_blocks.custom_python_sandbox"] = (
        get_effective_custom_python_sandbox(init_parameters)
    )


def _bind_image_codec_to_deserializers(
    kinds_deserializers: Dict[str, Callable[..., Any]],
    image_codec: ImageCodec,
) -> Dict[str, Callable[..., Any]]:
    """Return a COPY of the map with the image deserializer bound to `image_codec`.

    A copy, not a mutation: `compile_workflow_graph` serves `kinds_deserializers`
    out of `COMPILATION_CACHE` (`compiler/core.py:124-128`), so mutating it would
    hand one engine's codec to every later engine compiled from the same
    definition.

    A plugin may register its own image-kind deserializer with the historic
    3-argument signature; binding a keyword it does not accept would raise at run
    time, so such a deserializer is left exactly as it is.
    """
    deserializer = kinds_deserializers.get(IMAGE_KIND.name)
    if deserializer is None:
        return kinds_deserializers
    try:
        signature = inspect.signature(deserializer)
    except (TypeError, ValueError):
        return kinds_deserializers
    accepts_codec = "image_codec" in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if not accepts_codec:
        return kinds_deserializers
    bound = dict(kinds_deserializers)
    bound[IMAGE_KIND.name] = partial(deserializer, image_codec=image_codec)
    return bound


class ExecutionEngineV1(BaseExecutionEngine):

    @classmethod
    def init(
        cls,
        workflow_definition: dict,
        init_parameters: Optional[Dict[str, Any]] = None,
        max_concurrent_steps: int = 1,
        prevent_local_images_loading: bool = False,
        workflow_id: Optional[str] = None,
        profiler: Optional[WorkflowsProfiler] = None,
        executor: Optional[ThreadPoolExecutor] = None,
        step_error_handler: Optional[
            Union[str, Callable[[str, Exception], None], _OmittedStepErrorHandler]
        ] = OMITTED_STEP_ERROR_HANDLER,
        dependencies_pre_init: Optional[List[str]] = None,
        run_single_step_waves_inline: bool = False,
    ) -> "ExecutionEngineV1":
        # The engine mutates this dict (dynamic-block mirrors below) and the
        # compiled workflow retains it. Work on a private copy so a caller that
        # reuses its dictionary across engines never sees, or re-supplies, a
        # value this engine derived.
        init_parameters = dict(init_parameters or {})
        # Raw-ModelManager compatibility: if the effective model_manager
        # exposes a class-level ``__workflows_bind__``, let the host fill the
        # missing ``workflows_core.*`` services into the private dictionary
        # BEFORE configuration validation, dynamic-block mirroring, observer
        # resolution, compilation and preloading. Namespaced key wins over
        # the bare name (including an explicit ``None`` - disables the hook);
        # lookup is on the TYPE (walks MRO) so a permissive ``MagicMock`` or
        # instance-only attribute does not opt in. Callable values are NOT
        # invoked: block-initializer semantics stay unchanged.
        if "workflows_core.model_manager" in init_parameters:
            effective_model_manager = init_parameters["workflows_core.model_manager"]
        else:
            effective_model_manager = init_parameters.get("model_manager")
        bind_hook = (
            getattr(type(effective_model_manager), "__workflows_bind__", None)
            if effective_model_manager is not None
            else None
        )
        if bind_hook is not None:
            step_error_handler = bind_hook(
                effective_model_manager, init_parameters, step_error_handler
            )
        # Sentinel collapse only after the hook had its chance. Explicit
        # ``None``, callable, or string values retain their identity.
        if isinstance(step_error_handler, _OmittedStepErrorHandler):
            step_error_handler = DEFAULT_WORKFLOWS_STEP_ERROR_HANDLER
        # Before compilation, so a warm COMPILATION_CACHE (compiler/core.py:64)
        # cannot skip the check with it. The configuration is process-wide; a
        # per-engine object that differs anywhere means the process is
        # mis-wired, and every value it carries is already frozen into module
        # constants, so accepting it would honour nothing. The value is passed
        # AS IS: a callable - or an explicit None - is refused by the isinstance
        # guard, never invoked or forwarded. PRESENCE is decided here (the key
        # is in the dict), VALIDITY there: blocks receive explicit init
        # parameters unchanged (steps_initialiser.py:124-125), so a factory
        # "validated" by calling it, or a None waved through, would still reach
        # every configuration-consuming block (round-3 defect 3, round-4 defect 1).
        if CONFIGURATION_INIT_PARAMETER_KEY in init_parameters:
            ensure_process_configuration_matches(
                init_parameters[CONFIGURATION_INIT_PARAMETER_KEY]
            )
        if isinstance(step_error_handler, str):
            if step_error_handler not in REGISTERED_STEP_ERROR_HANDLERS:
                raise WorkflowEnvironmentConfigurationError(
                    public_message=f"Execution engine was initialised with step_error_handler='{step_error_handler}' "
                    f"which is not registered. Supported values: "
                    f"{list(REGISTERED_STEP_ERROR_HANDLERS.keys())}",
                    context="workflow_compilation | engine_initialisation",
                )
            step_error_handler = REGISTERED_STEP_ERROR_HANDLERS[step_error_handler]
        _mirror_dynamic_block_parameters(init_parameters)
        # Phase 6 - resolve once, so the engine and every block observe through
        # the same object. Writes both namespaced keys; see
        # `_resolve_execution_observer`. After the mirror, before compilation:
        # blocks are constructed during `compile_workflow`.
        execution_observer = _resolve_execution_observer(init_parameters)

        if profiler is None:
            profiler = NullWorkflowsProfiler.init()
        compiled_workflow = compile_workflow(
            workflow_definition=workflow_definition,
            init_parameters=init_parameters,
            execution_engine_version=EXECUTION_ENGINE_V1_VERSION,
            profiler=profiler,
        )
        image_codec = init_parameters.get("workflows_core.image_codec")
        if image_codec is not None:
            compiled_workflow = replace(
                compiled_workflow,
                kinds_deserializers=_bind_image_codec_to_deserializers(
                    kinds_deserializers=compiled_workflow.kinds_deserializers,
                    image_codec=image_codec,
                ),
            )
        pre_init_dependencies_types = (
            _parse_dependencies_pre_init(dependencies_pre_init=dependencies_pre_init)
            if dependencies_pre_init
            else set()
        )
        pending_runtime_dependencies: List[DependentResource] = []
        pre_init_model_manager, pre_init_api_key = None, None
        pre_init_step_execution_mode = None
        if DependentResourceType.ROBOFLOW_PLATFORM_MODEL in pre_init_dependencies_types:
            pre_init_model_manager = _retrieve_init_parameter(
                init_parameters=init_parameters, parameter_name="model_manager"
            )
            if pre_init_model_manager is None:
                raise WorkflowEnvironmentConfigurationError(
                    public_message="`dependencies_pre_init` requested pre-loading of "
                    "Roboflow platform models, but `model_manager` cannot be found "
                    "in `init_parameters`.",
                    context="workflow_compilation | engine_initialisation",
                )
            pre_init_api_key = _retrieve_init_parameter(
                init_parameters=init_parameters, parameter_name="api_key"
            )
            pre_init_step_execution_mode = _retrieve_step_execution_mode(
                init_parameters=init_parameters
            )
            dependencies = deduce_blocks_dependencies(
                compiled_workflow=compiled_workflow
            )
            pending_runtime_dependencies = _pre_load_roboflow_platform_models(
                dependencies=dependencies,
                model_manager=pre_init_model_manager,
                api_key=pre_init_api_key,
                step_execution_mode=pre_init_step_execution_mode,
            )
        return cls(
            compiled_workflow=compiled_workflow,
            max_concurrent_steps=max_concurrent_steps,
            prevent_local_images_loading=prevent_local_images_loading,
            profiler=profiler,
            workflow_id=workflow_id,
            internal_id=workflow_definition.get("id"),
            executor=executor,
            step_error_handler=step_error_handler,
            pending_runtime_dependencies=pending_runtime_dependencies,
            pre_init_model_manager=pre_init_model_manager,
            pre_init_api_key=pre_init_api_key,
            pre_init_step_execution_mode=pre_init_step_execution_mode,
            execution_observer=execution_observer,
            run_single_step_waves_inline=run_single_step_waves_inline,
        )

    def __init__(
        self,
        compiled_workflow: CompiledWorkflow,
        max_concurrent_steps: int,
        prevent_local_images_loading: bool,
        profiler: WorkflowsProfiler,
        workflow_id: Optional[str] = None,
        internal_id: Optional[str] = None,
        executor: Optional[ThreadPoolExecutor] = None,
        step_error_handler: Optional[Callable[[str, Exception], None]] = None,
        pending_runtime_dependencies: Optional[List[DependentResource]] = None,
        pre_init_model_manager: Optional[Any] = None,
        pre_init_api_key: Optional[str] = None,
        pre_init_step_execution_mode: Optional[StepExecutionMode] = None,
        execution_observer: Optional[ExecutionObserver] = None,
        run_single_step_waves_inline: bool = False,
    ):
        self._compiled_workflow = compiled_workflow
        self._max_concurrent_steps = max_concurrent_steps
        self._prevent_local_images_loading = prevent_local_images_loading
        self._workflow_id = workflow_id
        self._profiler = profiler
        self._internal_id = internal_id
        self._executor = executor
        self._run_single_step_waves_inline = run_single_step_waves_inline
        self._step_error_handler = step_error_handler
        self._pending_runtime_dependencies = pending_runtime_dependencies or []
        self._pre_init_model_manager = pre_init_model_manager
        self._pre_init_api_key = pre_init_api_key
        self._pre_init_step_execution_mode = pre_init_step_execution_mode
        self._pending_dependencies_resolution_attempted = False
        self._execution_observer = (
            execution_observer
            if execution_observer is not None
            else NULL_EXECUTION_OBSERVER
        )
        # Hosts may close from two threads at once (two `pipeline.join()` calls):
        # one lock serialises both phases, the flags make each run at most once.
        self._close_lock = threading.RLock()
        self._close_prepared = False
        self._closed = False

    def run(
        self,
        runtime_parameters: Dict[str, Any],
        fps: float = 0,
        _is_preview: bool = False,
        serialize_results: bool = False,
        defer_stream_pipeline_flush: bool = False,
        resolve_output_futures: bool = True,
    ) -> List[Dict[str, Any]]:
        self._profiler.start_workflow_run()
        runtime_parameters = assemble_runtime_parameters(
            runtime_parameters=runtime_parameters,
            defined_inputs=self._compiled_workflow.workflow_definition.inputs,
            kinds_deserializers=self._compiled_workflow.kinds_deserializers,
            prevent_local_images_loading=self._prevent_local_images_loading,
            profiler=self._profiler,
        )
        validate_runtime_input(
            runtime_parameters=runtime_parameters,
            input_substitutions=self._compiled_workflow.input_substitutions,
            profiler=self._profiler,
        )
        if (
            self._pending_runtime_dependencies
            and not self._pending_dependencies_resolution_attempted
        ):
            self._pending_dependencies_resolution_attempted = True
            _resolve_and_pre_load_runtime_dependencies(
                pending_dependencies=self._pending_runtime_dependencies,
                runtime_parameters=runtime_parameters,
                model_manager=self._pre_init_model_manager,
                api_key=self._pre_init_api_key,
                step_execution_mode=self._pre_init_step_execution_mode,
            )
        usage_workflow_id = self._internal_id
        if self._workflow_id and not usage_workflow_id:
            logger.debug(
                "Workflow ID is set to '%s' however internal Workflow ID is missing",
                self._workflow_id,
            )
            usage_workflow_id = self._workflow_id
        result = self._execution_observer.observe_workflow_run(
            workflow=self._compiled_workflow,
            runtime_parameters=runtime_parameters,
            workflow_id=usage_workflow_id,
            fps=fps,
            is_preview=_is_preview,
            run=partial(
                run_workflow,
                workflow=self._compiled_workflow,
                runtime_parameters=runtime_parameters,
                max_concurrent_steps=self._max_concurrent_steps,
                kinds_serializers=self._compiled_workflow.kinds_serializers,
                serialize_results=serialize_results,
                profiler=self._profiler,
                executor=self._executor,
                step_error_handler=self._step_error_handler,
                defer_stream_pipeline_flush=defer_stream_pipeline_flush,
                resolve_output_futures=resolve_output_futures,
                observer=self._execution_observer,
                run_single_step_waves_inline=self._run_single_step_waves_inline,
            ),
        )
        self._profiler.end_workflow_run()
        return result

    def prepare_close(self, deadline_seconds: Optional[float] = None) -> None:
        """Call ``prepare_close(deadline_seconds)`` on the blocks that define one.

        Runs once; later calls, and calls after ``close()``, do nothing.

        Args:
            deadline_seconds: Seconds the host allows, from now, for the blocks
                to finish before ``close()``; ``None`` when it sets no limit.
        """
        with self._close_lock:
            if self._close_prepared or self._closed:
                return None

            self._close_prepared = True
            prepare_close_workflow_blocks(
                self._compiled_workflow,
                deadline_seconds=deadline_seconds,
            )

    def close(self) -> None:
        """Call ``close()`` on every block of the compiled workflow that defines one.

        Runs once. A concurrent call waits for the first to finish, then returns.
        """
        with self._close_lock:
            if self._closed:
                return None

            self._closed = True
            close_workflow_blocks(workflow=self._compiled_workflow)

    def flush_stream_pipeline(
        self,
        runtime_parameters: Dict[str, Any],
        fps: float = 0,
        _is_preview: bool = False,
        serialize_results: bool = False,
    ) -> List[Dict[str, Any]]:
        self._profiler.start_workflow_run()
        runtime_parameters = assemble_runtime_parameters(
            runtime_parameters=runtime_parameters,
            defined_inputs=self._compiled_workflow.workflow_definition.inputs,
            kinds_deserializers=self._compiled_workflow.kinds_deserializers,
            prevent_local_images_loading=self._prevent_local_images_loading,
            profiler=self._profiler,
        )
        validate_runtime_input(
            runtime_parameters=runtime_parameters,
            input_substitutions=self._compiled_workflow.input_substitutions,
            profiler=self._profiler,
        )
        result = flush_stream_pipeline_workflow(
            workflow=self._compiled_workflow,
            runtime_parameters=runtime_parameters,
            max_concurrent_steps=self._max_concurrent_steps,
            kinds_serializers=self._compiled_workflow.kinds_serializers,
            serialize_results=serialize_results,
            profiler=self._profiler,
            executor=self._executor,
            step_error_handler=self._step_error_handler,
            observer=self._execution_observer,
            run_single_step_waves_inline=self._run_single_step_waves_inline,
        )
        self._profiler.end_workflow_run()
        return result
