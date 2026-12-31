import json
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

from packaging.version import Version
from roboflow_workflows.execution_engine.entities.base import WorkflowParameter
from roboflow_workflows.execution_engine.introspection.blocks_loader import (
    load_initializers,
    load_kinds_deserializers,
    load_kinds_serializers,
    load_workflow_blocks,
)
from roboflow_workflows.execution_engine.profiling.core import (
    WorkflowsProfiler,
    execution_phase,
)
from roboflow_workflows.execution_engine.v1.compiler.cache import BasicWorkflowsCache
from roboflow_workflows.execution_engine.v1.compiler.entities import (
    CompiledWorkflow,
    GraphCompilationResult,
    InputSubstitution,
    ParsedWorkflowDefinition,
    StructuralCompilationResult,
)
from roboflow_workflows.execution_engine.v1.compiler.graph_constructor import (
    prepare_execution_graph,
)
from roboflow_workflows.execution_engine.v1.compiler.steps_initialiser import (
    initialise_steps,
)
from roboflow_workflows.execution_engine.v1.compiler.syntactic_parser import (
    parse_workflow_definition,
)
from roboflow_workflows.execution_engine.v1.compiler.utils import (
    construct_input_selector,
)
from roboflow_workflows.execution_engine.v1.compiler.validator import (
    validate_workflow_specification,
)
from roboflow_workflows.execution_engine.v1.compiler.video_clip_checks import (
    verify_video_clip_anchors,
)
from roboflow_workflows.execution_engine.v1.debugger.core import dump_execution_graph
from roboflow_workflows.execution_engine.v1.dynamic_blocks import block_scaffolding
from roboflow_workflows.execution_engine.v1.dynamic_blocks.block_assembler import (
    compile_dynamic_blocks,
    ensure_dynamic_blocks_allowed,
)
from roboflow_workflows.execution_engine.v1.inner_workflow.compiler_bridge import (
    validate_inner_workflow_composition_from_raw_workflow_definition,
)
from roboflow_workflows.execution_engine.v1.inner_workflow.dynamic_blocks_collection import (
    apply_collected_dynamic_blocks_definitions_to_workflow_root,
    collect_dynamic_blocks_definitions_from_workflow_definition,
)
from roboflow_workflows.execution_engine.v1.inner_workflow.inline import (
    inline_inner_workflow_steps,
)
from roboflow_workflows.execution_engine.v1.inner_workflow.reference_resolution import (
    normalize_inner_workflow_references_in_definition,
    workflow_definition_contains_unresolved_inner_workflow_reference,
)
from roboflow_workflows.prototypes.block import WorkflowBlockManifest
from roboflow_workflows.prototypes.workspace_resolver import NULL_WORKSPACE_RESOLVER

if TYPE_CHECKING:
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.sandbox import (
        CustomPythonSandbox,
    )

COMPILATION_CACHE = BasicWorkflowsCache[GraphCompilationResult](
    cache_size=256,
    hash_functions=[
        (
            "workflow_definition",
            partial(json.dumps, sort_keys=True),
        ),
        ("execution_engine_version", lambda version: str(version)),
    ],
)


def _effective_workspace_resolver(
    init_parameters: Dict[str, Union[Any, Callable[[None], Any]]],
):
    """The resolver the GENERATED BLOCK will use, so compilation-time Modal
    validation and runtime execution cannot disagree.

    `ExecutionEngineV1.init` mirrors the effective value into
    `dynamic_workflows_blocks.workspace_resolver`, preserving an explicit
    override in that namespace; reading `workflows_core.*` here would consult a
    different object (round-2 defect 5).
    """
    return init_parameters.get(
        "dynamic_workflows_blocks.workspace_resolver",
        init_parameters.get(
            "workflows_core.workspace_resolver", NULL_WORKSPACE_RESOLVER
        ),
    )


def _effective_dynamic_api_key(
    init_parameters: Dict[str, Union[Any, Callable[[None], Any]]],
) -> Optional[str]:
    """The api key the GENERATED BLOCK will hold (`steps_initialiser` prefers
    `dynamic_workflows_blocks.api_key`, which the engine mirrors from
    `workflows_core.api_key` unless a caller set it explicitly). Compile-time
    Modal validation resolves the workspace with this key, so it names the
    same sandbox the block later executes in (round-5 defect 2)."""
    return init_parameters.get(
        "dynamic_workflows_blocks.api_key",
        init_parameters.get("workflows_core.api_key"),
    )


def get_effective_custom_python_sandbox(
    init_parameters: Dict[str, Union[Any, Callable[[None], Any]]],
) -> Optional["CustomPythonSandbox"]:
    """Return the sandbox reserved for the custom Python blocks of this run.

    The sandbox may be given under the dynamic blocks' namespace, the core one
    or the bare name, in this order of preference. `None` counts as not given,
    so a default set under one name never hides a sandbox given under another.

    Args:
        init_parameters: Init parameters of the Execution Engine.

    Returns:
        The sandbox, or None when there is none.
    """
    for key in (
        "dynamic_workflows_blocks.custom_python_sandbox",
        "workflows_core.custom_python_sandbox",
        "custom_python_sandbox",
    ):
        sandbox = init_parameters.get(key)
        if sandbox is not None:
            return sandbox

    return None


def _is_resolver_dependent(
    workflow_definition: dict, dynamic_blocks_definitions: List[dict]
) -> bool:
    """True when compiling this definition consults an injected resolver.

    Compilation consults resolvers for Modal-mode dynamic blocks (workspace
    validation) and for unresolved inner-workflow references. `COMPILATION_CACHE`
    keys on neither the resolvers nor the api key, so such definitions bypass it.
    Local dynamic blocks consult no resolver and are cached.
    """
    if (
        dynamic_blocks_definitions
        and block_scaffolding.WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE == "modal"
    ):
        return True
    return workflow_definition_contains_unresolved_inner_workflow_reference(
        workflow_definition=workflow_definition
    )


@execution_phase(
    name="workflow_compilation",
    categories=["execution_engine_operation"],
)
def compile_workflow(
    workflow_definition: dict,
    init_parameters: Dict[str, Union[Any, Callable[[None], Any]]],
    execution_engine_version: Optional[Version] = None,
    profiler: Optional[WorkflowsProfiler] = None,
) -> CompiledWorkflow:
    graph_compilation_results = compile_workflow_graph(
        workflow_definition=workflow_definition,
        execution_engine_version=execution_engine_version,
        profiler=profiler,
        init_parameters=init_parameters,
    )
    steps = initialise_steps(
        steps_manifest=graph_compilation_results.parsed_workflow_definition.steps,
        available_blocks=graph_compilation_results.available_blocks,
        # The engine sets this key itself. Callers that compile without it must
        # not be required to know about the sandbox.
        explicit_init_parameters={
            **init_parameters,
            "dynamic_workflows_blocks.custom_python_sandbox": (
                get_effective_custom_python_sandbox(init_parameters)
            ),
        },
        initializers=graph_compilation_results.initializers,
        profiler=profiler,
    )
    input_substitutions = collect_input_substitutions(
        workflow_definition=graph_compilation_results.parsed_workflow_definition,
    )
    steps_by_name = {step.manifest.name: step for step in steps}
    dump_execution_graph(execution_graph=graph_compilation_results.execution_graph)
    return CompiledWorkflow(
        workflow_definition=graph_compilation_results.parsed_workflow_definition,
        workflow_json=workflow_definition,
        init_parameters=init_parameters,
        execution_graph=graph_compilation_results.execution_graph,
        steps=steps_by_name,
        input_substitutions=input_substitutions,
        kinds_serializers=graph_compilation_results.kinds_serializers,
        kinds_deserializers=graph_compilation_results.kinds_deserializers,
    )


def compile_workflow_graph(
    workflow_definition: dict,
    execution_engine_version: Optional[Version] = None,
    profiler: Optional[WorkflowsProfiler] = None,
    init_parameters: Optional[Dict[str, Union[Any, Callable[[None], Any]]]] = None,
) -> GraphCompilationResult:
    if init_parameters is None:
        init_parameters = {}
    pre_resolution_dynamic_blocks_definitions = (
        collect_dynamic_blocks_definitions_from_workflow_definition(
            workflow_definition=workflow_definition,
            warn_on_duplicates=False,
        )
    )
    cacheable = not _is_resolver_dependent(
        workflow_definition=workflow_definition,
        dynamic_blocks_definitions=pre_resolution_dynamic_blocks_definitions,
    )
    key = COMPILATION_CACHE.get_hash_key(
        workflow_definition=workflow_definition,
        execution_engine_version=execution_engine_version,
    )
    cached_value = COMPILATION_CACHE.get(key=key) if cacheable else None
    if cached_value is not None:
        ensure_dynamic_blocks_allowed(
            dynamic_blocks_definitions=pre_resolution_dynamic_blocks_definitions
        )
        return cached_value

    raw_workflow_definition: Dict[str, Any] = (
        normalize_inner_workflow_references_in_definition(
            workflow_definition=workflow_definition,
            init_parameters=init_parameters,
        )
    )
    dynamic_blocks_definitions = (
        apply_collected_dynamic_blocks_definitions_to_workflow_root(
            workflow_definition=raw_workflow_definition,
        )
    )
    statically_defined_blocks = load_workflow_blocks(
        execution_engine_version=execution_engine_version,
        profiler=profiler,
    )
    initializers = load_initializers(profiler=profiler)
    kinds_serializers = load_kinds_serializers(profiler=profiler)
    kinds_deserializers = load_kinds_deserializers(profiler=profiler)
    dynamic_blocks = compile_dynamic_blocks(
        dynamic_blocks_definitions=dynamic_blocks_definitions,
        profiler=profiler,
        api_key=_effective_dynamic_api_key(init_parameters),
        workspace_resolver=_effective_workspace_resolver(init_parameters),
        custom_python_sandbox=get_effective_custom_python_sandbox(init_parameters),
    )
    available_blocks = statically_defined_blocks + dynamic_blocks
    validate_inner_workflow_composition_from_raw_workflow_definition(
        raw_workflow_definition
    )
    inlined_raw_workflow_definition: Dict[str, Any] = inline_inner_workflow_steps(
        raw_workflow_definition,
        available_blocks=available_blocks,
        profiler=profiler,
    )
    parsed_workflow_definition = parse_workflow_definition(
        raw_workflow_definition=inlined_raw_workflow_definition,
        available_blocks=available_blocks,
        profiler=profiler,
    )
    validate_workflow_specification(
        workflow_definition=parsed_workflow_definition,
        profiler=profiler,
    )
    execution_graph = prepare_execution_graph(
        workflow_definition=parsed_workflow_definition,
        profiler=profiler,
    )
    verify_video_clip_anchors(
        execution_graph,
        available_blocks=available_blocks,
        step_execution_mode=init_parameters.get(
            "workflows_core.step_execution_mode",
            init_parameters.get("step_execution_mode"),
        ),
    )
    result = GraphCompilationResult(
        execution_graph=execution_graph,
        parsed_workflow_definition=parsed_workflow_definition,
        available_blocks=available_blocks,
        initializers=initializers,
        kinds_serializers=kinds_serializers,
        kinds_deserializers=kinds_deserializers,
    )
    if cacheable:
        COMPILATION_CACHE.cache(key=key, value=result)
    return result


@execution_phase(
    name="workflow_structural_compilation",
    categories=["execution_engine_operation"],
)
def compile_workflow_structure(
    workflow_definition: dict,
    init_parameters: Optional[Dict[str, Union[Any, Callable[[None], Any]]]] = None,
    execution_engine_version: Optional[Union[str, Version]] = None,
    profiler: Optional[WorkflowsProfiler] = None,
) -> StructuralCompilationResult:
    """Compile a workflow for INSPECTION: the same resolution, hoisting,
    inlining, parsing, validation and graph construction as
    `compile_workflow_graph`, with everything executable left out.

    Differences from the executable path, each deliberate:

    * the caller's definition is deep-copied first, so hoisting nested
      `dynamic_blocks_definitions` (which mutates) never reaches the request;
    * dynamic blocks are compiled in structural mode - no allowance / tensor
      gates, no code evaluation, no Modal validation, no workspace resolution;
    * no step initialisation, no initializers, no kinds (de)serializers;
    * `COMPILATION_CACHE` is neither read nor written, and the result is built
      fresh per call, so structural objects never reach the executable cache.

    Inner-workflow references are still resolved through the injected
    `workflows_core.inner_workflow_spec_resolver`, embedded children are
    inlined under their compiler-generated `<inner>__<child>` names, and
    `remote_dispatch` children stay opaque steps.
    """
    if init_parameters is None:
        init_parameters = {}
    workflow_definition = deepcopy(workflow_definition)
    raw_workflow_definition: Dict[str, Any] = (
        normalize_inner_workflow_references_in_definition(
            workflow_definition=workflow_definition,
            init_parameters=init_parameters,
        )
    )
    dynamic_blocks_definitions = (
        apply_collected_dynamic_blocks_definitions_to_workflow_root(
            workflow_definition=raw_workflow_definition,
        )
    )
    statically_defined_blocks = load_workflow_blocks(
        execution_engine_version=execution_engine_version,
        profiler=profiler,
    )
    dynamic_blocks = compile_dynamic_blocks(
        dynamic_blocks_definitions=dynamic_blocks_definitions,
        profiler=profiler,
        structural=True,
    )
    available_blocks = statically_defined_blocks + dynamic_blocks
    validate_inner_workflow_composition_from_raw_workflow_definition(
        raw_workflow_definition
    )
    inlined_raw_workflow_definition: Dict[str, Any] = inline_inner_workflow_steps(
        raw_workflow_definition,
        available_blocks=available_blocks,
        profiler=profiler,
    )
    parsed_workflow_definition = parse_workflow_definition(
        raw_workflow_definition=inlined_raw_workflow_definition,
        available_blocks=available_blocks,
        profiler=profiler,
    )
    validate_workflow_specification(
        workflow_definition=parsed_workflow_definition,
        profiler=profiler,
    )
    execution_graph = prepare_execution_graph(
        workflow_definition=parsed_workflow_definition,
        profiler=profiler,
    )
    return StructuralCompilationResult(
        execution_graph=execution_graph,
        parsed_workflow_definition=parsed_workflow_definition,
        available_blocks=available_blocks,
    )


def collect_input_substitutions(
    workflow_definition: ParsedWorkflowDefinition,
) -> List[InputSubstitution]:
    result = []
    for declared_input in workflow_definition.inputs:
        if not isinstance(declared_input, WorkflowParameter):
            continue
        input_substitutions = collect_substitutions_for_selected_input(
            input_name=declared_input.name,
            steps=workflow_definition.steps,
        )
        result.extend(input_substitutions)
    return result


def collect_substitutions_for_selected_input(
    input_name: str,
    steps: List[WorkflowBlockManifest],
) -> List[InputSubstitution]:
    input_selector = construct_input_selector(input_name=input_name)
    substitutions = []
    for step in steps:
        for field in step.model_fields:
            if getattr(step, field) != input_selector:
                continue
            substitution = InputSubstitution(
                input_parameter_name=input_name,
                step_manifest=step,
                manifest_property=field,
            )
            substitutions.append(substitution)
    return substitutions
