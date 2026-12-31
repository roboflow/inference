from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from roboflow_workflows.environment import (
    ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS,
    ENABLE_TENSOR_DATA_REPRESENTATION,
    WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE,
)
from roboflow_workflows.errors import (
    DynamicBlockError,
    WorkflowEnvironmentConfigurationError,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import (
    WILDCARD_KIND,
    Kind,
    Selector,
    StepOutputImageSelector,
    StepOutputSelector,
    WorkflowImageSelector,
    WorkflowParameterSelector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    Severity,
    WorkOperation,
    custom_python_internals_unknown_problem,
    incomplete_discovery,
)
from roboflow_workflows.execution_engine.introspection.blocks_loader import (
    load_all_defined_kinds,
)
from roboflow_workflows.execution_engine.introspection.utils import (
    build_human_friendly_block_name,
    get_full_type_name,
)
from roboflow_workflows.execution_engine.profiling.core import (
    WorkflowsProfiler,
    execution_phase,
)
from roboflow_workflows.execution_engine.v1.compiler.entities import BlockSpecification
from roboflow_workflows.execution_engine.v1.dynamic_blocks.block_scaffolding import (
    assembly_custom_python_block,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.entities import (
    BLOCK_SOURCE,
    DynamicBlockDefinition,
    DynamicInputDefinition,
    DynamicOutputDefinition,
    ManifestDescription,
    SelectorType,
    TensorCompatibility,
    ValueType,
)
from roboflow_workflows.prototypes.block import (
    WorkflowBlockManifest,
    actual_restrictions_of,
)
from roboflow_workflows.prototypes.workspace_resolver import (
    NULL_WORKSPACE_RESOLVER,
    WorkspaceResolver,
)

if TYPE_CHECKING:
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.sandbox import (
        CustomPythonSandbox,
    )


@execution_phase(
    name="dynamic_blocks_compilation",
    categories=["execution_engine_operation"],
)
def compile_dynamic_blocks(
    dynamic_blocks_definitions: List[dict],
    profiler: Optional[WorkflowsProfiler] = None,
    api_key: Optional[str] = None,
    workspace_resolver: WorkspaceResolver = NULL_WORKSPACE_RESOLVER,
    skip_class_eval: Optional[bool] = False,
    structural: bool = False,
    custom_python_sandbox: Optional["CustomPythonSandbox"] = None,
) -> List[BlockSpecification]:
    """Compile dynamic block definitions into block specifications.

    `structural=True` is the INSPECTION mode: the manifest is built and
    validated exactly as in executable mode, but this host's custom-Python
    allowance and tensor gates are not consulted, the user code is never
    evaluated (locally or in Modal), no workspace is resolved, and the returned
    block class is a placeholder that refuses to initialise or run.
    `skip_class_eval` alone does not give that - the gates run before it.

    Args:
        dynamic_blocks_definitions: Raw dynamic block definitions from the
            workflow definition.
        profiler: Optional profiler recording the compilation phase.
        api_key: Api key used to resolve the workspace in executable mode.
        workspace_resolver: Resolves the workspace in executable mode.
        skip_class_eval: If True, the block class is not evaluated.
        structural: If True, compile for inspection only, as described above.
        custom_python_sandbox: The sandbox reserved for this run, if there is
            one. The code is then checked there and no workspace is resolved.

    Returns:
        One block specification per dynamic block definition.

    Raises:
        WorkflowEnvironmentConfigurationError: If custom Python is not allowed
            in this installation and `structural` is False, or if there is a
            sandbox but custom Python is not executed remotely.
        DynamicBlockError: If a definition does not match the
            `DynamicBlockDefinition` schema, with the Pydantic
            `ValidationError` as inner error, or if a valid definition cannot
            be assembled into a block.
    """
    if not dynamic_blocks_definitions:
        return []
    if not structural:
        ensure_dynamic_blocks_allowed(
            dynamic_blocks_definitions=dynamic_blocks_definitions
        )
    all_defined_kinds = load_all_defined_kinds()
    kinds_lookup = {kind.name: kind for kind in all_defined_kinds}
    dynamic_blocks = [
        _parse_dynamic_block_definition(dynamic_block, index=index)
        for index, dynamic_block in enumerate(dynamic_blocks_definitions)
    ]
    compiled_blocks = []
    for dynamic_block in dynamic_blocks:
        block_specification = create_dynamic_block_specification(
            dynamic_block_definition=dynamic_block,
            kinds_lookup=kinds_lookup,
            api_key=api_key,
            workspace_resolver=workspace_resolver,
            skip_class_eval=skip_class_eval,
            structural=structural,
            custom_python_sandbox=custom_python_sandbox,
        )
        compiled_blocks.append(block_specification)
    return compiled_blocks


def _parse_dynamic_block_definition(
    dynamic_block: Any,
    *,
    index: int,
) -> DynamicBlockDefinition:
    # Only schema validation of the request is a client error here; failures of
    # later assembly steps keep their own error types.
    try:
        dynamic_block_definition = DynamicBlockDefinition.model_validate(dynamic_block)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or '<root>'}: "
            f"{problem['msg']}"
            for problem in error.errors(include_url=False)
        )
        raise DynamicBlockError(
            public_message=f"Dynamic block definition at index {index} is malformed: "
            f"{problems}. Details available in inner error object.",
            context="workflow_compilation | dynamic_blocks_compilation",
            inner_error=error,
        ) from error

    return dynamic_block_definition


def ensure_dynamic_blocks_allowed(dynamic_blocks_definitions: List[dict]) -> None:
    """Ensure that dynamic blocks are allowed based on configuration.

    Dynamic blocks are allowed if:
    1. Local custom Python execution is enabled (ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=True)
    2. OR Modal execution mode is set (WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=modal)

    This allows secure execution via Modal sandboxes even when local execution is disabled.
    """
    if not dynamic_blocks_definitions:
        return

    # Check if we're using Modal for secure remote execution
    is_modal_mode = WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE == "modal"

    # Allow if either local execution is enabled OR Modal mode is set
    if not ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS and not is_modal_mode:
        raise WorkflowEnvironmentConfigurationError(
            public_message="Cannot use dynamic blocks with custom Python code in this installation of `workflows`. "
            "This can be changed by either setting environmental variable "
            "`ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=True` for local execution "
            "or `WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=modal` for secure remote execution.",
            context="workflow_compilation | dynamic_blocks_compilation",
        )


def create_dynamic_block_specification(
    dynamic_block_definition: DynamicBlockDefinition,
    kinds_lookup: Dict[str, Kind],
    api_key: Optional[str] = None,
    workspace_resolver: WorkspaceResolver = NULL_WORKSPACE_RESOLVER,
    skip_class_eval: Optional[bool] = False,
    structural: bool = False,
    custom_python_sandbox: Optional["CustomPythonSandbox"] = None,
) -> BlockSpecification:
    if not structural:
        # Inspection reports the tensor contract as a portable restriction
        # (see `assembly_manifest_class_methods`) instead of enforcing this
        # host's flags.
        ensure_tensor_compatibility_supported(
            manifest_description=dynamic_block_definition.manifest,
        )
    unique_identifier = str(uuid4())
    block_manifest = assembly_dynamic_block_manifest(
        unique_identifier=unique_identifier,
        manifest_description=dynamic_block_definition.manifest,
        kinds_lookup=kinds_lookup,
    )
    block_class = assembly_custom_python_block(
        block_type_name=dynamic_block_definition.manifest.block_type,
        unique_identifier=unique_identifier,
        manifest=block_manifest,
        python_code=dynamic_block_definition.code,
        api_key=api_key,
        workspace_resolver=workspace_resolver,
        skip_class_eval=skip_class_eval,
        manifest_description=dynamic_block_definition.manifest,
        structural=structural,
        custom_python_sandbox=custom_python_sandbox,
    )
    return BlockSpecification(
        block_source=BLOCK_SOURCE,
        identifier=get_full_type_name(selected_type=block_class),
        block_class=block_class,
        manifest_class=block_manifest,
    )


def ensure_tensor_compatibility_supported(
    manifest_description: ManifestDescription,
) -> None:
    """D4 of the tensor_compatibility plan: `tensor_native` blocks fail fast at
    compile time when the server cannot honor the declared contract — their
    tensor-expecting user code would break mid-run anyway."""
    if (
        manifest_description.tensor_compatibility
        is not TensorCompatibility.TENSOR_NATIVE
    ):
        return
    # Deliberate precedence: with flag-off AND modal both misconfigured, the flag
    # error fires alone — enabling the flag is the prerequisite that makes the
    # modal limitation relevant at all.
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        raise DynamicBlockError(
            public_message=f"Dynamic block `{manifest_description.block_type}` declares "
            f"`tensor_compatibility=tensor_native`, but this server runs the numpy data "
            f"representation. Use `legacy_compatibility` (the default) or enable "
            f"`ENABLE_TENSOR_DATA_REPRESENTATION` on the server.",
            context="workflow_compilation | dynamic_blocks_compilation",
        )
    if WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE == "modal":
        raise DynamicBlockError(
            public_message=f"Dynamic block `{manifest_description.block_type}` declares "
            f"`tensor_compatibility=tensor_native`, which is not yet supported for remote "
            f"(modal) custom Python execution. Use `legacy_compatibility` or run custom "
            f"Python code locally.",
            context="workflow_compilation | dynamic_blocks_compilation",
        )


def assembly_dynamic_block_manifest(
    unique_identifier: str,
    manifest_description: ManifestDescription,
    kinds_lookup: Dict[str, Kind],
) -> Type[WorkflowBlockManifest]:
    """Build a manifest marked as ineligible for global class-keyed caches.

    Args:
        unique_identifier: Identity of this compilation's generated class.
        manifest_description: Custom block's input, output and execution contract.
        kinds_lookup: Available data kinds indexed by name.

    Returns:
        Generated manifest class implementing the workflow block interface.
    """
    inputs_definitions = build_inputs(
        block_type=manifest_description.block_type,
        inputs=manifest_description.inputs,
        kinds_lookup=kinds_lookup,
    )
    json_schema_extra = {
        "name": build_human_friendly_block_name(
            fully_qualified_name=manifest_description.block_type
        ),
        "short_description": manifest_description.description,
    }
    if manifest_description.ui_manifest:
        json_schema_extra["ui_manifest"] = manifest_description.ui_manifest

    manifest_class = create_model(
        f"DynamicBlockManifest[{unique_identifier}]",
        __config__=ConfigDict(
            extra="allow",
            json_schema_extra=json_schema_extra,
        ),
        name=(str, ...),
        type=(Literal[manifest_description.block_type], ...),
        **inputs_definitions,
    )
    # This class is fresh on every compilation. Global introspection caches
    # must not extend its lifetime beyond the workflow that owns it.
    manifest_class.__workflow_dynamic_manifest__ = True
    outputs_definitions = build_outputs_definitions(
        block_type=manifest_description.block_type,
        outputs=manifest_description.outputs,
        kinds_lookup=kinds_lookup,
    )
    return assembly_manifest_class_methods(
        block_type=manifest_description.block_type,
        manifest_class=manifest_class,
        outputs_definitions=outputs_definitions,
        manifest_description=manifest_description,
    )


PYTHON_TYPES_MAPPING = {
    ValueType.ANY: Any,
    ValueType.INTEGER: int,
    ValueType.FLOAT: float,
    ValueType.BOOLEAN: bool,
    ValueType.DICT: dict,
    ValueType.LIST: list,
    ValueType.STRING: str,
}


def build_inputs(
    block_type: str,
    inputs: Dict[str, DynamicInputDefinition],
    kinds_lookup: Dict[str, Kind],
) -> Dict[str, Tuple[type, Field]]:
    result = {}
    for input_name, input_definition in inputs.items():
        result[input_name] = build_input(
            block_type=block_type,
            input_name=input_name,
            input_definition=input_definition,
            kinds_lookup=kinds_lookup,
        )
    return result


def build_input(
    block_type: str,
    input_name: str,
    input_definition: DynamicInputDefinition,
    kinds_lookup: Dict[str, Kind],
) -> Tuple[type, Field]:
    input_type = build_input_field_type(
        block_type=block_type,
        input_name=input_name,
        input_definition=input_definition,
        kinds_lookup=kinds_lookup,
    )
    field_metadata = build_input_field_metadata(input_definition=input_definition)
    return input_type, field_metadata


# Kinds whose values are serialized as strings on the wire. When one of these kinds
# is declared on the selector side of a dynamic input, `str` is auto-added to the
# accepted value types so literals like "BLACK" or "#FF0000" are accepted — mirroring
# how core blocks like text_display declare `Union[str, Selector(kind=[STRING_KIND])]`.
_STRING_LITERAL_KINDS = {"rgb_color"}


def build_input_field_type(
    block_type: str,
    input_name: str,
    input_definition: DynamicInputDefinition,
    kinds_lookup: Dict[str, Kind],
) -> type:
    input_type_union_elements = collect_python_types_for_selectors(
        block_type=block_type,
        input_name=input_name,
        input_definition=input_definition,
        kinds_lookup=kinds_lookup,
    )
    input_type_union_elements += collect_python_types_for_values(
        block_type=block_type,
        input_name=input_name,
        input_definition=input_definition,
    )
    if (
        _declares_string_literal_kind(input_definition)
        and str not in input_type_union_elements
    ):
        input_type_union_elements.append(str)
    if not input_type_union_elements:
        raise DynamicBlockError(
            public_message=f"There is no definition of input type found for property: {input_name} of "
            f"dynamic block {block_type}.",
            context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
        )
    if len(input_type_union_elements) > 1:
        input_type = Union[tuple(input_type_union_elements)]
    else:
        input_type = input_type_union_elements[0]
    if input_definition.is_optional:
        input_type = Optional[input_type]
    return input_type


def _declares_string_literal_kind(input_definition: DynamicInputDefinition) -> bool:
    for kinds in input_definition.selector_data_kind.values():
        if any(kind in _STRING_LITERAL_KINDS for kind in kinds):
            return True
    return False


def collect_python_types_for_selectors(
    block_type: str,
    input_name: str,
    input_definition: DynamicInputDefinition,
    kinds_lookup: Dict[str, Kind],
) -> List[type]:
    result = []
    for selector_type in input_definition.selector_types:
        selector_kind_names = input_definition.selector_data_kind.get(
            selector_type, ["*"]
        )
        selector_kind = []
        for kind_name in selector_kind_names:
            if kind_name not in kinds_lookup:
                raise DynamicBlockError(
                    public_message=f"Could not find kind with name `{kind_name}` declared for input `{input_name}` "
                    f"of dynamic block `{block_type}` within kinds that would be recognised by Execution "
                    f"Engine knowing the following kinds: {list(kinds_lookup.keys())}.",
                    context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
                )
            selector_kind.append(kinds_lookup[kind_name])
        if selector_type is SelectorType.INPUT_IMAGE:
            result.append(WorkflowImageSelector)
        elif selector_type is SelectorType.STEP_OUTPUT_IMAGE:
            result.append(StepOutputImageSelector)
        elif selector_type is SelectorType.INPUT_PARAMETER:
            result.append(WorkflowParameterSelector(kind=selector_kind))
        elif selector_type is SelectorType.STEP_OUTPUT:
            result.append(StepOutputSelector(kind=selector_kind))
        elif selector_type is SelectorType.GENERIC:
            result.append(Selector(kind=selector_kind))
        else:
            raise DynamicBlockError(
                public_message=f"Could not recognise selector type `{selector_type}` declared for input `{input_name}` "
                f"of dynamic block `{block_type}`.",
                context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
            )
    return result


def collect_python_types_for_values(
    block_type: str,
    input_name: str,
    input_definition: DynamicInputDefinition,
) -> List[type]:
    result = []
    for value_type_name in input_definition.value_types:
        if value_type_name not in PYTHON_TYPES_MAPPING:
            raise DynamicBlockError(
                public_message=f"Could not resolve Python type `{value_type_name}` declared for input `{input_name}` "
                f"of dynamic block `{block_type}` within types that would be recognised by Execution "
                f"Engine knowing the following types: {list(PYTHON_TYPES_MAPPING.keys())}.",
                context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
            )
        value_type = PYTHON_TYPES_MAPPING[value_type_name]
        result.append(value_type)
    return result


def build_input_field_metadata(input_definition: DynamicInputDefinition) -> Field:
    if not input_definition.has_default_value:
        return Field()
    default_value = input_definition.default_value
    field_metadata_params = {}
    if default_holds_compound_object(default_value=default_value):
        field_metadata_params["default_factory"] = lambda: deepcopy(default_value)
    else:
        field_metadata_params["default"] = default_value
    field_metadata = Field(**field_metadata_params)
    return field_metadata


def default_holds_compound_object(default_value: Any) -> bool:
    return (
        isinstance(default_value, list)
        or isinstance(default_value, dict)
        or isinstance(default_value, set)
    )


def build_outputs_definitions(
    block_type: str,
    outputs: Dict[str, DynamicOutputDefinition],
    kinds_lookup: Dict[str, Kind],
) -> List[OutputDefinition]:
    result = []
    for name, definition in outputs.items():
        if not definition.kind:
            result.append(OutputDefinition(name=name, kind=[WILDCARD_KIND]))
        else:
            actual_kinds = collect_actual_kinds_for_output(
                block_type=block_type,
                output_name=name,
                output=definition,
                kinds_lookup=kinds_lookup,
            )
            result.append(OutputDefinition(name=name, kind=actual_kinds))
    return result


def collect_actual_kinds_for_output(
    block_type: str,
    output_name: str,
    output: DynamicOutputDefinition,
    kinds_lookup: Dict[str, Kind],
) -> List[Kind]:
    actual_kinds = []
    for kind_name in output.kind:
        if kind_name not in kinds_lookup:
            raise DynamicBlockError(
                public_message=f"Could not find kind with name `{kind_name}` declared for output `{output_name}` "
                f"of dynamic block `{block_type}` within kinds that would be recognised by Execution "
                f"Engine knowing the following kinds: {list(kinds_lookup.keys())}.",
                context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
            )
        actual_kinds.append(kinds_lookup[kind_name])
    return actual_kinds


def collect_input_dimensionality_offsets(
    inputs: Dict[str, DynamicInputDefinition],
) -> Dict[str, int]:
    result = {}
    for name, definition in inputs.items():
        if definition.dimensionality_offset != 0:
            result[name] = definition.dimensionality_offset
    return result


def assembly_manifest_class_methods(
    block_type: str,
    manifest_class: Type[BaseModel],
    outputs_definitions: List[OutputDefinition],
    manifest_description: ManifestDescription,
) -> Type[WorkflowBlockManifest]:
    describe_outputs = lambda cls: outputs_definitions
    setattr(manifest_class, "describe_outputs", classmethod(describe_outputs))
    setattr(manifest_class, "get_actual_outputs", describe_outputs)
    accepts_batch_input = (
        lambda cls: len(manifest_description.batch_oriented_parameters) > 0
        or len(manifest_description.parameters_with_scalars_and_batches)
        or manifest_description.accepts_batch_input
    )
    setattr(manifest_class, "accepts_batch_input", classmethod(accepts_batch_input))
    get_parameters_accepting_batches = (
        lambda cls: manifest_description.batch_oriented_parameters
    )
    setattr(
        manifest_class,
        "get_parameters_accepting_batches",
        classmethod(get_parameters_accepting_batches),
    )
    get_parameters_accepting_batches_and_scalars = (
        lambda cls: manifest_description.parameters_with_scalars_and_batches
    )
    setattr(
        manifest_class,
        "get_parameters_accepting_batches_and_scalars",
        classmethod(get_parameters_accepting_batches_and_scalars),
    )
    get_parameters_enforcing_auto_batch_casting = (
        lambda cls: manifest_description.get_parameters_enforcing_auto_batch_casting
    )
    setattr(
        manifest_class,
        "get_parameters_enforcing_auto_batch_casting",
        classmethod(get_parameters_enforcing_auto_batch_casting),
    )
    input_dimensionality_offsets = collect_input_dimensionality_offsets(
        inputs=manifest_description.inputs
    )
    get_input_dimensionality_offsets = lambda cls: input_dimensionality_offsets
    setattr(
        manifest_class,
        "get_input_dimensionality_offsets",
        classmethod(get_input_dimensionality_offsets),
    )
    dimensionality_reference = pick_dimensionality_reference_property(
        block_type=block_type,
        inputs=manifest_description.inputs,
    )
    get_dimensionality_reference_property = lambda cls: dimensionality_reference
    setattr(
        manifest_class,
        "get_dimensionality_reference_property",
        classmethod(get_dimensionality_reference_property),
    )
    get_output_dimensionality_offset = (
        lambda cls: manifest_description.output_dimensionality_offset
    )
    setattr(
        manifest_class,
        "get_output_dimensionality_offset",
        classmethod(get_output_dimensionality_offset),
    )
    accepts_empty_values = lambda cls: manifest_description.accepts_empty_values
    setattr(manifest_class, "accepts_empty_values", classmethod(accepts_empty_values))
    get_execution_engine_compatibility = lambda cls: ">=1.0.0,<2.0.0"
    setattr(
        manifest_class,
        "get_execution_engine_compatibility",
        classmethod(get_execution_engine_compatibility),
    )
    # Dynamic manifests do not subclass WorkflowBlockManifest, so the
    # dependent-resources contract must be patched on explicitly. The python
    # body is opaque to static analysis — `None` (unknown), not `[]` (declares
    # no resources), is the only honest answer.
    discover_dependent_resources = lambda self: None
    setattr(
        manifest_class,
        "discover_dependent_resources",
        discover_dependent_resources,
    )
    # Workload declarations (same for executable and structural compilation):
    # the block IS custom Python, whatever else it does inside is unknown, and
    # its restrictions are the gates the executable path enforces - expressed
    # as conditions on the TARGET configuration, never evaluated against this
    # host's flags by the declaration itself.
    tensor_native = (
        manifest_description.tensor_compatibility is TensorCompatibility.TENSOR_NATIVE
    )

    def discover_work_operations(self):
        return _dynamic_block_work_operations(step_name=self.name)

    # A dynamic manifest does not subclass `WorkflowBlockManifest`, so the
    # public restriction API has to be patched on; it builds the same
    # declaration and applies the flag the same way a built-in manifest does.
    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=_dynamic_block_restrictions(
                step_name=self.name, tensor_native=tensor_native
            ),
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    setattr(manifest_class, "discover_work_operations", discover_work_operations)
    setattr(manifest_class, "get_actual_restrictions", get_actual_restrictions)
    return manifest_class


def _dynamic_block_work_operations(step_name: str) -> Discovery[WorkOperation]:
    return incomplete_discovery(
        [WorkOperation.CUSTOM_PYTHON],
        [
            custom_python_internals_unknown_problem(
                node_id=f"$steps.{step_name}", declaration="operations"
            )
        ],
    )


def _dynamic_block_restrictions(
    step_name: str, tensor_native: bool
) -> Discovery[RuntimeRestriction]:
    items = [
        RuntimeRestriction(
            code="custom_python_execution_disabled",
            severity=Severity.HARD,
            note=(
                "Local custom Python execution is refused when "
                "ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS is False: the "
                "block cannot be compiled or run."
            ),
            applies_to_configuration={
                "ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS": False,
                "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE": "local",
            },
        )
    ]
    if tensor_native:
        items.append(
            RuntimeRestriction(
                code="tensor_native_requires_tensor_representation",
                severity=Severity.HARD,
                note=(
                    "The block declares itself tensor-native, so it cannot run "
                    "on a server using the numpy image representation "
                    "(ENABLE_TENSOR_DATA_REPRESENTATION=False)."
                ),
                applies_to_configuration={"ENABLE_TENSOR_DATA_REPRESENTATION": False},
            )
        )
        items.append(
            RuntimeRestriction(
                code="tensor_native_unsupported_in_modal",
                severity=Severity.HARD,
                note=(
                    "A tensor-native custom Python block cannot be dispatched "
                    "to the Modal executor "
                    "(WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=modal)."
                ),
                applies_to_configuration={
                    "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE": "modal"
                },
            )
        )
    return incomplete_discovery(
        items,
        [
            custom_python_internals_unknown_problem(
                node_id=f"$steps.{step_name}", declaration="restrictions"
            )
        ],
    )


def pick_dimensionality_reference_property(
    block_type: str, inputs: Dict[str, DynamicInputDefinition]
) -> Optional[str]:
    references = []
    for name, definition in inputs.items():
        if definition.is_dimensionality_reference:
            references.append(name)
    if not references:
        return None
    if len(references) == 1:
        return references[0]
    raise DynamicBlockError(
        public_message=f"For dynamic block {block_type} detected multiple inputs declared to be "
        f"dimensionality reference: {references}, whereas at max one should be declared "
        f"to be reference.",
        context="workflow_compilation | dynamic_block_compilation | manifest_compilation",
    )
