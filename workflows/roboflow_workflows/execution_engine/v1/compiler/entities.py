from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional, Set, Type, Union

import networkx as nx
from roboflow_workflows.execution_engine.entities.base import InputType, JsonField
from roboflow_workflows.execution_engine.entities.types import WILDCARD_KIND, Kind
from roboflow_workflows.execution_engine.introspection.entities import ParsedSelector
from roboflow_workflows.prototypes.block import WorkflowBlock, WorkflowBlockManifest


@dataclass(frozen=True)
class BlockSpecification:
    block_source: str
    identifier: str
    block_class: Type[WorkflowBlock]
    manifest_class: Type[WorkflowBlockManifest]


@dataclass(frozen=True)
class InitialisedStep:
    block_specification: BlockSpecification
    manifest: WorkflowBlockManifest
    step: WorkflowBlock


@dataclass(frozen=True)
class ParsedWorkflowDefinition:
    version: str
    inputs: List[InputType]
    steps: List[WorkflowBlockManifest]
    outputs: List[JsonField]


@dataclass(frozen=True)
class GraphCompilationResult:
    execution_graph: nx.DiGraph
    parsed_workflow_definition: ParsedWorkflowDefinition
    available_blocks: List[BlockSpecification]
    initializers: Dict[str, Union[Any, Callable[[None], Any]]]
    kinds_serializers: Dict[str, Callable[[Any], Any]]
    kinds_deserializers: Dict[str, Callable[[str, Any], Any]]


@dataclass(frozen=True)
class StructuralCompilationResult:
    """Output of `compile_workflow_structure` - the compiled graph and the
    parsed definition, without initialised steps, initializers or serializers.
    Built fresh per call; never stored in `COMPILATION_CACHE`."""

    execution_graph: nx.DiGraph
    parsed_workflow_definition: ParsedWorkflowDefinition
    available_blocks: List[BlockSpecification]


@dataclass(frozen=True)
class InputSubstitution:
    input_parameter_name: str
    step_manifest: WorkflowBlockManifest
    manifest_property: str


@dataclass(frozen=True)
class CompiledWorkflow:
    workflow_definition: ParsedWorkflowDefinition
    execution_graph: nx.DiGraph
    steps: Dict[str, InitialisedStep]
    input_substitutions: List[InputSubstitution]
    workflow_json: Dict[str, Any]
    init_parameters: Dict[str, Any]
    kinds_serializers: Dict[str, Callable[[str, Any], Any]] = field(
        default_factory=dict
    )
    kinds_deserializers: Dict[str, Callable[[str, Any], Any]] = field(
        default_factory=dict
    )


class NodeCategory(Enum):
    INPUT_NODE = "INPUT_NODE"
    STEP_NODE = "STEP_NODE"
    OUTPUT_NODE = "OUTPUT_NODE"


@dataclass
class ExecutionGraphNode:
    node_category: NodeCategory
    name: str
    selector: str
    data_lineage: List[str]


@dataclass
class InputNode(ExecutionGraphNode):
    input_manifest: InputType

    @property
    def dimensionality(self) -> int:
        return len(self.data_lineage)

    def is_batch_oriented(self) -> bool:
        return len(self.data_lineage) > 0


@dataclass
class OutputNode(ExecutionGraphNode):
    output_manifest: JsonField
    kind: Union[List[Union[Kind, str]], Dict[str, List[Union[Kind, str]]]] = field(
        default_factory=lambda: [WILDCARD_KIND]
    )

    @property
    def dimensionality(self) -> int:
        return len(self.data_lineage)

    def is_batch_oriented(self) -> bool:
        return len(self.data_lineage) > 0


class NodeInputCategory(Enum):
    NON_BATCH_INPUT_PARAMETER = "NON_BATCH_INPUT_PARAMETER"
    BATCH_INPUT_PARAMETER = "BATCH_INPUT_PARAMETER"
    NON_BATCH_STEP_OUTPUT = "NON_BATCH_STEP_OUTPUT"
    BATCH_STEP_OUTPUT = "BATCH_STEP_OUTPUT"
    STATIC_VALUE = "STATIC_VALUE"


INPUTS_REFERENCES = {
    NodeInputCategory.NON_BATCH_INPUT_PARAMETER,
    NodeInputCategory.BATCH_INPUT_PARAMETER,
}
STEPS_OUTPUTS_REFERENCES = {
    NodeInputCategory.NON_BATCH_STEP_OUTPUT,
    NodeInputCategory.BATCH_STEP_OUTPUT,
}


@dataclass(frozen=True)
class ParameterSpecification:
    parameter_name: str
    nested_element_key: Optional[str] = None
    nested_element_index: Optional[int] = None


@dataclass(frozen=True)
class StepInputDefinition:
    parameter_specification: ParameterSpecification
    category: NodeInputCategory

    def points_to_input(self) -> bool:
        return self.category in INPUTS_REFERENCES

    def points_to_step_output(self) -> bool:
        return self.category in STEPS_OUTPUTS_REFERENCES

    def is_static_value(self) -> bool:
        return self.category is NodeInputCategory.STATIC_VALUE

    @abstractmethod
    def is_batch_oriented(self) -> bool:
        pass

    @abstractmethod
    def get_dimensionality(self) -> int:
        pass

    @classmethod
    def is_compound_input(cls) -> bool:
        return False


@dataclass(frozen=True)
class DynamicStepInputDefinition(StepInputDefinition):
    data_lineage: List[str]
    selector: str

    def is_batch_oriented(self) -> bool:
        return len(self.data_lineage) > 0

    def get_dimensionality(self) -> int:
        return len(self.data_lineage)


@dataclass(frozen=True)
class StaticStepInputDefinition(StepInputDefinition):
    value: Any

    def is_batch_oriented(self) -> bool:
        return False

    def get_dimensionality(self) -> int:
        return 0


@dataclass(frozen=True)
class CompoundStepInputDefinition:
    name: str
    nested_definitions: Union[List[StepInputDefinition], Dict[str, StepInputDefinition]]

    @classmethod
    def is_compound_input(cls) -> bool:
        return True

    def represents_list_of_inputs(self) -> bool:
        return isinstance(self.nested_definitions, list)

    @abstractmethod
    def iterate_through_definitions(self) -> Generator[StepInputDefinition, None, None]:
        pass


@dataclass(frozen=True)
class ListOfStepInputDefinitions(CompoundStepInputDefinition):
    nested_definitions: List[StepInputDefinition]

    def iterate_through_definitions(self) -> Generator[StepInputDefinition, None, None]:
        for definition in self.nested_definitions:
            yield definition


@dataclass(frozen=True)
class DictOfStepInputDefinitions(CompoundStepInputDefinition):
    nested_definitions: Dict[str, StepInputDefinition]

    def iterate_through_definitions(self) -> Generator[StepInputDefinition, None, None]:
        for definition in self.nested_definitions.values():
            yield definition


StepInputData = Dict[str, Union[StepInputDefinition, CompoundStepInputDefinition]]


@dataclass
class AutoBatchCastingConfig:
    casted_dimensionality: int
    lineage_support: Optional[List[str]]


@dataclass
class StepNode(ExecutionGraphNode):
    step_manifest: WorkflowBlockManifest
    input_data: StepInputData = field(default_factory=dict)
    # Input name -> whether serialized OBB dictionaries must also be rejected.
    inputs_requiring_native_obb_check: Dict[str, bool] = field(default_factory=dict)
    dimensionality_reference_property: Optional[str] = None
    child_execution_branches: Dict[str, str] = field(default_factory=dict)
    execution_branches_impacting_inputs: Set[str] = field(default_factory=set)
    batch_oriented_parameters: Set[str] = field(default_factory=set)
    auto_batch_casting_lineage_supports: Dict[str, AutoBatchCastingConfig] = field(
        default_factory=dict
    )
    control_flow_lineage_dims: List[int] = field(
        default_factory=list,
        metadata={
            "help": "The number of dimensions at which masks are provided through the control-flow lineage support"
        },
    )
    control_flow_lineage_support: List[str] = field(
        default_factory=list,
        metadata={
            "help": "The deepest control-flow lineage (mask level) supported by the step"
        },
    )
    step_execution_dimensionality: int = 0
    reference_dimensionality: int = field(
        default=0,
        metadata={
            "help": "Depth of the reference lineage the step's output lineage was "
            "derived from - the effective compiled input depth (control-flow "
            "lineage depth for input-less controlled steps). NOT the executor "
            "loop depth (`step_execution_dimensionality`): reducers and "
            "mixed-depth parameters make those two differ."
        },
    )

    def controls_flow(self) -> bool:
        if self.child_execution_branches:
            return True
        return False

    @property
    def output_dimensionality(self) -> int:
        return len(self.data_lineage)

    def is_batch_oriented(self) -> bool:
        return (
            len(self.batch_oriented_parameters) > 0
            or len(self.control_flow_lineage_support) > 0
        )


@dataclass(frozen=True)
class PropertyPredecessorDefinition:
    predecessor_selector: str
    parsed_selector: ParsedSelector


@dataclass(frozen=True)
class InputDimensionalitySpecification:
    actual_dimensionality: int
    expected_offset: int
