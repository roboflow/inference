"""Class-owned block declarations for the V2 execution engine.

A block is one Python class. The class itself declares everything the engine
and tools need; nothing is restated in a separate registry::

    class Scale(Block):
        \"\"\"Multiply a number by a factor.\"\"\"

        type = "demo/scale@v1"
        outputs = {"scaled": Output(FLOAT_KIND)}

        class Params(BlockParams):
            value: Ref(FLOAT_KIND)
            factor: float | Ref(FLOAT_KIND) = 2.0

        def run(self, *, value: float, factor: float) -> dict:
            return {"scaled": value * factor}

Parameters live in a nested Pydantic model. The same field accepts a literal,
its default, a workflow-input selector or an upstream-output selector,
depending on its annotation. Selector annotations (``Ref``, ``Group``,
``StepRef``) may be the whole field or the elements of one ``list`` / values of
one ``dict`` level; each such leaf keeps its own role and batch mode. Strings
at undeclared positions always stay literal. Deeper nesting, selectors inside
nested models and two selector alternatives for one position are rejected, as
in V1's single container level. Names follow V1 selector segments (letters,
digits, ``_``, ``-``; ``$steps.parse.2026``) and complete strings are matched
with ``fullmatch``. Pydantic aliases decide the keys a step writes; each
``FieldSpec`` relates its field name to those keys (``input_paths``) and to
its JSON schema property (``schema_property``).

Each output declares its layout relative to the step's invocation level ``P``
and where its source/temporal context comes from:

* ``Output(...)``: one value per invocation, at ``P``.
* ``Output(..., expand="axis")``: a ``Batch`` of new children per invocation.
* ``Output(..., preserve="group_field")``: a ``Batch`` with one value per child
  of that ``Group`` field, keeping the group's existing axis and indices.
* ``source="field"``: take context from that field's bound values;
  ``context_policy="common_or_none"`` keeps a context only when all
  contributing values share it. Without ``source``, all data bindings of the
  invocation contribute under the same policy.

Collapse needs no keyword: a block with a ``Group`` field runs once per parent,
so its ordinary outputs sit at the parent level. Outputs taking context from a
``Group`` field may pick it from one member instead::

    policy            block returns                 context of the result
    common_or_none    the value                     shared by all members, else None
    first / last      the value                     temporal: first / last member;
                                                    sample: common_or_none
    selected          Selected(index[, value])      sample and temporal of the
                                                    chosen member
    selected+expand   Selection(indices[, values])  per child: its chosen member

``index`` is a full logical index from the delivered ``Batch.indices``, e.g.
``Selected(frames.indices[best])``. Without ``value`` the chosen member's
payload object itself is the result. A selection is a new, non-stationary
collection axis, even with one child.

Invalid declarations raise ``DeclarationError`` while the class is created.
``spec_of(cls)`` returns the validated ``BlockSpec`` the compiler, executor,
catalogue and dynamic-block assembly consume.
"""

import inspect
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    Any,
    ClassVar,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Type,
    Union,
)

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)
from pydantic.fields import FieldInfo
from roboflow_workflows.v2.engine import recovery as _recovery
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
    declaration_failed_problem,
    declaration_unavailable_problem,
    normalize_declaration,
)
from roboflow_workflows.v2.data.kinds import Kind, normalize_kinds
from roboflow_workflows.v2.data.readiness import ResultWrapper
from roboflow_workflows.v2.engine._selectors import (
    DATA_SELECTOR_HINT,
    BATCH_MODES,
    DATA_SELECTOR_PATTERN,
    SELECTOR_PREFIXES,
    SELECTOR_SEGMENT,
    STEP_SELECTOR_PATTERN,
    BatchMode,
    ContainerKind,
    Group,
    ParsedSelector,
    Ref,
    SelectorMarker,
    SelectorRole,
    StepRef,
    analyze_annotation,
    field_annotation,
    is_selector_segment,
    parse_selector,
)
from roboflow_workflows.v2.engine._validation import (
    ParamsValidator,
    clean_errors,
)
from roboflow_workflows.v2.engine.context import ExecutionContextReader
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    DeclarationError,
    FieldPath,
    ParamsValidationError,
    ResolvedParameterError,
    SelectorError,
    StepPath,
    format_step_path,
)
from roboflow_workflows.v2.engine.events import Event, validate_events
from roboflow_workflows.v2.engine.implementations import (
    DEFAULT_IMPLEMENTATION,
    PHASE_OVERLAP_ATTRIBUTE,
    QUALITY_ATTRIBUTE,
    RESERVED_PHASE_NAMES,
    ImplementationSpec,
    check_keyword_signature,
    read_implementation_specs,
    read_state_requirements,
    read_phase_overlap,
    read_quality_labels,
)
from roboflow_workflows.v2.engine.phases import (
    declare_phases,
    read_phase_graph,
)
from roboflow_workflows.v2.engine.processing import (
    StatePartition,
    StateRequirements,
)
from roboflow_workflows.v2.engine.resources import (
    MANAGED_STATE_RESOURCE,
    ResourceSpec,
    read_resource_specs,
)

__all__ = [
    "BATCH_MODES",
    "CONTEXT_POLICIES",
    "DATA_SELECTOR_PATTERN",
    "SELECTOR_SEGMENT",
    "STEP_SELECTOR_PATTERN",
    "BatchMode",
    "Block",
    "BlockParams",
    "BlockSpec",
    "ContextPolicy",
    "DependentResource",
    "FieldSpec",
    "Group",
    "InputPath",
    "Output",
    "OutputTransform",
    "ParsedSelector",
    "Ref",
    "Select",
    "SelectorMarker",
    "Selected",
    "Selection",
    "SelectorUse",
    "StepRef",
    "Stop",
    "WorkloadDeclaration",
    "is_selector_segment",
    "parse_selector",
    "spec_of",
]


OutputTransform = Literal["same", "expand", "preserve"]
ContextPolicy = Literal["common_or_none", "first", "last", "selected"]
InputPath = Tuple[Union[str, int], ...]
"""Location of a parameter in the step mapping: object keys and list indices."""

CONTEXT_POLICIES: Tuple[str, ...] = ("common_or_none", "first", "last", "selected")
MEMBER_POLICIES: Tuple[str, ...] = ("first", "last", "selected")
"""Policies taking context from one member of the ``source`` group."""
RESERVED_PARAM_NAMES: Tuple[str, ...] = ("type", "name")

_IDENTITY = re.compile(r"[A-Za-z0-9_\-./@]+")


class BlockParams(BaseModel):
    """Base class of every block's nested ``Params`` model.

    Unknown parameters are rejected and validated instances are immutable.
    ``type`` and ``name`` belong to the step, not to the block, and cannot be
    declared as fields.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        """Mark secret-bearing parameters private, including literal alternatives."""
        schema = handler(core_schema)
        for field in schema.get("properties", {}).values():
            if _accepts_secret(field):
                field["private"] = True
        return schema


def _accepts_secret(schema: Any) -> bool:
    """Follow selector arms and supported list/dict leaf schemas."""
    if not isinstance(schema, dict):
        return False
    selector = schema.get("selector")
    if isinstance(selector, dict) and {
        "secret",
        "roboflow_api_key",
        "ROBOFLOW_MANAGED_KEY",
    }.intersection(selector.get("kinds", ())):
        return True
    return (
        _accepts_secret(schema.get("items"))
        or _accepts_secret(schema.get("additionalProperties"))
        or any(_accepts_secret(item) for item in schema.get("anyOf", ()))
    )


@dataclass(frozen=True, init=False)
class Output:
    """Declaration of one block output.

    Args:
        *kinds: Kinds of produced values; none means the wildcard.
        expand: Key of a new nesting axis. The block returns a ``Batch`` of
            children for each invocation.
        preserve: Name of a ``Group`` field. The block returns a ``Batch``
            with one value per child of that group, keeping its axis.
        stationary: With ``expand``, the producer's promise that child
            position ``k`` identifies the same logical entity or region in
            every arrival, so a window may collect each position over time.
            Fixed configured crops are one example. The engine checks the
            declared structure and contradictions in known source identities.
            It cannot prove that position ``k`` shows the same region, so the
            block is responsible for keeping that promise. Children that
            depend on the data or can be reordered without this guarantee
            (for example crops around detections) stay non-stationary and must
            be collapsed before temporal collection.
        source: Field whose bound values provide the output's source and
            temporal context. ``None`` uses every data binding. A declared
            ``source`` also tells the compile-time mutation checks
            (``Block.mutates``, ``retains_inputs``, ``retains_outputs``) that
            the output may carry payload objects bound to that field. The
            checks follow only these declared paths; they cannot inspect
            ``run``. An output that returns an input object or a part of it
            should therefore declare that field as ``source``. Without it, a
            mutation that reaches the object through this output is not
            reported. The checks are conservative hints, not proof that every
            shared object is found.
        context_policy: How several contributing contexts combine:
            ``common_or_none`` keeps one only when all are equal; ``first`` /
            ``last`` take the temporal context of the first / last member of
            the ``source`` group; ``selected`` takes both contexts of the
            member the block returns with ``Selected`` (or, with ``expand``,
            ``Selection``). The last three need a ``Group`` ``source``.
        description: Human-readable meaning of the output.

    Raises:
        DeclarationError: On invalid kinds, both ``expand`` and ``preserve``,
            invalid names, ``stationary`` without ``expand``, an unknown
            context policy, a ``source`` differing from ``preserve``, a member
            policy without ``source`` or with ``preserve``, or a stationary
            selection.
    """

    kinds: Tuple[Kind, ...]
    expand: Optional[str]
    preserve: Optional[str]
    stationary: bool
    source: Optional[str]
    context_policy: ContextPolicy
    description: str

    def __init__(
        self,
        *kinds: Kind,
        expand: Optional[str] = None,
        preserve: Optional[str] = None,
        stationary: bool = False,
        source: Optional[str] = None,
        context_policy: ContextPolicy = "common_or_none",
        description: str = "",
    ):
        try:
            normalized_kinds = normalize_kinds(kinds, context="Output")
        except ContractError as error:
            raise DeclarationError(str(error)) from error
        if expand is not None and preserve is not None:
            raise DeclarationError(
                "Output declares both expand and preserve; choose one layout"
            )
        if expand is not None and not is_selector_segment(expand):
            raise DeclarationError(
                f"Output expand axis key must use letters, digits, _ or -, got {expand!r}"
            )
        for label, value in (("preserve", preserve), ("source", source)):
            if value is not None and not (
                isinstance(value, str) and value.isidentifier()
            ):
                raise DeclarationError(
                    f"Output {label} must name a Params field, got {value!r}"
                )
        if not isinstance(stationary, bool):
            raise DeclarationError(
                f"Output stationary must be a bool, got {stationary!r}"
            )
        if stationary and expand is None:
            raise DeclarationError("Output stationary=True requires expand")
        if context_policy not in CONTEXT_POLICIES:
            raise DeclarationError(
                f"Output context_policy must be one of {list(CONTEXT_POLICIES)}, "
                f"got {context_policy!r}"
            )
        if preserve is not None and source not in (None, preserve):
            raise DeclarationError(
                f"Output preserving {preserve!r} takes its context from that group; "
                f"source {source!r} cannot differ"
            )
        if context_policy in MEMBER_POLICIES:
            if preserve is not None:
                raise DeclarationError(
                    f"Output preserving {preserve!r} keeps every member's context; "
                    f"context_policy={context_policy!r} does not apply"
                )
            if source is None:
                raise DeclarationError(
                    f"Output context_policy={context_policy!r} picks one member of "
                    "a group; name that Group field with source=..."
                )
        if context_policy == "selected" and stationary:
            raise DeclarationError(
                "Output with context_policy='selected' and expand returns a "
                "Selection, whose chosen members change between arrivals; it "
                "cannot be stationary"
            )

        values = {
            "kinds": normalized_kinds,
            "expand": expand,
            "preserve": preserve,
            "stationary": stationary,
            "source": preserve if preserve is not None else source,
            "context_policy": context_policy,
            "description": description,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def kind_names(self) -> Tuple[str, ...]:
        """Declared kind names."""
        return tuple(kind.name for kind in self.kinds)

    @property
    def transform(self) -> OutputTransform:
        """Layout of the output relative to the step's invocation level."""
        if self.expand is not None:
            return "expand"
        if self.preserve is not None:
            return "preserve"

        return "same"

    @property
    def returns(self) -> str:
        """Form ``run`` returns for this output, per invocation."""
        if self.context_policy == "selected":
            return "Selection" if self.expand is not None else "Selected"
        if self.transform == "same":
            return "value"

        return "Batch"

    def describe(self) -> Dict[str, Any]:
        """Return a JSON-friendly description."""
        description = {
            "kinds": list(self.kind_names),
            "transform": self.transform,
            "returns": self.returns,
            "expand": self.expand,
            "preserve": self.preserve,
            "stationary": self.stationary,
            "source": self.source,
            "context_policy": self.context_policy,
            "description": self.description,
        }

        return description


@dataclass(frozen=True, init=False)
class Select:
    """Result of a control block: the targets whose branches continue.

    Targets are selector strings exactly as the block received them from its
    ``StepRef`` fields. Targets that are not selected are denied for this
    invocation.

    Args:
        targets: One selector or an iterable of selectors; empty denies all.

    Raises:
        ContractError: When a target is not a complete step selector.
    """

    targets: Tuple[str, ...]

    def __init__(self, targets: Union[str, Iterable[str]] = ()):
        if isinstance(targets, str):
            targets = (targets,)
        normalized = tuple(targets)
        for target in normalized:
            try:
                parsed = parse_selector(target)
            except SelectorError as error:
                raise ContractError(
                    f"Select targets must be step selectors like '$steps.name', "
                    f"got {target!r}"
                ) from error
            if parsed.target != "step":
                raise ContractError(
                    f"Select targets must be step selectors like '$steps.name', "
                    f"got {target!r}"
                )

        object.__setattr__(self, "targets", normalized)


@dataclass(frozen=True, init=False)
class Stop(Select):
    """Control result that denies every target of this invocation."""

    def __init__(self):
        super().__init__(())


class _SamePayload:
    """Marker of a ``Selected`` value: the chosen member's own payload."""

    def __repr__(self) -> str:
        return "<chosen payload>"


SAME_PAYLOAD = _SamePayload()


def _member_index(value: Any) -> Tuple[int, ...]:
    if (
        not isinstance(value, tuple)
        or not value
        or not all(
            isinstance(part, int) and not isinstance(part, bool) for part in value
        )
    ):
        raise ContractError(
            f"a selected index is a full logical index from Batch.indices, such as "
            f"(0, 3), got {value!r}; a position p is written group.indices[p]"
        )

    return value


@dataclass(frozen=True, init=False)
class Selected(ResultWrapper):
    """One chosen member of a ``Group``, returned for a ``selected`` output.

    The engine resolves the result's sample and temporal context from the
    chosen member, so the output carries that member's PTS.

    Args:
        index: Full logical index of the member, taken from the delivered
            ``Batch.indices`` (``frames.indices[best]``), not its position.
        value: Result to emit. Omitted, the member's payload object itself is
            emitted; a transformed value keeps the member's context.

    Raises:
        ContractError: When ``index`` is not a non-empty tuple of integers.
    """

    index: Tuple[int, ...]
    value: Any

    def __init__(self, index: Tuple[int, ...], value: Any = SAME_PAYLOAD):
        object.__setattr__(self, "index", _member_index(index))
        object.__setattr__(self, "value", value)

    def result_payload(self) -> Any:
        """Return the selected value for readiness validation."""
        return self.value


@dataclass(frozen=True, init=False)
class Selection(ResultWrapper):
    """Chosen members of a ``Group``, returned for a ``selected`` expand output.

    The result is a new collection with one child per chosen member, in the
    requested order, each with that member's sample and temporal context. It
    stays a collection even with one child.

    Args:
        indices: Full logical indices of the members, from the delivered
            ``Batch.indices``; each at most once.
        values: Results to emit, one per index. Omitted, the members' payload
            objects themselves are emitted.

    Raises:
        ContractError: On a malformed or repeated index, or ``values`` of a
            different length.
    """

    indices: Tuple[Tuple[int, ...], ...]
    values: Optional[Tuple[Any, ...]]

    def __init__(
        self,
        indices: Iterable[Tuple[int, ...]],
        values: Optional[Iterable[Any]] = None,
    ):
        normalized = tuple(_member_index(index) for index in indices)
        repeated = sorted(
            {index for index in normalized if normalized.count(index) > 1}
        )
        if repeated:
            raise ContractError(
                f"Selection repeats member(s) {[list(index) for index in repeated]}; "
                "each member can be chosen once"
            )
        chosen_values = None if values is None else tuple(values)
        if chosen_values is not None and len(chosen_values) != len(normalized):
            raise ContractError(
                f"Selection has {len(normalized)} indices but {len(chosen_values)} "
                "values"
            )

        object.__setattr__(self, "indices", normalized)
        object.__setattr__(self, "values", chosen_values)

    def result_payload(self) -> Any:
        """Return the selected values for readiness validation."""
        return self.values

    def chosen(self) -> List[Selected]:
        """Return one ``Selected`` per chosen member, in the requested order."""
        values = self.values or (SAME_PAYLOAD,) * len(self.indices)
        members = [Selected(index, value) for index, value in zip(self.indices, values)]

        return members


class DependentResource(BaseModel):
    """External resource a step needs, reported by workload introspection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_type: str = Field(
        description="Category of the resource, e.g. a model or a project.",
        examples=["roboflow_platform_model"],
    )
    identifier: str = Field(
        description=(
            "Resource identifier. A selector string when the identifier is "
            "only known at run time."
        ),
        examples=["yolov8n-640", "$inputs.model_id"],
    )
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional JSON-friendly facts about the resource.",
    )


@dataclass(frozen=True)
class StaticWorkload:
    """Explicit defaults for blocks with known work and no other dependencies.

    Args:
        operations: Categories of work the block can perform.
        restrictions: Portable runtime caveats for the block.

    A parameter-dependent hook overrides only its own domain. Blocks without
    a declaration or hook continue to report that domain as unknown.
    """

    operations: Tuple[WorkOperation, ...]
    restrictions: Tuple[RuntimeRestriction, ...] = ()


@dataclass(frozen=True)
class WorkloadDeclaration:
    """Normalized workload declarations of one configured step.

    Args:
        dependencies: External resources, as ``Discovery`` items.
        operations: Meaningful work performed, usually ``WorkOperation`` items.
        restrictions: ``RuntimeRestriction`` items with conditions intact.
    """

    dependencies: Discovery
    operations: Discovery
    restrictions: Discovery


@dataclass(frozen=True)
class FieldSpec:
    """Declared structure of one ``Params`` field.

    Args:
        name: Field name, identical to the ``run`` keyword argument.
        required: Whether the step must supply the field.
        has_default: Whether an omitted field takes a default.
        whole: Marker when the whole field may be a selector.
        leaves: Marker for list elements or dict values.
        container: ``"list"`` or ``"dict"`` when ``leaves`` is set.
        literal_allowed: Whether a non-selector value is accepted.
        description: Field description from the ``Params`` model.
        input_paths: Locations in the step mapping that Pydantic reads the
            field from, in its lookup order: the aliases (``alias``,
            ``validation_alias``, ``AliasChoices``, ``AliasPath``) when the
            model validates by alias, then the field name only when the model
            validates by name or the field has no alias. A step supplies one
            of them; supplying a second is rejected as an extra input. Paths
            under the step's own ``type``/``name`` keys are omitted, so a
            field may have none. Several fields may share a path.
        schema_property: Key of ``BlockSpec.params_schema()["properties"]``
            describing the field's value; several fields may share one. It is
            itself a writable key only when ``(schema_property,)`` is in
            ``input_paths``: Pydantic names the property of an
            ``AliasPath``-only field after the field.
    """

    name: str
    required: bool
    has_default: bool
    whole: Optional[SelectorMarker]
    leaves: Optional[SelectorMarker]
    container: Optional[ContainerKind]
    literal_allowed: bool
    description: Optional[str]
    input_paths: Tuple[InputPath, ...]
    schema_property: str

    @property
    def input_path(self) -> Optional[InputPath]:
        """First accepted location made of object keys only, or ``None``.

        A JSON writer nests one object per key and puts the value last.
        Locations with list indices are listed in ``input_paths`` only.
        """
        for path in self.input_paths:
            if all(isinstance(segment, str) for segment in path):
                return path

        return None

    @property
    def markers(self) -> Tuple[SelectorMarker, ...]:
        """Declared markers: whole field first, then container leaves."""
        return tuple(
            marker for marker in (self.whole, self.leaves) if marker is not None
        )

    @property
    def accepts_selectors(self) -> bool:
        """Whether any position of the field may hold a selector."""
        return bool(self.markers)

    @property
    def role(self) -> Optional[SelectorRole]:
        """Selector role of the field, or ``None`` for literal-only fields."""
        if not self.markers:
            return None

        return self.markers[0].role

    def marker_at(self, position: Tuple[Any, ...]) -> Optional[SelectorMarker]:
        """Return the marker governing ``()`` (whole field) or a leaf position.

        Args:
            position: ``()`` or ``(index_or_key,)``.

        Returns:
            The marker, or ``None`` when no selector is declared there.
        """
        marker = self.whole if not position else self.leaves

        return marker

    def describe(self) -> Dict[str, Any]:
        """Return a JSON-friendly description."""
        description = {
            "required": self.required,
            "literal_allowed": self.literal_allowed,
            "whole_selector": self.whole.describe() if self.whole else None,
            "leaf_selector": self.leaves.describe() if self.leaves else None,
            "container": self.container,
            "description": self.description,
            "input_path": list(self.input_path) if self.input_path else None,
            "input_paths": [list(path) for path in self.input_paths],
            "schema_property": self.schema_property,
        }

        return description


@dataclass(frozen=True)
class SelectorUse:
    """One selector found in validated step parameters.

    Args:
        field: Field holding the selector.
        position: ``()`` for the whole field, ``(i,)`` for a list element or
            ``(key,)`` for a dict value.
        selector: Selector text as written.
        marker: Declaration of that position (role, kinds, batch mode).
    """

    field: str
    position: Tuple[Any, ...]
    selector: str
    marker: SelectorMarker

    @property
    def field_path(self) -> FieldPath:
        """Field name followed by the position inside it."""
        return (self.field,) + self.position


@dataclass(frozen=True)
class BlockSpec:
    """Validated, class-owned declaration of one block type.

    Built once per concrete ``Block`` subclass; read it with ``spec_of``.
    Holds no instance and allocates no resource.

    Args:
        type: Canonical identity used by workflow steps.
        aliases: Additional accepted identities.
        block_class: The declaring class.
        params_model: The nested ``Params`` model.
        fields: Field declarations in model order, keyed by field name (not
            by alias; see ``FieldSpec.input_paths``).
        outputs: Static output declarations.
        configured_outputs: Whether ``describe_outputs`` derives outputs from
            literal parameters.
        output_fields: Literal-only fields that shape configured outputs.
        implementations: Runnable implementations in preference order: the
            declared ones, or the block itself as the single ``default``.
        is_control: Whether the block routes control via ``StepRef`` fields.
        accepts_batches: Capability: some selector declares ``always`` or
            ``if_varying`` batch delivery. Whether a particular step receives
            batches depends on its bindings (``PlannedStep.delivers_batches``).
        accepts_empty: Whether missing, filtered or ``None`` inputs still
            invoke the block.
        mutates: Fields whose bound payloads the block may modify in place.
        engine_compatibility: PEP 440 specifier of supported engine versions.
        description: Block documentation.
        metadata: Free-form UI and catalogue metadata.
        kinds: Every kind referenced by fields and static outputs.
        events: Events the block may emit, by name.
        prunable: Capability: a call none of whose outputs is demanded may be
            left out entirely without changing observable behaviour
            (``Block.prunable``). ``False`` (default) retains every call.
        retains_inputs: Fields whose bound payloads the block may keep after
            the call returns (``Block.retains_inputs``).
        retains_outputs: Outputs whose values the block, or one of its
            resources, may keep after the call returns
            (``Block.retains_outputs``). For configured outputs the names are
            checked by ``resolve_outputs``.
    """

    type: str
    aliases: Tuple[str, ...]
    block_class: type
    params_model: Type[BlockParams]
    fields: Mapping[str, FieldSpec]
    outputs: Mapping[str, Output]
    configured_outputs: bool
    output_fields: Tuple[str, ...]
    implementations: Tuple[ImplementationSpec, ...]
    is_control: bool
    accepts_batches: bool
    accepts_empty: bool
    mutates: Tuple[str, ...]
    engine_compatibility: Optional[str]
    description: str
    metadata: Mapping[str, Any]
    kinds: Tuple[Kind, ...]
    _validator: ParamsValidator = field(repr=False, compare=False)
    events: Mapping[str, Event] = field(default_factory=lambda: MappingProxyType({}))
    prunable: bool = False
    retains_inputs: Tuple[str, ...] = ()
    retains_outputs: Tuple[str, ...] = ()
    state_partition: Optional[StatePartition] = None

    @property
    def resources(self) -> Optional[Tuple[ResourceSpec, ...]]:
        """Constructor resources of an ordinary block, the block itself.

        ``None`` for a block listing ``implementations``: it is never
        constructed, and each ``ImplementationSpec`` lists its own resources.
        """
        default, *alternatives = self.implementations
        if alternatives or default.implementation_class is not self.block_class:
            return None

        return default.resources

    @property
    def identities(self) -> Tuple[str, ...]:
        """Canonical type followed by aliases."""
        return (self.type,) + self.aliases

    def validate_params(
        self,
        raw: Mapping[str, Any],
        *,
        step_path: StepPath = (),
    ) -> BlockParams:
        """Validate step parameters, keeping selectors as strings.

        ``type`` and ``name`` keys, when present, are ignored. Explicitly
        supplied values, including ``None``, are recorded in
        ``params.model_fields_set``; defaults are not.

        Args:
            raw: Step mapping or its parameters.
            step_path: Step location for error messages.

        Returns:
            Validated, immutable parameters.

        Raises:
            ParamsValidationError: When Pydantic rejects the parameters or an
                author validator raises an exception, retained as the cause.
            SelectorError: When a selector-capable position holds a string
                that starts like a selector but is malformed.
        """
        params = _validate_declared_params(
            self._validator,
            self.fields,
            raw,
            owner=f"{format_step_path(step_path)} ({self.type})",
            step_path=step_path,
        )

        return params

    def find_selectors(self, params: BlockParams) -> Tuple[SelectorUse, ...]:
        """Find every selector at a declared position of validated params.

        Args:
            params: Parameters returned by ``validate_params``.

        Returns:
            Selector uses in field order, then list order or dict key order.
            Each keeps the leaf's role, kinds and batch mode.
        """
        uses = _find_selector_uses(self.fields, params)

        return uses

    def validate_resolved_arguments(
        self, params: BlockParams, arguments: Mapping[str, Any]
    ) -> None:
        """Check one logical invocation after its selectors were resolved.

        Call it once per logical invocation, before values are packed into
        batches. ``arguments`` holds one value per ``Params`` field: literals
        as validated in ``params`` (also a literal the engine casts into a
        group or batch, which stays the literal here), each selected ``Ref``
        leaf as its resolved payload for this invocation, each selected
        ``Group`` leaf as the ``Batch`` of its children, and ``None`` for an
        unavailable leaf.

        Selected payloads are checked against their ``Ref``/``Group`` kinds,
        independently of any literal alternative. Shared field constraints
        (outer ``Field(...)`` metadata) and the author's field and model
        validators then run on the resolved values; literal-only fields are
        not revalidated. Nothing is converted or copied: the call returns
        nothing and the caller delivers its own values.

        Args:
            params: Parameters returned by ``validate_params`` for the step.
            arguments: Resolved arguments of one invocation, by field name.

        Raises:
            ResolvedParameterError: With ``field_path`` of the first violation.
        """
        # find_selectors without building SelectorUse objects: this runs per
        # logical invocation.
        selected = [
            (field_path, marker)
            for field_path, candidate, marker in _selector_candidates(
                self.fields, params
            )
            if marker.role != "step" and marker.matches(candidate)
        ]
        self._validator.check_resolved(params, arguments, selected)

    def validate_resolved_value(
        self,
        field_name: str,
        value: Any,
        *,
        position: Tuple[Any, ...] = (),
    ) -> Any:
        """Check one selected value against its position only.

        Applies the kinds of the selector at ``position`` and the constraints
        shared by that position (outer ``Field`` metadata), never a literal
        alternative. Field and model validators need the whole invocation;
        use ``validate_resolved_arguments`` for them.

        Args:
            field_name: Field holding the selector.
            value: Resolved value; ``None`` (unavailable) is not checked.
            position: ``()`` for the whole field or ``(index_or_key,)``.

        Returns:
            ``value`` itself, unchanged.

        Raises:
            ResolvedParameterError: On a wrong kind or violated constraint.
        """
        marker = self.fields[field_name].marker_at(tuple(position))
        if value is None or marker is None:
            return value

        path = (field_name,) + tuple(position)
        try:
            marker.check_payload(value)
        except ContractError as error:
            raise ResolvedParameterError(
                f"{self.type} parameter {'.'.join(map(str, path))} is not a valid "
                f"{list(marker.kind_names)}: {error}",
                field_path=path,
            ) from error
        self._validator.check_value(field_name, value, position=tuple(position))

        return value

    def resolve_outputs(self, params: BlockParams) -> Mapping[str, Output]:
        """Return the outputs of a configured step.

        Args:
            params: Validated parameters of the step.

        Returns:
            Static outputs, or those derived by ``describe_outputs``.

        Raises:
            DeclarationError: When ``describe_outputs`` returns an invalid
                declaration or leaves out an output named in
                ``retains_outputs``.
        """
        if not self.configured_outputs:
            return self.outputs

        declared = self.block_class.describe_outputs(params)
        outputs = _validate_outputs(
            declared,
            fields=self.fields,
            block_class=self.block_class.__name__,
            origin="describe_outputs()",
        )
        _check_retained_outputs(
            self.retains_outputs,
            outputs=outputs,
            fail=lambda message: DeclarationError(
                f"describe_outputs() {message}", block_class=self.block_class.__name__
            ),
        )

        return outputs

    def describe_workload(
        self,
        params: BlockParams,
        *,
        node_id: str,
        implementation: Optional[ImplementationSpec] = None,
    ) -> WorkloadDeclaration:
        """Normalize the block's workload hooks for one configured step.

        ``None`` from a hook means unknown and yields an incomplete discovery.
        A raising hook yields an incomplete discovery with a failure problem;
        the exception text is not reported. Nothing is constructed.

        Args:
            params: Validated parameters of the step.
            node_id: Step selector used in reported problems.
            implementation: Selected implementation. Each hook it defines
                replaces the block's; the others stay the block's.

        Returns:
            Dependencies, operations and restrictions.
        """
        owner = implementation.implementation_class if implementation else None
        declaration = WorkloadDeclaration(
            dependencies=self._discover(
                "discover_dependent_resources",
                params,
                owner=owner,
                node_id=node_id,
                domain="resources",
            ),
            operations=self._discover(
                "discover_work_operations",
                params,
                owner=owner,
                node_id=node_id,
                domain="operations",
            ),
            restrictions=self._discover(
                "discover_restrictions",
                params,
                owner=owner,
                node_id=node_id,
                domain="restrictions",
            ),
        )

        return declaration

    def params_schema(self) -> Dict[str, Any]:
        """Return the JSON schema of the parameters, including selector metadata.

        Property names follow the model's ``validate_by_alias`` setting. Each
        ``FieldSpec.schema_property`` names the property of its field.
        """
        schema = _params_json_schema(self.params_model)

        return schema

    def describe(self) -> Dict[str, Any]:
        """Return a JSON-friendly description without creating an instance.

        A block listing implementations has no top-level ``resources``; each
        entry of ``implementations`` describes its own.
        """
        resources = self.resources
        description = {
            "type": self.type,
            "aliases": list(self.aliases),
            "class": f"{self.block_class.__module__}.{self.block_class.__qualname__}",
            "description": self.description,
            "params_schema": self.params_schema(),
            "fields": {name: spec.describe() for name, spec in self.fields.items()},
            "outputs": {
                name: output.describe() for name, output in self.outputs.items()
            },
            "configured_outputs": self.configured_outputs,
            "output_fields": list(self.output_fields),
            "resources": [resource.describe() for resource in resources or ()],
            "implementations": [
                implementation.describe() for implementation in self.implementations
            ],
            "is_control": self.is_control,
            "accepts_batches": self.accepts_batches,
            "accepts_empty": self.accepts_empty,
            "mutates": list(self.mutates),
            "retains_inputs": list(self.retains_inputs),
            "retains_outputs": list(self.retains_outputs),
            "prunable": self.prunable,
            "engine_compatibility": self.engine_compatibility,
            "metadata": dict(self.metadata),
        }
        if self.state_partition is not None:
            description["state_partition"] = self.state_partition.value
        if resources is None:
            del description["resources"]
        if self.events:
            description["events"] = {
                name: event.describe() for name, event in self.events.items()
            }

        return description

    def _discover(
        self,
        hook_name: str,
        params: BlockParams,
        *,
        owner: Optional[type],
        node_id: str,
        domain: str,
    ) -> Discovery:
        hook = getattr(owner, hook_name, None) or getattr(self.block_class, hook_name)
        try:
            declared = hook(params)
            discovery = normalize_declaration(
                declared,
                declaration_unavailable_problem(
                    node_id=node_id, declaration=domain, block_type=self.type
                ),
            )
        except Exception:
            problem = declaration_failed_problem(
                node_id=node_id, declaration=domain, block_type=self.type
            )
            discovery = Discovery(items=[], complete=False, unknown_reasons=[problem])

        return discovery


def _container_items(value: Any, *, container: Optional[str]) -> List[Tuple[Any, Any]]:
    if container == "list" and isinstance(value, list):
        items = list(enumerate(value))
        return items
    if container == "dict" and isinstance(value, Mapping):
        items = list(value.items())
        return items

    return []


def _validate_declared_params(
    validator: ParamsValidator,
    fields: Mapping[str, FieldSpec],
    raw: Mapping[str, Any],
    *,
    owner: str,
    step_path: StepPath,
) -> BlockParams:
    """Validate a step's or source's parameters as written (shared by both specs).

    ``owner`` is the location text of the error messages, e.g.
    ``"$steps.scale (demo/scale@v1)"``; ``step_path`` is the structured
    location the errors carry.
    """
    values = {
        key: value for key, value in raw.items() if key not in RESERVED_PARAM_NAMES
    }
    try:
        params = validator.validate_definition(values)
    except ValidationError as error:
        located = clean_errors(error, values)
        details = "; ".join(
            f"{'.'.join(str(part) for part in path)}: {message}"
            for path, message in located
        )
        raise ParamsValidationError(
            f"{owner} has invalid parameters: {details}",
            step_path=step_path,
            field_path=located[0][0] if located else (),
        ) from error
    except TypeError as error:
        raise ParamsValidationError(
            f"{owner} declares a constraint that cannot apply to the given "
            f"literal: {error}",
            step_path=step_path,
        ) from error
    except Exception as error:
        raise ParamsValidationError(
            f"{owner} parameter validation raised {type(error).__name__}: {error}",
            step_path=step_path,
        ) from error

    for position_path, candidate, marker in _selector_candidates(fields, params):
        if not isinstance(candidate, str) or not candidate.startswith(
            SELECTOR_PREFIXES
        ):
            continue
        if marker.matches(candidate):
            continue
        expected = "$steps.<step>" if marker.role == "step" else DATA_SELECTOR_HINT
        raise SelectorError(
            f"{owner} parameter {'.'.join(str(part) for part in position_path)} "
            f"holds malformed selector {candidate!r}; expected {expected}",
            step_path=step_path,
            field_path=position_path,
        )

    return params


def _find_selector_uses(
    fields: Mapping[str, FieldSpec], params: BlockParams
) -> Tuple[SelectorUse, ...]:
    """Every selector at a declared position of validated params, in field order."""
    uses = tuple(
        SelectorUse(
            field=position_path[0],
            position=position_path[1:],
            selector=candidate,
            marker=marker,
        )
        for position_path, candidate, marker in _selector_candidates(fields, params)
        if marker.matches(candidate)
    )

    return uses


def _selector_candidates(
    fields: Mapping[str, FieldSpec], params: BlockParams
) -> List[Tuple[FieldPath, Any, SelectorMarker]]:
    """Values at declared selector positions, with their field paths."""
    candidates: List[Tuple[FieldPath, Any, SelectorMarker]] = []
    for name, field_spec in fields.items():
        value = getattr(params, name)
        if field_spec.whole is not None and isinstance(value, str):
            candidates.append(((name,), value, field_spec.whole))
            continue
        if field_spec.leaves is None:
            continue
        candidates.extend(
            ((name, position), leaf, field_spec.leaves)
            for position, leaf in _container_items(
                value, container=field_spec.container
            )
        )

    return candidates


class Block(ExecutionContextReader):
    """Base class of V2 blocks.

    A concrete block sets ``type`` in its own class body. Classes without their
    own ``type`` are abstract bases and cannot be registered.

    Class attributes:
        type: Canonical identity, e.g. ``"demo/scale@v1"``.
        aliases: Additional accepted identities.
        Params: Nested ``BlockParams`` model; defaults to no parameters.
        outputs: Mapping of output name to ``Output``. Names use letters,
            digits, ``_`` and ``-`` (``"class-name"``, ``"2026"``). Control
            blocks declare none; output-free side-effect blocks are valid.
        output_fields: Literal-only fields read by an overridden
            ``describe_outputs``.
        accepts_empty: ``False`` skips an invocation whose bound value is
            missing, filtered or ``None``, and a group whose children were all
            filtered. ``True`` invokes the block anyway: missing items arrive
            as ``None`` and groups contain only surviving children, possibly
            none; ``Batch.known_indices`` still lists the filtered children.
            Genuinely empty groups reach the block under both settings.
        mutates: Fields whose bound payloads ``run`` (or any phase of any
            implementation) may modify in place.
        retains_inputs: Fields whose bound payloads the block may keep after
            the call returns, e.g. in a cache resource. Keeping an input is
            an effect: later calls or other sessions can observe it.
        retains_outputs: Outputs whose values the block or one of its
            resources may keep after the call returns, e.g. an object handed
            out by a cache. Returning a kept value is not an effect by itself.
            Both declarations are conservative alias statements for
            compile-time mutation checks: the engine copies nothing and adds
            no ordering, and a step mutating a kept payload is reported
            under ``CompileOptions.mutation_conflicts``. A payload is followed
            through another block's output only along its declared
            ``Output.source``.
        prunable: ``True`` promises that a call none of whose outputs is
            demanded can be left out entirely without changing observable
            behaviour: no events, no managed or instance state anyone relies
            on, no in-place mutation, no external effect. Compilation then
            drops undemanded steps of the block (``compilation.demand``).
            ``False`` (default) keeps every call, which is always safe. A
            block declaring events, requesting ``managed_state``, declaring
            ``mutates`` or ``retains_inputs`` or (outside control blocks) no
            outputs cannot be prunable.
        engine_compatibility: PEP 440 specifier, e.g. ``">=2.0,<3"``.
        workload: Optional static declaration, overridden by discovery hooks.
        metadata: Free-form UI and catalogue metadata.
        implementations: ``Implementation`` classes in preference order. A
            block listing them is only the logical contract: it declares no
            ``run``, phases, ``__init__``, ``phase_overlap`` or ``quality``;
            compilation selects one per step.
        phase_overlap: Whether a pipelined run may execute different phases
            of this block's one instance at once, for different pulses
            (default ``True``); see ``Implementation``. ``False`` holds the
            whole call, including every phase, per pulse.
        state_requirements: Private state of an ordinary block. The partition
            is part of the block contract.
        state_partition: Shared logical partition required of every listed
            implementation, including contributions.
        quality: Quality labels an ordinary block (its own single
            implementation) serves; see ``Implementation.quality``.

    Resources are the keyword parameters of ``__init__``. The engine creates
    one instance per step per execution session and keeps it across runs and
    preserving graph updates. A processing reset replaces it: the new
    instance is constructed while the old one may still run, so both exist
    at once, and the old one is dropped, never closed. No close hook and no
    ``reset_state()`` call reaches it. Keep exclusive handles, open files and
    module-global state out of ``__init__``, or make them safe to share.
    ``run`` may compose ``@phase`` methods, which the engine can also execute
    from their declared graph (see ``phases``).

    Concurrency: pipelined execution serializes calls of each step's stage
    in pulse sequence order within a domain. An ordinary ``run`` step has one
    call stage; a phased implementation has one stage per phase, so eligible
    different phases of that instance can overlap across pulses when
    ``phase_overlap=True``. ``False`` serializes its whole invocation.
    Different steps and pulses may execute concurrently; W > 1 also
    permits independent graph units of one pulse to overlap. W does not
    parallelize members within a step's batch and does not apply to ordinary
    serial ``session.run()``. These gates belong to one pipeline/run, not to
    arbitrary shared Python objects across sessions. Caller-owned resources
    shared by steps or sessions must support the concurrency they encounter.
    Mutation warnings do not add ordering between conflicting accesses; use
    ``CompileOptions(mutation_conflicts="error")`` to reject those workflows.

    ``run`` receives one keyword argument per ``Params`` field and returns a
    mapping of output name to value, or a ``Select`` for control blocks. A
    step that actually receives batches (see ``PlannedStep.delivers_batches``)
    is called once and returns a list with one such result per invocation.
    All values must be ready when returned. Futures and awaitables are
    rejected. A call may leave
    out an output only after ``self.wants(name)`` returned ``False`` for it
    in that call (``ExecutionContextReader.wants``).
    """

    type: ClassVar[str]
    workload: ClassVar[Optional[StaticWorkload]] = None
    aliases: ClassVar[Tuple[str, ...]] = ()
    Params: ClassVar[Type[BlockParams]] = BlockParams
    outputs: ClassVar[Mapping[str, Output]] = MappingProxyType({})
    output_fields: ClassVar[Tuple[str, ...]] = ()
    accepts_empty: ClassVar[bool] = False
    mutates: ClassVar[Tuple[str, ...]] = ()
    retains_inputs: ClassVar[Tuple[str, ...]] = ()
    retains_outputs: ClassVar[Tuple[str, ...]] = ()
    prunable: ClassVar[bool] = False
    engine_compatibility: ClassVar[Optional[str]] = None
    metadata: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    events: ClassVar[Mapping[str, Event]] = MappingProxyType({})
    implementations: ClassVar[Tuple[type, ...]] = ()
    state_partition: ClassVar[Optional[StatePartition]] = None
    state_requirements: ClassVar[Optional[StateRequirements]] = None
    phase_overlap: ClassVar[bool] = True
    quality: ClassVar[Tuple[str, ...]] = ()

    __block_spec__: ClassVar[Optional[BlockSpec]] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.__block_spec__ = None
        declare_phases(
            cls,
            reserved=RESERVED_PHASE_NAMES,
            fail=lambda message: DeclarationError(message, block_class=cls.__name__),
        )
        if "type" not in cls.__dict__:
            return

        cls.__block_spec__ = _build_spec(cls)

    @classmethod
    def describe_outputs(cls, params: BlockParams) -> Mapping[str, Output]:
        """Derive outputs from literal parameters.

        Override together with ``output_fields`` when output names or kinds
        depend on configuration. Read only the fields named there.

        Args:
            params: Validated step parameters.

        Returns:
            Mapping of output name to ``Output``.
        """
        return cls.outputs

    @classmethod
    def discover_dependent_resources(
        cls, params: BlockParams
    ) -> Union[None, List[DependentResource], Discovery]:
        """Declare external resources the step needs; ``None`` means unknown.

        Args:
            params: Validated step parameters.

        Returns:
            ``None``, a complete list or a ``Discovery``.
        """
        if cls.workload is not None:
            return []

        return None

    @classmethod
    def discover_work_operations(
        cls, params: BlockParams
    ) -> Union[None, list, Discovery]:
        """Declare meaningful work performed; ``None`` means unknown.

        Args:
            params: Validated step parameters.

        Returns:
            ``None``, a complete list of ``WorkOperation`` or a ``Discovery``.
        """
        if cls.workload is not None:
            return list(cls.workload.operations)

        return None

    @classmethod
    def discover_restrictions(cls, params: BlockParams) -> Union[None, list, Discovery]:
        """Declare runtime restrictions; ``None`` means unknown.

        Args:
            params: Validated step parameters.

        Returns:
            ``None``, a complete list of ``RuntimeRestriction`` or a ``Discovery``.
        """
        if cls.workload is not None:
            return list(cls.workload.restrictions)

        return None

    def run(self, **kwargs: Any) -> Any:
        """Execute one invocation; concrete blocks must override it."""
        raise NotImplementedError(f"{type(self).__name__} does not implement run()")


def spec_of(block_class: Any) -> BlockSpec:
    """Return the validated declaration of a concrete block class.

    Args:
        block_class: A ``Block`` subclass that sets its own ``type``.

    Returns:
        The class's ``BlockSpec``.

    Raises:
        DeclarationError: When ``block_class`` is not a concrete block class.
    """
    if not isinstance(block_class, type) or not issubclass(block_class, Block):
        raise DeclarationError(f"Expected a Block subclass, got {block_class!r}")

    spec = block_class.__dict__.get("__block_spec__")
    if spec is None:
        raise DeclarationError(
            "is abstract: set `type` in the class body to make it registrable",
            block_class=block_class.__name__,
        )

    return spec


def _build_spec(block_class: type) -> BlockSpec:
    class_name = block_class.__name__

    def fail(message: str) -> DeclarationError:
        return DeclarationError(message, block_class=class_name)

    block_type = block_class.__dict__["type"]
    if not isinstance(block_type, str) or not _IDENTITY.fullmatch(block_type):
        raise fail(
            f"type must be a non-empty identity of letters, digits and _-./@, "
            f"got {block_type!r}"
        )

    aliases = _validate_aliases(block_class.aliases, block_type=block_type, fail=fail)

    params_model = block_class.Params
    if not isinstance(params_model, type) or not issubclass(params_model, BlockParams):
        raise fail("Params must be a subclass of BlockParams")
    if params_model.model_config.get("extra") != "forbid":
        raise fail("Params must keep extra='forbid' so unknown parameters are rejected")

    fields = _analyze_fields(params_model, fail=fail)
    try:
        validator = ParamsValidator(params_model)
    except Exception as error:
        raise fail(f"Params cannot be projected for validation: {error}") from error
    static_outputs = _validate_outputs(
        block_class.outputs, fields=fields, block_class=class_name, origin="outputs"
    )

    configured_outputs = (
        block_class.describe_outputs.__func__ is not Block.describe_outputs.__func__
    )
    output_fields = _validate_output_fields(
        block_class.output_fields,
        fields=fields,
        configured_outputs=configured_outputs,
        fail=fail,
    )

    is_control = any(spec.role == "step" for spec in fields.values())
    if is_control and (static_outputs or configured_outputs):
        raise fail(
            "declares StepRef control targets and outputs; control blocks return "
            "Select/Stop and must declare no outputs"
        )

    accepts_batches = any(
        marker.batch != "never" for spec in fields.values() for marker in spec.markers
    )

    accepts_empty = block_class.accepts_empty
    if not isinstance(accepts_empty, bool):
        raise fail(f"accepts_empty must be a bool, got {accepts_empty!r}")

    mutates = _validate_payload_fields(
        block_class.mutates, attribute="mutates", fields=fields, fail=fail
    )
    retains_inputs = _validate_payload_fields(
        block_class.retains_inputs, attribute="retains_inputs", fields=fields, fail=fail
    )
    retains_outputs = _validate_retains_outputs(
        block_class.retains_outputs,
        outputs=None if configured_outputs else static_outputs,
        fail=fail,
    )
    engine_compatibility = _validate_compatibility(
        block_class.engine_compatibility, fail=fail
    )
    implementations = _read_implementations(block_class, fields=fields, fail=fail)

    metadata = block_class.metadata
    if not isinstance(metadata, Mapping):
        raise fail(f"metadata must be a mapping, got {type(metadata).__name__}")
    events = validate_events(block_class.events, owner="Block", fail=fail)
    prunable = _validate_prunable(
        block_class.prunable,
        is_control=is_control,
        has_outputs=bool(static_outputs) or configured_outputs,
        events=events,
        mutates=mutates,
        retains_inputs=retains_inputs,
        implementations=implementations,
        fail=fail,
    )

    spec = BlockSpec(
        type=block_type,
        aliases=aliases,
        block_class=block_class,
        params_model=params_model,
        fields=MappingProxyType(fields),
        outputs=static_outputs,
        configured_outputs=configured_outputs,
        output_fields=output_fields,
        implementations=implementations,
        state_partition=(
            implementations[0].state_requirements.partition
            if implementations[0].state_requirements is not None
            else None
        ),
        is_control=is_control,
        accepts_batches=accepts_batches,
        accepts_empty=accepts_empty,
        mutates=mutates,
        engine_compatibility=engine_compatibility,
        description=inspect.cleandoc(block_class.__doc__ or ""),
        metadata=MappingProxyType(dict(metadata)),
        kinds=_collect_kinds(
            fields=fields, outputs=static_outputs, events=events, fail=fail
        ),
        _validator=validator,
        events=events,
        prunable=prunable,
        retains_inputs=retains_inputs,
        retains_outputs=retains_outputs,
    )

    return spec


def _validate_prunable(
    prunable: Any,
    *,
    is_control: bool,
    has_outputs: bool,
    events: Mapping[str, Event],
    mutates: Tuple[str, ...],
    retains_inputs: Tuple[str, ...],
    implementations: Tuple[ImplementationSpec, ...],
    fail,
) -> bool:
    """Reject ``prunable = True`` on a block whose declaration contradicts it."""
    if not isinstance(prunable, bool):
        raise fail(f"prunable must be True or False, got {prunable!r}")
    if not prunable:
        return False

    contradictions = []
    if events:
        contradictions.append(f"declares events {sorted(events)}, which are effects")
    if mutates:
        contradictions.append(
            f"declares mutates {list(mutates)}, an in-place effect on shared payloads"
        )
    if retains_inputs:
        contradictions.append(
            f"declares retains_inputs {list(retains_inputs)}, so a call keeps "
            "payloads that later calls can observe"
        )
    if not has_outputs and not is_control:
        contradictions.append("declares no outputs, so it exists only for its effects")
    stateful = sorted(
        implementation.name
        for implementation in implementations
        if any(
            resource.name == MANAGED_STATE_RESOURCE
            for resource in implementation.resources
        )
    )
    if stateful:
        contradictions.append(
            f"implementation(s) {stateful} request managed_state, which other steps "
            "and handlers read"
        )
    if contradictions:
        raise fail(
            "cannot be prunable: " + "; ".join(contradictions) + ". A prunable "
            "block promises that leaving out an undemanded call changes nothing "
            "observable"
        )

    return True


def _validate_aliases(aliases: Any, *, block_type: str, fail) -> Tuple[str, ...]:
    if isinstance(aliases, str) or not isinstance(aliases, (tuple, list)):
        raise fail(f"aliases must be a tuple of identities, got {aliases!r}")

    normalized = tuple(aliases)
    for alias in normalized:
        if not isinstance(alias, str) or not _IDENTITY.fullmatch(alias):
            raise fail(f"alias {alias!r} is not a valid identity")
    if block_type in normalized:
        raise fail(f"alias repeats the canonical type {block_type!r}")
    if len(set(normalized)) != len(normalized):
        raise fail(f"aliases repeat an identity: {list(normalized)}")

    return normalized


def _analyze_fields(params_model: Type[BlockParams], *, fail) -> Dict[str, FieldSpec]:
    fields: Dict[str, FieldSpec] = {}
    for name, info in params_model.model_fields.items():
        if name in RESERVED_PARAM_NAMES:
            raise fail(f"Params field {name!r} is reserved for the step itself")

        structure = analyze_annotation(
            field_annotation(info), field_name=name, fail=fail
        )
        fields[name] = FieldSpec(
            name=name,
            required=info.is_required(),
            has_default=not info.is_required(),
            whole=structure.whole,
            leaves=structure.leaves,
            container=structure.container,
            literal_allowed=structure.literal_allowed,
            description=info.description,
            input_paths=_input_paths(name, info, config=params_model.model_config),
            schema_property=_schema_property(
                name, info, config=params_model.model_config
            ),
        )

    return fields


def _validates_by_alias(config: Mapping[str, Any]) -> bool:
    return config.get("validate_by_alias", True)


def _validates_by_name(config: Mapping[str, Any]) -> bool:
    # As in Pydantic: the legacy populate_by_name applies only when
    # validate_by_name is not set.
    validate_by_name = config.get("validate_by_name")
    if validate_by_name is None:
        return config.get("populate_by_name", False)

    return validate_by_name


def _params_json_schema(params_model: Type[BlockParams]) -> Dict[str, Any]:
    by_alias = _validates_by_alias(params_model.model_config)
    schema = params_model.model_json_schema(by_alias=by_alias)

    return schema


def _input_paths(
    name: str, info: FieldInfo, *, config: Mapping[str, Any]
) -> Tuple[InputPath, ...]:
    """Locations Pydantic validation reads the field from, in lookup order.

    Paths under ``type`` or ``name`` are left out: ``validate_params`` removes
    those keys before Pydantic sees them.
    """
    alias = info.validation_alias if info.validation_alias is not None else info.alias
    paths: List[InputPath] = []
    if alias is not None and _validates_by_alias(config):
        choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
        paths.extend(
            tuple(choice.path) if isinstance(choice, AliasPath) else (choice,)
            for choice in choices
        )
    if alias is None or _validates_by_name(config):
        paths.append((name,))
    writable = [path for path in paths if path[0] not in RESERVED_PARAM_NAMES]

    return tuple(dict.fromkeys(writable))


def _schema_property(name: str, info: FieldInfo, *, config: Mapping[str, Any]) -> str:
    """Property naming of Pydantic's validation-mode JSON schema.

    A string alias names the property; ``AliasChoices`` contributes its first
    single-key choice; an ``AliasPath`` alone leaves the field name.
    """
    alias = info.validation_alias if info.validation_alias is not None else info.alias
    if not _validates_by_alias(config) or alias is None:
        return name
    if isinstance(alias, str):
        return alias
    if isinstance(alias, AliasChoices):
        for choice in alias.choices:
            path = choice.path if isinstance(choice, AliasPath) else [choice]
            if len(path) == 1 and isinstance(path[0], str):
                return path[0]

    return name


def _validate_outputs(
    declared: Any,
    *,
    fields: Mapping[str, FieldSpec],
    block_class: str,
    origin: str,
) -> Mapping[str, Output]:
    def fail(message: str) -> DeclarationError:
        return DeclarationError(f"{origin} {message}", block_class=block_class)

    if not isinstance(declared, Mapping):
        raise fail(
            f"must be a mapping of output name to Output, got {type(declared).__name__}"
        )

    outputs: Dict[str, Output] = {}
    for name, output in declared.items():
        if not is_selector_segment(name):
            raise fail(
                f"output name {name!r} must use letters, digits, _ or - so a "
                "selector can address it"
            )
        if not isinstance(output, Output):
            raise fail(
                f"output {name!r} must be an Output, got {type(output).__name__}"
            )
        if output.preserve is not None:
            group_field = fields.get(output.preserve)
            if group_field is None or group_field.role != "group":
                raise fail(
                    f"output {name!r} preserves {output.preserve!r}, which is not a "
                    "Group field"
                )
        if output.source is not None:
            source_field = fields.get(output.source)
            if source_field is None or source_field.role not in ("item", "group"):
                raise fail(
                    f"output {name!r} takes context from {output.source!r}, which "
                    "accepts no data selector"
                )
        if output.context_policy in MEMBER_POLICIES:
            source_field = fields[output.source]
            if (
                source_field.whole is None
                or source_field.whole.role != "group"
                or source_field.leaves is not None
            ):
                raise fail(
                    f"output {name!r} uses context_policy="
                    f"{output.context_policy!r}, which picks a member of one "
                    f"group; {output.source!r} must be a whole Group(...) field"
                )
        outputs[name] = output

    frozen_outputs = MappingProxyType(outputs)

    return frozen_outputs


def _validate_output_fields(
    output_fields: Any,
    *,
    fields: Mapping[str, FieldSpec],
    configured_outputs: bool,
    fail,
) -> Tuple[str, ...]:
    if isinstance(output_fields, str) or not isinstance(output_fields, (tuple, list)):
        raise fail(
            f"output_fields must be a tuple of field names, got {output_fields!r}"
        )

    names = tuple(output_fields)
    if configured_outputs and not names:
        raise fail(
            "overrides describe_outputs but declares no output_fields; name the "
            "literal-only fields that shape its outputs"
        )
    if names and not configured_outputs:
        raise fail("declares output_fields without overriding describe_outputs")

    for name in names:
        field_spec = fields.get(name)
        if field_spec is None:
            raise fail(f"output_fields names unknown field {name!r}")
        if field_spec.accepts_selectors:
            raise fail(
                f"output field {name!r} accepts selectors; fields shaping outputs "
                "must be literal-only so topology is known at compile time"
            )

    return names


def _validate_payload_fields(
    value: Any, *, attribute: str, fields: Mapping[str, FieldSpec], fail
) -> Tuple[str, ...]:
    """Names of selector-bound fields, for ``mutates`` and ``retains_inputs``."""
    if isinstance(value, str) or not isinstance(value, (tuple, list)):
        raise fail(f"{attribute} must be a tuple of field names, got {value!r}")

    names = tuple(value)
    for name in names:
        field_spec = fields.get(name)
        if field_spec is None:
            raise fail(f"{attribute} names unknown field {name!r}")
        if field_spec.role not in ("item", "group"):
            raise fail(
                f"{attribute} names {name!r}, which accepts no data selector; only "
                "selector-bound payloads can be shared with other steps"
            )

    return names


def _validate_retains_outputs(
    value: Any, *, outputs: Optional[Mapping[str, Output]], fail
) -> Tuple[str, ...]:
    """Output names; checked against ``outputs`` unless they are configured."""
    if isinstance(value, str) or not isinstance(value, (tuple, list)):
        raise fail(f"retains_outputs must be a tuple of output names, got {value!r}")

    names = tuple(value)
    for name in names:
        if not is_selector_segment(name):
            raise fail(f"retains_outputs names {name!r}, which is not an output name")
    if outputs is not None:
        _check_retained_outputs(names, outputs=outputs, fail=fail)

    return names


def _check_retained_outputs(
    names: Tuple[str, ...], *, outputs: Mapping[str, Output], fail
) -> None:
    unknown = [name for name in names if name not in outputs]
    if unknown:
        raise fail(
            f"retains_outputs names {unknown}, which are not outputs; the outputs "
            f"are {sorted(outputs)}"
        )


def _validate_compatibility(value: Any, *, fail) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise fail(f"engine_compatibility must be a string, got {value!r}")

    try:
        SpecifierSet(value)
    except InvalidSpecifier as error:
        raise fail(
            f"engine_compatibility {value!r} is not a valid specifier"
        ) from error

    return value


def _read_implementations(
    block_class: type, *, fields: Mapping[str, FieldSpec], fail
) -> Tuple[ImplementationSpec, ...]:
    """The declared implementations, or the block itself as ``default``."""
    if getattr(block_class, "run_many", None) is not None:
        raise fail("run_many belongs on an Implementation class, not on a Block")
    declared = block_class.implementations
    partition = block_class.state_partition
    if partition is not None and not isinstance(partition, StatePartition):
        raise fail("state_partition must be a StatePartition")
    own_init = block_class.__init__ is not Block.__init__
    own_phases = read_phase_graph(block_class, external=fields, fail=fail)
    if declared:
        if block_class.run is not Block.run or own_init or own_phases is not None:
            raise fail(
                "lists implementations, so it is only the logical contract; move "
                "run(), phases and __init__ resources into the implementations"
            )
        if any(
            PHASE_OVERLAP_ATTRIBUTE in vars(klass)
            for klass in block_class.__mro__
            if klass is not Block and issubclass(klass, Block)
        ):
            raise fail(
                "lists implementations, so phase_overlap belongs to each "
                "Implementation class that has phases, not to the block"
            )
        if any(
            QUALITY_ATTRIBUTE in vars(klass)
            for klass in block_class.__mro__
            if klass is not Block and issubclass(klass, Block)
        ):
            raise fail(
                "lists implementations, so quality belongs to each Implementation "
                "class that serves a label, not to the block"
            )
        if block_class.state_requirements is not None:
            raise fail(
                "lists implementations, so state_requirements belongs to each Implementation"
            )
        specs = read_implementation_specs(
            declared, fields=fields, fail=fail, state_partition=partition
        )
        return specs

    if block_class.run is Block.run:
        raise fail("does not implement run()")
    check_keyword_signature(block_class.run, name="run", fields=fields, fail=fail)
    try:
        resources = read_resource_specs(block_class)
    except ContractError as error:
        raise fail(str(error)) from error

    requirements = read_state_requirements(block_class, phases=own_phases, fail=fail)
    if partition is not None and (
        requirements is None or requirements.partition is not partition
    ):
        raise fail("state_partition must match state_requirements.partition")
    default = ImplementationSpec(
        state_requirements=requirements,
        name=DEFAULT_IMPLEMENTATION,
        implementation_class=block_class,
        recovery=_recovery._capabilities(block_class, fail=fail),
        requires=frozenset(),
        resources=resources,
        phases=own_phases,
        phase_overlap=read_phase_overlap(block_class, fail=fail),
        quality=read_quality_labels(block_class, fail=fail),
    )

    return (default,)


_validate_keyword_signature = check_keyword_signature
"""Kept for ``sources``, which checks ``open`` the same way."""


def _collect_kinds(
    *,
    fields: Mapping[str, FieldSpec],
    outputs: Mapping[str, Output],
    events: Mapping[str, Event] = MappingProxyType({}),
    fail,
) -> Tuple[Kind, ...]:
    kind_groups = [output.kinds for output in outputs.values()]
    kind_groups.extend(
        marker.kinds for field_spec in fields.values() for marker in field_spec.markers
    )
    kind_groups.extend(
        kinds for event in events.values() for kinds in event.fields.values()
    )
    collected: Dict[str, Kind] = {}
    for kinds in kind_groups:
        for kind in kinds:
            known = collected.setdefault(kind.name, kind)
            if known != kind:
                raise fail(
                    f"uses two different kinds named {kind.name!r}; import one "
                    "shared Kind object"
                )

    ordered = tuple(collected[name] for name in sorted(collected))

    return ordered
