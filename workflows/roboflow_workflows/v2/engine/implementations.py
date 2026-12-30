"""Alternative implementations of one logical block.

The logical block owns the contract exactly once: ``type``, ``Params``,
``outputs``, mutation, retention, batching, aliases and documentation. It
lists small runnable classes in preference order; compilation selects one per
step for the caller's target (``targets.select_implementation``)::

    class TorchCpu(Implementation):
        name = "torch-cpu"
        requires = ("cpu", "torch")

        def __init__(self, *, weights_path): ...     # resources of this choice only
        @phase
        def tensor(self, *, image): ...              # optional phases
        def run(self, *, image): ...                 # explicit composition

    class TorchMps(TorchCpu):                        # shares the phases
        name = "torch-mps"
        requires = ("mps", "torch")

    class Classify(Block):
        type = "demo/classify@v1"
        class Params(BlockParams): ...
        outputs = {...}
        implementations = (TorchMps, TorchCpu)       # preference order

An implementation restates none of the contract, may have its own phase
graph or none, and may share phases through a common base class. Its
``phase_overlap`` says whether a pipelined run may execute different phases
of its one instance for different pulses at the same time. A block
without ``implementations`` is its own single ``default`` implementation.
Reading the declarations constructs nothing and loads no model.

Quality: an implementation may list the quality labels it serves
(``quality = ("fast",)``). A definition's root ``execution`` section, or
``CompileOptions.quality``, then asks for a label at compile time and the
selection prefers an implementation serving it (``targets``). Implementations
without labels never take part in quality selection, so legacy blocks behave
exactly as before.

A host may add implementations to an existing block without changing its
class (``contributions`` and ``Catalogue.with_contributions``). Each added
``ImplementationSpec`` carries an ``ImplementationOrigin``; the block's own
implementations have none.

Coalesced calls: an implementation may also define
``run_many(self, *, invocations)``. ``invocations`` is an ordered sequence of
the exact keyword mappings the engine would pass to ``run(**kwargs)``, one per
admitted logical invocation; the result is a list with one ``run`` result per
mapping. ``run`` stays required. Whether the engine uses the hook for a step
is ``PlannedStep.coalesces_invocations``; the contract and its digest do not
change.
"""

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, FrozenSet, Iterable, Optional, Tuple

from roboflow_workflows.v2.engine import recovery as _recovery
from roboflow_workflows.v2.engine.context import ExecutionContextReader
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    DeclarationError,
)
from roboflow_workflows.v2.engine.phases import (
    PhaseGraph,
    declare_phases,
    read_phase_graph,
)
from roboflow_workflows.v2.engine.resources import (
    ResourceSpec,
    read_resource_specs,
)
from roboflow_workflows.v2.engine.processing import (
    StatePartition,
    StateRequirements,
    StateStorage,
)
from roboflow_workflows.v2.engine.targets import check_quality_label

__all__ = [
    "CONTRACT_ATTRIBUTES",
    "DEFAULT_IMPLEMENTATION",
    "PHASE_OVERLAP_ATTRIBUTE",
    "QUALITY_ATTRIBUTE",
    "RESERVED_PHASE_NAMES",
    "RUN_MANY_METHOD",
    "Implementation",
    "ImplementationOrigin",
    "ImplementationSpec",
    "check_keyword_signature",
    "read_implementation_specs",
    "read_phase_overlap",
    "read_quality_labels",
]

DEFAULT_IMPLEMENTATION = "default"
"""Name of the single implementation of a block without ``implementations``."""

CONTRACT_ATTRIBUTES: Tuple[str, ...] = (
    "type",
    "aliases",
    "Params",
    "outputs",
    "output_fields",
    "describe_outputs",
    "accepts_empty",
    "mutates",
    "retains_inputs",
    "retains_outputs",
    "prunable",
    "state_partition",
    "engine_compatibility",
    "metadata",
    "implementations",
)
"""Block attributes forming the logical contract; implementations may not set them."""

PHASE_OVERLAP_ATTRIBUTE = "phase_overlap"
"""Class attribute allowing concurrent phases of one instance (see ``Implementation``)."""

QUALITY_ATTRIBUTE = "quality"
"""Class attribute listing the quality labels an implementation serves."""

RUN_MANY_METHOD = "run_many"
"""Optional method running several invocations in one call (see ``Implementation``)."""

RESERVED_PHASE_NAMES: Tuple[str, ...] = CONTRACT_ATTRIBUTES + (
    "name",
    "requires",
    "state_requirements",
    PHASE_OVERLAP_ATTRIBUTE,
    QUALITY_ATTRIBUTE,
    "run",
    RUN_MANY_METHOD,
    "wants",
    "reset_state",
    "execution_context",
    "discover_dependent_resources",
    "discover_work_operations",
    "discover_restrictions",
)
"""Attributes of ``Block`` and ``Implementation`` that a phase cannot shadow.

``reset_state`` is the reset capability a ``reset_on_enable`` control needs:
an instance method without arguments that returns the block's local state to
its freshly constructed value (``controls``).
"""

_NAME = re.compile(r"[A-Za-z0-9_\-.]+")


class Implementation(ExecutionContextReader):
    """Base class of a runnable alternative of a logical block.

    Class attributes:
        name: Identity, unique among the block's implementations; letters,
            digits, ``_``, ``-`` and ``.``.
        requires: Capabilities the compile target must have, e.g.
            ``("cpu", "torch")``.
        state_requirements: Private state representations, access interval
            and failure policy. The partition must match the logical block.
        quality: Quality labels this implementation serves, e.g.
            ``("fast",)`` or ``("balanced", "accurate")``; letters, digits,
            ``_`` and ``-``. Empty (default) opts out of quality selection.
            A step-level request for a label no fitting implementation of
            the block serves is a compile error; a workflow or deployment
            level request that nothing serves is recorded and ignored.
        phase_overlap: ``True`` (default) lets a pipelined run execute
            different phases of this one instance at the same time, for
            different pulses: pulse 1 may run ``tensor`` while pulse 0 runs
            ``logits``. One phase never runs twice at once. Set ``False``
            when phases share mutable state on ``self`` across a call; a
            pipelined run then holds the whole call, including all
            phases, before the next pulse enters. Serial runs and
            ``run``-mode steps always execute one whole call at a time.
            Phase signatures describe data flow, not the safety of ``self``;
            a resource shared with other steps needs its own lock.

    Resources are the keyword parameters of ``__init__``, resolved only for
    the selected implementation. ``run`` takes the block's ``Params`` fields
    and returns what the block's ``run`` would. Phases follow ``@phase``.

    An implementation may also define ``run_many(self, *, invocations)``, a
    plain (not async, not generator) method. ``invocations`` is an ordered
    sequence of complete ``run`` keyword mappings; it returns a list or
    tuple with one ready ``run`` result per mapping, in order.
    To attribute a failure to one mapping, raise
    ``errors.InvocationBatchError(position) from error``. The engine calls it
    only for steps where ``PlannedStep.coalesces_invocations`` holds, and
    never retries ``run`` after it started; ``run`` remains required.
    The hook must preserve ordered scalar results and manage any internal
    asynchronous work and its resources, including on failure.

    The call context is batched, even for one row: use ``source_id_at(index)``
    rather than ``source_id``. A ``wants`` query applies to all returned rows.
    Logical observer callbacks run only after whole-call readiness; they are
    observations, not hooks between row executions.

    An implementation may define the classmethods
    ``discover_dependent_resources``, ``discover_work_operations`` and
    ``discover_restrictions`` (see ``Block``). Hooks it does not define fall
    back to the logical block's.
    """

    name: ClassVar[str]
    requires: ClassVar[Tuple[str, ...]] = ()
    state_requirements: ClassVar[Optional[StateRequirements]] = None
    quality: ClassVar[Tuple[str, ...]] = ()
    phase_overlap: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declare_phases(
            cls,
            reserved=RESERVED_PHASE_NAMES,
            fail=lambda message: DeclarationError(
                f"Implementation class {cls.__name__}: {message}"
            ),
        )

    def run(self, **kwargs: Any) -> Any:
        """Execute one invocation; concrete implementations must override it."""
        raise NotImplementedError(f"{type(self).__name__} does not implement run()")


@dataclass(frozen=True)
class ImplementationOrigin:
    """Who added an implementation to an existing block, and for which contract.

    Args:
        provider: Provider name the host's contribution declared.
        version: Provider version the host's contribution declared.
        contract: Contract digest of the block the implementation was built
            for (``contributions.contract_digest``).
    """

    provider: str
    version: str
    contract: str

    def describe(self) -> Dict[str, str]:
        """Return a JSON-friendly description."""
        description = {
            "provider": self.provider,
            "version": self.version,
            "contract": self.contract,
        }

        return description


@dataclass(frozen=True)
class ImplementationSpec:
    """Validated declaration of one implementation of a logical block.

    Args:
        name: Implementation name; ``"default"`` for an ordinary block.
        implementation_class: Class the session constructs: the
            ``Implementation`` subclass, or the block class itself.
        requires: Capabilities a target needs to select it.
        resources: Constructor resources of ``implementation_class``.
        phases: Phase graph, or ``None`` without phases.
        phase_overlap: Whether a pipelined run may overlap different phases
            of one instance; meaningful only with ``phases``.
        quality: Quality labels this implementation serves; empty when it
            takes no part in quality selection.
        origin: Provider, version and contract of a contributed
            implementation; ``None`` for the block's own implementations.
            Part of equality, so a plan comparison sees a provider or version
            change even when the class is the same.
        recovery: Guaranteed failure isolation per execution method.
        state_requirements: State contract, if declared.
        state_storage: Concrete storage on a planned step's selected spec.
            Unresolved catalogue specs carry None.
        run_many: Whether the class declares a validated ``run_many``
            method. ``False`` for an ordinary block's ``default`` and for a
            hand-built spec unless set.
    """

    name: str
    implementation_class: type
    requires: FrozenSet[str]
    resources: Tuple[ResourceSpec, ...]
    phases: Optional[PhaseGraph]
    phase_overlap: bool = True
    quality: FrozenSet[str] = frozenset()
    origin: Optional[ImplementationOrigin] = None
    run_many: bool = False
    recovery: _recovery.RecoveryCapabilities = _recovery.RecoveryCapabilities()
    state_requirements: Optional[StateRequirements] = None
    state_storage: Optional[StateStorage] = None

    def serves(self, label: str) -> bool:
        """Whether this implementation declares the quality ``label``."""
        return label in self.quality

    @property
    def resettable(self) -> bool:
        """Whether a control may reset private state or an explicit reset hook."""
        return self.state_requirements is not None or callable(
            getattr(self.implementation_class, "reset_state", None)
        )

    def describe(self) -> Dict[str, Any]:
        """Return a JSON-friendly description without constructing anything."""
        owner = self.implementation_class
        description = {
            "name": self.name,
            "class": f"{owner.__module__}.{owner.__qualname__}",
            "requires": sorted(self.requires),
            "resources": [resource.describe() for resource in self.resources],
            "phases": self.phases.describe() if self.phases is not None else None,
            "phase_overlap": self.phase_overlap,
        }
        if self.state_requirements is not None:
            description["state_requirements"] = self.state_requirements.describe()
        if self.state_storage is not None:
            description["state_storage"] = self.state_storage.value
        if self.quality:
            description["quality"] = sorted(self.quality)
        if self.resettable:
            description["resettable"] = True
        if self.run_many:
            description["run_many"] = True
        if self.origin is not None:
            description["origin"] = self.origin.describe()

        return description


def read_quality_labels(
    owner: type, *, fail: Callable[[str], Exception]
) -> FrozenSet[str]:
    """Read and validate the ``quality`` class attribute.

    Args:
        owner: ``Implementation`` subclass or block class.
        fail: Builds the exception to raise from a message.

    Returns:
        The declared labels; empty when the owner declares none.

    Raises:
        Exception: ``fail(message)`` when the value is not a tuple of literal
            labels (``targets.check_quality_label``) or repeats a label.
    """
    declared = getattr(owner, QUALITY_ATTRIBUTE, ())
    if isinstance(declared, str) or not isinstance(declared, (tuple, list)):
        raise fail(
            f"quality must be a tuple of labels such as ('fast',), got {declared!r}"
        )

    labels = tuple(declared)
    for label in labels:
        check_quality_label(label, location="quality entry", fail=fail)
    if len(set(labels)) != len(labels):
        raise fail(f"quality repeats a label: {list(labels)}")

    return frozenset(labels)


def read_phase_overlap(owner: type, *, fail: Callable[[str], Exception]) -> bool:
    """Read and validate the ``phase_overlap`` class attribute.

    Args:
        owner: ``Implementation`` subclass or block class.
        fail: Builds the exception to raise from a message.

    Returns:
        The declared value.

    Raises:
        Exception: ``fail(message)`` when the value is not a bool.
    """
    value = getattr(owner, PHASE_OVERLAP_ATTRIBUTE, True)
    if not isinstance(value, bool):
        raise fail(
            f"phase_overlap must be True or False, got {value!r}; False keeps "
            "one whole call (every phase) of an instance at a time when pipelined"
        )

    return value


def read_state_requirements(
    owner: type, *, phases: Optional[PhaseGraph], fail: Callable[[str], Exception]
) -> Optional[StateRequirements]:
    """Validate an implementation's state declaration against its own phases."""
    requirements = owner.state_requirements
    if requirements is not None:
        if not isinstance(requirements, StateRequirements):
            raise fail("state_requirements must be StateRequirements")
        requirements.access.validate(phases, fail=fail)
    return requirements


def read_implementation_specs(
    declared: Any,
    *,
    state_partition: Optional[StatePartition] = None,
    fields: Iterable[str],
    fail: Callable[[str], Exception],
) -> Tuple[ImplementationSpec, ...]:
    """Validate the implementations a logical block lists.

    Args:
        declared: The block's non-empty ``implementations`` value.
        fields: The block's ``Params`` field names.
        fail: Builds the exception to raise from a message.

    Returns:
        One spec per implementation, in declared (preference) order.

    Raises:
        Exception: ``fail(message)`` for a malformed list, a duplicate name,
            or an implementation that restates the contract, lacks a valid
            ``name``/``requires``/``run``, or declares invalid resources or
            phases.
    """
    if isinstance(declared, str) or not isinstance(declared, (tuple, list)):
        raise fail(
            f"implementations must be a tuple of Implementation classes, got "
            f"{declared!r}"
        )

    field_names = tuple(fields)
    specs = tuple(
        _read_implementation(item, fields=field_names, fail=fail) for item in declared
    )
    for spec in specs:
        req = spec.state_requirements
        partition = req.partition if req is not None else None
        if partition is not state_partition:
            raise fail(
                f"implementation {spec.name!r} has state partition {partition!r}, "
                f"but the block declares state_partition={state_partition!r}"
            )
    names = [spec.name for spec in specs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise fail(f"implementations repeat name(s) {repeated}")

    return specs


def _read_implementation(
    implementation: Any,
    *,
    fields: Tuple[str, ...],
    fail: Callable[[str], Exception],
) -> ImplementationSpec:
    if not isinstance(implementation, type) or not issubclass(
        implementation, Implementation
    ):
        raise fail(f"implementations lists {implementation!r}, not an Implementation")

    label = implementation.__name__

    def fail_here(message: str) -> Exception:
        return fail(f"implementation {label}: {message}")

    restated = [
        attribute
        for attribute in CONTRACT_ATTRIBUTES
        if any(attribute in vars(klass) for klass in implementation.__mro__[:-1])
    ]
    if restated:
        raise fail_here(
            f"restates contract attribute(s) {restated}; the logical block declares "
            "them once for every implementation"
        )

    name = getattr(implementation, "name", None)
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise fail_here(f"name must be letters, digits, _, - or ., got {name!r}")

    requires = implementation.requires
    if isinstance(requires, str) or not isinstance(requires, (tuple, list)):
        raise fail_here(
            f"requires must be a tuple of capability names, got {requires!r}"
        )
    if not all(isinstance(item, str) and item for item in requires):
        raise fail_here(f"requires holds a non-name: {list(requires)!r}")

    if implementation.run is Implementation.run:
        raise fail_here("does not implement run()")
    check_keyword_signature(
        implementation.run, name="run", fields=fields, fail=fail_here
    )

    try:
        resources = read_resource_specs(implementation)
    except ContractError as error:
        raise fail_here(str(error)) from error

    phases = read_phase_graph(implementation, external=fields, fail=fail_here)
    spec = ImplementationSpec(
        name=name,
        implementation_class=implementation,
        requires=frozenset(requires),
        resources=resources,
        phases=phases,
        state_requirements=read_state_requirements(
            implementation, phases=phases, fail=fail_here
        ),
        phase_overlap=read_phase_overlap(implementation, fail=fail_here),
        quality=read_quality_labels(implementation, fail=fail_here),
        recovery=_recovery._capabilities(implementation, fail=fail_here),
        run_many=_read_run_many(implementation, fail=fail_here),
    )

    return spec


def _read_run_many(owner: type, *, fail: Callable[[str], Exception]) -> bool:
    """Whether ``owner`` declares a valid ``run_many(self, *, invocations)``."""
    method = inspect.getattr_static(owner, RUN_MANY_METHOD, None)
    if method is None:
        return False

    if not inspect.isfunction(method):
        raise fail(
            f"{RUN_MANY_METHOD} must be a plain instance method, got "
            f"{type(method).__name__}"
        )
    if (
        inspect.iscoroutinefunction(method)
        or inspect.isgeneratorfunction(method)
        or inspect.isasyncgenfunction(method)
    ):
        raise fail(
            f"{RUN_MANY_METHOD}() must return its results, not a coroutine or "
            "generator"
        )
    check_keyword_signature(
        method, name=RUN_MANY_METHOD, fields=("invocations",), fail=fail
    )

    return True


def check_keyword_signature(
    method: Callable[..., Any],
    *,
    name: str,
    fields: Iterable[str],
    fail: Callable[[str], Exception],
) -> None:
    """Check that a method takes every ``Params`` field as a keyword argument.

    Args:
        method: Unbound method, e.g. ``run`` of a block or implementation.
        name: Method name for messages.
        fields: The ``Params`` field names.
        fail: Builds the exception to raise from a message.

    Raises:
        Exception: ``fail(message)`` for a parameter not passable by keyword,
            a required parameter that is not a field, or a field the method
            does not accept.
    """
    field_names = tuple(fields)
    parameters = list(inspect.signature(method).parameters.values())[1:]
    accepts_any_keyword = False
    accepted_names = set()
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            accepts_any_keyword = True
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.POSITIONAL_ONLY,
        ):
            raise fail(
                f"{name}() parameter {parameter.name!r} must be passable by keyword"
            )
        accepted_names.add(parameter.name)
        if (
            parameter.name not in field_names
            and parameter.default is inspect.Parameter.empty
        ):
            raise fail(
                f"{name}() requires {parameter.name!r}, which is not a Params field"
            )

    missing = [field for field in field_names if field not in accepted_names]
    if missing and not accepts_any_keyword:
        raise fail(f"{name}() does not accept Params field(s) {missing}")
