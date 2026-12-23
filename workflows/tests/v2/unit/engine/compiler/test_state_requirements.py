"""State declaration and deployment choices are checked without constructing state."""

from dataclasses import replace

import pytest
from roboflow_workflows.v2.data.kinds import INTEGER_KIND
from roboflow_workflows.v2.engine import (
    Block,
    Catalogue,
    CompileOptions,
    Implementation,
    ImplementationContribution,
    Output,
    compile_workflow,
    contract_digest,
    phase,
    spec_of,
)
from roboflow_workflows.v2.engine.errors import (
    CatalogueError,
    ContractError,
    DeclarationError,
)
from roboflow_workflows.v2.engine.state import (
    NativeState,
    OrderedAccess,
    SerializableState,
    StatePartition,
    StateRequirements,
    StateStorage,
    StorageFailure,
)
from roboflow_workflows.v2.engine.targets import UnsupportedTargetError


def never(*args):
    raise AssertionError("compile should not call state factories or codecs")


NATIVE = NativeState(never)
PORTABLE = SerializableState(never, never, never, schema_version=4)


class Local(Implementation):
    name = "local"
    state_requirements = StateRequirements(StatePartition.SOURCE, (NATIVE,))

    def run(self):
        return {"out": 1}


class Durable(Local):
    name = "durable"
    state_requirements = StateRequirements(StatePartition.SOURCE, (PORTABLE,))


class Counter(Block):
    type = "test/state-counter@v1"
    outputs = {"out": Output(INTEGER_KIND)}
    state_partition = StatePartition.SOURCE
    implementations = (Local, Durable)


class Flexible(Block):
    type = "test/state-flexible@v1"
    outputs = Counter.outputs
    state_requirements = StateRequirements(StatePartition.SOURCE, (PORTABLE, NATIVE))

    def run(self):
        return {"out": 1}


def compile_block(block=Counter, **options):
    return compile_workflow(
        {
            "version": "2.0",
            "inputs": [],
            "steps": [{"type": block.type, "name": "count"}],
            "outputs": [{"name": "n", "selector": "$steps.count.out"}],
        },
        catalogue=Catalogue([block]),
        options=CompileOptions(**options),
    )


@pytest.mark.parametrize(
    "storage,name",
    [
        (StateStorage.AUTO, "local"),
        (StateStorage.NATIVE, "local"),
        (StateStorage.PERSISTENT, "durable"),
        ((StateStorage.PERSISTENT, StateStorage.NATIVE), "durable"),
        ((StateStorage.NATIVE, StateStorage.PERSISTENT), "local"),
    ],
)
def test_deployment_storage_filters_and_ranks_implementations(storage, name):
    step = compile_block(state_storage=storage).steps[0]
    assert step.selected.name == name
    resolved = StateStorage.NATIVE if name == "local" else StateStorage.PERSISTENT
    assert step.selected.state_storage is resolved
    assert step.implementation.describe()["state_storage"] == resolved.value
    assert step.implementation.spec.state_storage is None
    assert step.selected.state_requirements.representation(resolved).storage is resolved


def test_auto_uses_first_representation_and_records_codec_version():
    plan = compile_block(Flexible, on_storage_failure=StorageFailure.RESTART_LOCAL)
    assert plan.steps[0].selected.state_storage is StateStorage.PERSISTENT
    spec = spec_of(Flexible).describe()
    assert spec["state_partition"] == "source"
    assert spec["implementations"][0]["state_requirements"]["representations"] == [
        {"storage": "persistent", "schema_version": 4},
        {"storage": "native"},
    ]
    with pytest.raises(ContractError, match="state_storage"):
        replace(plan, options=CompileOptions(state_storage=StateStorage.NATIVE))


def test_restart_requires_local_representation_of_same_implementation():
    with pytest.raises(UnsupportedTargetError, match=r"count.*restart_local"):
        compile_block(
            state_storage=StateStorage.PERSISTENT,
            on_storage_failure=StorageFailure.RESTART_LOCAL,
        )
    step = compile_block(
        state_storage=(StateStorage.PERSISTENT, StateStorage.NATIVE),
        on_storage_failure=StorageFailure.RESTART_LOCAL,
    ).steps[0]
    assert step.selected.name == "local"


@pytest.mark.parametrize(
    "bad", [(), ("native",), "native", (StateStorage.AUTO, StateStorage.AUTO)]
)
def test_bad_options_rejected_even_without_state(bad):
    with pytest.raises(ContractError, match="state_storage"):
        CompileOptions(state_storage=bad)


def test_partition_is_part_of_logical_contract_for_contributions():
    class Bad(Local):
        name = "bad"
        state_requirements = StateRequirements(StatePartition.GLOBAL, (NATIVE,))

    with pytest.raises(DeclarationError, match="state_partition"):

        class Wrong(Counter):
            type = "test/wrong@v1"
            implementations = (Bad,)

    contribution = ImplementationContribution(
        block_type=Counter.type,
        contract=contract_digest(Counter),
        implementations=(Bad,),
        provider="probe",
        version="1",
    )
    with pytest.raises(CatalogueError, match="state_partition"):
        Catalogue([Counter]).with_contributions((contribution,))


def test_ordered_access_validates_phases_and_range():
    class Phased(Flexible):
        type = "test/phased@v1"
        state_requirements = replace(
            Flexible.state_requirements,
            access=OrderedAccess(start="load", end="finish"),
        )

        @phase
        def load(self):
            return 1

        @phase
        def finish(self, *, load):
            return {"out": load}

    assert (
        compile_block(Phased, block_execution="phases").steps[0].execution == "phases"
    )
    for access in (
        OrderedAccess(phase="unknown"),
        OrderedAccess(start="finish", end="load"),
    ):
        with pytest.raises(DeclarationError, match="OrderedAccess"):

            class Invalid(Phased):
                type = "test/bad-phase@v1"
                state_requirements = replace(Flexible.state_requirements, access=access)


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: OrderedAccess(phase="a", start="b", end="b"),
        lambda: OrderedAccess(start="a"),
        lambda: SerializableState(never, never, never, schema_version=True),
        lambda: NativeState(None),
        lambda: StateRequirements(StatePartition.SOURCE, (NATIVE, NATIVE)),
        lambda: StateRequirements(StatePartition.GLOBAL, ()),
    ],
)
def test_invalid_declarations(invalid):
    with pytest.raises(ContractError):
        invalid()


@pytest.mark.parametrize(
    "block,storage,alternate",
    [
        (Flexible, StateStorage.AUTO, "default"),
        (Counter, (StateStorage.PERSISTENT, StateStorage.NATIVE), "local"),
    ],
)
def test_session_renegotiates_missing_backend_without_mutating_plan(
    block, storage, alternate
):
    from roboflow_workflows.v2.engine.state import ManagedState

    plan = compile_block(block, state_storage=storage)
    assert plan.steps[0].selected.state_storage is StateStorage.PERSISTENT
    with plan.create_session() as local:
        assert local.plan.steps[0].selected.name == alternate
        assert local.plan.steps[0].selected.state_storage is StateStorage.NATIVE
        assert (
            type(local.instances[("count",)])
            is local.plan.steps[0].selected.implementation_class
        )
        assert local.assess_update(plan).kind == "preserve"
        local.update(plan)
        assert local.plan.steps[0].selected.state_storage is StateStorage.NATIVE
        local.update(plan, reset=True)
        assert local.plan.steps[0].selected.state_storage is StateStorage.NATIVE
    assert plan.steps[0].selected.state_storage is StateStorage.PERSISTENT
    service = ManagedState(namespace="caller")
    try:
        with plan.create_session({"managed_state": service}) as explicit:
            assert explicit.plan is plan
            assert (
                explicit.plan.steps[0].selected.state_storage is StateStorage.PERSISTENT
            )
    finally:
        service.close()


def test_strict_persistent_never_runs_against_implicit_service():
    from roboflow_workflows.v2.engine.errors import ResourceError
    from roboflow_workflows.v2.engine.state import ManagedState
    from roboflow_workflows.v2.engine.errors import IncompatibleUpdateError

    strict = compile_block(state_storage=StateStorage.PERSISTENT)
    with pytest.raises(ResourceError, match="explicit managed_state") as error:
        strict.create_session()
    assert error.value.step_path == ("count",)

    service = ManagedState(namespace="replacement")
    try:
        with compile_block().create_session() as local:
            with pytest.raises(ResourceError, match="explicit managed_state"):
                local.prepare_update(strict)
            with pytest.raises(
                IncompatibleUpdateError, match="persistent_backend_required"
            ):
                local.prepare_update(strict, reset=True)
            assert local.plan.steps[0].selected.state_storage is StateStorage.NATIVE
            local.update(strict, resources={"managed_state": service}, reset=True)
            assert local.plan.steps[0].selected.state_storage is StateStorage.PERSISTENT
    finally:
        service.close()


def test_persistent_only_auto_requires_explicit_service():
    from roboflow_workflows.v2.engine.errors import ResourceError

    class OnlyDurable(Counter):
        type = "test/only-durable@v1"
        implementations = (Durable,)

    with pytest.raises(ResourceError, match="Native fallback unavailable"):
        compile_block(OnlyDurable).create_session()


def compile_handler(block=Counter, **options):
    return compile_workflow(
        {
            "version": "2.0",
            "inputs": [],
            "signals": [{"name": "update", "fields": {}}],
            "steps": [],
            "outputs": [],
            "handlers": [
                {
                    "name": "handle",
                    "on": "$signals.update",
                    "bindings": {},
                    "workflow": {
                        "inputs": [],
                        "steps": [{"type": block.type, "name": "count"}],
                        "outputs": [{"name": "n", "selector": "$steps.count.out"}],
                    },
                }
            ],
        },
        catalogue=Catalogue([block]),
        options=CompileOptions(**options),
    )


def test_handler_uses_same_storage_negotiation_as_parent():
    plan = compile_handler(state_storage=(StateStorage.PERSISTENT, StateStorage.NATIVE))
    assert plan.reactions.handlers[0].plan.steps[0].selected.name == "durable"
    with plan.create_session() as session:
        child = session.handler_sessions[("handle",)]
        assert child.plan is session.plan.reactions.handlers[0].plan
        assert child.plan.steps[0].selected.state_storage is StateStorage.NATIVE
        assert isinstance(child.instances[("count",)], Local)


@pytest.mark.parametrize("compile_plan", [compile_block, compile_handler])
def test_failure_policy_or_concrete_representation_change_requires_reset(compile_plan):
    from roboflow_workflows.v2.engine.errors import IncompatibleUpdateError
    from roboflow_workflows.v2.engine.state import ManagedState

    native = compile_plan(Flexible, state_storage=StateStorage.NATIVE)
    persistent = compile_plan(Flexible, state_storage=StateStorage.PERSISTENT)
    restart = compile_plan(
        Flexible,
        state_storage=StateStorage.PERSISTENT,
        on_storage_failure=StorageFailure.RESTART_LOCAL,
    )
    service = ManagedState(namespace="caller")
    try:
        with persistent.create_session({"managed_state": service}) as session:
            for replacement in (native, restart):
                assert session.assess_update(replacement).kind == "reset"
                with pytest.raises(IncompatibleUpdateError):
                    session.prepare_update(replacement)
            session.update(restart, reset=True)
            assert (
                session.plan.options.on_storage_failure is StorageFailure.RESTART_LOCAL
            )
    finally:
        service.close()
