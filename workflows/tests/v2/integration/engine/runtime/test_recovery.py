"""Portable recovery policy and physical execution boundaries."""

import pytest
from roboflow_workflows.v2.engine.catalogue import Catalogue
from roboflow_workflows.v2.engine.errors import StepExecutionError, WorkflowCompileError
from roboflow_workflows.v2.engine.recovery import (
    InvocationFailure,
    RecoverableExecutionError,
    Recovery,
    RecoveryCapabilities,
)

from .test_run_many import (
    PAINT,
    BatchPaint,
    BatchRows,
    Recording,
    compiled,
    contract,
    painted,
    simple,
)


class Fused(Recording):
    name = "fused"
    recovery = RecoveryCapabilities(run=Recovery.INVOCATION, run_many=Recovery.CALL)

    def run_many(self, *, invocations):
        raise RecoverableExecutionError("unavailable")

    def run(self, **kwargs):
        if kwargs["value"] == 2:
            raise RecoverableExecutionError("invalid_crop")

        return painted(kwargs)


class Isolated(Fused):
    name = "isolated"
    recovery = RecoveryCapabilities(
        run=Recovery.INVOCATION, run_many=Recovery.INVOCATION
    )

    def run_many(self, *, invocations):
        return [
            InvocationFailure("invalid_crop") if row["value"] == 2 else painted(row)
            for row in invocations
        ]


class Native(BatchRows):
    recovery = RecoveryCapabilities(run=Recovery.CALL)

    def run(self, *, value):
        raise RecoverableExecutionError("batch_failure")


class NativePaint(BatchPaint):
    type = "test/native_recovery@v1"
    implementations = (Native,)


def _plan(*implementations, mode="strict", action="continue", local=None, block=None):
    if block is None:
        block = contract("recovery", *implementations)

    definition = simple(block)
    definition["execution"] = {"on_error": action, "recovery_mode": mode}
    if local is not None:
        definition["steps"][0]["execution"] = local

    return compiled(definition, catalogue=Catalogue([block]))


@pytest.mark.parametrize("alternatives", [(Fused,), (Fused, Isolated)])
def test_strict_preserves_siblings(alternatives):
    plan = _plan(*alternatives)
    step = plan.step(PAINT)
    assert step.selected.implementation_class is alternatives[-1]
    assert step.coalesces_invocations == (len(alternatives) == 2)

    result = plan.create_session().run({"values": [1.0, 2.0, 3.0]})
    assert result.failures[0].indices == ((1,),)
    assert result.failures[0].code == "invalid_crop"
    assert [row["painted"] for row in result.rows()] == [1, None, 3]


def test_best_effort_retains_fusion_and_reports_all_lost_indices():
    plan = _plan(Fused, Isolated, local={"recovery_mode": "best_effort"})
    assert plan.step(PAINT).selected.name == "fused"
    assert any("sibling" in warning for warning in plan.warnings)
    result = plan.create_session().run({"values": [1.0, 2.0]})
    assert result.failures[0].indices == ((0,), (1,))


def test_native_batch_is_one_invocation():
    result = _plan(block=NativePaint).create_session().run({"values": [1.0, 2.0]})
    assert result.failures[0].indices == ((0,), (1,))


def test_unsupported_policy_is_enforced_at_compile_time():
    with pytest.raises(WorkflowCompileError, match="strict recovery"):
        _plan(Recording)

    plan = _plan(Recording, mode="best_effort")
    assert any("fail-fast" in warning for warning in plan.warnings)


@pytest.mark.parametrize("implementation", [Fused, Isolated])
def test_local_fail_propagates(implementation):
    plan = _plan(implementation, local={"on_error": "fail"})
    with pytest.raises(StepExecutionError):
        plan.create_session().run({"values": [1.0, 2.0]})


def test_required_aggregate_skips_failed_group_without_poisoning_its_sibling():
    from .test_run_many import Gather, Split, workflow

    class Crops(Isolated):
        def run_many(self, *, invocations):
            return [
                InvocationFailure("bad_crop") if row["value"] == 21 else painted(row)
                for row in invocations
            ]

    block = contract("crops", Crops)
    definition = workflow(
        [
            {"type": Split.type, "name": "split", "value": "$inputs.values"},
            {
                "type": block.type,
                "name": "paint",
                "value": "$steps.split.parts",
                "execution": {"on_error": "continue", "recovery_mode": "strict"},
            },
            {"type": Gather.type, "name": "gather", "members": "$steps.paint.painted"},
        ],
        {"total": "$steps.gather.total"},
    )
    plan = compiled(definition, catalogue=Catalogue([Split, block, Gather]))
    result = plan.create_session().run({"values": [2.0, 1.0]})
    assert result.rows() == [{"total": None}, {"total": 10.0}]
    assert result.failures[0].indices == ((0, 1),)
    assert result.failed_paths == {"total": ((0,),)}


def test_opaque_error_cannot_discard_siblings_under_strict_recovery():
    class Broken(Isolated):
        def run_many(self, *, invocations):
            raise RecoverableExecutionError("all_failed")

    with pytest.raises(StepExecutionError):
        _plan(Broken).create_session().run({"values": [1.0, 2.0]})


def test_unexpected_error_is_fatal_even_under_best_effort():
    class Broken(Fused):
        def run_many(self, *, invocations):
            raise RuntimeError("bug")

    with pytest.raises(StepExecutionError, match="bug"):
        _plan(Broken, mode="best_effort").create_session().run({"values": [1.0]})


def test_pipelined_failure_retires_all_remaining_phase_turns():
    from roboflow_workflows.v2.engine.phases import phase
    from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions

    class Phased(Fused):
        @phase
        def prepare(self, *, value):
            if value == 2:
                raise RecoverableExecutionError("invalid_crop")

            return value

        @phase
        def output(self, *, prepare, offset):
            return {"painted": prepare + offset}

    block = contract("phased_recovery", Phased)
    definition = simple(block)
    definition["execution"] = {"on_error": "continue", "recovery_mode": "strict"}
    plan = compiled(definition, catalogue=Catalogue([block]), block_execution="phases")
    with plan.create_session() as session:
        with session.pipeline(options=PipelineOptions(max_in_flight=2)) as pipeline:
            first = pipeline.submit({"values": [1.0, 2.0, 3.0]})
            second = pipeline.submit({"values": [4.0]})
            assert first.result(timeout=10).failures[0].indices == ((1,),)
            assert second.result(timeout=10).rows() == [{"painted": 4.0}]
