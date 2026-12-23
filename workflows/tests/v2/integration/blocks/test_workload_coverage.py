"""Audit workload declarations for every installed core block implementation."""

import ast

from tests.v2.support.paths import WORKFLOWS_ROOT
from roboflow_workflows.execution_engine.entities.workload import (
    DiscoveryProblemCode,
    WorkOperation,
)
from roboflow_workflows.v2.blocks import create_catalogue


def test_builtin_workload_coverage():
    catalogue = create_catalogue()
    for identity in catalogue.block_types:
        spec = catalogue.entry(identity).spec
        # Probe hook availability without manufacturing inputs for execution.
        # Parameter-specific behavior is tested with compiled graphs separately.
        params = spec.params_model.model_construct(
            **{
                name: "example"
                for name, field in spec.params_model.model_fields.items()
                if field.is_required()
            }
        )
        for implementation in spec.implementations:
            facts = spec.describe_workload(
                params, node_id="$steps.test", implementation=implementation
            )
            context = (identity, implementation.name)
            assert facts.operations.complete and facts.operations.items, context
            assert facts.restrictions.complete, context
            if identity == "roboflow_core/google_vision_ocr@v1":
                # A vendor feature has no statically knowable model identity.
                assert not facts.dependencies.complete
                assert (
                    facts.dependencies.unknown_reasons[0].code
                    == DiscoveryProblemCode.DECLARATION_UNAVAILABLE
                )
            else:
                assert facts.dependencies.complete, context
            if any(r.name == "models" and r.required for r in implementation.resources):
                assert WorkOperation.MODEL_INFERENCE in facts.operations.items, context
                assert facts.dependencies.items, context


def test_restrictions_follow_delivery_configuration():
    catalogue = create_catalogue()
    spec = catalogue.entry("roboflow_core/webhook_sink@v1").spec

    def restrictions(seconds):
        params = spec.params_model.model_construct(cooldown_seconds=seconds)
        facts = spec.describe_workload(params, node_id="$steps.send")
        return [r.code for r in facts.restrictions.items]

    assert restrictions(0) == []
    assert restrictions(10) == ["cooldown_timer_resets_on_stateless_http"]
    assert restrictions("$inputs.interval") == restrictions(10)


def test_control_and_state_modules_are_registered():
    catalogue = create_catalogue()
    root = WORKFLOWS_ROOT / "roboflow_workflows" / "v2" / "blocks"
    for family in ("control", "state"):
        for path in (root / family).glob("*/v[0-9]*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name.endswith("Block"):
                    identity = next(
                        stmt.value.value
                        for stmt in node.body
                        if isinstance(stmt, ast.Assign)
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id == "type"
                        and isinstance(stmt.value, ast.Constant)
                    )
                    assert identity in catalogue.block_types, path


def test_session_restrictions_for_control_cache_and_reporting():
    catalogue = create_catalogue()
    for block, overrides, expected in [
        ("continue_if", {"stop_delay": 0}, set()),
        ("continue_if", {"stop_delay": 1}, {"cooldown_timer_resets_on_stateless_http"}),
        ("cache_get", {}, {"in_process_cache_not_shared_across_workers"}),
        ("cache_set", {}, {"in_process_cache_not_shared_across_workers"}),
        (
            "model_monitoring_inference_aggregator",
            {},
            {"aggregation_buffer_resets_on_stateless_http"},
        ),
    ]:
        spec = catalogue.entry(f"roboflow_core/{block}@v1").spec
        params = spec.params_model.model_construct(**overrides)
        facts = spec.describe_workload(params, node_id="$steps.test")
        assert {item.code for item in facts.restrictions.items} == expected, block
