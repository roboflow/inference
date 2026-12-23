"""Public ``ManagedState`` semantics on the in-memory backend.

Backend-independent cases live in ``tests/v2/support/state/managed_state_contract.py``;
``integration/external/redis/state/test_managed_state.py`` runs them on Redis.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pytest
from roboflow_workflows.v2.engine.context import (
    ExecutionContext,
    use_execution_context,
)
from roboflow_workflows.v2.engine.state import (
    MANAGED_STATE_RESOURCE,
    MISSING,
    InMemoryStateBackend,
    ManagedState,
    StateBackendError,
    StateOutcomeUnknownError,
    StateRestoreError,
    StateRestorePolicy,
    StateScopeError,
    StateValueError,
)

from tests.v2.support.state.managed_state_contract import (  # noqa: F401  collected here
    test_at_selects_a_member_of_a_batch_call,
    test_compare_and_set_equality_is_canonical,
    test_compare_and_set_with_missing,
    test_concurrent_compare_and_set_has_one_winner,
    test_concurrent_first_use_seeds_before_any_operation,
    test_concurrent_increments_are_exact,
    test_declared_defaults_are_stored_initial_values,
    test_global_and_source_scopes_are_isolated,
    test_incr_counts_from_zero_and_accepts_negative_amounts,
    test_incr_of_a_missing_key_returns_exactly_the_amount,
    test_incr_on_non_integer_raises_type_error_and_keeps_value,
    test_incr_overflow_raises_and_keeps_value,
    test_incr_returns_exactly_the_stored_value,
    test_initialize_once_shares_bookkeeping_with_defaults,
    test_invalid_amount_is_rejected_before_the_backend,
    test_invalid_declared_defaults_are_rejected,
    test_missing_differs_from_null,
    test_namespaces_are_isolated_with_unusual_names,
    test_new_service_on_the_same_namespace_seeds_only_absent_defaults,
    test_rejected_values_change_nothing,
    test_require_new_has_one_winner_across_services,
    test_restore_policy_is_per_machine_and_leaves_defaults_alone,
    test_same_backend_and_namespace_share_state,
    test_set_only_if_absent_and_delete,
    test_source_defaults_seed_through_the_current_call,
    test_source_scope_rejects_every_batch_delivering_call,
    test_source_scope_rejects_missing_sources_and_contexts,
    test_source_scope_resolves_the_current_call,
    test_values_are_copied,
    test_views_of_one_service_initialize_each_key_once,
)


@pytest.fixture(params=["memory"])
def make_state(request, namespace):
    backends = []

    def factory(namespace_override: Optional[str] = None) -> ManagedState:
        backend = backends[0] if backends else InMemoryStateBackend()
        backends.append(backend)
        state = ManagedState(backend, namespace=namespace_override or namespace)

        return state

    yield factory

    for backend in backends:
        backend.close()


def test_blocked_seed_does_not_block_unrelated_keys():
    entered, release = threading.Event(), threading.Event()

    class HeldBackend(InMemoryStateBackend):
        def set(self, key, value, *, only_if_absent):
            if key == "slow":
                entered.set()
                assert release.wait(5)
            return super().set(key, value, only_if_absent=only_if_absent)

    state = ManagedState(HeldBackend(), namespace="seed")
    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(state.initialize_once, "slow", 1)
        try:
            assert entered.wait(5)
            pool.submit(state.initialize_once, "independent", 2).result(timeout=2)
        finally:
            release.set()
        slow.result(timeout=5)


def test_call_without_engine_sources_has_no_source_scope():
    state = ManagedState()
    context = ExecutionContext(("count",), "demo/count", "s", indices=((0,),))

    with use_execution_context(context):
        with pytest.raises(StateScopeError, match="no single source"):
            state.source.get("k")


def test_random_namespace_on_persistent_storage_warns_about_retention():
    class PersistentBackend(InMemoryStateBackend):
        persistent = True

    backend = PersistentBackend()
    with pytest.warns(RuntimeWarning, match="Keys survive close"):
        state = ManagedState(backend)
    state.global_.set("example", 2)
    state.close()
    assert ManagedState(backend, namespace=state.namespace).global_.get("example") == 2


def test_default_state_is_private_and_needs_no_singleton():
    first, second = ManagedState(), ManagedState()

    first.global_.set("k", 1)

    assert second.global_.get("k", MISSING) is MISSING
    assert first.namespace != second.namespace
    assert MANAGED_STATE_RESOURCE == "managed_state"


def test_close_only_closes_an_owned_backend():
    shared = InMemoryStateBackend()
    borrowed = ManagedState(shared, namespace="n")
    borrowed_view = borrowed.with_defaults(global_={"k": 1})
    owned = ManagedState()
    owned_view = owned.with_defaults(global_={"k": 1})

    borrowed_view.close()
    borrowed.close()
    owned_view.close()
    owned_view.global_.incr("k")

    assert borrowed.global_.get("k") == 1
    assert owned.global_.get("k") == 2

    owned.close()

    with pytest.raises(StateBackendError, match="closed"):
        owned_view.global_.get("k")


def test_invalid_namespace_is_rejected():
    with pytest.raises(StateValueError):
        ManagedState(namespace="")
    with pytest.raises(StateValueError):
        ManagedState().for_source("")


@pytest.mark.parametrize("policy", [None, "allow", True, [], 1])
def test_invalid_restore_policy_is_rejected(policy):
    with pytest.raises(StateValueError, match="restore_policy"):
        ManagedState(restore_policy=policy)


def test_require_new_does_not_claim_record_after_unknown_write():
    class LostReply(InMemoryStateBackend):
        def set(self, key, value, *, only_if_absent):
            created = super().set(key, value, only_if_absent=only_if_absent)
            if created:
                raise StateOutcomeUnknownError("reply lost")
            return created

    service = ManagedState(LostReply(), namespace="test", restore_policy="require_new")
    with pytest.raises(StateOutcomeUnknownError):
        service.initialize_machine_once("gate", "idle")
    stored = service.backend.get("gate")
    with pytest.raises(StateRestoreError):
        service.initialize_machine_once("gate", "open")
    assert service.backend.get("gate") == stored


def test_concurrent_views_encode_once_and_existing_policy_never_encodes(monkeypatch):
    from roboflow_workflows.v2.engine.state import api

    encoded = []
    encode = api.encode_value

    def track(record):
        encoded.append(record)
        return encode(record)

    monkeypatch.setattr(api, "encode_value", track)
    service = ManagedState(restore_policy=StateRestorePolicy.REQUIRE_NEW)
    views = [service.with_defaults() for _ in range(4)]
    barrier = threading.Barrier(len(views), timeout=5)

    def initialize(view):
        barrier.wait()
        view.initialize_machine_once("gate", "idle")

    with ThreadPoolExecutor(max_workers=len(views)) as pool:
        list(pool.map(initialize, views))
    existing = ManagedState(
        service.backend,
        namespace=service.namespace,
        restore_policy=StateRestorePolicy.REQUIRE_EXISTING,
    )
    existing.initialize_machine_once("gate", "idle")
    service.initialize_machine_once("gate", "idle")
    assert len(encoded) == 1
