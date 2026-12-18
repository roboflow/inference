import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import List

import pytest
from roboflow_workflows.execution_engine.v1.executor.utils import run_steps_in_parallel

# A test-local ContextVar unrelated to billing: the point of these tests is
# that run_steps_in_parallel() propagates any ContextVar generically, not that
# it special-cases a hand-picked list of them.
_test_ctx_var: ContextVar[bool] = ContextVar("test_ctx_var", default=False)


def test_run_steps_in_parallel_propagates_context_var_with_owned_executor() -> None:
    # given - no executor passed in, run_steps_in_parallel creates its own
    token = _test_ctx_var.set(True)

    def read_ctx_var() -> bool:
        return _test_ctx_var.get()

    try:
        # when
        results = run_steps_in_parallel(
            steps=[read_ctx_var, read_ctx_var], max_workers=2
        )
    finally:
        _test_ctx_var.reset(token)

    # then
    assert results == [True, True]


def test_run_steps_in_parallel_propagates_context_var_with_external_executor() -> None:
    # given - caller supplies its own ThreadPoolExecutor
    token = _test_ctx_var.set(True)

    def read_ctx_var() -> bool:
        return _test_ctx_var.get()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            # when
            results = run_steps_in_parallel(
                steps=[read_ctx_var, read_ctx_var],
                max_workers=2,
                executor=executor,
            )
    finally:
        _test_ctx_var.reset(token)

    # then
    assert results == [True, True]


def test_run_steps_in_parallel_does_not_leak_across_executor_reuse() -> None:
    # given - a single-worker executor so the same worker thread is reused
    # across both calls below
    with ThreadPoolExecutor(max_workers=1) as executor:

        def suppressing_task_that_raises() -> None:
            assert _test_ctx_var.get() is True
            raise RuntimeError("boom")

        token = _test_ctx_var.set(True)
        try:
            # when - first "request" sets the var and its step blows up
            with pytest.raises(RuntimeError, match="boom"):
                run_steps_in_parallel(
                    steps=[suppressing_task_that_raises],
                    max_workers=1,
                    executor=executor,
                )
        finally:
            _test_ctx_var.reset(token)

        def ordinary_task() -> bool:
            return _test_ctx_var.get()

        # when - a later ordinary "request" reuses the same executor/thread,
        # with no override active in the calling thread
        results = run_steps_in_parallel(
            steps=[ordinary_task],
            max_workers=1,
            executor=executor,
        )

    # then - the earlier request's suppression must not have leaked
    assert results == [False]


@pytest.fixture()
def pool_submissions(monkeypatch: pytest.MonkeyPatch) -> List[ThreadPoolExecutor]:
    """Every `ThreadPoolExecutor.submit` call (`map` submits through it too)."""
    submissions: List[ThreadPoolExecutor] = []
    original_submit = ThreadPoolExecutor.submit

    def recording_submit(self, fn, *args, **kwargs):
        submissions.append(self)
        return original_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", recording_submit)
    return submissions


def test_single_step_wave_on_host_executor_is_submitted_to_it_by_default(
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given
    def thread_of_step() -> int:
        return threading.get_ident()

    with ThreadPoolExecutor(max_workers=2) as executor:
        # when
        results = run_steps_in_parallel(
            steps=[thread_of_step],
            max_workers=2,
            executor=executor,
        )

        # then - the step went through the host pool, like any other
        assert pool_submissions == [executor]
    assert results != [threading.get_ident()]


def test_host_executor_bounds_single_step_waves_of_concurrent_runs_by_default() -> None:
    # given - six concurrent runs, each a wave of one step, on a host pool of
    # two workers: what an HTTP server's shared workflows pool is there for
    pool_size, concurrent_runs = 2, 6
    lock = threading.Lock()
    release = threading.Event()
    running_now: List[int] = [0]
    most_running_at_once: List[int] = [0]

    def blocking_step() -> None:
        with lock:
            running_now[0] += 1
            most_running_at_once[0] = max(most_running_at_once[0], running_now[0])
        release.wait(timeout=10)
        with lock:
            running_now[0] -= 1

    def pool_is_full() -> bool:
        with lock:
            return running_now[0] >= pool_size

    with ThreadPoolExecutor(max_workers=pool_size) as host_executor:
        with ThreadPoolExecutor(max_workers=concurrent_runs) as callers:
            # when
            runs = [
                callers.submit(
                    run_steps_in_parallel,
                    steps=[blocking_step],
                    max_workers=1,
                    executor=host_executor,
                )
                for _ in range(concurrent_runs)
            ]
            deadline = time.monotonic() + 10
            while not pool_is_full() and time.monotonic() < deadline:
                time.sleep(0.005)
            # time for a step that is not held back by the pool to start
            time.sleep(0.2)
            release.set()
            for run in runs:
                run.result(timeout=10)

    # then - never more steps at once than the host pool has workers
    assert most_running_at_once[0] == pool_size


def test_single_step_wave_on_host_executor_runs_in_the_calling_thread_when_asked(
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given
    def thread_of_step() -> int:
        return threading.get_ident()

    with ThreadPoolExecutor(max_workers=2) as executor:
        # when
        results = run_steps_in_parallel(
            steps=[thread_of_step],
            max_workers=2,
            executor=executor,
            run_single_step_waves_inline=True,
        )

    # then - nothing was handed to the pool; the step ran right here
    assert results == [threading.get_ident()]
    assert pool_submissions == []


@pytest.mark.parametrize("run_single_step_waves_inline", [False, True])
def test_multi_step_wave_on_host_executor_is_dispatched_to_the_pool(
    run_single_step_waves_inline: bool,
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given
    def thread_of_step() -> int:
        return threading.get_ident()

    with ThreadPoolExecutor(max_workers=2) as executor:
        # when
        results = run_steps_in_parallel(
            steps=[thread_of_step, thread_of_step],
            max_workers=2,
            executor=executor,
            run_single_step_waves_inline=run_single_step_waves_inline,
        )

        # then
        assert pool_submissions == [executor, executor]
    assert threading.get_ident() not in results


@pytest.mark.parametrize("run_single_step_waves_inline", [False, True])
def test_single_step_wave_on_run_owned_pool_still_runs_on_a_pool_thread(
    run_single_step_waves_inline: bool,
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given - `flat_dispatch` marks the pool the engine builds for one run.
    # Its threads die with the run, which is what keeps raw thread-local state
    # a step sets from outliving the run, so one-step waves must stay on it,
    # also for a host that asked for inline one-step waves.
    def thread_of_step() -> int:
        return threading.get_ident()

    with ThreadPoolExecutor(max_workers=2) as executor:
        # when
        results = run_steps_in_parallel(
            steps=[thread_of_step],
            max_workers=2,
            executor=executor,
            flat_dispatch=True,
            run_single_step_waves_inline=run_single_step_waves_inline,
        )

        # then
        assert pool_submissions == [executor]
    assert results != [threading.get_ident()]


@pytest.mark.parametrize("run_single_step_waves_inline", [False, True])
def test_single_step_wave_without_executor_still_runs_on_a_fresh_pool_thread(
    run_single_step_waves_inline: bool,
) -> None:
    # given
    def thread_of_step() -> int:
        return threading.get_ident()

    # when
    results = run_steps_in_parallel(
        steps=[thread_of_step],
        max_workers=2,
        run_single_step_waves_inline=run_single_step_waves_inline,
    )

    # then
    assert results != [threading.get_ident()]


def test_single_step_wave_run_inline_sees_callers_context_and_cannot_change_it(
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given
    token = _test_ctx_var.set(True)

    def read_then_poison() -> bool:
        seen = _test_ctx_var.get()
        _test_ctx_var.set(False)
        return seen

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            # when
            first = run_steps_in_parallel(
                steps=[read_then_poison],
                max_workers=1,
                executor=executor,
                run_single_step_waves_inline=True,
            )
            second = run_steps_in_parallel(
                steps=[read_then_poison],
                max_workers=1,
                executor=executor,
                run_single_step_waves_inline=True,
            )

        # then - each step saw the caller's value, and what it set stayed in
        # its own snapshot: neither the caller nor the next wave observes it
        assert first == [True]
        assert second == [True]
        assert _test_ctx_var.get() is True
        # and both ran in this thread, not on the pool
        assert pool_submissions == []
    finally:
        _test_ctx_var.reset(token)


def test_single_step_wave_run_inline_raises_the_steps_own_exception(
    pool_submissions: List[ThreadPoolExecutor],
) -> None:
    # given
    error = RuntimeError("boom")

    def failing_step() -> None:
        raise error

    with ThreadPoolExecutor(max_workers=1) as executor:
        # when
        with pytest.raises(RuntimeError) as raised:
            run_steps_in_parallel(
                steps=[failing_step],
                max_workers=1,
                executor=executor,
                run_single_step_waves_inline=True,
            )

    # then
    assert raised.value is error
    assert pool_submissions == []


@pytest.mark.parametrize("run_single_step_waves_inline", [False, True])
@pytest.mark.parametrize("max_workers", [1, 2, 4])
def test_results_keep_step_order_whatever_the_wave_size(
    max_workers: int,
    run_single_step_waves_inline: bool,
) -> None:
    # given
    steps = [lambda value=value: value for value in range(5)]

    with ThreadPoolExecutor(max_workers=4) as executor:
        # when
        results = [
            run_steps_in_parallel(
                steps=steps[:size],
                max_workers=max_workers,
                executor=executor,
                run_single_step_waves_inline=run_single_step_waves_inline,
            )
            for size in range(6)
        ]

    # then
    assert results == [list(range(size)) for size in range(6)]
