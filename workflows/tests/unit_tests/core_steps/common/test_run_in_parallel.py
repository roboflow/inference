from contextvars import ContextVar
from threading import Event

import pytest
from roboflow_workflows.core_steps.common.utils import run_in_parallel

# Upper bound for waits that end early unless the code under test is broken.
DEADLOCK_TIMEOUT = 10
# How long a test watches for a queued task that must not start.
QUEUE_WATCH_TIME = 0.2

_context_variable: ContextVar[str] = ContextVar("context_variable", default="default")


class _FirstError(Exception):
    pass


class _SecondError(Exception):
    pass


@pytest.mark.parametrize("stop_on_first_failure", [False, True])
def test_results_keep_the_task_order(stop_on_first_failure: bool) -> None:
    # given
    second_finished = Event()

    def first() -> str:
        assert second_finished.wait(DEADLOCK_TIMEOUT)
        return "first"

    def second() -> str:
        second_finished.set()
        return "second"

    # when
    result = run_in_parallel(
        tasks=[first, second, lambda: "third"],
        max_workers=2,
        stop_on_first_failure=stop_on_first_failure,
    )

    # then
    assert result == ["first", "second", "third"]


def test_tasks_see_the_context_of_the_caller_when_stopping_on_failure() -> None:
    # given
    token = _context_variable.set("caller")

    # when
    try:
        result = run_in_parallel(
            tasks=[_context_variable.get] * 3,
            max_workers=2,
            stop_on_first_failure=True,
        )
    finally:
        _context_variable.reset(token)

    # then
    assert result == ["caller"] * 3


def test_queued_tasks_run_after_a_failure_by_default() -> None:
    # given
    queued_task_ran = Event()

    def running() -> bool:
        return queued_task_ran.wait(DEADLOCK_TIMEOUT)

    def failing() -> None:
        raise _FirstError("failed")

    # when
    with pytest.raises(_FirstError, match="failed"):
        run_in_parallel(tasks=[running, failing, queued_task_ran.set], max_workers=2)

    # then
    assert queued_task_ran.is_set()


def test_queued_tasks_do_not_start_after_a_failure_when_stopping_on_failure() -> None:
    # given
    queued_task_ran = Event()
    first_error = _FirstError("first")

    def failing_last() -> None:
        # Keeps the caller waiting for this task, so only the workers can stop the
        # queue. Ends early only when a queued task runs, which fails the test.
        queued_task_ran.wait(QUEUE_WATCH_TIME)
        raise first_error

    def failing_at_once() -> None:
        raise _SecondError("second")

    # when
    with pytest.raises(_FirstError) as error:
        run_in_parallel(
            tasks=[failing_last, failing_at_once, queued_task_ran.set],
            max_workers=2,
            stop_on_first_failure=True,
        )

    # then
    assert error.value is first_error
    assert not queued_task_ran.is_set()


def test_running_task_finishes_before_the_failure_is_raised() -> None:
    # given
    calls = []
    other_task_is_failing = Event()

    def running() -> None:
        assert other_task_is_failing.wait(DEADLOCK_TIMEOUT)
        calls.append("running")

    def failing() -> None:
        other_task_is_failing.set()
        raise _FirstError("failed")

    # when
    with pytest.raises(_FirstError, match="failed"):
        run_in_parallel(
            tasks=[running, failing], max_workers=2, stop_on_first_failure=True
        )

    # then
    assert calls == ["running"]
