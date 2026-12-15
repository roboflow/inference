import contextvars
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, TimeoutError
from typing import Any, Callable, Generator, Iterable, List, Optional, TypeVar

from roboflow_workflows.environment import WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT
from roboflow_workflows.errors import ExecutionEngineRuntimeError
from roboflow_workflows.execution_engine.entities.base import Batch

T = TypeVar("T")


def run_steps_in_parallel(
    steps: List[Callable[[], T]],
    max_workers: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
    flat_dispatch: bool = False,
    run_single_step_waves_inline: bool = False,
) -> List[T]:
    """Run the steps of one wave and return their results in step order.

    Every step runs inside its own copy of the caller's ``contextvars`` context
    (see ``wrap_with_context_snapshot``), whichever thread it runs on.

    Args:
        steps: The steps of the wave, as callables without arguments.
        max_workers: Size of the pool built when ``executor`` is None, and the
            number of steps a host-provided ``executor`` is given at a time.
        executor: Pool to run the steps on. When None, a pool is built for
            this wave and shut down with it.
        flat_dispatch: Whether ``executor`` is a pool the engine built for one
            run. The whole wave is then submitted at once, not in chunks of
            ``max_workers``.
        run_single_step_waves_inline: Whether a wave of one step runs on the
            calling thread instead of being submitted to a host-provided
            ``executor``. Off by default: every step of every wave goes
            through the host's pool, so the pool's size bounds how many steps
            run at once across concurrent runs. No effect when ``executor``
            is None or ``flat_dispatch`` is True.

    Returns:
        The results of the steps, in the order of ``steps``.
    """
    steps = [wrap_with_context_snapshot(step) for step in steps]
    if executor is None:
        with ThreadPoolExecutor(max_workers=max_workers) as inner_executor:
            return list(inner_executor.map(_run, steps))
    if flat_dispatch:
        # Dedicated (run-owned) pool: submit the whole wave in one flat map,
        # exactly like the historical executor=None branch - no chunk
        # barriers. Shared host pools must keep batched dispatch so one
        # wide wave cannot monopolise them.
        #
        # Failure path: the historical per-wave `with` block ran
        # `shutdown(wait=True)` before a step error could leave this
        # function, so callers between here and `_run_workflow`'s `finally`
        # (profiler phases, execution-phase closes) never observed a
        # still-running sibling. Reproduce that by cancelling not-yet-
        # started futures and draining in-flight ones before propagating.
        # `CancelledError` is a `BaseException` (3.8+), so it must be
        # caught explicitly - `except Exception` would mask the step error.
        # The run-owned pool is NOT shut down here; its creator owns it.
        futures = [executor.submit(_run, step) for step in steps]
        try:
            return [future.result() for future in futures]
        finally:
            for future in futures:
                future.cancel()
            for future in futures:
                try:
                    future.exception()
                except CancelledError:
                    pass
    if run_single_step_waves_inline and len(steps) == 1:
        # The host asked for this (`ExecutionEngine.init(
        # run_single_step_waves_inline=True)`); by default the step is
        # submitted to the host pool below, like any other.
        #
        # A wave of one step has nothing to run in parallel with: the
        # calling thread would only submit the step and block on its future,
        # paying one thread hand-off out and one back for every step of a
        # linear workflow (per frame, on a video stream). Run it here
        # instead. The step still executes inside its own context snapshot,
        # so it sees the caller's `contextvars` and nothing it sets reaches
        # the caller - exactly as on a worker - and a step error propagates
        # as the same exception object `Future.result()` would re-raise.
        #
        # What differs is the thread the step runs on: the caller's, not a
        # pool worker. Raw `threading.local` state a step sets therefore
        # lands on the calling thread, and the host pool does not bound how
        # many one-step waves run at once across concurrent runs (the
        # host's own request or frame concurrency does). That bound is why
        # this is opt-in: a host whose pool is shared between concurrent
        # runs, like an HTTP server, must leave it off.
        #
        # The two branches above are deliberately left alone: their pools
        # are built for one run (or one wave) and destroyed with it, which
        # is what guarantees that raw thread-local state a step sets cannot
        # outlive the run.
        result = steps[0]()

        return [result]
    results = []
    for batch in create_batches(sequence=steps, batch_size=max_workers):
        batch_results = list(executor.map(_run, batch))
        results.extend(batch_results)
    return results


def wrap_with_context_snapshot(fun: Callable[[], T]) -> Callable[[], T]:
    """Bind ``fun`` to run inside its own copy of the caller's context.

    ``ThreadPoolExecutor`` workers do not inherit the submitting thread's
    ``contextvars`` state, and pool threads are reused across requests. Taking
    a fresh snapshot per task and entering it with ``Context.run`` gives every
    task the caller's context - any ``ContextVar``, not a hand-picked list -
    while guaranteeing a reused worker thread cannot retain state a previous
    task set: each snapshot is a throwaway ``Context`` scoped to this one
    call. A separate snapshot is required per task because the same
    ``Context`` object cannot be entered concurrently.
    """
    ctx = contextvars.copy_context()
    return lambda: ctx.run(fun)


def create_batches(
    sequence: Iterable[T], batch_size: int
) -> Generator[List[T], None, None]:
    batch_size = max(batch_size, 1)
    current_batch = []
    for element in sequence:
        if len(current_batch) == batch_size:
            yield current_batch
            current_batch = []
        current_batch.append(element)
    if len(current_batch) > 0:
        yield current_batch


def _run(fun: Callable[[], T]) -> T:
    return fun()


def resolve_future_result(
    future: Future,
    *,
    context: str,
    timeout: float = WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT,
) -> Any:
    try:
        return future.result(timeout=timeout)
    except TimeoutError as error:
        raise ExecutionEngineRuntimeError(
            public_message=(
                "Timed out while resolving an asynchronous workflow future."
            ),
            context=context,
            inner_error=error,
        ) from error


def resolve_futures(
    value: Any,
    timeout: float = WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT,
    context: str = "workflow_execution | future_resolution",
) -> Any:
    if isinstance(value, Future):
        return resolve_futures(
            resolve_future_result(value, context=context, timeout=timeout),
            timeout=timeout,
            context=context,
        )
    if isinstance(value, Batch):
        return Batch.init(
            content=[
                resolve_futures(element, timeout=timeout, context=context)
                for element in value
            ],
            indices=value.indices,
        )
    if isinstance(value, list):
        return [
            resolve_futures(element, timeout=timeout, context=context)
            for element in value
        ]
    if isinstance(value, tuple):
        return tuple(
            resolve_futures(element, timeout=timeout, context=context)
            for element in value
        )
    if isinstance(value, dict):
        return {
            key: resolve_futures(element, timeout=timeout, context=context)
            for key, element in value.items()
        }
    return value


def contains_future(value: Any) -> bool:
    if isinstance(value, Future):
        return True
    if isinstance(value, Batch):
        return any(contains_future(element) for element in value)
    if isinstance(value, (list, tuple)):
        return any(contains_future(element) for element in value)
    if isinstance(value, dict):
        return any(contains_future(element) for element in value.values())
    return False


def maybe_resolve_futures(
    value: Any,
    timeout: float = WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT,
    context: str = "workflow_execution | future_resolution",
) -> Any:
    if not contains_future(value):
        return value
    return resolve_futures(value=value, timeout=timeout, context=context)
