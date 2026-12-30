"""Host-owned ONVIF tracking and motion lifecycle."""

import asyncio
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
import torch
from roboflow_workflows.v2.blocks.query.detections import boxes_of, select_rows
from roboflow_workflows.v2.data.frames import root_placement_from_metadata
from roboflow_workflows.v2.data.prediction_ops import RowSelection
from roboflow_workflows.v2.blocks.industrial.onvif_sink.transport import (
    CameraPort,
    OnvifCameraPort,
    OnvifError,
    OnvifTarget,
    TrackingOptions,
    _DriverUnavailable,
    _LocalFailure,
    _TransportCloseError,
    _LOCAL_DIAGNOSTICS,
)


@dataclass
class _Failure:
    message: str


class OnvifController:
    """Host-owned loop, transport, tracking state and delayed preset.

    Commands are serialized across borrowers and finish before ``process``
    returns. The host must close this owner, including after a failed command.
    No destructor or engine hook performs cleanup. Callbacks running on the
    owner loop must never call its synchronous public methods.

    Args:
        target: Fixed connection identity; mismatches reject enabled block calls.
        port_factory: Optional async CameraPort factory for host adapters/tests.
        clock: Monotonic clock for control state (seconds).
        sleep: Async timer primitive; injectable for deterministic tests.
    """

    def __init__(
        self,
        target: OnvifTarget,
        *,
        port_factory: Callable = OnvifCameraPort,
        clock: Callable = time.monotonic,
        sleep: Callable = asyncio.sleep,
    ):
        self._target = target
        self._port_factory = port_factory
        self._clock = clock
        self._sleep = sleep
        self._port = None
        self._pid = None
        self._timer = None
        self._failures = []
        self._pending_failure = None
        self._executor_to_join = None
        self._admission = threading.Lock()
        self._lifecycle = threading.Lock()
        self._accepting = True
        self._closed = False
        self._serial = asyncio.Lock()
        self._clear_state()
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="onvif-controller")
        try:
            self._thread.start()
            self._ready.wait()
        except BaseException:
            self._loop.close()
            raise

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def _clear_state(self):
        self._tracked = None
        self._seeking = False
        self._zoom_start = None
        self._zoomed = False
        self._last_update = -math.inf
        self._speeds = (0.0, 0.0, 0.0)
        self._pulse = [0.0, 0.0, 0.0]
        self._idle_key = None
        self._idle_fired = False
        self._preset_travel = False
        if self._pid is not None:
            for pid in self._pid:
                pid.reset()

    def _check_thread(self):
        if threading.current_thread() is self._thread:
            raise OnvifError("ONVIF synchronous methods cannot run on the owner loop")

    def _record_failure(self, operation, error):
        # No third-party error text or exception chain escapes; those may hold credentials.
        # Exact types and a table lookup: injected errors cannot supply local text.
        reason = error.reason if type(error) is _LocalFailure else None
        if type(error) in (_DriverUnavailable, _TransportCloseError):
            message = str(error)
        elif isinstance(reason, str) and reason in _LOCAL_DIAGNOSTICS:
            message = f"ONVIF {operation} failed: {_LOCAL_DIAGNOSTICS[reason]}"
        else:
            message = f"ONVIF {operation} failed ({type(error).__name__}); outcome may be uncertain"
        failure = _Failure(message)
        with self._admission:
            self._failures.append(failure.message)
        return failure

    def _wait(self, future):
        result = future.result()
        if isinstance(result, _Failure):
            raise OnvifError(result.message)
        return result

    @property
    def failures(self) -> tuple:
        """Return retained sanitized errors, including delayed-command failures."""
        with self._admission:
            result = tuple(self._failures)
        return result

    @property
    def closed(self) -> bool:
        """Whether host shutdown has completed and joined the loop thread."""
        return self._closed

    def process(
        self, predictions: Any, *, target: OnvifTarget, options: TrackingOptions
    ) -> dict:
        """Select one target and await the corresponding camera command.

        Args:
            predictions: Tensor detection/segmentation carrier with frame metadata.
            target: Must match this owner's complete connection identity.
            options: Immutable movement settings for this frame.

        Returns:
            Aligned predictions and the last acknowledged seeking state.

        Raises:
            OnvifError: On a closed/quiesced owner, identity change or camera failure.
        """
        self._check_thread()
        if target._identity() != self._target._identity():
            raise OnvifError(
                "ONVIF connection identity changed; explicitly bind a new host owner"
            )
        with self._admission:
            if not self._accepting:
                raise OnvifError("ONVIF owner is quiesced or closed")
            future = asyncio.run_coroutine_threadsafe(
                self._process(predictions, options), self._loop
            )
        result = self._wait(future)
        return result

    async def _ensure_port(self):
        if self._port is not None:
            return
        try:
            from simple_pid import PID
        except ImportError:
            raise _DriverUnavailable(
                "ONVIF tracking requires simple-pid==2.0.1"
            ) from None
        if self._pid is None:
            self._pid = [
                PID(0, 0, 0, setpoint=0, output_limits=(-1, 1), time_fn=self._clock)
                for _ in range(3)
            ]
        self._port = self._port_factory(self._target)
        try:
            await self._port.open()
        except BaseException:
            # Keep the original setup failure while recording both cleanup attempts.
            for operation in ("stop", "close"):
                try:
                    await getattr(self._port, operation)()
                except BaseException as error:
                    self._record_failure(f"partial-setup {operation}", error)
            self._port = None
            raise

    async def _cancel_timer(self):
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
            try:
                await timer
            except asyncio.CancelledError:
                pass

    async def _idle_preset(self, key):
        try:
            await self._sleep(key[1])
            async with self._serial:
                with self._admission:
                    accepting = self._accepting
                if accepting and self._idle_key == key:
                    await self._port.preset(key[0])
                    self._idle_fired = True
                    self._preset_travel = True
                    self._tracked = None
                    self._zoomed = False
                    self._zoom_start = None
                    for pid in self._pid:
                        pid.reset()
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._pending_failure = self._record_failure("delayed preset", error)

    async def _idle(self, options):
        key = (
            options.default_position_preset,
            options.move_to_position_after_idle_seconds,
        )
        if key != self._idle_key:
            await self._cancel_timer()
            self._idle_key = key
            self._idle_fired = False
        if key[1] and not self._idle_fired and self._timer is None:
            self._timer = asyncio.create_task(self._idle_preset(key))

    async def _active(self):
        await self._cancel_timer()
        self._idle_key = None
        self._idle_fired = False

    async def _stop(self, options):
        # Stop is never rate-limited, even on the first empty frame. It would also
        # abort a preset the camera acknowledged and is still travelling to.
        if not self._preset_travel:
            await self._port.stop()
        self._speeds = (0.0, 0.0, 0.0)
        self._seeking = False
        self._zoom_start = None
        await self._idle(options)

    async def _move(self, speeds, options):
        await self._active()
        now = self._clock()
        stop_axis = any(old != 0 and new == 0 for old, new in zip(self._speeds, speeds))
        if (
            not stop_axis
            and now - self._last_update < options.camera_update_rate_limit / 1000
        ):
            return
        if options.simulate_variable_speed:
            emitted = []
            for axis, speed in enumerate(speeds):
                self._pulse[axis] += abs(speed)
                pulse = self._pulse[axis] >= 1 - 1e-12
                emitted.append(math.copysign(1.0, speed) if speed and pulse else 0.0)
                if pulse:
                    self._pulse[axis] -= 1
            speeds = tuple(emitted)
        # Cleared before sending: an uncertain move failure must not skip later Stop.
        self._preset_travel = False
        if speeds == (0.0, 0.0, 0.0):
            await self._port.stop()
        else:
            await self._port.move(*speeds)
        self._speeds = speeds
        self._last_update = now
        self._seeking = any(speeds)
        if speeds[2] > 0:
            self._zoomed = True

    def _velocity(self, box, mapping, options):
        x1, y1, x2, y2 = box
        sx, sy = mapping.scale_xy
        ox, oy = mapping.offset_xy
        x1, x2, y1, y2 = x1 * sx + ox, x2 * sx + ox, y1 * sy + oy, y2 * sy + oy
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 < x1 or y2 < y1:
            raise _LocalFailure("box")
        height, width = mapping.frame_size_hw
        dx, dy = width / 2 - (x1 + x2) / 2, height / 2 - (y1 + y2) / 2
        zoom_delta = min(x1, width - x2, y1, height - y2)
        edge = zoom_delta <= 1
        now = self._clock()
        if self._zoom_start is not None and (
            now - self._zoom_start >= 2 or (zoom_delta < options.dead_zone and not edge)
        ):
            self._zoom_start = None
        minimum = (
            max(options.minimum_camera_speed, 0.1)
            if options.simulate_variable_speed
            else options.minimum_camera_speed
        )
        for pid in self._pid:
            pid.tunings = (options.pid_kp, options.pid_ki, options.pid_kd)

        def boost(value):
            return math.copysign(max(abs(value), minimum), value) if value else 0.0

        if (
            abs(dx) <= options.dead_zone and abs(dy) <= options.dead_zone
        ) or self._zoom_start is not None:
            if (
                not options.zoom_if_able
                or not self._port.supports_zoom
                or (zoom_delta < options.dead_zone and not edge)
            ):
                return (0.0, 0.0, 0.0)
            if self._zoom_start is None:
                self._zoom_start = now
            z = (
                -minimum
                if edge
                else -boost(
                    self._pid[2](
                        abs(zoom_delta - options.dead_zone / 2) / max(width, height)
                    )
                )
            )
            return (0.0, 0.0, z)

        magnitude = max(abs(dx), abs(dy))
        x = (
            abs(dx) / magnitude * boost(self._pid[0](dx / width))
            if abs(dx) > options.dead_zone
            else 0.0
        )
        y = (
            abs(dy) / magnitude * boost(self._pid[1](dy / height))
            if abs(dy) > options.dead_zone
            else 0.0
        )
        x *= 1 if options.flip_x_movement else -1
        y *= 1 if options.flip_y_movement else -1
        if self._zoomed:
            x *= 0.5
            y *= 0.5
        return (x, y, 0.0)

    async def _process(self, predictions, options):
        async with self._serial:
            if self._pending_failure is not None:
                failure, self._pending_failure = self._pending_failure, None
                return failure
            try:
                boxes = boxes_of(predictions)
                count = len(boxes.xyxy)
                await self._ensure_port()
                if options.movement_type == "Go To Preset":
                    await self._active()
                    # Stop continuous motion only; GotoPreset replaces earlier travel.
                    if not self._preset_travel:
                        await self._port.stop()
                    self._seeking = False
                    self._speeds = (0.0, 0.0, 0.0)
                    if (
                        self._clock() - self._last_update
                        >= options.camera_update_rate_limit / 1000
                    ):
                        await self._port.preset(options.default_position_preset)
                        self._clear_state()
                        self._preset_travel = True
                        self._last_update = self._clock()
                    selected = select_rows(
                        predictions, RowSelection.of(count, indices=[])
                    )
                elif count == 0:
                    self._tracked = None
                    await self._stop(options)
                    selected = predictions
                else:
                    tracker_ids = [
                        row.get("tracker_id")
                        for row in (boxes.bboxes_metadata or [{}] * count)
                    ]
                    index = None
                    if options.follow_tracker and self._tracked is not None:
                        index = next(
                            (
                                i
                                for i, value in enumerate(tracker_ids)
                                if value == self._tracked
                            ),
                            None,
                        )
                    if index is None:
                        index = int(torch.argmax(boxes.confidence).item())
                    self._tracked = (
                        tracker_ids[index] if options.follow_tracker else None
                    )
                    selected = select_rows(
                        predictions, RowSelection.of(count, indices=[index])
                    )
                    placement = root_placement_from_metadata(boxes.image_metadata or {})
                    if placement is None:
                        raise _LocalFailure("root_geometry")
                    # Four scalars only: no full predictions/masks transfer or root-mask expansion.
                    box = boxes.xyxy[index].detach().tolist()
                    was_zooming = self._zoom_start is not None
                    speeds = self._velocity(box, placement.root, options)
                    if speeds[2] and not was_zooming:
                        # Match the deliberate stop-before-zoom transition.
                        self._preset_travel = False
                        await self._port.stop()
                        self._speeds = (0.0, 0.0, 0.0)
                        self._last_update = -math.inf
                    if any(speeds):
                        await self._move(speeds, options)
                    else:
                        await self._stop(options)
                return {"predictions": selected, "seeking": self._seeking}
            except BaseException as error:
                return self._record_failure("command", error)

    def quiesce(self) -> None:
        """Stop admissions, drain commands, cancel timers and reset tracking.

        Host runs must settle before an engine update. Call ``resume`` after
        that update. If Stop fails, the owner remains quiesced and raises.

        Raises:
            OnvifError: On camera failure or calls from the owner loop.
        """
        self._check_thread()
        with self._lifecycle:
            with self._admission:
                if self._closed:
                    raise OnvifError("ONVIF owner is closed")
                self._accepting = False
                future = asyncio.run_coroutine_threadsafe(self._reset(), self._loop)
            self._wait(future)

    async def _reset(self):
        async with self._serial:
            await self._cancel_timer()
            failure, self._pending_failure = self._pending_failure, None
            try:
                if self._port is not None:
                    await self._port.stop()
            except BaseException as error:
                failure = self._record_failure("reset Stop", error)
            self._clear_state()
            return failure

    def reset_tracking(self) -> None:
        """Stops admission until ``resume()``; an alias of ``quiesce()``.

        Retained for existing host callers; new code calls ``quiesce()``. Every
        ``process`` call fails until the host calls ``resume()``.

        Raises:
            OnvifError: As ``quiesce()``.
        """
        self.quiesce()

    def resume(self) -> None:
        """Admit commands after host reset and graph update.

        Raises:
            OnvifError: If the controller is already closed.
        """
        self._check_thread()
        with self._lifecycle, self._admission:
            if self._closed:
                raise OnvifError("ONVIF owner is closed")
            self._accepting = True

    async def _shutdown(self):
        failure = await self._reset()
        if self._port is not None:
            try:
                await self._port.close()
            except BaseException as error:
                close_failure = self._record_failure("transport close", error)
                failure = failure or close_failure
            self._port = None
        try:
            await self._loop.shutdown_asyncgens()
        except BaseException as error:
            shutdown_failure = self._record_failure("async generator shutdown", error)
            failure = failure or shutdown_failure
        try:
            await self._loop.shutdown_default_executor()
        except BaseException as error:
            # CPython starts a helper thread before joining its default executor.
            # If that start fails, the host must join the executor with the loop
            # still running so worker callbacks can finish. close() owns this join.
            self._executor_to_join = self._loop._default_executor
            shutdown_failure = self._record_failure("executor shutdown", error)
            failure = failure or shutdown_failure
        return failure

    def close(self) -> None:
        """Drain, cancel timers, attempt Stop/transport close and join exactly once.

        No total timeout is imposed: resources are never torn out from under an
        admitted operation. A failing Stop still permits transport cleanup. If
        executor joining fails, the loop remains available for a later close retry.

        Raises:
            OnvifError: If Stop, a delayed command or shutdown failed.
        """
        self._check_thread()
        with self._lifecycle:
            with self._admission:
                if self._closed:
                    return
                self._accepting = False
                future = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
            try:
                self._wait(future)
            finally:
                # Interruption of a host wait must not retire live transports.
                # Settle the admitted shutdown before stopping its event loop.
                failure = future.result()
                join_failure = None
                if self._executor_to_join is not None:
                    try:
                        self._executor_to_join.shutdown(wait=True)
                    except BaseException as error:
                        join_failure = self._record_failure("executor join", error)
                    if join_failure is not None:
                        # Keep the loop/executor available for a later close retry.
                        # Raise outside the handler so no driver exception is chained.
                        failure = failure or join_failure
                        raise OnvifError(failure.message) from None
                    self._executor_to_join = None
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join()
                self._loop.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except OnvifError:
                # Retained in failures; never replace a foreground exception.
                pass
