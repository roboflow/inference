"""Bounded shutdown through the real SDK event-loop and ownership paths."""

import asyncio
import builtins
import importlib.util
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from inference_sdk.webrtc import session as session_module
from inference_sdk.webrtc.session import WebRTCSession

WATCHDOG = 10


class _Transport:
    def __init__(self):
        self.closed = asyncio.Event()
        self.abort_calls = 0

    def abort(self):
        self.abort_calls += 1
        self.closed.set()


class _Peer:
    def __init__(self):
        self.transports = [_Transport(), _Transport()]
        self.started = threading.Event()
        self.close_calls = 0
        self.finished = False
        self.ice = [
            SimpleNamespace(
                _connection=SimpleNamespace(
                    _protocols=[SimpleNamespace(transport=transport)]
                )
            )
            for transport in self.transports
        ]
        self.sctp = SimpleNamespace(transport=SimpleNamespace(transport=self.ice[0]))

    def getTransceivers(self):  # noqa: N802
        # Include the SCTP ICE transport again to verify de-duplication.
        return [
            SimpleNamespace(
                receiver=SimpleNamespace(transport=SimpleNamespace(transport=ice))
            )
            for ice in self.ice
        ]

    async def close(self):
        self.close_calls += 1
        self.started.set()
        for transport in self.transports:
            await transport.closed.wait()
        self.finished = True


class _Source:
    def __init__(self):
        self.calls = 0
        self.release = None
        self.started = threading.Event()
        self.cancelled = threading.Event()

    async def cleanup(self):
        self.calls += 1
        self.started.set()
        if self.release is not None:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise


def _make_session(source):
    return WebRTCSession(
        api_url="http://127.0.0.1:9",
        api_key="test-key",
        source=source,
        image_input_name="image",
        workflow_config={},
        stream_config=MagicMock(),
    )


@pytest.fixture
def cleanup_timeout():
    return 2.0


@pytest.fixture
def owned_session(monkeypatch, cleanup_timeout):
    monkeypatch.setattr(session_module, "WEBRTC_CLEANUP_TIMEOUT", cleanup_timeout)
    monkeypatch.setattr(session_module, "WEBRTC_EVENT_LOOP_SHUTDOWN_TIMEOUT", 3.0)
    peer = _Peer()
    source = _Source()
    session = _make_session(source)

    async def initialize():
        session._pc = peer

    monkeypatch.setattr(session, "_init", initialize)
    session._ensure_started()
    callers = []
    yield session, peer, source, callers

    # Parent failures must also release every gate and reap the real owner loop.
    if session._loop.is_running():
        for transport in peer.transports:
            session._loop.call_soon_threadsafe(transport.closed.set)
        if source.release is not None:
            session._loop.call_soon_threadsafe(source.release.set)
    for caller in callers:
        caller.join(timeout=WATCHDOG)
        assert not caller.is_alive()
    if session._loop.is_running():
        session._loop.call_soon_threadsafe(session._loop.stop)
    session._loop_thread.join(timeout=WATCHDOG)
    assert not session._loop_thread.is_alive()


def _call_in_thread(operation, callers):
    finished = threading.Event()
    errors = []

    def call():
        try:
            operation()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    caller = threading.Thread(target=call, daemon=True)
    callers.append(caller)
    caller.start()
    return finished, errors


def test_timeout_aborts_all_and_only_peer_owned_udp_transports(owned_session):
    session, peer, source, callers = owned_session
    unrelated = _Transport()
    finished, errors = _call_in_thread(session.close, callers)
    assert peer.started.wait(timeout=WATCHDOG)

    assert finished.wait(
        timeout=WATCHDOG
    ), "SDK close waited indefinitely for UDP close"
    assert errors == []
    assert peer.finished
    assert peer.close_calls == 1
    assert [transport.abort_calls for transport in peer.transports] == [1, 1]
    assert unrelated.abort_calls == 0
    assert source.calls == 1
    assert session._loop.is_closed()
    assert not session._loop_thread.is_alive()
    session.close()


def test_graceful_peer_close_preserves_transports(owned_session):
    session, peer, source, _ = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)

    session.close()

    assert peer.close_calls == 1
    assert peer.finished
    assert [transport.abort_calls for transport in peer.transports] == [0, 0]
    assert source.calls == 1
    assert session._loop.is_closed()


def test_callback_and_concurrent_callers_share_bounded_cleanup(owned_session):
    session, peer, source, callers = owned_session
    callback_returned = threading.Event()

    def callback():
        session.close()
        callback_returned.set()

    session._loop.call_soon_threadsafe(callback)
    assert callback_returned.wait(timeout=WATCHDOG)
    assert peer.started.wait(timeout=WATCHDOG)
    first_done, first_errors = _call_in_thread(session.close, callers)
    second_done, second_errors = _call_in_thread(session.close, callers)

    assert first_done.wait(timeout=WATCHDOG), "First duplicate close did not finish"
    assert second_done.wait(timeout=WATCHDOG), "Second duplicate close did not finish"
    assert first_errors == second_errors == []
    assert peer.close_calls == source.calls == 1
    assert [transport.abort_calls for transport in peer.transports] == [1, 1]
    assert session._loop.is_closed()


@pytest.mark.parametrize("cleanup_timeout", [0.15])
def test_source_cleanup_timeout_is_visible_only_to_the_owner(owned_session):
    session, peer, source, callers = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    source.release = asyncio.Event()
    finished, errors = _call_in_thread(session.close, callers)
    assert source.started.wait(timeout=WATCHDOG)
    duplicate_done, duplicate_errors = _call_in_thread(session.close, callers)

    assert finished.wait(timeout=WATCHDOG), "Source cleanup blocked close indefinitely"
    assert duplicate_done.wait(timeout=WATCHDOG)
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
    assert duplicate_errors == []
    assert source.cancelled.is_set()
    assert source.calls == 1
    assert session._loop.is_closed()
    session.close()


def test_peer_error_still_aborts_owned_transports_and_cleans_source(
    owned_session, monkeypatch
):
    session, peer, source, _ = owned_session

    async def fail():
        raise RuntimeError("peer shutdown failed")

    monkeypatch.setattr(peer, "close", fail)
    with pytest.raises(RuntimeError, match="peer shutdown failed"):
        session.close()

    assert [transport.abort_calls for transport in peer.transports] == [1, 1]
    assert source.calls == 1
    assert session._loop.is_closed()


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_cleanup_budget_fails_before_starting_resources(monkeypatch, value):
    monkeypatch.setattr(session_module, "WEBRTC_CLEANUP_TIMEOUT", value)
    with pytest.raises(ValueError, match="finite and greater than zero"):
        _make_session(_Source())


def test_finished_startup_timeout_is_not_a_close_error(owned_session, monkeypatch):
    session, peer, source, _ = owned_session
    startup_error = TimeoutError("startup timed out")

    async def fail_startup():
        raise startup_error

    monkeypatch.setattr(session, "_init", fail_startup)
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    startup = asyncio.run_coroutine_threadsafe(session._run_startup(), session._loop)
    with pytest.raises(TimeoutError, match="startup timed out") as raised:
        startup.result(timeout=WATCHDOG)
    assert raised.value.args == startup_error.args
    assert session._startup_task.done()

    session.close()
    assert peer.finished and source.calls == 1
    assert session._loop.is_closed()


def test_run_retains_startup_timeout_diagnostic(monkeypatch):
    source = _Source()
    session = _make_session(source)
    startup_error = TimeoutError("startup timed out")

    async def fail_startup():
        raise startup_error

    monkeypatch.setattr(session, "_init", fail_startup)
    with pytest.raises(RuntimeError, match="API URL: http://127.0.0.1:9") as raised:
        session.run()
    cause = raised.value.__cause__
    assert isinstance(cause, TimeoutError)
    assert cause.args == startup_error.args
    assert "startup timed out" in str(raised.value)
    session.close()
    assert source.calls == 1
    assert session._loop.is_closed()


@pytest.mark.parametrize("ignore_first_cancel", [False, True])
def test_close_can_cancel_public_run_during_startup(monkeypatch, ignore_first_cancel):
    cleanup_timeout = 0.5 if ignore_first_cancel else 2.0
    monkeypatch.setattr(session_module, "WEBRTC_CLEANUP_TIMEOUT", cleanup_timeout)
    monkeypatch.setattr(session_module, "WEBRTC_EVENT_LOOP_SHUTDOWN_TIMEOUT", 2.0)
    session = _make_session(_Source())
    entered = threading.Event()
    release = asyncio.Event()
    order = []
    callers = []

    async def initialize():
        entered.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                order.append("cancel")
                if not ignore_first_cancel or len(order) > 1:
                    raise

    async def cleanup_source():
        order.append("source")

    monkeypatch.setattr(session, "_init", initialize)
    monkeypatch.setattr(session._source, "cleanup", cleanup_source)
    started_finished, startup_errors = _call_in_thread(session.run, callers)
    try:
        assert entered.wait(timeout=WATCHDOG)
        closed, close_errors = _call_in_thread(session.close, callers)
        assert closed.wait(
            timeout=5
        ), "close did not reach the startup wait or its deadline"
        assert started_finished.wait(timeout=WATCHDOG)
        if ignore_first_cancel:
            assert len(close_errors) == 1
            assert isinstance(close_errors[0], TimeoutError)
            assert "startup cancellation" in str(close_errors[0])
        else:
            assert close_errors == []
        assert order == ["cancel"] * (2 if ignore_first_cancel else 1) + ["source"]
        assert len(startup_errors) == 1
        assert isinstance(startup_errors[0], RuntimeError)
        assert "API URL: http://127.0.0.1:9" in str(startup_errors[0])
        assert session._loop.is_closed()
        session.close()
    finally:
        if session._loop is not None and session._loop.is_running():
            session._loop.call_soon_threadsafe(release.set)
        for caller in callers:
            caller.join(timeout=WATCHDOG)
            assert not caller.is_alive()
        session.close()


def test_close_before_loop_registration_does_not_start_a_new_loop(monkeypatch):
    session = _make_session(_Source())
    initialize = session._init_connection
    registered = threading.Event()
    release = threading.Event()
    callers = []

    def wait_before_registration():
        registered.set()
        assert release.wait(timeout=WATCHDOG)
        initialize()

    monkeypatch.setattr(session, "_init_connection", wait_before_registration)
    run_done, run_errors = _call_in_thread(session.run, callers)
    try:
        assert registered.wait(timeout=WATCHDOG)
        close_done, close_errors = _call_in_thread(session.close, callers)
        assert close_done.wait(timeout=3), "close waited for loop registration"
        assert close_errors == []
    finally:
        release.set()
        for caller in callers:
            caller.join(timeout=WATCHDOG)
            assert not caller.is_alive()
        session.close()

    assert run_done.is_set()
    assert len(run_errors) == 1
    assert str(run_errors[0]) == "Cannot use closed WebRTCSession"
    assert session._loop is None and session._loop_thread is None
    assert session._source.calls == 0


@pytest.mark.parametrize("body_raises", [False, True])
def test_context_manager_preserves_error_ownership(
    owned_session, monkeypatch, caplog, body_raises
):
    session, peer, source, _ = owned_session
    body_error = ValueError("body failed")
    cleanup_error = RuntimeError("source close failed")

    async def fail_source():
        source.calls += 1
        raise cleanup_error

    monkeypatch.setattr(source, "cleanup", fail_source)
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    expected = body_error if body_raises else cleanup_error
    with pytest.raises(type(expected), match=str(expected)) as raised:
        with session:
            if body_raises:
                raise body_error
    assert raised.value is expected
    assert (
        "Failed to close WebRTC session while handling an exception" in caplog.text
    ) is body_raises
    session.close()
    assert source.calls == 1
    assert session._loop.is_closed()


def test_zero_join_timeout_preserves_async_cleanup(monkeypatch):
    monkeypatch.setattr(session_module, "WEBRTC_CLEANUP_TIMEOUT", 2.0)
    monkeypatch.setattr(session_module, "WEBRTC_EVENT_LOOP_SHUTDOWN_TIMEOUT", 0.0)
    source = _Source()
    session = _make_session(source)

    async def initialize():
        pass

    async def cleanup():
        await asyncio.sleep(0.01)
        source.calls += 1

    monkeypatch.setattr(session, "_init", initialize)
    monkeypatch.setattr(source, "cleanup", cleanup)
    session._ensure_started()
    try:
        session.close()
        assert source.calls == 1
    finally:
        session._loop_thread.join(timeout=WATCHDOG)
        assert session._loop.is_closed()
        assert not session._loop_thread.is_alive()


def test_real_aiortc_and_stun_close_finish_after_owned_abort(owned_session):
    from aioice.ice import StunProtocol
    from aiortc import RTCConfiguration, RTCPeerConnection

    session, _, source, callers = owned_session
    carriers = []
    holder = {}

    class StalledCarrier:
        def __init__(self, protocol, loop):
            self.protocol = protocol
            self.loop = loop
            self.abort_calls = 0

        def close(self):
            # Model a kernel transport which does not deliver connection_lost.
            pass

        def abort(self):
            self.abort_calls += 1
            self.loop.call_soon(self.protocol.connection_lost, None)

    async def initialize_real_peer():
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        peer.createDataChannel("owned-test")
        connection = peer.sctp.transport.transport._connection
        for _ in range(2):
            protocol = StunProtocol(connection)
            carrier = StalledCarrier(protocol, asyncio.get_running_loop())
            protocol.connection_made(carrier)
            connection._protocols.append(protocol)
            carriers.append(carrier)
        session._pc = peer
        holder["peer"] = peer
        holder["connection"] = connection

    asyncio.run_coroutine_threadsafe(initialize_real_peer(), session._loop).result(
        timeout=WATCHDOG
    )
    finished, errors = _call_in_thread(session.close, callers)
    try:
        assert finished.wait(timeout=WATCHDOG)
        assert errors == []
        assert [carrier.abort_calls for carrier in carriers] == [1, 1]
        assert holder["peer"].connectionState == "closed"
        assert holder["connection"]._closed
        assert holder["connection"]._protocols == []
        assert source.calls == 1
        assert session._loop.is_closed()
    finally:
        if session._loop.is_running():
            for carrier in carriers:
                session._loop.call_soon_threadsafe(carrier.abort)


@pytest.mark.parametrize("carrier_kind", ["udp", "tcp"])
def test_real_turn_wrapper_releases_protocol_through_its_owned_carrier(carrier_kind):
    from aioice.ice import Connection, StunProtocol
    from aioice.turn import TurnClientTcpProtocol, TurnClientUdpProtocol, TurnTransport

    from inference_sdk.webrtc._cleanup import _abort_peer_transports

    async def exercise():
        connection = Connection(ice_controlling=False)
        protocol = StunProtocol(connection)
        cls = TurnClientUdpProtocol if carrier_kind == "udp" else TurnClientTcpProtocol
        inner = cls(
            server=("127.0.0.1", 9),
            username="test",
            password="test",
            lifetime=600,
            channel_refresh_time=500,
        )
        inner.receiver = protocol

        class Carrier:
            def __init__(self):
                self.calls = 0

            def abort(self):
                self.calls += 1
                inner.connection_lost(None)

        carrier = Carrier()
        inner.connection_made(carrier)
        # aioice 0.9 (aiortc's supported floor) also takes the receiver here.
        wrapper = (
            TurnTransport(protocol, inner)
            if "protocol" in inspect.signature(TurnTransport).parameters
            else TurnTransport(inner)
        )
        protocol.connection_made(wrapper)
        connection._protocols.append(protocol)
        ice = SimpleNamespace(_connection=connection)
        peer = SimpleNamespace(
            sctp=SimpleNamespace(transport=SimpleNamespace(transport=ice))
        )
        _abort_peer_transports(peer)
        assert carrier.calls == 1
        closed = getattr(protocol, "_StunProtocol__closed")
        assert closed.done() and not closed.cancelled()

    asyncio.run(exercise())


@pytest.mark.parametrize("cleanup_timeout", [0.15])
def test_one_abort_failure_does_not_strand_other_owned_transports(
    owned_session, monkeypatch, caplog
):
    session, peer, source, _ = owned_session

    def fail_abort():
        peer.transports[0].abort_calls += 1
        raise OSError("controlled abort failure")

    monkeypatch.setattr(peer.transports[0], "abort", fail_abort)
    with pytest.raises(TimeoutError, match="peer connection cleanup timed out"):
        session.close()
    assert "controlled abort failure" in caplog.text
    assert [transport.abort_calls for transport in peer.transports] == [1, 1]
    assert source.calls == 1
    assert session._loop.is_closed()


def test_unrecognized_turn_layout_logs_and_preserves_unrelated_wrapper(caplog):
    from aioice.turn import TurnTransport

    from inference_sdk.webrtc._cleanup import _abort_peer_transports

    malformed = object.__new__(TurnTransport)
    sibling = _Transport()
    unrelated = _Transport()
    ice = SimpleNamespace(
        _connection=SimpleNamespace(
            _protocols=[
                SimpleNamespace(transport=malformed),
                SimpleNamespace(transport=sibling),
            ]
        )
    )
    peer = SimpleNamespace(
        sctp=SimpleNamespace(transport=SimpleNamespace(transport=ice))
    )
    _abort_peer_transports(peer)
    assert "Unsupported WebRTC TURN transport layout" in caplog.text
    assert sibling.abort_calls == 1
    assert unrelated.abort_calls == 0


def test_import_succeeds_without_optional_turn_internals(monkeypatch, caplog):
    from inference_sdk.webrtc import _cleanup

    original_import = builtins.__import__

    def import_without_private_turn(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "aioice.turn" and "TurnClientTcpProtocol" in fromlist:
            raise ImportError("missing TURN internals in this aioice version")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_private_turn)
    spec = importlib.util.spec_from_file_location("cleanup_probe", _cleanup.__file__)
    cleanup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cleanup)

    peer = _Peer()
    cleanup._abort_peer_transports(peer)
    assert "ICE transport abort is unavailable with this aioice version" in caplog.text
    assert [transport.abort_calls for transport in peer.transports] == [0, 0]


def test_abort_inspection_failure_still_allows_peer_to_finish(
    owned_session, monkeypatch, caplog
):
    session, peer, source, _ = owned_session

    def fail_inspection(peer_connection):
        assert peer_connection is peer
        for transport in peer.transports:
            transport.closed.set()
        raise AttributeError("simulated incompatible layout")

    monkeypatch.setattr(session_module, "_abort_peer_transports", fail_inspection)
    session.close()
    assert "simulated incompatible layout" in caplog.text
    assert peer.finished and source.calls == 1
    assert session._loop.is_closed()


def test_cancellation_error_does_not_replace_cleanup_timeout(caplog):
    from inference_sdk.webrtc._cleanup import _await_cleanup

    class CleanupFailure(BaseException):
        pass

    async def stalled():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise CleanupFailure("secondary cancellation error")

    with pytest.raises(TimeoutError, match="test phase cleanup timed out"):
        asyncio.run(
            _await_cleanup(
                stalled(), timeout=0.03, cancel_timeout=2.0, phase="test phase"
            )
        )
    assert "secondary cancellation error" in caplog.text


@pytest.mark.parametrize("stall", [False, True])
def test_async_generator_shutdown_logs_incomplete_finalization(
    owned_session, stall, caplog
):
    session, peer, _, _ = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    observed = {"started": False, "finished": False}

    async def generator():
        try:
            yield 1
        finally:
            observed["started"] = True
            if stall:
                await asyncio.Event().wait()
            observed["finished"] = True

    async def open_generator():
        session.retained_generator = generator()
        await session.retained_generator.__anext__()

    asyncio.run_coroutine_threadsafe(open_generator(), session._loop).result(WATCHDOG)
    session.close()
    session.close()
    assert ("async generators cleanup timed out" in caplog.text) is stall
    assert observed == {"started": True, "finished": not stall}
    assert session._loop.is_closed()
    assert not session._loop_thread.is_alive()


def test_secondary_cleanup_error_does_not_replace_first_failure(
    owned_session, monkeypatch, caplog
):
    session, peer, source, _ = owned_session
    primary = RuntimeError("original peer failure")

    async def fail_peer():
        raise primary

    async def fail_source():
        source.calls += 1
        raise TimeoutError("secondary source failure")

    monkeypatch.setattr(peer, "close", fail_peer)
    monkeypatch.setattr(source, "cleanup", fail_source)
    with pytest.raises(RuntimeError, match="original peer failure") as first:
        session.close()
    assert first.value is primary
    session.close()
    assert "secondary source failure" in caplog.text
    assert source.calls == 1
    assert session._loop.is_closed()


@pytest.mark.parametrize("resource", ["task", "async_generator"])
def test_finalizer_exception_is_logged_without_failing_close(
    owned_session, resource, caplog
):
    session, peer, _, _ = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    primary = RuntimeError("finalizer failed")

    async def generator():
        try:
            yield 1
        finally:
            raise primary

    async def worker():
        try:
            await asyncio.Event().wait()
        finally:
            raise primary

    async def create_resource():
        if resource == "task":
            session.retained_worker = asyncio.create_task(worker())
            await asyncio.sleep(0)
        else:
            session.retained_generator = generator()
            await session.retained_generator.__anext__()

    asyncio.run_coroutine_threadsafe(create_resource(), session._loop).result(WATCHDOG)
    session.close()
    session.close()
    assert any(
        record.exc_info and record.exc_info[1] is primary for record in caplog.records
    )
    assert session._loop.is_closed()
    assert not session._loop_thread.is_alive()


def test_slow_unowned_task_is_logged_without_failing_close(owned_session, caplog):
    session, peer, _, _ = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)

    async def create_resources():
        release_worker = asyncio.Event()

        async def worker():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release_worker.wait()

        task = asyncio.create_task(worker())

        async def generator():
            try:
                yield 1
            finally:
                release_worker.set()
                await task

        session.retained_generator = generator()
        await session.retained_generator.__anext__()
        await asyncio.sleep(0)
        return task

    task = asyncio.run_coroutine_threadsafe(create_resources(), session._loop).result(
        WATCHDOG
    )
    session.close()
    assert "WebRTC event-loop tasks did not cancel" in caplog.text
    assert task.done()
    assert session._loop.is_closed()


def test_asyncgen_error_capture_preserves_existing_loop_exception_handler(
    owned_session,
):
    session, peer, _, _ = owned_session
    for transport in peer.transports:
        session._loop.call_soon_threadsafe(transport.closed.set)
    contexts = []
    primary = RuntimeError("asyncgen finalizer failed")
    unrelated = ValueError("unrelated handler context")

    def existing_handler(loop, context):
        contexts.append(context)

    async def generator():
        try:
            yield 1
        finally:
            asyncio.get_running_loop().call_exception_handler({"exception": unrelated})
            raise primary

    async def open_generator():
        session._loop.set_exception_handler(existing_handler)
        session.retained_generator = generator()
        await session.retained_generator.__anext__()

    asyncio.run_coroutine_threadsafe(open_generator(), session._loop).result(WATCHDOG)
    session.close()
    assert [context["exception"] for context in contexts] == [unrelated, primary]
    assert session._loop.get_exception_handler() is existing_handler


@pytest.mark.parametrize("cleanup_timeout", [0.15])
def test_cancelled_real_startup_cannot_allocate_peer_after_close(
    owned_session, monkeypatch
):
    from aiortc import RTCConfiguration

    session, _, source, _ = owned_session
    session._pc = None
    entered = threading.Event()
    release = asyncio.Event()

    async def get_config():
        return RTCConfiguration(iceServers=[])

    async def delayed_probe(config):
        entered.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
        return config

    async def cleanup():
        source.calls += 1
        release.set()
        await asyncio.sleep(0)

    constructor = MagicMock(side_effect=AssertionError("Peer allocated after close"))
    monkeypatch.setattr("aiortc.RTCPeerConnection", constructor)
    monkeypatch.setattr(session, "_init", WebRTCSession._init.__get__(session))
    monkeypatch.setattr(session, "_get_turn_config", get_config)
    monkeypatch.setattr(session_module, "prefer_reachable_turn", delayed_probe)
    monkeypatch.setattr(source, "cleanup", cleanup)
    startup = asyncio.run_coroutine_threadsafe(session._run_startup(), session._loop)
    assert entered.wait(WATCHDOG)
    with pytest.raises(TimeoutError, match="startup cancellation"):
        session.close()
    assert startup.done()
    constructor.assert_not_called()
    assert session._pc is None
    assert source.calls == 1
    assert session._loop.is_closed()


def test_outer_wait_handles_pre_311_future_timeout_class(owned_session, monkeypatch):
    session, _, _, _ = owned_session

    class LegacyFutureTimeout(Exception):
        pass

    future = MagicMock()
    future.result.side_effect = LegacyFutureTimeout()
    future.done.return_value = False

    def stalled_submission(coro, loop):
        coro.close()
        return future

    monkeypatch.setattr(
        session_module, "FutureTimeoutError", LegacyFutureTimeout, raising=False
    )
    monkeypatch.setattr(
        session_module.asyncio, "run_coroutine_threadsafe", stalled_submission
    )
    with pytest.raises(TimeoutError, match="cleanup event loop did not respond"):
        session.close()
    future.cancel.assert_called_once_with()
    assert session._loop.is_closed()
    assert not session._loop_thread.is_alive()
