"""Server-side protocol v2 guarantees in modal/modal_app.py.

Covers the at-most-once execution machinery: the executed-request registry
that survives response-cache eviction, the bounded response cache, and the
session registry that answers the client's hello.
"""

import time

import msgpack
import pytest
from types import SimpleNamespace

from .conftest import build_ws_app as _ws_app


class TestTtlKeySet:
    def test_membership_add_and_refresh(self, modal_app) -> None:
        keys = modal_app._TtlKeySet(ttl_seconds=3600, max_entries=8)

        assert "a" not in keys
        keys.add("a")
        assert "a" in keys
        # refresh never adds, so an unknown key stays unknown
        assert keys.refresh("b") is False
        assert "b" not in keys
        assert keys.refresh("a") is True

    def test_empty_key_is_never_stored(self, modal_app) -> None:
        keys = modal_app._TtlKeySet(ttl_seconds=3600, max_entries=8)

        keys.add("")

        assert "" not in keys

    def test_expired_entries_drop_out(self, modal_app) -> None:
        keys = modal_app._TtlKeySet(ttl_seconds=-1, max_entries=8)

        keys.add("a")

        assert "a" not in keys

    def test_size_cap_evicts_oldest_first(self, modal_app) -> None:
        keys = modal_app._TtlKeySet(ttl_seconds=3600, max_entries=2)

        keys.add("a")
        keys.add("b")
        keys.add("c")

        assert "a" not in keys
        assert "b" in keys and "c" in keys

    def test_refresh_protects_an_entry_from_eviction(self, modal_app) -> None:
        keys = modal_app._TtlKeySet(ttl_seconds=3600, max_entries=2)
        keys.add("a")
        keys.add("b")

        keys.refresh("a")
        keys.add("c")

        assert "a" in keys
        assert "b" not in keys


class TestResponseCache:
    def test_round_trip_and_entry_cap(self, modal_app) -> None:
        cache = modal_app._WsResponseCache(
            max_entries=2, max_bytes=10**9, ttl_seconds=60
        )

        cache.put("1", b"a")
        cache.put("2", b"b")
        cache.put("3", b"c")

        assert cache.get("1") is None
        assert cache.get("2") == b"b"
        assert cache.get("3") == b"c"

    def test_byte_cap_evicts_oldest_first(self, modal_app) -> None:
        cache = modal_app._WsResponseCache(
            max_entries=16, max_bytes=100, ttl_seconds=60
        )
        cache.put("a", b"x" * 40)
        cache.put("b", b"y" * 40)

        # A hit must NOT promote: entries stay in age order so the TTL is a
        # real TTL and the early-exit expiry scan stays correct.
        cache.get("a")
        cache.put("c", b"z" * 40)

        assert cache.get("a") is None
        assert cache.get("b") is not None
        assert cache.get("c") is not None

    def test_hit_does_not_extend_the_ttl(self, modal_app, monkeypatch) -> None:
        # Driven by a fake clock rather than a real busy-wait: the previous
        # form spun on wall time for 0.2s, which burns CPU and can flake on a
        # loaded CI runner.
        now = [1000.0]
        monkeypatch.setattr(
            modal_app, "time", SimpleNamespace(monotonic=lambda: now[0])
        )
        cache = modal_app._WsResponseCache(
            max_entries=8, max_bytes=10**9, ttl_seconds=60.0
        )
        cache.put("a", b"payload")

        # Repeated hits inside the TTL must not slide the expiry forward.
        for _ in range(5):
            now[0] += 20.0
            if now[0] < 1060.0:
                assert cache.get("a") == b"payload"

        now[0] = 1061.0
        assert cache.get("a") is None

    def test_expired_entry_is_not_served(self, modal_app) -> None:
        cache = modal_app._WsResponseCache(
            max_entries=8, max_bytes=10**9, ttl_seconds=-1
        )

        cache.put("a", b"payload")

        assert cache.get("a") is None

    def test_oversized_payload_is_refused_without_draining_the_cache(
        self, modal_app
    ) -> None:
        # A response too large to coexist with anything else must not be
        # inserted at all: inserting it would evict every other entry and
        # then itself, wiping the dedup cache for every concurrent
        # connection on this container.
        cache = modal_app._WsResponseCache(max_entries=8, max_bytes=100, ttl_seconds=60)
        cache.put("keep", b"ok")

        cache.put("huge", b"x" * 500)

        assert cache.get("huge") is None
        assert cache.get("keep") == b"ok"
        assert cache._total_bytes == 2


class TestExecutionIsAtMostOnce:
    def test_resend_of_completed_request_is_answered_from_cache(
        self, modal_app, monkeypatch
    ) -> None:
        from fastapi.testclient import TestClient

        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {"n": len(calls)}}

        executor, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            first = msgpack.unpackb(ws.receive_bytes(), raw=False)
            ws.send_bytes(frame)
            second = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert len(calls) == 1, "resend must not run the user code again"
        assert first == second

    def test_resend_after_cache_eviction_fails_loudly_instead_of_rerunning(
        self, modal_app
    ) -> None:
        # The response cache is best effort; the executed-request registry
        # is what makes execution at-most-once. With the payload gone, a
        # resend must get an error, never a second execution.
        from fastapi.testclient import TestClient

        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {}}

        executor, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            msgpack.unpackb(ws.receive_bytes(), raw=False)
            # Simulate eviction of the payload while the request id is still
            # known to have executed.
            executor._ws_response_cache = modal_app._WsResponseCache()
            ws.send_bytes(frame)
            resent = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert len(calls) == 1
        assert resent["success"] is False
        assert resent["error_type"] == "ResponseNoLongerAvailable"
        assert resent["request_id"] == "req-1"

    def test_unserializable_result_returns_error_and_is_not_rerun(
        self, modal_app
    ) -> None:
        # A result the server cannot pack must not escape as an exception:
        # that would kill the connection with nothing cached and invite a
        # resend of a request whose side effects already happened.
        from fastapi.testclient import TestClient

        calls = []

        class _Unpackable:
            def __repr__(self):
                raise RuntimeError("cannot repr")

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {"bad": _Unpackable()}}

        executor, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            first = msgpack.unpackb(ws.receive_bytes(), raw=False)
            ws.send_bytes(frame)
            second = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert len(calls) == 1, "the failed request must not be re-executed"
        assert first["success"] is False
        assert first["request_id"] == "req-1"
        # The resend is answered from the cached error, identically.
        assert second == first

    def test_undecodable_inputs_are_reported_as_not_run_and_stay_retryable(
        self, modal_app, monkeypatch
    ) -> None:
        # Nothing executed, so the error must say so — and the request must
        # not be marked executed, or a legitimate retry would be refused.
        from fastapi.testclient import TestClient

        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {}}

        executor, app = _ws_app(modal_app, run_user_code)

        def boom(_inputs):
            raise ValueError("bad input payload")

        monkeypatch.setattr(
            (
                modal_app.Executor._get_user_cls()
                if hasattr(modal_app.Executor, "_get_user_cls")
                else modal_app.Executor
            ),
            "_deserialize_msgpack_inputs",
            staticmethod(boom),
        )
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert calls == []
        assert resp["success"] is False
        assert "was not run" in resp["error"]
        assert "req-1" not in executor._ws_executed

    def test_session_is_registered_only_after_a_successful_execution(
        self, modal_app
    ) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            return {"success": False, "error": "boom", "error_type": "ValueError"}

        executor, app = _ws_app(modal_app, run_user_code)
        hello = msgpack.packb(
            {"_kind": "hello", "proto": 2, "session_id": "s1"}, use_bin_type=True
        )

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(hello)
            first_hello = msgpack.unpackb(ws.receive_bytes(), raw=False)
            ws.send_bytes(
                msgpack.packb({"request_id": "r1", "inputs": {}}, use_bin_type=True)
            )
            msgpack.unpackb(ws.receive_bytes(), raw=False)
            ws.send_bytes(hello)
            second_hello = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert first_hello["session_known"] is False
        # A failed execution builds no runtime state, and asking twice must
        # not itself register the session.
        assert second_hello["session_known"] is False
        assert first_hello["container_id"] == executor._container_id


class TestSessionRegistry:
    def _executor(self, modal_app):
        cls = modal_app.Executor
        user_cls = cls._get_user_cls() if hasattr(cls, "_get_user_cls") else cls

        class _Standin:
            _WS_SESSION_TTL_SECONDS = user_cls._WS_SESSION_TTL_SECONDS
            _WS_SESSION_MAX_ENTRIES = user_cls._WS_SESSION_MAX_ENTRIES
            _ws_session_seen = user_cls._ws_session_seen
            _ws_register_session = user_cls._ws_register_session

        standin = _Standin()
        standin._ws_sessions = modal_app._TtlKeySet(
            ttl_seconds=_Standin._WS_SESSION_TTL_SECONDS,
            max_entries=_Standin._WS_SESSION_MAX_ENTRIES,
        )
        return standin

    def test_unknown_session_is_not_registered_by_asking(self, modal_app) -> None:
        # Asking must not create the entry: a hello that reports "unknown"
        # and then registers would let the very next reconnect pass the
        # check silently.
        executor = self._executor(modal_app)

        assert executor._ws_session_seen("s1") is False
        assert executor._ws_session_seen("s1") is False

    def test_registered_session_is_known(self, modal_app) -> None:
        executor = self._executor(modal_app)

        executor._ws_register_session("s1")

        assert executor._ws_session_seen("s1") is True
        assert executor._ws_session_seen("s2") is False

    def test_seen_refreshes_so_an_active_session_cannot_age_out(
        self, modal_app
    ) -> None:
        # The namespaces this answers for are never evicted, so a session
        # that keeps reconnecting must not expire out of the registry.
        executor = self._executor(modal_app)
        executor._ws_sessions = modal_app._TtlKeySet(ttl_seconds=3600, max_entries=2)
        executor._ws_register_session("s1")
        executor._ws_register_session("s2")

        executor._ws_session_seen("s1")
        executor._ws_register_session("s3")

        assert executor._ws_session_seen("s1") is True
        assert executor._ws_session_seen("s2") is False


class TestBaseExceptionFromUserCode:
    def test_system_exit_returns_an_error_frame_instead_of_killing_the_conn(
        self, modal_app
    ) -> None:
        # Untrusted user code can call sys.exit(). concurrent.futures
        # re-raises SystemExit in the coroutine, so `except Exception` missed
        # it: the exception escaped the shielded task, tore the connection
        # down with nothing cached, and poisoned the request id for the whole
        # executed-marker TTL.
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            raise SystemExit(2)

        executor, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)
            # The connection is still usable afterwards.
            ws.send_bytes(frame)
            resent = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert resp["error_type"] == "SystemExit"
        assert resp["server_error"] is True
        # The payload was cached, so the resend is answered, not re-run.
        assert resent == resp

    def test_a_request_that_never_ran_stays_resendable(self, modal_app) -> None:
        # If the worker thread never entered the user code, the executed
        # marker must be rolled back — otherwise every resend of that id
        # gets ResponseNoLongerAvailable for the whole TTL.
        registry = modal_app._TtlKeySet(ttl_seconds=60, max_entries=8)
        registry.add("req-1")
        assert "req-1" in registry

        registry.discard("req-1")

        assert "req-1" not in registry


class TestMalformedFrames:
    def test_non_map_execution_frame_is_reported_not_fatal(self, modal_app) -> None:
        # request.get(...) on a list used to raise AttributeError outside
        # every handler and kill the connection.
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            raise AssertionError("must not run")

        _, app = _ws_app(modal_app, run_user_code)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(msgpack.packb([1, 2, 3], use_bin_type=True))
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert resp["error_type"] == "InvalidRequest"

    @pytest.mark.parametrize("chunk_count", [0, -1, 10**9, "many"])
    def test_bogus_chunk_header_closes_with_a_server_error(
        self, modal_app, chunk_count
    ) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            raise AssertionError("must not run")

        _, app = _ws_app(modal_app, run_user_code)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(msgpack.packb({"_chunked": chunk_count}, use_bin_type=True))
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert "chunk count" in resp["error"]


class TestWireBoundaryTypes:
    def test_non_string_request_id_is_rejected_without_running_the_block(
        self, modal_app
    ) -> None:
        # _TtlKeySet.add() used to store any hashable while __contains__ gated
        # on isinstance(str), so an int request_id was recorded as executed but
        # never found again. Downgrading it to "no request id" is not a fix
        # either: the block would run with NO at-most-once record, so a resend
        # runs it a second time. It must be refused before execution.
        from fastapi.testclient import TestClient

        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {}}

        executor, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": 12345, "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert resp["error_type"] == "InvalidRequest"
        assert resp["server_error"] is True
        assert calls == [], "the block must not run without a dedup record"
        assert len(executor._ws_executed._seen) == 0
        assert executor._ws_inflight == {}

    def test_registries_agree_on_what_a_key_is(self, modal_app) -> None:
        registry = modal_app._TtlKeySet(ttl_seconds=60, max_entries=8)

        for bogus in (12345, None, "", (1, 2)):
            registry.add(bogus)
            assert bogus not in registry
            assert registry.refresh(bogus) is False
        assert len(registry._seen) == 0

    def test_unhashable_session_id_does_not_kill_the_connection(
        self, modal_app
    ) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            return {"success": True, "result": {}}

        _, app = _ws_app(modal_app, run_user_code)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb(
                    {"_kind": "hello", "session_id": {"a": 1}}, use_bin_type=True
                )
            )
            reply = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert reply["_kind"] == "hello"
        assert reply["session_known"] is False


class TestInflightDedup:
    def test_concurrent_resend_awaits_the_running_execution(self, modal_app) -> None:
        # The one genuinely new concurrency guarantee: a second connection
        # resending the same request_id WHILE the first execution is still
        # running must await the in-flight task, not start a second one.
        import asyncio
        import threading

        from fastapi.testclient import TestClient

        release = threading.Event()
        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            release.wait(timeout=5)
            return {"success": True, "result": {"n": len(calls)}}

        _, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)
        # One TestClient context => one portal => one event loop, matching a
        # real container where every connection shares the ASGI loop.
        client = TestClient(app)
        results = {}

        def second_connection():
            with client.websocket_connect("/ws") as ws2:
                # Wait until the first execution is actually running. Bounded:
                # an unbounded spin in a non-daemon thread turns a genuine
                # regression into a CI hang instead of a fast failure.
                deadline = time.monotonic() + 10.0
                while not calls:
                    if time.monotonic() > deadline:
                        raise AssertionError("first execution never started within 10s")
                    time.sleep(0.01)
                ws2.send_bytes(frame)
                release.set()
                results["second"] = msgpack.unpackb(ws2.receive_bytes(), raw=False)

        # `with` rather than a bare __enter__/__exit__ pair: an assertion
        # raising between them would leak the ASGI portal thread.
        with client:
            with client.websocket_connect("/ws") as ws1:
                ws1.send_bytes(frame)
                worker = threading.Thread(target=second_connection, daemon=True)
                worker.start()
                results["first"] = msgpack.unpackb(ws1.receive_bytes(), raw=False)
                worker.join(timeout=10)

        assert len(calls) == 1, "the resend must not start a second execution"
        assert results["first"] == results["second"]


class TestContainerIdentity:
    def test_two_containers_get_distinct_ids(self, modal_app, monkeypatch) -> None:
        # The client trusts container_id to decide whether a resend may be
        # answered from this container's dedup registry. Two containers
        # sharing an id (e.g. if identify() were ever marked snap=True and
        # ran pre-snapshot) would let a resend re-execute user code silently.
        monkeypatch.delenv("MODAL_TASK_ID", raising=False)
        cls = modal_app.Executor
        user_cls = cls._get_user_cls() if hasattr(cls, "_get_user_cls") else cls

        ids = set()
        for _ in range(2):
            executor = user_cls.__new__(user_cls)
            executor.workspace_id = "test-ws"
            user_cls.identify(executor)
            ids.add(executor._container_id)

        assert len(ids) == 2


_COUNTER_CODE = """
module_calls = 0

def run(self, **inputs):
    global module_calls
    module_calls += 1
    self.calls = getattr(self, "calls", 0) + 1
    globals["calls"] = globals.get("calls", 0) + 1
    return {
        "self": self.calls,
        "module": module_calls,
        "globals": globals["calls"],
        "context": self.get_workflow_context(),
        "init": self._init_results if hasattr(self, "_init_results") else None,
    }
"""

_INIT_CODE = """
init_calls = 0

def init():
    global init_calls
    init_calls += 1
    print("init output")
    return {"init_calls": init_calls}
"""


def _pack(message: dict) -> bytes:
    return msgpack.packb(message, use_bin_type=True)


def _exchange(ws, message: dict) -> dict:
    ws.send_bytes(_pack(message))
    return msgpack.unpackb(ws.receive_bytes(), raw=False)


def _run_request(request_id: str, code: str = _COUNTER_CODE, **overrides) -> dict:
    request = {
        "request_id": request_id,
        "code_str": code,
        "imports": [],
        "run_function_name": "run",
        "init_function_name": "init",
        "inputs": {},
        "run_id": "run-1",
        "block_id": "block-1",
    }
    request.update(overrides)

    return {key: value for key, value in request.items() if value is not _ABSENT}


_ABSENT = object()


@pytest.fixture()
def run_server(modal_app):
    """The real server, user code execution included."""
    from fastapi.testclient import TestClient

    executor, app = _ws_app(modal_app, modal_app.Executor._run_user_code_ws)
    with TestClient(app) as client:
        yield executor, client


class TestRunState:
    def test_hello_announces_run_support(self, run_server) -> None:
        _, client = run_server

        with client.websocket_connect("/ws") as ws:
            reply = _exchange(ws, {"_kind": "hello", "proto": 2, "session_id": "s"})

        assert reply["runs"] is True

    def test_self_module_and_globals_survive_calls_and_reconnects(
        self, run_server
    ) -> None:
        _, client = run_server
        results = []

        for connection in range(2):
            with client.websocket_connect("/ws") as ws:
                for call in range(2):
                    # Full code every time, as a client does after a reconnect:
                    # the namespace must be reused, not executed again.
                    reply = _exchange(ws, _run_request(f"r-{connection}-{call}"))
                    results.append(reply["result"])

        assert [r["self"] for r in results] == [1, 2, 3, 4]
        assert [r["module"] for r in results] == [1, 2, 3, 4]
        assert [r["globals"] for r in results] == [1, 2, 3, 4]

    def test_hash_only_request_finds_the_namespace_of_its_run(self, run_server) -> None:
        executor, client = run_server
        code_hash = executor._get_code_hash(_COUNTER_CODE, [])

        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1"))
            same_run = _exchange(
                ws, _run_request("r-2", code_str=_ABSENT, code_hash=code_hash)
            )
            other_run = _exchange(
                ws,
                _run_request(
                    "r-3", code_str=_ABSENT, code_hash=code_hash, run_id="run-2"
                ),
            )
            no_run = _exchange(
                ws,
                _run_request(
                    "r-4",
                    code_str=_ABSENT,
                    code_hash=code_hash,
                    run_id=_ABSENT,
                    block_id=_ABSENT,
                ),
            )

        assert same_run["result"]["self"] == 2
        assert other_run["error_type"] == "UnknownCodeHash"
        assert no_run["error_type"] == "UnknownCodeHash"

    def test_each_block_has_its_own_self_and_shares_the_run_globals(
        self, run_server
    ) -> None:
        _, client = run_server

        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1", block_id="block-1"))
            second = _exchange(ws, _run_request("r-2", block_id="block-2"))["result"]

        assert second["self"] == 1
        assert second["globals"] == 2

    def test_open_runs_do_not_see_each_other(self, run_server) -> None:
        _, client = run_server

        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1", run_id="run-1"))
            other = _exchange(ws, _run_request("r-2", run_id="run-2"))["result"]

        assert (other["self"], other["module"], other["globals"]) == (1, 1, 1)

    def test_request_without_a_run_keeps_the_container_wide_state(
        self, run_server
    ) -> None:
        executor, client = run_server

        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1"))
            results = [
                _exchange(
                    ws, _run_request(f"plain-{i}", run_id=_ABSENT, block_id=_ABSENT)
                )["result"]
                for i in range(2)
            ]

        assert [r["self"] for r in results] == [1, 1]
        assert [r["globals"] for r in results] == [1, 2]
        assert [r["init"] for r in results] == [None, None]
        assert executor._shared_globals == {"calls": 2}

    def test_end_run_drops_only_that_run(self, run_server) -> None:
        executor, client = run_server

        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1", run_id="run-1"))
            _exchange(ws, _run_request("r-2", run_id="run-2"))
            ack = _exchange(ws, {"_kind": "end_run", "run_id": "run-1"})
            unknown = _exchange(ws, {"_kind": "end_run", "run_id": "run-1"})
            malformed = _exchange(ws, {"_kind": "end_run", "run_id": {"a": 1}})
            assert set(executor._runs) == {"run-2"}
            kept = _exchange(ws, _run_request("r-3", run_id="run-2"))["result"]

        assert ack == unknown == malformed == {"_kind": "end_run_ack"}
        assert kept["self"] == 2

    @pytest.mark.parametrize("was_opened", [True, False])
    def test_late_request_does_not_reopen_an_ended_run(
        self, run_server, was_opened: bool
    ) -> None:
        executor, client = run_server

        with client.websocket_connect("/ws") as ws:
            if was_opened:
                _exchange(ws, _run_request("r-1"))
            _exchange(ws, {"_kind": "end_run", "run_id": "run-1"})
            refused = [_exchange(ws, _run_request("r-2")) for _ in range(2)]
            other_run = _exchange(ws, _run_request("r-3", run_id="run-2"))

        for reply in refused:
            assert reply["success"] is False
            assert reply["error_type"] == "InvalidRequest"
            assert reply["server_error"] is True
            assert reply["request_id"] == "r-2"
            assert "already ended" in reply["error"]
        assert set(executor._runs) == {"run-2"}
        assert other_run["result"]["self"] == 1

    def test_sys_exit_in_the_run_function_fails_the_call_and_keeps_the_run(
        self, run_server
    ) -> None:
        _, client = run_server
        code = (
            "import sys\n"
            "def run(self, leave):\n"
            "    self.calls = getattr(self, 'calls', 0) + 1\n"
            "    if leave:\n"
            "        sys.exit(3)\n"
            "    return {'calls': self.calls}\n"
        )

        with client.websocket_connect("/ws") as ws:
            first, left, last = [
                _exchange(
                    ws, _run_request(f"r-{i}", code=code, inputs={"leave": leave})
                )
                for i, leave in enumerate([False, True, False])
            ]

        assert first["result"] == {"calls": 1}
        assert left["success"] is False
        assert left["error_type"] == "SystemExit"
        assert last["result"] == {"calls": 3}

    def test_workflow_context_is_the_one_of_the_current_call(self, run_server) -> None:
        _, client = run_server
        contexts = [{"workflow_execution_id": "frame-1"}, {}, {"step_name": "other"}]

        with client.websocket_connect("/ws") as ws:
            seen = [
                _exchange(ws, _run_request(f"r-{i}", workflow_context=context))[
                    "result"
                ]["context"]
                for i, context in enumerate(contexts)
            ]

        assert seen == contexts

    def test_state_is_real_attributes(self, run_server) -> None:
        _, client = run_server
        code = (
            "def run(self):\n"
            "    self.tracker = getattr(self, 'tracker', 0) + 1\n"
            "    return {'names': sorted(vars(self)), 'value': self.tracker}\n"
        )

        with client.websocket_connect("/ws") as ws:
            result = _exchange(ws, _run_request("r-1", code=code))["result"]

        assert result == {"names": ["_init_results", "tracker"], "value": 1}

    @pytest.mark.parametrize(
        "ids",
        [
            {"run_id": _ABSENT},
            {"block_id": _ABSENT},
            {"run_id": None, "block_id": None},
            {"run_id": 1},
            {"run_id": {"a": 1}},
            {"block_id": ["b"]},
            {"run_id": ""},
            {"block_id": "b" * 129},
            {"init_function_name": ["init"]},
        ],
    )
    def test_bad_ids_are_rejected_without_running_and_stay_resendable(
        self, run_server, ids: dict
    ) -> None:
        executor, client = run_server

        with client.websocket_connect("/ws") as ws:
            rejected = _exchange(ws, _run_request("r-1", **ids))
            assert executor._runs == {}
            assert executor._shared_globals == {}
            retried = _exchange(ws, _run_request("r-1"))

        assert rejected["success"] is False
        assert rejected["error_type"] == "InvalidRequest"
        assert rejected["server_error"] is True
        assert rejected["request_id"] == "r-1"
        assert retried["result"]["self"] == 1


class TestRunInit:
    def test_init_runs_once_per_block_and_its_result_is_kept(self, run_server) -> None:
        _, client = run_server
        code = _COUNTER_CODE + "\n\n" + _INIT_CODE

        with client.websocket_connect("/ws") as ws:
            replies = [_exchange(ws, _run_request(f"r-{i}", code=code)) for i in (1, 2)]
            other_block = _exchange(
                ws, _run_request("r-3", code=code, block_id="block-2")
            )

        assert [r["result"]["init"] for r in replies] == [{"init_calls": 1}] * 2
        assert other_block["result"]["init"] == {"init_calls": 2}

    def test_block_without_init_gets_an_empty_result(self, run_server) -> None:
        _, client = run_server

        with client.websocket_connect("/ws") as ws:
            reply = _exchange(ws, _run_request("r-1"))

        assert reply["result"]["init"] == {}

    def test_init_output_is_reported_with_the_first_call_only(self, run_server) -> None:
        _, client = run_server
        code = "def run(self):\n    print('run output')\n    return {}\n" + _INIT_CODE

        with client.websocket_connect("/ws") as ws:
            first = _exchange(ws, _run_request("r-1", code=code))
            second = _exchange(ws, _run_request("r-2", code=code))

        assert first["stdout"] == "init output\nrun output\n"
        assert second["stdout"] == "run output\n"

    def test_init_time_is_not_part_of_the_execution_time(self, run_server) -> None:
        _, client = run_server
        code = (
            "def run(self):\n    return {}\n\n"
            "def init():\n    time.sleep(0.5)\n    return {}\n"
        )

        with client.websocket_connect("/ws") as ws:
            reply = _exchange(ws, _run_request("r-1", code=code))

        assert reply["success"] is True
        assert reply["execution_time_seconds"] < 0.4

    @pytest.mark.parametrize(
        "statement,error_type",
        [("raise ValueError('bad init')", "ValueError"), ("sys.exit(3)", "SystemExit")],
    )
    def test_failed_init_is_not_repeated(
        self, run_server, statement: str, error_type: str
    ) -> None:
        executor, client = run_server
        code = (
            "import sys\n"
            "def run(self):\n"
            "    globals['ran'] = True\n"
            "def init():\n"
            "    globals['inits'] = globals.get('inits', 0) + 1\n"
            f"    {statement}\n"
        )

        with client.websocket_connect("/ws") as ws:
            replies = [_exchange(ws, _run_request(f"r-{i}", code=code)) for i in (1, 2)]

        for reply in replies:
            assert reply["success"] is False
            assert reply["error_type"] == error_type
            assert reply["line_number"] == 6
            assert reply["function_name"] == "init"
            assert "server_error" not in reply
        assert executor._runs["run-1"].shared_globals == {"inits": 1}


class TestAbandonedRunWatchdog:
    def _clock(self, modal_app, monkeypatch) -> list:
        now = [1000.0]
        monkeypatch.setattr(
            modal_app,
            "time",
            SimpleNamespace(
                monotonic=lambda: now[0], perf_counter=time.perf_counter, sleep=None
            ),
        )

        return now

    def test_fires_only_with_an_open_run_and_no_client_for_the_whole_limit(
        self, modal_app, monkeypatch
    ) -> None:
        now = self._clock(modal_app, monkeypatch)
        executor, _ = _ws_app(modal_app, modal_app.Executor._run_user_code_ws)
        limit = modal_app.WEBEXEC_RUN_ABANDONED_SECONDS
        executor._ws_connection_opened()
        now[0] += 10 * limit
        executor._runs["run-1"] = modal_app._RunState()

        # A client is connected, however long its block runs.
        assert executor._has_abandoned_run() is False

        executor._ws_connection_closed()
        now[0] += limit - 1
        assert executor._has_abandoned_run() is False

        now[0] += 1
        assert executor._has_abandoned_run() is True

        executor._ws_connection_opened()
        assert executor._has_abandoned_run() is False

        executor._ws_connection_closed()
        executor._runs.clear()
        now[0] += 10 * limit
        assert executor._has_abandoned_run() is False

    def test_one_of_two_clients_leaving_does_not_count_as_abandoned(
        self, modal_app, monkeypatch
    ) -> None:
        now = self._clock(modal_app, monkeypatch)
        executor, _ = _ws_app(modal_app, modal_app.Executor._run_user_code_ws)
        executor._runs["run-1"] = modal_app._RunState()
        executor._ws_connection_opened()
        executor._ws_connection_opened()
        executor._ws_connection_closed()
        now[0] += 10 * modal_app.WEBEXEC_RUN_ABANDONED_SECONDS

        assert executor._has_abandoned_run() is False

    def test_every_way_out_of_a_connection_is_counted(
        self, run_server, modal_app
    ) -> None:
        from starlette.websockets import WebSocketDisconnect

        executor, client = run_server

        # The client leaves.
        with client.websocket_connect("/ws") as ws:
            _exchange(ws, _run_request("r-1"))
            assert executor._ws_open_connections == 1
        assert executor._ws_open_connections == 0

        # The handler fails.
        with client.websocket_connect("/ws") as ws:
            assert _exchange(ws, {"_chunked": 0})["success"] is False
            with pytest.raises(WebSocketDisconnect):
                ws.receive_bytes()
        assert executor._ws_open_connections == 0

        # The server closes.
        modal_app.WEBEXEC_WS_MAX_CONNECTION_SECONDS = 0
        with client.websocket_connect("/ws") as ws:
            with pytest.raises(WebSocketDisconnect):
                ws.receive_bytes()
        assert executor._ws_open_connections == 0

    def test_thread_starts_with_the_first_run_and_exits_the_process(
        self, modal_app, monkeypatch
    ) -> None:
        import threading

        from fastapi.testclient import TestClient

        exits = []
        exited = threading.Event()

        def fake_exit(code: int) -> None:
            exits.append(code)
            exited.set()
            raise SystemExit(code)

        monkeypatch.setattr(modal_app.os, "_exit", fake_exit)
        monkeypatch.setattr(modal_app, "WEBEXEC_RUN_ABANDONED_SECONDS", 0.2)
        monkeypatch.setattr(modal_app, "_RUN_WATCHDOG_INTERVAL_SECONDS", 0.02)
        executor, app = _ws_app(modal_app, modal_app.Executor._run_user_code_ws)

        with TestClient(app) as client:
            with client.websocket_connect("/ws") as ws:
                _exchange(ws, _run_request("r-0", run_id=_ABSENT, block_id=_ABSENT))
                assert executor._run_watchdog is None

                _exchange(ws, _run_request("r-1"))
                watchdog = executor._run_watchdog
                assert watchdog.daemon
                _exchange(ws, _run_request("r-2", run_id="run-2"))
                assert executor._run_watchdog is watchdog
                # Connected for longer than the limit: still alive.
                assert not exited.wait(0.5)

            assert exited.wait(5)

        assert exits == [1]
