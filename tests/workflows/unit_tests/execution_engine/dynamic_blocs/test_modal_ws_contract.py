"""Client <-> server wire contract for the webexec websocket protocol.

The client ships inside the ``inference`` package and the server is deployed
separately with ``modal deploy``, so the two halves ride independent release
trains — exactly the situation where a silently drifted constant or wire key
bites. Every value that crosses the boundary is pinned here against BOTH
implementations, loaded as real modules.

The repo already established this pattern in
``test_modal_code_hash.py::test_client_and_server_code_hashes_stay_in_sync``.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgpack
import pytest

from roboflow_workflows.execution_engine.v1.dynamic_blocks import (
    modal_executor as client,
)

from .conftest import build_ws_app as _ws_app


class TestSharedConstants:
    def test_max_frame_bytes_match(self, modal_app) -> None:
        # Both sides chunk independently; a mismatch means one side splits at
        # a size the other never expects.
        assert client._WS_MAX_FRAME_BYTES == modal_app.WEBEXEC_WS_MAX_FRAME_BYTES

    def test_max_chunk_count_matches(self, modal_app) -> None:
        assert client._WS_MAX_CHUNKS == modal_app.WEBEXEC_WS_MAX_CHUNKS

    def test_connection_cap_stays_under_the_modal_input_timeout(
        self, modal_app
    ) -> None:
        # A websocket connection is one Modal input. If the cap is not below
        # the input timeout, Modal kills the connection instead of the server
        # closing it cleanly: no close frame, and in-flight executions are
        # cancelled mid-run.
        assert (
            modal_app.WEBEXEC_WS_MAX_CONNECTION_SECONDS
            < modal_app._executor_decorator_kwargs["timeout"]
        )

    def test_connection_cap_is_advertised_to_containers(self, modal_app) -> None:
        assert modal_app._executor_decorator_kwargs["env"][
            "WEBEXEC_WS_MAX_CONNECTION_SECONDS"
        ] == str(modal_app.WEBEXEC_WS_MAX_CONNECTION_SECONDS)


class TestHandshakeContract:
    def test_client_handshake_against_the_real_server_reply(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        _, app = _ws_app(
            modal_app, lambda self, *a, **kw: {"success": True, "result": {}}
        )

        executor = client.WebSocketModalExecutor(workspace_id="test-ws")

        with TestClient(app).websocket_connect("/ws") as ws:
            # Drive the REAL client handshake over the REAL server route.
            executor._ws = _BridgeWS(ws)
            executor._handshake()

        assert executor._server.proto == 2
        # The one constant that cannot drift: learned, not duplicated.
        assert executor._server.idle_timeout == float(
            modal_app.WEBEXEC_WS_IDLE_TIMEOUT_SECONDS
        )
        assert executor._server.container_id is not None

    def test_reconnect_to_the_same_container_reports_session_known(
        self, modal_app
    ) -> None:
        from fastapi.testclient import TestClient

        _, app = _ws_app(
            modal_app, lambda self, *a, **kw: {"success": True, "result": {}}
        )
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        test_client = TestClient(app)

        with test_client.websocket_connect("/ws") as ws:
            executor._ws = _BridgeWS(ws)
            executor._handshake()
            first_container = executor._server.container_id
            ws.send_bytes(
                msgpack.packb(
                    {"request_id": "r1", "inputs": {}, "code_hash": "h"},
                    use_bin_type=True,
                )
            )
            assert msgpack.unpackb(ws.receive_bytes(), raw=False)["success"] is True

        executor._had_success = True
        with test_client.websocket_connect("/ws") as ws:
            executor._ws = _BridgeWS(ws)
            # Same container object -> the session is known, no loud failure.
            executor._handshake()

        assert executor._server.container_id == first_container


class TestRequestFrameContract:
    def test_every_key_the_client_sends_is_a_key_the_server_reads(
        self, modal_app
    ) -> None:
        from fastapi.testclient import TestClient

        seen = {}

        def run_user_code(
            self,
            code_str,
            imports,
            run_function_name,
            inputs,
            client_code_hash,
            workflow_context,
        ):
            seen.update(
                code_str=code_str,
                imports=imports,
                run_function_name=run_function_name,
                inputs=inputs,
                code_hash=client_code_hash,
                workflow_context=workflow_context,
            )
            return {"success": True, "result": {}}

        _, app = _ws_app(modal_app, run_user_code)

        frame = client.WebSocketModalExecutor._build_ws_frame(
            python_code=SimpleNamespace(
                run_function_code="def run(x):\n    return x\n",
                run_function_name="run",
                imports=["import os"],
            ),
            packed_inputs={"x": 1},
            code_hash="hash-1",
            send_full_code=True,
            msgpack=msgpack,
            workflow_context={"workflow_id": "wf-1"},
            request_id="req-1",
        )

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is True
        assert resp["request_id"] == "req-1"
        assert seen == {
            "code_str": "def run(x):\n    return x\n",
            "imports": ["import os"],
            "run_function_name": "run",
            "inputs": {"x": 1},
            "code_hash": "hash-1",
            "workflow_context": {"workflow_id": "wf-1"},
        }


class TestChunkingContract:
    def test_server_reassembles_a_client_split_frame(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        seen = {}

        def run_user_code(self, code_str, imports, name, inputs, code_hash, ctx):
            seen["inputs"] = inputs
            return {"success": True, "result": {}}

        _, app = _ws_app(modal_app, run_user_code)
        big = b"x" * (client._WS_MAX_FRAME_BYTES * 2 + 17)
        frame = msgpack.packb(
            {"request_id": "req-1", "inputs": {"blob": big}}, use_bin_type=True
        )
        frames = client._split_ws_frames(frame, msgpack)
        assert len(frames) == 4  # control frame + 3 chunks

        with TestClient(app).websocket_connect("/ws") as ws:
            for part in frames:
                ws.send_bytes(part)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is True
        assert seen["inputs"] == {"blob": big}

    def test_client_reassembles_a_server_split_payload(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        big = b"y" * (modal_app.WEBEXEC_WS_MAX_FRAME_BYTES * 2 + 5)

        def run_user_code(self, *args, **kwargs):
            return {"success": True, "result": {"blob": big}}

        _, app = _ws_app(modal_app, run_user_code)
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)
            )
            executor._ws = _BridgeWS(ws)
            payload = executor._recv_reassembled(msgpack)

        assert msgpack.unpackb(payload, raw=False)["result"]["blob"] == big

    def test_a_cached_response_is_re_chunked_on_resend(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        big = b"z" * (modal_app.WEBEXEC_WS_MAX_FRAME_BYTES * 2 + 5)
        calls = []

        def run_user_code(self, *args, **kwargs):
            calls.append(1)
            return {"success": True, "result": {"blob": big}}

        _, app = _ws_app(modal_app, run_user_code)
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            executor._ws = _BridgeWS(ws)
            ws.send_bytes(frame)
            first = executor._recv_reassembled(msgpack)
            ws.send_bytes(frame)
            second = executor._recv_reassembled(msgpack)

        assert len(calls) == 1
        assert first == second


class TestErrorTypeContract:
    def test_unknown_code_hash_string_matches(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, code_str, imports, name, inputs, code_hash, ctx):
            # Mirrors the real hash-only path: no code_str and no cached
            # namespace for this hash.
            return {
                "success": False,
                "error": "unknown hash",
                "error_type": "UnknownCodeHash",
            }

        _, app = _ws_app(modal_app, run_user_code)
        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb(
                    {"request_id": "req-1", "inputs": {}, "code_hash": "h"},
                    use_bin_type=True,
                )
            )
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        # The literal the client keys its resend-with-full-code retry on.
        # (This stubs _run_user_code_ws, so it pins the wire literal only;
        # the real server's stamping is covered by
        # test_unknown_code_hash_is_stamped_as_server_originated below.)
        assert resp["error_type"] == "UnknownCodeHash"

    def test_unknown_code_hash_actually_drives_the_full_code_resend(self) -> None:
        # Grepping the client source for the literal proves nothing: a broken
        # retry condition, or one that resends with a stale hash, passes that
        # check. Drive the real path instead — first attempt hash-only, and
        # assert the retry carries the full code and succeeds.
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        executor._server = client._ServerInfo(
            proto=2, idle_timeout=10.0, container_id="container-1"
        )
        code_hash = client._compute_code_hash("def run(): return 1", [])
        executor._hashes_sent_on_ws = {code_hash}
        sent: list = []

        def fake_send_recv(frame_bytes, workspace, request_id=None):
            sent.append(msgpack.unpackb(frame_bytes, raw=False))
            if len(sent) == 1:
                return msgpack.packb(
                    {
                        "success": False,
                        "error": "unknown hash",
                        "error_type": "UnknownCodeHash",
                        "server_error": True,
                        "request_id": request_id,
                    },
                    use_bin_type=True,
                )
            return msgpack.packb(
                {"success": True, "result": {}, "request_id": request_id},
                use_bin_type=True,
            )

        executor._send_recv_with_retry = fake_send_recv
        code = SimpleNamespace(
            run_function_code="def run(): return 1",
            run_function_name="run",
            imports=[],
        )

        executor._execute_ws("MyBlock", code, {}, "test-ws", msgpack, {})

        assert len(sent) == 2
        assert "code_str" not in sent[0], "first attempt should be hash-only"
        assert sent[1]["code_str"] == "def run(): return 1"
        # A distinct logical request, or the server's dedup cache would just
        # replay the failure it already cached for the first id.
        assert sent[0]["request_id"] != sent[1]["request_id"]

    def test_response_no_longer_available_is_recognised_by_the_client(
        self, modal_app
    ) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            return {"success": True, "result": {}}

        executor_obj, app = _ws_app(modal_app, run_user_code)
        frame = msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(frame)
            msgpack.unpackb(ws.receive_bytes(), raw=False)
            executor_obj._ws_response_cache = modal_app._WsResponseCache()
            ws.send_bytes(frame)
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        # The client must classify this as a TRANSPORT failure, not as the
        # user's block raising.
        from roboflow_workflows.errors import (
            DynamicBlockCodeError,
            DynamicBlockError,
        )

        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        with pytest.raises(DynamicBlockError) as excinfo:
            executor._raise_server_error_if_infrastructure(resp, "MyBlock")
        assert not isinstance(excinfo.value, DynamicBlockCodeError)

    def test_server_stamps_infrastructure_errors(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        def run_user_code(self, *args, **kwargs):
            raise AssertionError("must not run")

        _, app = _ws_app(modal_app, run_user_code)
        with TestClient(app).websocket_connect("/ws") as ws:
            # Undecodable inputs: the block is never run.
            ws.send_bytes(
                msgpack.packb(
                    {"request_id": "req-1", "inputs": {"i": {"type": "nope"}}},
                    use_bin_type=True,
                )
            )
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert resp.get("server_error") is True

    def test_unknown_code_hash_is_stamped_as_server_originated(self, modal_app) -> None:
        # Drives the REAL _run_user_code_ws hash-only path with nothing
        # cached, so it pins the stamping the client now relies on instead of
        # matching a forgeable error_type name.
        from fastapi.testclient import TestClient

        # Deliberately NOT stubbed: this is the one path where the real
        # implementation is what we are pinning.
        real_run_user_code = modal_app.Executor._run_user_code_ws
        _, app = _ws_app(modal_app, real_run_user_code)
        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb(
                    {
                        "request_id": "req-1",
                        "inputs": {},
                        "code_hash": "never-compiled-here",
                        "run_function_name": "run",
                    },
                    use_bin_type=True,
                )
            )
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is False
        assert resp["error_type"] == "UnknownCodeHash"
        assert resp["server_error"] is True

    def test_chunk_count_at_the_limit_round_trips(self, monkeypatch) -> None:
        # Only invalid counts were covered, so an off-by-one in either side's
        # ``1 <= n <= MAX`` guard passed every test. Pin the valid upper
        # boundary from both directions.
        #
        # The limits are monkeypatched down rather than allocating
        # MAX_FRAME_BYTES * MAX_CHUNKS (1 GiB) of real payload: the guard
        # under test is the COUNT comparison, and a unit test should not
        # allocate a gigabyte to exercise it.
        monkeypatch.setattr(client, "_WS_MAX_FRAME_BYTES", 8)
        monkeypatch.setattr(client, "_WS_MAX_CHUNKS", 4)
        payload = b"z" * (8 * 4)

        frames = client._split_ws_frames(payload, msgpack)

        assert msgpack.unpackb(frames[0], raw=False) == {"_chunked": 4}
        assert b"".join(frames[1:]) == payload

        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        executor._ws = SimpleNamespace(
            recv=iter(frames).__next__,
            gettimeout=lambda: None,
            settimeout=lambda _v: None,
        )
        assert executor._recv_reassembled(msgpack) == payload

    def test_one_chunk_over_the_limit_is_refused_before_the_wire(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(client, "_WS_MAX_FRAME_BYTES", 8)
        monkeypatch.setattr(client, "_WS_MAX_CHUNKS", 4)
        payload = b"z" * (8 * 4 + 1)

        from roboflow_workflows.errors import DynamicBlockError

        with pytest.raises(DynamicBlockError, match="too large"):
            client._split_ws_frames(payload, msgpack)

    def test_oversized_reassembled_response_is_refused(self, monkeypatch) -> None:
        # The chunk COUNT ceiling alone still admits 1 GiB, reassembled inside
        # the shared inference server process once per concurrent executor.
        # An oversized result must fail its own request, not the process.
        monkeypatch.setattr(client, "_WS_MAX_RESPONSE_BYTES", 16)
        frames = [msgpack.packb({"_chunked": 3}, use_bin_type=True)] + [
            b"z" * 8,
            b"z" * 8,
            b"z" * 8,
        ]
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")
        executor._ws = SimpleNamespace(
            recv=iter(frames).__next__,
            gettimeout=lambda: None,
            settimeout=lambda _v: None,
        )

        with pytest.raises(ConnectionError, match="exceeds"):
            executor._recv_reassembled(msgpack)


class _BridgeWS:
    """Adapts a starlette TestClient websocket to websocket-client's surface."""

    def __init__(self, ws: Any):
        self._ws = ws

    def send_binary(self, frame: bytes) -> None:
        self._ws.send_bytes(frame)

    def recv(self) -> Any:
        message = self._ws.receive()
        if "bytes" in message and message["bytes"] is not None:
            return message["bytes"]
        return message.get("text", "")

    def settimeout(self, value: float) -> None:
        pass

    def close(self) -> None:
        pass

    def ping(self) -> None:
        pass


class TestGracefulCloseContract:
    """The `closing` frame is the client's PROOF that a frame was never read.

    The client resets its delivery state on it and retries on ANY container,
    so if the real server could ever emit `closing` after having read a frame,
    that would be duplicate execution of user code. These drive the real
    server's own close triggers rather than a hand-written frame.
    """

    def test_server_announces_closing_on_the_idle_timeout(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        # Idle deadline short enough to fire without slowing the suite.
        modal_app.WEBEXEC_WS_IDLE_TIMEOUT_SECONDS = 1
        _, app = _ws_app(
            modal_app, lambda self, *a, **kw: {"success": True, "result": {}}
        )

        with TestClient(app).websocket_connect("/ws") as ws:
            # Say hello so the connection is v2 — a v1 client must never be
            # sent this frame.
            ws.send_bytes(
                msgpack.packb(
                    {"_kind": "hello", "proto": 2, "session_id": "s-1"},
                    use_bin_type=True,
                )
            )
            assert msgpack.unpackb(ws.receive_bytes(), raw=False)["_kind"] == "hello"
            # Then go silent and let the server's idle deadline fire.
            frame = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert frame == {"_kind": "closing"}

    def test_server_announces_closing_on_the_connection_cap(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        # Cap already elapsed => the very first loop iteration closes.
        modal_app.WEBEXEC_WS_MAX_CONNECTION_SECONDS = 0
        _, app = _ws_app(
            modal_app, lambda self, *a, **kw: {"success": True, "result": {}}
        )

        with TestClient(app).websocket_connect("/ws") as ws:
            # No hello: a v1 client must NOT receive a `closing` frame, since
            # it would feed the unrecognised map straight to msgpack as a
            # response. The server should just close.
            with pytest.raises(Exception):
                ws.receive_bytes()

    def test_v1_shaped_frame_still_executes(self, modal_app) -> None:
        # "Backward compatible against v1 clients" is a wire claim: a frame
        # with no _kind, no request_id and no session is what a v1 client
        # actually sends. Every other test here sends a request_id.
        from fastapi.testclient import TestClient

        seen = {}

        def run_user_code(self, code_str, imports, name, inputs, code_hash, ctx):
            seen["inputs"] = inputs
            return {"success": True, "result": {"ok": 1}}

        _, app = _ws_app(modal_app, run_user_code)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb(
                    {
                        "code_str": "def run():\n    return 1\n",
                        "imports": [],
                        "run_function_name": "run",
                        "inputs": {"x": 1},
                    },
                    use_bin_type=True,
                )
            )
            resp = msgpack.unpackb(ws.receive_bytes(), raw=False)

        assert resp["success"] is True
        assert "request_id" not in resp, "must not invent an id the client never sent"
        assert seen["inputs"] == {"x": 1}


class TestRunContract:
    def test_server_stub_gets_no_run_arguments_without_a_run(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        received = []

        def run_user_code(self, *args, **kwargs):
            received.append((len(args), kwargs))
            return {"success": True, "result": {}}

        _, app = _ws_app(modal_app, run_user_code)

        with TestClient(app).websocket_connect("/ws") as ws:
            ws.send_bytes(
                msgpack.packb({"request_id": "req-1", "inputs": {}}, use_bin_type=True)
            )
            ws.receive_bytes()

        assert received == [(6, {})]

    def test_client_learns_run_support_from_the_real_hello(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        _, app = _ws_app(modal_app, lambda self, *a, **kw: {})
        executor = client.WebSocketModalExecutor(workspace_id="test-ws")

        with TestClient(app).websocket_connect("/ws") as ws:
            executor._ws = _BridgeWS(ws)
            executor._handshake()

        assert executor._server.runs is True

    def test_server_idle_timeout_keeps_a_killed_sandbox_noticed_in_time(
        self, modal_app
    ) -> None:
        # The client's heartbeat interval derives from it, and the time limit
        # checked in the package's test_sandbox.py assumes 10 seconds.
        assert modal_app.WEBEXEC_WS_IDLE_TIMEOUT_SECONDS <= 10

    def test_server_reads_the_run_fields_the_client_sends(self, modal_app) -> None:
        from fastapi.testclient import TestClient

        _, app = _ws_app(modal_app, modal_app.Executor._run_user_code_ws)
        frames = [
            client.WebSocketModalExecutor._build_ws_frame(
                python_code=SimpleNamespace(
                    run_function_code=(
                        "def run(self):\n"
                        "    self.n = getattr(self, 'n', self._init_results) + 1\n"
                        "    return {'n': self.n}\n\n"
                        "def start():\n"
                        "    return 10\n"
                    ),
                    run_function_name="run",
                    imports=[],
                ),
                packed_inputs={},
                code_hash="",
                send_full_code=True,
                msgpack=msgpack,
                workflow_context={},
                request_id=f"req-{call}",
                extra_fields={
                    "run_id": "run-1",
                    "block_id": "block-1",
                    "init_function_name": "start",
                },
            )
            for call in range(2)
        ]

        results = []
        with TestClient(app).websocket_connect("/ws") as ws:
            for frame in frames:
                ws.send_bytes(frame)
                results.append(msgpack.unpackb(ws.receive_bytes(), raw=False)["result"])

        assert results == [{"n": 11}, {"n": 12}]

    def test_frame_without_a_run_has_no_new_keys(self) -> None:
        frame = client.WebSocketModalExecutor._build_ws_frame(
            python_code=SimpleNamespace(
                run_function_code="def run(): pass", run_function_name="run", imports=[]
            ),
            packed_inputs={},
            code_hash="hash-1",
            send_full_code=True,
            msgpack=msgpack,
            workflow_context={},
            request_id="req-1",
        )

        assert set(msgpack.unpackb(frame, raw=False)) == {
            "code_hash",
            "run_function_name",
            "inputs",
            "workflow_context",
            "request_id",
            "code_str",
            "imports",
        }
