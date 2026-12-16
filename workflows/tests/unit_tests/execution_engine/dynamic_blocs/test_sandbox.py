"""Behavior of CustomPythonSandbox against a scripted controller and executor.

The controller is a real HTTP server. The executor side is replaced where the
websocket is opened; the end-to-end test in the root suite runs the real one.
"""

import base64
import hashlib
import json
import logging
import re
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Tuple

import msgpack
import pytest
from roboflow_workflows.errors import DynamicBlockCodeError, DynamicBlockError
from roboflow_workflows.execution_engine.v1.dynamic_blocks import modal_executor
from roboflow_workflows.execution_engine.v1.dynamic_blocks import (
    sandbox as sandbox_module,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.entities import PythonCode
from roboflow_workflows.execution_engine.v1.dynamic_blocks.sandbox import (
    CustomPythonSandbox,
    SandboxLostError,
    SandboxUnavailableError,
)

# What modal_app.py announces. The contract test in the root suite checks it.
SERVER_IDLE_TIMEOUT_SECONDS = 10.0

CLAIM = {
    "pod": "pod-1",
    "address": "10.1.2.3:8000",
    "workspace_id": "workspace-a",
    "claim_token": "secret-token",
    "acquisition_id": "acquisition-1",
}


class _Controller(ThreadingHTTPServer):
    """Answers each path with the next scripted status; the last one repeats."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ControllerHandler)
        self.replies: Dict[str, List[Tuple[int, Any]]] = {
            "/v1/claim": [(200, CLAIM)],
            "/v1/release": [(204, None)],
        }
        self.requests: List[Tuple[str, dict]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def bodies(self, path: str) -> List[dict]:
        return [body for request_path, body in self.requests if request_path == path]


class _ControllerHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        raw_body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.requests.append((self.path, json.loads(raw_body)))
        replies = self.server.replies[self.path]
        status, body = replies.pop(0) if len(replies) > 1 else replies[0]
        content = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args) -> None:
        pass


class _Executor:
    """The executor in the sandbox, as seen through its websocket."""

    def __init__(self) -> None:
        self.container_id = "container-1"
        self.runs: Any = True
        self.idle_timeout = 10.0
        self.connections: List[Tuple[str, Dict[str, str]]] = []
        self.failing_connects = 0
        self.hellos = 0
        self.frames: List[dict] = []
        # One entry per execution request: a reply to merge in, or an
        # exception the client gets instead of the reply.
        self.script: List[Any] = []
        self.sockets: List["_WebSocket"] = []
        # Called before a connection opens and before an end_run is answered.
        self.on_connect = lambda: None
        self.on_end_run = lambda: None
        # One entry per end_run: a reply instead of the ack.
        self.end_run_script: List[Any] = []

    def open_websocket(self, url: str, headers: Dict[str, str]) -> "_WebSocket":
        self.connections.append((url, headers))
        if self.failing_connects > 0:
            self.failing_connects -= 1
            raise ConnectionRefusedError("refused")

        self.on_connect()
        self.sockets.append(_WebSocket(self))

        return self.sockets[-1]

    def answer(self, frame: dict) -> Any:
        if frame.get("_kind") == "hello":
            self.hellos += 1
            return {
                "_kind": "hello",
                "proto": 2,
                "idle_timeout_s": self.idle_timeout,
                "session_known": True,
                "container_id": self.container_id,
                "runs": self.runs,
            }
        self.frames.append(frame)
        if frame.get("_kind") == "end_run":
            self.on_end_run()
            if self.end_run_script:
                return self.end_run_script.pop(0)
            return {"_kind": "end_run_ack"}
        outcome = self.script.pop(0) if self.script else {}
        if isinstance(outcome, (Exception, bytes)):
            return outcome
        if "_kind" in outcome:
            return outcome

        return {
            "success": True,
            "result": {"ok": 1},
            "request_id": frame.get("request_id"),
            **outcome,
        }

    @property
    def executions(self) -> List[dict]:
        return [frame for frame in self.frames if "_kind" not in frame]


class _WebSocket:
    def __init__(self, executor: _Executor) -> None:
        self._executor = executor
        self._replies: List[Any] = []
        self.closed = False

    def getstatus(self) -> int:
        return 101

    def settimeout(self, value: float) -> None:
        pass

    def gettimeout(self) -> None:
        return None

    def send_binary(self, frame: bytes) -> None:
        message = msgpack.unpackb(frame, raw=False)
        if message.get("_kind") == "heartbeat":
            heartbeat = getattr(self._executor, "heartbeat_reply", None)
            self._replies.append(heartbeat or {"_kind": "heartbeat_ack"})
            self._executor.heartbeat_reply = None
            return
        self._replies.append(self._executor.answer(message))

    def recv(self) -> bytes:
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, bytes):
            return reply

        return msgpack.packb(reply, use_bin_type=True)

    def shutdown(self) -> None:
        self.closed = True


@pytest.fixture
def controller():
    server = _Controller()
    threading.Thread(
        kwargs={"poll_interval": 0.01}, target=server.serve_forever, daemon=True
    ).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def executor(monkeypatch) -> _Executor:
    executor = _Executor()
    monkeypatch.setattr(
        sandbox_module._SandboxExecutor,
        "_open_websocket",
        lambda self, url, headers: executor.open_websocket(url, headers),
    )
    monkeypatch.setattr(sandbox_module, "_RECONNECT_PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(sandbox_module, "_CLAIM_RETRY_INITIAL_PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(sandbox_module, "_RELEASE_RETRY_PAUSE_SECONDS", 0.01)

    return executor


@pytest.fixture
def sandbox(controller, executor):
    with CustomPythonSandbox(
        controller_url=controller.url, workspace_id="workspace-a", max_wait_seconds=5
    ) as sandbox:
        yield sandbox


# The real ones; the ``executor`` fixture replaces them.
RECONNECT_PAUSE_SECONDS = sandbox_module._RECONNECT_PAUSE_SECONDS
OPEN_WEBSOCKET = sandbox_module._SandboxExecutor._open_websocket


@contextmanager
def _silent_websocket_server(upgrades: bool) -> Iterator[str]:
    """Accepts connections, at most upgrades them, and never says more."""
    connections = []

    def serve() -> None:
        try:
            connection, _ = server.accept()
        except OSError:
            return
        connections.append(connection)
        request = b""
        while b"\r\n\r\n" not in request:
            received = connection.recv(4096)
            if not received:
                return
            request += received
        if upgrades:
            key = re.search(rb"Sec-WebSocket-Key: (\S+)", request).group(1)
            accept = hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
            connection.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\n"
                b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                b"Sec-WebSocket-Accept: "
                + base64.b64encode(accept.digest())
                + b"\r\n\r\n"
            )

    with socket.create_server(("127.0.0.1", 0)) as server:
        threading.Thread(target=serve, daemon=True).start()
        try:
            yield f"127.0.0.1:{server.getsockname()[1]}"
        finally:
            for connection in connections:
                connection.close()


def _code(init: Optional[str] = None) -> PythonCode:
    return PythonCode(
        type="PythonCode",
        run_function_code="def run(self):\n    return {}",
        init_function_code=init,
        init_function_name="start",
    )


def _run(
    sandbox: CustomPythonSandbox, block_id: str = "block-1", init: Optional[str] = None
) -> Any:
    return sandbox.execute_remote(
        block_type_name="MyBlock",
        python_code=_code(init),
        inputs={},
        block_id=block_id,
        workflow_context={"step_name": "step"},
    )


class TestClaim:
    def test_sandbox_that_is_never_used_is_never_claimed(
        self, controller, executor
    ) -> None:
        with CustomPythonSandbox(controller.url, "workspace-a", 1) as sandbox:
            assert sandbox.lost is False

        assert controller.requests == []

    def test_one_claim_serves_every_call(self, controller, sandbox) -> None:
        for _ in range(3):
            assert _run(sandbox) == {"ok": 1}

        assert controller.requests == [("/v1/claim", {"workspace_id": "workspace-a"})]

    def test_concurrent_first_calls_claim_once(self, controller, sandbox) -> None:
        threads = [threading.Thread(target=_run, args=(sandbox,)) for _ in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert len(controller.requests) == 1

    def test_retries_until_a_sandbox_is_free(self, controller, sandbox) -> None:
        controller.replies["/v1/claim"] = [
            (429, None),
            (503, None),
            (500, None),
            (200, CLAIM),
        ]

        assert _run(sandbox) == {"ok": 1}
        assert len(controller.requests) == 4

    def test_gives_up_after_max_wait_seconds(self, controller, executor) -> None:
        controller.replies["/v1/claim"] = [(429, None)]
        sandbox = CustomPythonSandbox(controller.url, "workspace-a", 0.3)

        started_at = time.monotonic()
        with pytest.raises(SandboxUnavailableError, match="429"):
            _run(sandbox)

        assert 0.3 <= time.monotonic() - started_at < 3
        assert sandbox.lost is False

    def test_unreachable_controller_is_retried_until_max_wait_seconds(
        self, executor
    ) -> None:
        with socket.create_server(("127.0.0.1", 0)) as server:
            url = f"http://127.0.0.1:{server.getsockname()[1]}"
        sandbox = CustomPythonSandbox(url, "workspace-a", 0.2)

        with pytest.raises(SandboxUnavailableError, match="did not answer"):
            _run(sandbox)

    @pytest.mark.parametrize("status", [307, 400, 404])
    def test_other_answers_fail_at_once(self, controller, sandbox, status: int) -> None:
        controller.replies["/v1/claim"] = [(status, None)]

        with pytest.raises(SandboxUnavailableError, match=str(status)):
            _run(sandbox)

        assert len(controller.requests) == 1

    def test_unusable_claim_fails_at_once_without_showing_the_token(
        self, controller, sandbox
    ) -> None:
        controller.replies["/v1/claim"] = [(200, {**CLAIM, "address": None})]

        with pytest.raises(SandboxUnavailableError) as error:
            _run(sandbox)

        assert "secret-token" not in str(error.value)
        assert len(controller.requests) == 1


class TestCalls:
    def test_connects_with_the_claim_and_without_modal_credentials(
        self, monkeypatch, sandbox, executor
    ) -> None:
        monkeypatch.setattr(modal_executor, "MODAL_AVAILABLE", False)
        monkeypatch.setenv("MODAL_WS_ENDPOINT_URL", "https://elsewhere")

        _run(sandbox)

        assert executor.connections == [
            (
                "ws://10.1.2.3:8000/ws?workspace_id=workspace-a",
                {"X-Sandbox-Claim-Token": "secret-token"},
            )
        ]

    def test_anonymous_workspace_is_allowed(self, controller, executor) -> None:
        with CustomPythonSandbox(controller.url, "anonymous", 1) as sandbox:
            assert _run(sandbox) == {"ok": 1}

    def test_request_carries_run_block_and_init(self, sandbox, executor) -> None:
        init = "def start():\n    return 1"

        _run(sandbox, block_id="block-1", init=init)
        _run(sandbox, block_id="block-2", init=init)

        first, second = executor.executions
        full_code = "def run(self):\n    return {}\n\n" + init
        assert first["code_str"] == full_code
        assert first["code_hash"] == modal_executor._compute_code_hash(full_code, [])
        assert first["init_function_name"] == "start"
        assert first["workflow_context"] == {"step_name": "step"}
        assert (first["block_id"], second["block_id"]) == ("block-1", "block-2")
        assert first["run_id"] == second["run_id"] != ""
        # Same code on the same connection: only its hash travels.
        assert "code_str" not in second

    def test_two_sandbox_objects_are_two_runs(self, controller, executor) -> None:
        for _ in range(2):
            with CustomPythonSandbox(controller.url, "workspace-a", 1) as sandbox:
                _run(sandbox)

        first, second = executor.executions
        assert first["run_id"] != second["run_id"]

    def test_error_in_init_code_is_shown_with_its_code(self, sandbox, executor) -> None:
        executor.script = [
            {
                "success": False,
                "error": "bad",
                "error_type": "ValueError",
                "line_number": 5,
                "function_name": "start",
            }
        ]

        with pytest.raises(DynamicBlockCodeError) as error:
            _run(sandbox, init="def start():\n    raise ValueError('bad')")

        assert ">>> 5:     raise ValueError('bad')" in error.value.code_snippet
        assert sandbox.lost is False

    def test_server_error_does_not_lose_the_sandbox(self, sandbox, executor) -> None:
        executor.script = [
            {
                "success": False,
                "error": "gone",
                "error_type": "ResponseNoLongerAvailable",
                "server_error": True,
            }
        ]

        with pytest.raises(DynamicBlockError):
            _run(sandbox)

        assert sandbox.lost is False
        assert _run(sandbox) == {"ok": 1}

    def test_image_without_runs_is_refused(self, sandbox, executor) -> None:
        executor.runs = None

        for _ in range(2):
            with pytest.raises(DynamicBlockError, match="too old"):
                _run(sandbox)

        assert executor.executions == []
        assert executor.hellos == 2
        assert sandbox.lost is False


class TestReconnect:
    def test_lost_response_is_resent_with_the_same_request_id(
        self, sandbox, executor
    ) -> None:
        _run(sandbox)
        executor.script = [ConnectionResetError("reset")]

        assert _run(sandbox) == {"ok": 1}

        _, sent, resent = executor.executions
        assert sent["request_id"] == resent["request_id"]
        assert len(executor.connections) == 2
        assert executor.connections[0] == executor.connections[1]

    def test_scheduled_close_is_followed_by_a_reconnect(
        self, sandbox, executor
    ) -> None:
        _run(sandbox)
        executor.script = [{"_kind": "closing"}]

        assert _run(sandbox) == {"ok": 1}
        assert sandbox.lost is False

    def test_two_failed_connects_are_survived(self, sandbox, executor) -> None:
        executor.failing_connects = 2

        assert _run(sandbox) == {"ok": 1}

    def test_three_failed_connects_lose_the_sandbox(
        self, controller, sandbox, executor
    ) -> None:
        _run(sandbox)
        executor.script = [ConnectionResetError("reset")]
        executor.failing_connects = 3

        with pytest.raises(SandboxLostError):
            _run(sandbox)

        assert sandbox.lost is True
        connects = len(executor.connections)
        assert connects == 4
        for _ in range(2):
            with pytest.raises(SandboxLostError):
                _run(sandbox)
        assert len(executor.connections) == connects
        # It never asks for a second sandbox: the run's state is gone.
        assert len(controller.bodies("/v1/claim")) == 1

    def test_another_container_loses_the_sandbox(self, sandbox, executor) -> None:
        _run(sandbox)
        executor.script = [ConnectionResetError("reset")]
        executor.container_id = "container-2"

        with pytest.raises(SandboxLostError, match="another container"):
            _run(sandbox)

        assert sandbox.lost is True
        # The request was not handed to the other container.
        assert len(executor.executions) == 2
        assert len(executor.connections) == 2

    def test_resends_that_all_fail_lose_the_sandbox(self, sandbox, executor) -> None:
        _run(sandbox)
        executor.script = [ConnectionResetError("reset")] * 3

        with pytest.raises(SandboxLostError):
            _run(sandbox)

        assert sandbox.lost is True

    def test_connection_dropped_on_a_bad_response_is_restored_at_once(
        self, sandbox, executor
    ) -> None:
        # Without a connection, a run that is then paused would trip the
        # executor's watchdog.
        _run(sandbox)
        executor.script = [{"request_id": "another-request"}]

        with pytest.raises(DynamicBlockError):
            _run(sandbox)

        assert len(executor.connections) == 2
        assert sandbox.lost is False

    @pytest.mark.parametrize(
        "script",
        [
            [ConnectionResetError("reset")] * 3,
            [{"_kind": "closing"}] * 3,
            [b"not msgpack: \xc1"],
            [b"\x01"],
        ],
    )
    def test_errors_name_the_sandbox_and_not_modal(
        self, sandbox, executor, script: list
    ) -> None:
        _run(sandbox)
        executor.script = script

        with pytest.raises((SandboxLostError, DynamicBlockError)) as error:
            _run(sandbox)

        assert "custom Python sandbox" in str(error.value)
        assert "Modal" not in str(error.value)


class TestKeepalive:
    @pytest.mark.parametrize(
        "reply", [{"_kind": "closing"}, ConnectionResetError("reset")]
    )
    def test_idle_connection_is_restored_without_a_call(
        self, sandbox, executor, reply
    ) -> None:
        executor.idle_timeout = 0.3
        executor.heartbeat_reply = None
        _run(sandbox)
        executor.heartbeat_reply = reply

        assert _wait_until(lambda: len(executor.connections) == 2)
        assert _run(sandbox) == {"ok": 1}
        assert sandbox.lost is False

    def test_sandbox_lost_while_idle_fails_the_next_call(
        self, sandbox, executor
    ) -> None:
        executor.idle_timeout = 0.3
        _run(sandbox)
        executor.failing_connects = 100
        executor.heartbeat_reply = ConnectionResetError("reset")

        assert _wait_until(lambda: sandbox.lost)
        with pytest.raises(SandboxLostError):
            _run(sandbox)
        assert len(executor.connections) == 4

    def test_idle_connection_is_never_released(
        self, monkeypatch, sandbox, executor
    ) -> None:
        monkeypatch.setattr(modal_executor, "WEBEXEC_WS_IDLE_RELEASE_SECONDS", 0.2)
        executor.idle_timeout = 0.3
        _run(sandbox)

        time.sleep(0.6)

        assert len(executor.connections) == 1
        _run(sandbox)
        assert len(executor.connections) == 1


class TestClose:
    def test_ends_the_run_and_releases_the_claim_once(
        self, controller, sandbox, executor
    ) -> None:
        _run(sandbox)
        run_id = executor.executions[0]["run_id"]

        sandbox.close()
        sandbox.close()

        assert executor.frames[-1] == {"_kind": "end_run", "run_id": run_id}
        assert controller.bodies("/v1/release") == [
            {
                "pod": "pod-1",
                "claim_token": "secret-token",
                "acquisition_id": "acquisition-1",
            }
        ]
        with pytest.raises(DynamicBlockError, match="closed"):
            _run(sandbox)
        assert len(controller.bodies("/v1/claim")) == 1

    def test_lost_sandbox_is_still_released(
        self, controller, sandbox, executor
    ) -> None:
        executor.failing_connects = 3
        with pytest.raises(SandboxLostError):
            _run(sandbox)

        sandbox.close()

        assert len(controller.bodies("/v1/release")) == 1
        assert executor.frames == []
        assert sandbox.lost is True
        with pytest.raises(SandboxLostError):
            _run(sandbox)

    @pytest.mark.parametrize(
        "replies,expected_requests",
        [
            ([(500, None), (503, None), (204, None)], 3),
            ([(500, None)], 3),
            ([(404, None)], 1),
            ([(409, None)], 1),
            ([(400, None)], 1),
        ],
    )
    def test_release_answers(
        self, controller, sandbox, replies: list, expected_requests: int
    ) -> None:
        _run(sandbox)
        controller.replies["/v1/release"] = replies

        sandbox.close()

        assert len(controller.bodies("/v1/release")) == expected_requests

    def test_failing_end_run_does_not_prevent_the_release(
        self, controller, sandbox, executor, monkeypatch
    ) -> None:
        _run(sandbox)
        monkeypatch.setattr(
            executor, "answer", lambda frame: ConnectionResetError("reset")
        )

        sandbox.close()

        assert len(controller.bodies("/v1/release")) == 1

    @pytest.mark.parametrize("problem", ["closing", "broken", "no connection"])
    def test_run_is_ended_over_a_new_connection_when_the_old_one_is_gone(
        self, controller, sandbox, executor, problem: str
    ) -> None:
        _run(sandbox)
        if problem == "closing":
            executor.end_run_script = [{"_kind": "closing"}]
        elif problem == "broken":
            # Nobody noticed yet: the last heartbeat was fine.
            executor.end_run_script = [ConnectionResetError("reset")]
        else:
            sandbox._executor._drop_ws_connection()

        sandbox.close()

        assert len(executor.connections) == 2
        assert executor.frames[-1] == {
            "_kind": "end_run",
            "run_id": executor.executions[0]["run_id"],
        }
        assert executor.end_run_script == []
        assert [websocket.closed for websocket in executor.sockets] == [True, True]
        assert sandbox._executor._ws is None
        assert sandbox._executor._keepalive_stop.is_set()
        assert len(controller.bodies("/v1/release")) == 1

    def test_run_is_resent_only_once(self, controller, sandbox, executor) -> None:
        _run(sandbox)
        executor.end_run_script = [{"_kind": "closing"}] * 3

        sandbox.close()

        assert len(executor.connections) == 2
        assert len(executor.end_run_script) == 1
        assert len(controller.bodies("/v1/release")) == 1

    def test_ending_the_run_tries_to_connect_only_once(
        self, controller, sandbox, executor
    ) -> None:
        _run(sandbox)
        sandbox._executor._drop_ws_connection()
        executor.failing_connects = 1

        sandbox.close()

        assert len(executor.connections) == 2
        assert len(controller.bodies("/v1/release")) == 1

    def test_run_is_not_ended_on_another_container(
        self, controller, sandbox, executor
    ) -> None:
        _run(sandbox)
        sandbox._executor._drop_ws_connection()
        executor.container_id = "container-2"

        sandbox.close()

        assert len(executor.connections) == 2
        assert len(executor.frames) == 1
        assert executor.sockets[-1].closed
        assert len(controller.bodies("/v1/release")) == 1

    @pytest.mark.parametrize("upgrades", [True, False])
    def test_server_that_does_not_answer_holds_up_close_only_briefly(
        self, controller, sandbox, executor, monkeypatch, upgrades: bool
    ) -> None:
        monkeypatch.setattr(sandbox_module, "_END_RUN_TIMEOUT_SECONDS", 0.2)
        with _silent_websocket_server(upgrades) as address:
            controller.replies["/v1/claim"] = [(200, {**CLAIM, "address": address})]
            _run(sandbox)
            sandbox._executor._drop_ws_connection()
            monkeypatch.setattr(
                sandbox_module._SandboxExecutor, "_open_websocket", OPEN_WEBSOCKET
            )

            started_at = time.monotonic()
            sandbox.close()

        assert 0.2 <= time.monotonic() - started_at < 3
        assert len(controller.bodies("/v1/release")) == 1

    def test_close_stops_waiting_for_a_sandbox(self, controller, executor) -> None:
        controller.replies["/v1/claim"] = [(429, None)]
        sandbox = CustomPythonSandbox(controller.url, "workspace-a", 60)
        errors = []

        def run() -> None:
            try:
                _run(sandbox)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert _wait_until(lambda: controller.requests)

        sandbox.close()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert isinstance(errors[0], DynamicBlockError)


class TestCloseDuringACall:
    def _start(self, sandbox) -> Tuple[threading.Thread, List[Any]]:
        outcome = []

        def run() -> None:
            try:
                outcome.append(_run(sandbox))
            except Exception as error:
                outcome.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        return thread, outcome

    def test_call_queued_while_the_run_ends_is_refused(
        self, sandbox, executor, monkeypatch
    ) -> None:
        # Its frame would open the run again, with a fresh ``self``.
        _run(sandbox)
        queued = threading.Event()
        get_executor = sandbox._get_executor
        close_executor = sandbox._executor.close

        def get_executor_and_tell():
            found = get_executor()
            queued.set()
            return found

        monkeypatch.setattr(sandbox, "_get_executor", get_executor_and_tell)
        sandbox._call_lock.acquire()
        thread, outcome = self._start(sandbox)
        assert queued.wait(5)
        # The call goes on while the run ends, and before the socket closes.
        executor.on_end_run = sandbox._call_lock.release

        def close_after_the_call() -> None:
            thread.join(timeout=5)
            close_executor()

        monkeypatch.setattr(sandbox._executor, "close", close_after_the_call)

        sandbox.close()

        assert not thread.is_alive()
        assert isinstance(outcome[0], DynamicBlockError)
        assert "closed" in str(outcome[0])
        assert len(executor.executions) == 1
        assert executor.frames[-1]["_kind"] == "end_run"
        assert sandbox.lost is False

    def test_connection_that_opens_after_close_is_dropped(
        self, controller, sandbox, executor, monkeypatch
    ) -> None:
        monkeypatch.setattr(sandbox_module, "_END_RUN_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(
            sandbox_module._SandboxExecutor, "_CLOSE_LOCK_TIMEOUT_SECONDS", 0.05
        )
        _run(sandbox)
        connecting, go_on = threading.Event(), threading.Event()

        def wait_in_the_handshake() -> None:
            connecting.set()
            go_on.wait(5)

        executor.on_connect = wait_in_the_handshake
        executor.script = [ConnectionResetError("reset")]
        thread, outcome = self._start(sandbox)
        assert connecting.wait(5)

        sandbox.close()
        assert len(controller.bodies("/v1/release")) == 1
        go_on.set()
        thread.join(timeout=5)

        assert isinstance(outcome[0], DynamicBlockError)
        assert "closed" in str(outcome[0])
        # The warm-up and the call that lost its connection; nothing after.
        assert len(executor.executions) == 2
        assert [websocket.closed for websocket in executor.sockets] == [True, True]
        assert sandbox._executor._ws is None
        assert sandbox._executor._keepalive_stop.is_set()


def test_claim_token_is_never_logged(controller, sandbox, executor, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    logger = modal_executor.logger
    logger.addHandler(caplog.handler)
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        controller.replies["/v1/release"] = [(400, {"echo": "secret-token"})]
        _run(sandbox)
        shown_claim = repr(sandbox._claim)
        executor.script = [ConnectionResetError("reset")]
        executor.failing_connects = 3
        with pytest.raises(SandboxLostError) as error:
            _run(sandbox)
        sandbox.close()
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(previous_level)

    assert caplog.records
    assert "secret-token" not in caplog.text
    assert "secret-token" not in str(error.value)
    assert "pod-1" in shown_claim
    assert "secret-token" not in shown_claim


class TestTcpSocket:
    def test_keepalive_options_are_set(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as server:
            connection = sandbox_module._open_tcp_socket(*server.getsockname())
            with connection:
                assert connection.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
                assert connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
                for name, value in (
                    ("TCP_KEEPIDLE", 10),
                    ("TCP_KEEPINTVL", 5),
                    ("TCP_KEEPCNT", 2),
                    ("TCP_USER_TIMEOUT", 15000),
                ):
                    option = getattr(socket, name, None)
                    if option is not None:
                        assert (
                            connection.getsockopt(socket.IPPROTO_TCP, option) == value
                        )

    def test_connect_is_short_and_replies_keep_the_long_timeout(
        self, monkeypatch
    ) -> None:
        timeouts = []
        real_create_connection = socket.create_connection

        def create_connection(address, timeout):
            timeouts.append(timeout)
            return real_create_connection(address, timeout=timeout)

        monkeypatch.setattr(
            sandbox_module.socket, "create_connection", create_connection
        )

        with socket.create_server(("127.0.0.1", 0)) as server:
            with sandbox_module._open_tcp_socket(*server.getsockname()) as connection:
                assert timeouts == [1.5]
                assert (
                    connection.gettimeout()
                    == modal_executor.WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS
                )

    def test_time_to_notice_a_killed_sandbox_stays_under_30_seconds(
        self, controller, executor
    ) -> None:
        options = sandbox_module._TCP_KEEPALIVE_OPTIONS
        # Killed during a call: nothing is waiting for an acknowledgement, so
        # the keepalive probes find out.
        probes = (
            options["TCP_KEEPIDLE"] + options["TCP_KEEPINTVL"] * options["TCP_KEEPCNT"]
        )
        # Killed between calls: the clock only starts at the next frame, which
        # is a heartbeat at the latest. The loop may skip one tick.
        executor.idle_timeout = SERVER_IDLE_TIMEOUT_SECONDS
        with CustomPythonSandbox(controller.url, "workspace-a", 1) as sandbox:
            _run(sandbox)
            heartbeat_gap = 2 * sandbox._executor._heartbeat_interval()
        unacknowledged = heartbeat_gap + options["TCP_USER_TIMEOUT"] / 1000
        assert 6 < heartbeat_gap < 7

        attempts = sandbox_module._CONNECT_ATTEMPTS
        reconnects = (
            attempts * sandbox_module._TCP_CONNECT_TIMEOUT_SECONDS
            + (attempts - 1) * RECONNECT_PAUSE_SECONDS
        )

        assert max(probes, unacknowledged) + reconnects < 28


def _wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)

    return False
