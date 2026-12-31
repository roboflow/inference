"""A workflow run in a reserved sandbox, with the real client and executor.

The executor runs under uvicorn in its own process, so it can be killed. Only
the controller is fake. Killing a local process closes its sockets at once, so
noticing a dead host through TCP keepalive is not covered here.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator
from unittest import mock

import pytest
from roboflow_workflows.errors import DynamicBlockCodeError, StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.v1.dynamic_blocks import (
    block_assembler,
    block_scaffolding,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.block_duration import (
    BLOCK_DURATION_SOURCE_REMOTE_RUNTIME,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.sandbox import (
    CustomPythonSandbox,
    SandboxLostError,
)

from inference.core.interfaces.workflows_execution_observer import (
    UsageTrackingExecutionObserver,
)
from inference.usage_tracking.collector import usage_collector

SERVER_SCRIPT = Path(__file__).parent / "sandbox_server.py"
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]

RUN_CODE = """
module_calls = 0

def run(self, delay):
    global module_calls
    module_calls += 1
    self.calls = getattr(self, "calls", 0) + 1
    globals["calls"] = globals.get("calls", 0) + 1
    if delay < 0:
        raise ValueError("negative delay")
    time.sleep(delay)
    return {
        "state": {
            "self": self.calls,
            "module": module_calls,
            "globals": globals["calls"],
            "init": self._init_results,
            "step": self.get_workflow_context()["step_name"],
        }
    }
"""
INIT_CODE = """
init_calls = 0

def start():
    global init_calls
    init_calls += 1
    return {"init_calls": init_calls}
"""


def _state(call: int) -> dict:
    return {
        "self": call,
        "module": call,
        "globals": call,
        "init": {"init_calls": 1},
        "step": "counter",
    }


WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "delay"}],
    "dynamic_blocks_definitions": [
        {
            "type": "DynamicBlockDefinition",
            "manifest": {
                "type": "ManifestDescription",
                "block_type": "Counter",
                "inputs": {
                    "delay": {
                        "type": "DynamicInputDefinition",
                        "selector_types": ["input_parameter"],
                    }
                },
                "outputs": {"state": {"type": "DynamicOutputDefinition", "kind": []}},
            },
            "code": {
                "type": "PythonCode",
                "run_function_code": RUN_CODE,
                "init_function_code": INIT_CODE,
                "init_function_name": "start",
            },
        }
    ],
    "steps": [{"type": "Counter", "name": "counter", "delay": "$inputs.delay"}],
    "outputs": [
        {"type": "JsonField", "name": "state", "selector": "$steps.counter.state"}
    ],
}


class _SandboxServer:
    def __init__(self, max_connection_seconds: int = 600) -> None:
        with socket.create_server(("127.0.0.1", 0)) as unused:
            self.port = unused.getsockname()[1]
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT), str(self.port)],
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(REPOSITORY_ROOT), *sys.path]),
                "WEBEXEC_WS_MAX_CONNECTION_SECONDS": str(max_connection_seconds),
                "WEBEXEC_WS_IDLE_TIMEOUT_SECONDS": "2",
            },
        )

    def wait_until_ready(self) -> None:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            assert self.process.poll() is None, "the sandbox server exited"
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                time.sleep(0.1)
        raise AssertionError("the sandbox server did not start")

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()


class _ControllerHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        content = b""
        if self.path == "/v1/claim":
            content = json.dumps(
                {
                    "pod": "pod-1",
                    "address": self.server.sandbox_address,
                    "workspace_id": body["workspace_id"],
                    "claim_token": "token",
                    "acquisition_id": "acquisition-1",
                }
            ).encode()
        self.send_response(200 if content else 204)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def controller() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ControllerHandler)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def shared_server() -> Iterator[_SandboxServer]:
    server = _SandboxServer()
    try:
        server.wait_until_ready()
        yield server
    finally:
        server.kill()


@pytest.fixture
def own_server() -> Iterator[_SandboxServer]:
    server = _SandboxServer(max_connection_seconds=3)
    try:
        server.wait_until_ready()
        yield server
    finally:
        server.kill()


@pytest.fixture(autouse=True)
def modal_mode() -> Iterator[None]:
    with mock.patch.object(
        block_assembler, "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE", "modal"
    ), mock.patch.object(
        block_scaffolding, "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE", "modal"
    ):
        yield


def _open_sandbox(
    controller: ThreadingHTTPServer, server: _SandboxServer
) -> CustomPythonSandbox:
    controller.sandbox_address = f"127.0.0.1:{server.port}"

    return CustomPythonSandbox(
        controller_url=f"http://127.0.0.1:{controller.server_port}",
        workspace_id="workspace-a",
        max_wait_seconds=5,
    )


def _compile(sandbox: CustomPythonSandbox) -> ExecutionEngine:
    return ExecutionEngine.init(
        workflow_definition=WORKFLOW,
        init_parameters={
            "workflows_core.api_key": None,
            "workflows_core.execution_observer": UsageTrackingExecutionObserver(),
            "workflows_core.custom_python_sandbox": sandbox,
        },
    )


def _call(engine: ExecutionEngine, delay: float = 0) -> dict:
    return engine.run(runtime_parameters={"delay": delay})[0]["state"]


def _drop_connection(sandbox: CustomPythonSandbox) -> None:
    sandbox._executor._ws.sock.shutdown(socket.SHUT_RDWR)


def test_state_is_kept_for_one_run_and_not_for_the_next(
    controller, shared_server
) -> None:
    for _ in range(2):
        with _open_sandbox(controller, shared_server) as sandbox:
            engine = _compile(sandbox)
            states = [_call(engine) for _ in range(3)]

            # While idle.
            _drop_connection(sandbox)
            states.append(_call(engine))

            # While the block runs: it must not run a second time.
            threading.Timer(0.5, _drop_connection, args=(sandbox,)).start()
            states.append(_call(engine, delay=1.5))
            states.append(_call(engine))

            assert states == [_state(call) for call in range(1, 7)]
            assert sandbox.lost is False

    assert [path for path, _ in controller.requests] == [
        "/v1/claim",
        "/v1/release",
    ] * 2


def test_run_outlives_the_connections_the_server_closes(controller, own_server) -> None:
    # The server closes every connection after 3 seconds here.
    with _open_sandbox(controller, own_server) as sandbox:
        engine = _compile(sandbox)
        states = []
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            states.append(_call(engine, delay=0.05))

        # Also when nobody calls: the run never stays without a client.
        first_socket = sandbox._executor._ws
        time.sleep(5)
        assert sandbox._executor._ws not in (None, first_socket)
        states.append(_call(engine))

    assert states == [_state(call) for call in range(1, len(states) + 1)]


@pytest.mark.parametrize("during_a_call", [True, False])
def test_killed_sandbox_fails_this_call_and_every_later_one(
    controller, own_server, during_a_call: bool
) -> None:
    with _open_sandbox(controller, own_server) as sandbox:
        engine = _compile(sandbox)
        _call(engine)
        if during_a_call:
            threading.Timer(0.5, own_server.process.kill).start()
        else:
            own_server.kill()

        started_at = time.monotonic()
        with pytest.raises(StepExecutionError) as error:
            _call(engine, delay=60)

        assert time.monotonic() - started_at < 30
        assert isinstance(error.value.inner_error, SandboxLostError)
        assert sandbox.lost is True

        started_at = time.monotonic()
        with pytest.raises(StepExecutionError) as error:
            _call(engine)

        assert time.monotonic() - started_at < 1
        assert isinstance(error.value.inner_error, SandboxLostError)

    assert controller.requests[-1][0] == "/v1/release"


def test_block_run_time_reaches_usage_reporting(controller, shared_server) -> None:
    with _open_sandbox(controller, shared_server) as sandbox:
        engine = _compile(sandbox)
        with mock.patch.object(usage_collector, "record_usage") as record_usage:
            _call(engine, delay=0.3)
            with pytest.raises(DynamicBlockCodeError, match="negative delay"):
                _call(engine, delay=-1)

    rows = [
        call.kwargs
        for call in record_usage.call_args_list
        if call.kwargs["category"] == "workflow_block"
    ]
    assert len(rows) == 2
    for row in rows:
        assert (
            row["resource_details"]["duration_source"]
            == BLOCK_DURATION_SOURCE_REMOTE_RUNTIME
        )
    assert 0.3 <= rows[0]["execution_duration"] < 1
    assert rows[1]["execution_duration"] < 0.3
