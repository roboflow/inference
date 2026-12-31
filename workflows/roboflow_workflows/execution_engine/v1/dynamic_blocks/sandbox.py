"""Client of a sandbox reserved for the custom Python blocks of one run.

Without a reservation, Modal may answer every call from another container, so
custom Python blocks cannot keep state. ``CustomPythonSandbox`` reserves one
sandbox from the sandbox controller and sends every call of the run to it. The
executor there keeps each block's ``self``, the module variables and the shared
``globals`` until the run ends.
"""

import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

import requests
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.environment import WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS
from roboflow_workflows.errors import DynamicBlockError
from roboflow_workflows.execution_engine.v1.dynamic_blocks.entities import PythonCode
from roboflow_workflows.execution_engine.v1.dynamic_blocks.modal_executor import (
    WebSocketModalExecutor,
    _as_ws_endpoint_url,
    get_full_block_code,
)
from roboflow_workflows.prototypes.block import BlockResult

logger = get_logger(__name__)

_CLAIM_RETRY_INITIAL_PAUSE_SECONDS = 0.5
_CLAIM_RETRY_MAX_PAUSE_SECONDS = 5.0
# (connect, read). Binding a sandbox can take the controller 10s, and a claim
# whose answer is not awaited keeps a sandbox that nobody uses.
_CLAIM_TIMEOUT_SECONDS = (5.0, 60.0)
_RELEASE_TIMEOUT_SECONDS = (5.0, 30.0)
_RELEASE_ATTEMPTS = 3
_RELEASE_RETRY_PAUSE_SECONDS = 1.0

# A sandbox that died is noticed because its kernel stops answering; the kernel
# of one that is merely busy still does. During a call nothing is left to
# acknowledge, and the keepalive probes notice it within 20s. Between calls,
# TCP_USER_TIMEOUT counts from the next frame: a heartbeat, 6.7s later at most.
# Options the operating system lacks are skipped; one it refuses is logged.
_TCP_KEEPALIVE_OPTIONS = {
    "TCP_KEEPIDLE": 10,
    "TCP_KEEPINTVL": 5,
    "TCP_KEEPCNT": 2,
    "TCP_USER_TIMEOUT": 15_000,
}
# Those 6.7s + 15s plus all reconnects (5.5s) make about 27.2s. The limit for
# reporting a dead sandbox is 30s.
_TCP_CONNECT_TIMEOUT_SECONDS = 1.5
_CONNECT_ATTEMPTS = 3
_RECONNECT_PAUSE_SECONDS = 0.5

_END_RUN_TIMEOUT_SECONDS = 5.0


class SandboxUnavailableError(Exception):
    """No sandbox could be reserved."""


class SandboxLostError(Exception):
    """The reserved sandbox is gone, and the state of the run with it."""


@dataclass(frozen=True)
class _SandboxClaim:
    pod: str
    address: str
    acquisition_id: Any
    claim_token: str = field(repr=False)


class CustomPythonSandbox:
    """One sandbox for all custom Python calls of one run.

    The sandbox is reserved on the first call, so a run without custom Python
    never takes one.

    Always use it in a ``with`` block, or call ``close()`` when the run is over,
    also after an error. Otherwise a background thread keeps the connection
    open, and the sandbox stays reserved for as long as this process lives.

    One call may last up to three times ``WEBEXEC_WS_READ_TIMEOUT_SECONDS``, 36
    minutes by default. Code that keeps Python's global interpreter lock (GIL)
    also keeps the sandbox from answering a reconnect, so its limit is one read
    timeout plus three times ``WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS``, about 13.5
    minutes by default. A longer call ends in ``SandboxLostError``, even though
    the sandbox still works.

    Attributes:
        lost (bool): Whether the reserved sandbox is gone. Once it is, every
            call raises ``SandboxLostError``.
    """

    def __init__(
        self,
        controller_url: str,
        workspace_id: str,
        max_wait_seconds: float,
    ):
        """Prepare a run. Nothing is reserved yet.

        Args:
            controller_url: Base URL of the sandbox controller.
            workspace_id: Workspace the sandbox is reserved for.
            max_wait_seconds: How long to keep asking when no sandbox is free.
        """
        self._controller_url = controller_url.rstrip("/")
        self._workspace_id = workspace_id
        self._max_wait_seconds = max_wait_seconds
        self._run_id = uuid.uuid4().hex
        self._closed = threading.Event()
        self._claim_lock = threading.Lock()
        self._claim: Optional[_SandboxClaim] = None
        self._executor: Optional[_SandboxExecutor] = None
        # One connection answers one call at a time. Queueing here rather than
        # on the socket keeps a call from dropping the connection of another.
        self._call_lock = threading.Lock()

    def __enter__(self) -> "CustomPythonSandbox":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @property
    def lost(self) -> bool:
        return self._executor is not None and self._executor.lost_reason is not None

    def execute_remote(
        self,
        block_type_name: str,
        python_code: PythonCode,
        inputs: Dict[str, Any],
        block_id: str,
        workflow_context: Optional[Dict[str, Any]] = None,
    ) -> BlockResult:
        """Run a custom Python block in the sandbox.

        Args:
            block_type_name: Name of the block, for error messages.
            python_code: The code of the block.
            inputs: Inputs of this call.
            block_id: Identifies the block within the run. Calls with the same
                id share one ``self``.
            workflow_context: What ``self.get_workflow_context()`` returns.

        Returns:
            The result of the block.

        Raises:
            SandboxUnavailableError: If no sandbox could be reserved.
            SandboxLostError: If the reserved sandbox is gone, or if the call
                took longer than the limits above.
            DynamicBlockCodeError: If the code of the block failed.
            DynamicBlockError: If the sandbox could not run the block.
        """
        executor = self._get_executor()
        # The code hash covers the code that is sent, so sending the init code
        # along makes it part of the hash.
        full_code = python_code.model_copy(
            update={"run_function_code": get_full_block_code(python_code)}
        )
        with self._call_lock:
            result = executor.execute_remote(
                block_type_name=block_type_name,
                python_code=full_code,
                inputs=inputs,
                workflow_context=workflow_context,
                extra_fields={
                    "run_id": self._run_id,
                    "block_id": block_id,
                    "init_function_name": python_code.init_function_name,
                },
            )

        return result

    def close(self) -> None:
        """End the run and give the sandbox back. Never raises.

        Safe to call more than once. When another thread is just reserving the
        sandbox, this waits for the answer, to not leave a reservation behind.
        """
        self._closed.set()
        with self._claim_lock:
            claim, self._claim = self._claim, None

        if claim is None:
            return

        for step in (
            lambda: self._executor.end_run(self._run_id),
            self._executor.close,
            lambda: self._release_sandbox(claim),
        ):
            try:
                step()
            except Exception as error:
                logger.warning(
                    "Error while closing custom Python sandbox %s: %s",
                    claim.pod,
                    error,
                )

    def _get_executor(self) -> "_SandboxExecutor":
        with self._claim_lock:
            if self._executor is None and not self._closed.is_set():
                self._claim = self._claim_sandbox()
                self._executor = _SandboxExecutor(
                    claim=self._claim,
                    workspace_id=self._workspace_id,
                    closed=self._closed,
                )
                logger.info("Reserved custom Python sandbox %s", self._claim.pod)
            executor = self._executor

        if executor is not None:
            executor.raise_if_lost()
        if self._closed.is_set():
            raise _create_closed_error()

        return executor

    def _claim_sandbox(self) -> _SandboxClaim:
        deadline = time.monotonic() + self._max_wait_seconds
        pause = _CLAIM_RETRY_INITIAL_PAUSE_SECONDS
        while True:
            try:
                response = requests.post(
                    f"{self._controller_url}/v1/claim",
                    json={"workspace_id": self._workspace_id},
                    timeout=_CLAIM_TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
            except requests.RequestException as error:
                problem = f"the sandbox controller did not answer: {error}"
            else:
                if response.status_code == 200:
                    return _parse_claim(response)
                problem = f"the sandbox controller answered {response.status_code}"
                if response.status_code != 429 and response.status_code < 500:
                    raise SandboxUnavailableError(
                        f"Could not reserve a custom Python sandbox: {problem}"
                    )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SandboxUnavailableError(
                    "No custom Python sandbox became available within "
                    f"{self._max_wait_seconds}s: {problem}"
                )
            if self._closed.wait(min(pause, remaining)):
                raise _create_closed_error()
            pause = min(2 * pause, _CLAIM_RETRY_MAX_PAUSE_SECONDS)

    def _release_sandbox(self, claim: _SandboxClaim) -> None:
        problem = None
        for attempt in range(_RELEASE_ATTEMPTS):
            if attempt > 0:
                time.sleep(_RELEASE_RETRY_PAUSE_SECONDS)
            try:
                response = requests.post(
                    f"{self._controller_url}/v1/release",
                    json={
                        "pod": claim.pod,
                        "claim_token": claim.claim_token,
                        "acquisition_id": claim.acquisition_id,
                    },
                    timeout=_RELEASE_TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
            except requests.RequestException as error:
                problem = str(error)
                continue
            # 404: the sandbox is gone. 409: it is no longer ours.
            if response.status_code < 300 or response.status_code in (404, 409):
                return
            problem = f"the sandbox controller answered {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break

        logger.warning(
            "Could not release custom Python sandbox %s: %s", claim.pod, problem
        )


class _SandboxExecutor(WebSocketModalExecutor):
    """Sends the calls of one run to the one sandbox reserved for it.

    Differs from the Modal executor in that another container is never good
    enough: the state of the run lives in the first one.
    """

    _FATAL_CONNECTION_ERRORS = (SandboxLostError, DynamicBlockError)
    _PEER_NAME = "custom Python sandbox"
    _SERVER_NAME = "custom Python sandbox"

    def __init__(
        self, claim: _SandboxClaim, workspace_id: str, closed: threading.Event
    ):
        super().__init__(workspace_id=workspace_id)
        self.workspace_id = workspace_id
        self.lost_reason: Optional[str] = None
        self._claim = claim
        self._closed = closed
        self._container_id: Optional[str] = None
        self._connect_timeout_seconds: float = WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS

    def raise_if_lost(self) -> None:
        if self.lost_reason is not None:
            raise SandboxLostError(self.lost_reason)

    def execute_remote(self, *args: Any, **kwargs: Any) -> BlockResult:
        try:
            return super().execute_remote(*args, **kwargs)
        finally:
            # A bad response also drops the connection. The executor exits when
            # a run has no client for long, so do not leave that to the next
            # call.
            if self._ws is None:
                with self._io_lock:
                    self._restore_connection()

    def end_run(self, run_id: str) -> None:
        """Let the executor drop the state of the run, if it is reachable.

        Called once ``_closed`` is set. When the connection is gone or fails,
        this connects one more time. Every step has a short timeout.
        """
        if not self._io_lock.acquire(timeout=_END_RUN_TIMEOUT_SECONDS):
            # A call, a heartbeat or a reconnect still uses the connection.
            logger.warning(
                "Custom Python sandbox %s did not end the run: its connection "
                "was still in use after %.1fs.",
                self._claim.pod,
                _END_RUN_TIMEOUT_SECONDS,
            )
            return
        try:
            if self._container_id is None or self.lost_reason is not None:
                return
            if self._ws is not None:
                try:
                    self._send_end_run(run_id)
                    return
                except Exception:
                    # Closed by the server, or broken without anybody noticing.
                    self._drop_ws_connection_locked()
            # All other connecting is refused by now, so these stay. The base
            # class connects without the retries, and without the refusal.
            self._connect_timeout_seconds = _END_RUN_TIMEOUT_SECONDS
            self._HANDSHAKE_REPLY_TIMEOUT_SECONDS = _END_RUN_TIMEOUT_SECONDS
            super()._connect(self.workspace_id)
            self._send_end_run(run_id)
        finally:
            self._io_lock.release()

    def _send_end_run(self, run_id: str) -> None:
        import msgpack

        self._ws.settimeout(_END_RUN_TIMEOUT_SECONDS)
        self._ws.send_binary(
            msgpack.packb({"_kind": "end_run", "run_id": run_id}, use_bin_type=True)
        )
        self._recv_reassembled(msgpack)

    def _ensure_execution_allowed(self, workspace: str) -> None:
        self.raise_if_lost()

    def _ensure_sending_allowed(self) -> None:
        # ``end_run`` takes the same lock after ``_closed`` is set, so no
        # request can follow it.
        if self._closed.is_set():
            raise _create_closed_error()

    def _get_ws_url(self, workspace_id: str) -> str:
        return _as_ws_endpoint_url(f"http://{self._claim.address}", workspace_id)

    def _get_connection_headers(self) -> Dict[str, str]:
        return {"X-Sandbox-Claim-Token": self._claim.claim_token}

    def _open_websocket(self, url: str, headers: Dict[str, str]) -> Any:
        import websocket as ws_lib

        address = urlsplit(url)
        connection = _open_tcp_socket(
            address.hostname, address.port, reply_timeout=self._connect_timeout_seconds
        )
        try:
            websocket = ws_lib.create_connection(
                url,
                header=[f"{k}: {v}" for k, v in headers.items()],
                timeout=self._connect_timeout_seconds,
                redirect_limit=0,
                socket=connection,
            )
        except BaseException:
            connection.close()
            raise

        return websocket

    def _close_websocket(self, websocket: Any) -> None:
        # ``close()`` waits for the peer's answer, which a dead one never sends.
        websocket.shutdown()

    def _connect(self, workspace_id: str) -> None:
        self.raise_if_lost()
        problem: Optional[Exception] = None
        for attempt in range(_CONNECT_ATTEMPTS):
            if attempt > 0:
                self._closed.wait(_RECONNECT_PAUSE_SECONDS)
            if self._closed.is_set():
                raise _create_closed_error()
            try:
                super()._connect(workspace_id)
                if self._closed.is_set():
                    # ``close()`` did not wait for this connection, and the
                    # sandbox may serve somebody else by now.
                    self._drop_ws_connection_locked()
                    self._keepalive_stop.set()
                    raise _create_closed_error()
                return
            except (SandboxLostError, DynamicBlockError):
                raise
            except Exception as error:
                problem = error
                logger.warning(
                    "Could not connect to custom Python sandbox %s (attempt %d/%d): %s",
                    self._claim.pod,
                    attempt + 1,
                    _CONNECT_ATTEMPTS,
                    error,
                )

        raise self._mark_lost(
            f"{_CONNECT_ATTEMPTS} attempts to connect to it failed: {problem}"
        )

    def _handshake(self) -> None:
        super()._handshake()
        container_id = self._server.container_id
        if not self._server.runs or container_id is None:
            raise DynamicBlockError(
                public_message="The custom Python sandbox runs an image that is too "
                "old to keep the state of a run.",
                context="custom_python_sandbox | handshake",
            )
        if self._container_id is None:
            self._container_id = container_id
        if container_id != self._container_id:
            raise self._mark_lost("another container answers at its address")

    def _get_idle_release_seconds(self) -> float:
        return 0

    def _on_keepalive_connection_dropped(self) -> None:
        self._restore_connection()

    def _restore_connection(self) -> None:
        """Reconnect outside of a call. Caller must hold ``_io_lock``."""
        if (
            self._ws is not None
            or self._container_id is None
            or self.lost_reason is not None
            or self._closed.is_set()
        ):
            return
        try:
            self._connect(self.workspace_id)
        except Exception as error:
            # The next call reports it.
            logger.warning(
                "Could not restore the connection to custom Python sandbox %s: %s",
                self._claim.pod,
                error,
            )

    def _create_delivery_error(self, public_message: str, context: str) -> Exception:
        # Whether the block ran is unknown, and so is the state of the run.
        return self._mark_lost(public_message)

    def _mark_lost(self, reason: str) -> SandboxLostError:
        self.lost_reason = (
            f"The sandbox reserved for the custom Python blocks of this run is lost: "
            f"{reason}"
        )

        return SandboxLostError(self.lost_reason)


def _parse_claim(response: requests.Response) -> _SandboxClaim:
    # The error must not carry the body: it contains the claim token.
    try:
        body = response.json()
        claim = _SandboxClaim(
            pod=body["pod"],
            address=body["address"],
            acquisition_id=body["acquisition_id"],
            claim_token=body["claim_token"],
        )
    except (ValueError, KeyError, TypeError):
        claim = None
    if claim is None or not all(
        isinstance(value, str) and value
        for value in (claim.pod, claim.address, claim.claim_token)
    ):
        raise SandboxUnavailableError(
            "Could not reserve a custom Python sandbox: the sandbox controller "
            "answered with an incomplete claim"
        )

    return claim


def _open_tcp_socket(
    host: str, port: int, reply_timeout: float = WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS
) -> socket.socket:
    connection = socket.create_connection(
        (host, port), timeout=_TCP_CONNECT_TIMEOUT_SECONDS
    )
    try:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _enable_keepalive(connection)
        # Connecting is quick or fails, but a busy sandbox may take a while to
        # answer the handshake.
        connection.settimeout(reply_timeout)
    except BaseException:
        connection.close()
        raise

    return connection


def _enable_keepalive(connection: socket.socket) -> None:
    options = [(socket.SOL_SOCKET, "SO_KEEPALIVE", 1)] + [
        (socket.IPPROTO_TCP, name, value)
        for name, value in _TCP_KEEPALIVE_OPTIONS.items()
    ]
    for level, name, value in options:
        option = getattr(socket, name, None)
        if option is None:
            continue

        try:
            connection.setsockopt(level, option, value)
        except OSError as error:
            # The connection works without it.
            logger.warning(
                "Could not set %s on the connection to the custom Python "
                "sandbox (%s); noticing a dead sandbox may be slower.",
                name,
                error,
            )


def _create_closed_error() -> DynamicBlockError:
    return DynamicBlockError(
        public_message="The custom Python sandbox of this run is already closed.",
        context="custom_python_sandbox | closed",
    )
