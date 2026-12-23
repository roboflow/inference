import logging
import os
import signal
import socket
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Process, Queue
from queue import Empty
from socketserver import BaseRequestHandler, BaseServer
from threading import Lock, Thread
from types import FrameType
from typing import Any, Deque, Dict, List, Optional
from uuid import uuid4

import psutil
from streamvision.camera.video_source import StreamState
from streamvision.stream.configuration import get_configuration
from streamvision.stream.environment import (
    STREAM_MANAGER_HOST,
    STREAM_MANAGER_MAX_ACTIVE_PIPELINES,
    STREAM_MANAGER_MAX_RAM_MB,
    STREAM_MANAGER_PORT,
    STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE,
    STREAM_MANAGER_SOCKET_TIMEOUT,
)
from streamvision.stream.pipeline import INFERENCE_THREAD_FINISHED_EVENT
from streamvision.stream_manager.manager_app.bootstrap import PipelineManagerProcess
from streamvision.stream_manager.manager_app.communication import (
    receive_socket_data,
    send_data_trough_socket,
)
from streamvision.stream_manager.manager_app.entities import (
    PIPELINE_ID_KEY,
    REPORT_KEY,
    SOURCES_METADATA_KEY,
    STATE_KEY,
    STATUS_KEY,
    TYPE_KEY,
    VIDEO_SOURCE_STATUS_UPDATES_KEY,
    CommandType,
    ErrorType,
    OperationStatus,
)
from streamvision.stream_manager.manager_app.errors import MalformedPayloadError
from streamvision.stream_manager.manager_app.host import (
    PipelineHostDescriptor,
    import_attribute,
    resolve_host_descriptor,
)
from streamvision.stream_manager.manager_app.inference_pipeline_manager import (
    InferencePipelineManager,
)
from streamvision.stream_manager.manager_app.serialisation import (
    describe_error,
    prepare_error_response,
    prepare_response,
)
from streamvision.stream_manager.manager_app.tcp_server import RoboflowTCPServer

logger = logging.getLogger(__name__)


@dataclass
class ManagedInferencePipeline:
    pipeline_id: str
    pipeline_manager: Process
    command_queue: Queue
    responses_queue: Queue
    operation_lock: Lock
    is_idle: bool
    ram_usage_queue: Deque = field(
        default_factory=lambda: deque(
            maxlen=min(max(STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE, 10), 10)
        )
    )
    is_terminating: bool = False


PROCESSES_TABLE: Dict[str, ManagedInferencePipeline] = {}
PROCESSES_TABLE_LOCK = Lock()
HEADER_SIZE = 4
SOCKET_BUFFER_SIZE = 16384
RESPONSES_QUEUE_POLL_INTERVAL = 1.0
# STREAM_MANAGER_HOST/PORT/SOCKET_TIMEOUT have no `env.py` counterpart; resolved here.
HOST = (
    STREAM_MANAGER_HOST
    if STREAM_MANAGER_HOST is not None
    else os.getenv("STREAM_MANAGER_HOST", "127.0.0.1")
)
PORT = (
    STREAM_MANAGER_PORT
    if STREAM_MANAGER_PORT is not None
    else int(os.getenv("STREAM_MANAGER_PORT", "7070"))
)
SOCKET_TIMEOUT = (
    STREAM_MANAGER_SOCKET_TIMEOUT
    if STREAM_MANAGER_SOCKET_TIMEOUT is not None
    else float(os.getenv("STREAM_MANAGER_SOCKET_TIMEOUT", "5.0"))
)


class InferencePipelinesManagerHandler(BaseRequestHandler):
    def __init__(
        self,
        request: socket.socket,
        client_address: Any,
        server: BaseServer,
        processes_table: Dict[str, ManagedInferencePipeline],
        host_descriptor: PipelineHostDescriptor,
    ):
        self._processes_table = processes_table  # in this case it's required to set the state of class before superclass init - as it invokes ()
        self._host_descriptor = host_descriptor
        super().__init__(request, client_address, server)

    def handle(self) -> None:
        pipeline_id: Optional[str] = None
        request_id = str(uuid4())
        try:
            data = receive_socket_data(
                source=self.request,
                header_size=HEADER_SIZE,
                buffer_size=SOCKET_BUFFER_SIZE,
            )
            data[TYPE_KEY] = CommandType(data[TYPE_KEY])
            if data[TYPE_KEY] is CommandType.LIST_PIPELINES:
                return self._list_pipelines(request_id=request_id)
            if data[TYPE_KEY] is CommandType.INIT:
                return self._initialise_pipeline(request_id=request_id, command=data)
            if data[TYPE_KEY] is CommandType.WEBRTC:
                return self._start_webrtc(request_id=request_id, command=data)
            pipeline_id = data[PIPELINE_ID_KEY]
            if data[TYPE_KEY] is CommandType.TERMINATE:
                self._terminate_pipeline(
                    request_id=request_id, pipeline_id=pipeline_id, command=data
                )
            else:
                response = handle_command(
                    processes_table=self._processes_table,
                    request_id=request_id,
                    pipeline_id=pipeline_id,
                    command=data,
                )
                serialised_response = prepare_response(
                    request_id=request_id, response=response, pipeline_id=pipeline_id
                )
                send_data_trough_socket(
                    target=self.request,
                    header_size=HEADER_SIZE,
                    data=serialised_response,
                    request_id=request_id,
                    pipeline_id=pipeline_id,
                )
        except (KeyError, ValueError, MalformedPayloadError) as error:
            logger.error(
                f"Invalid payload in processes manager. error={error} request_id={request_id}..."
            )
            payload = prepare_error_response(
                request_id=request_id,
                error=error,
                error_type=ErrorType.INVALID_PAYLOAD,
                pipeline_id=pipeline_id,
            )
            send_data_trough_socket(
                target=self.request,
                header_size=HEADER_SIZE,
                data=payload,
                request_id=request_id,
                pipeline_id=pipeline_id,
            )
        except Exception as error:
            logger.error(
                f"Internal error in processes manager. error={error} request_id={request_id}..."
            )
            payload = prepare_error_response(
                request_id=request_id,
                error=error,
                error_type=ErrorType.INTERNAL_ERROR,
                pipeline_id=pipeline_id,
            )
            send_data_trough_socket(
                target=self.request,
                header_size=HEADER_SIZE,
                data=payload,
                request_id=request_id,
                pipeline_id=pipeline_id,
            )

    def _list_pipelines(self, request_id: str) -> None:
        serialised_response = prepare_response(
            request_id=request_id,
            response={
                "pipelines": [
                    k for k, v in self._processes_table.items() if not v.is_idle
                ],
                STATUS_KEY: OperationStatus.SUCCESS,
            },
            pipeline_id=None,
        )
        send_data_trough_socket(
            target=self.request,
            header_size=HEADER_SIZE,
            data=serialised_response,
            request_id=request_id,
        )

    def _initialise_pipeline(self, request_id: str, command: dict) -> None:
        managed_pipeline = get_or_spawn_pipeline_process(
            processes_table=self._processes_table,
            host_descriptor=self._host_descriptor,
        )
        with managed_pipeline.operation_lock:
            managed_pipeline.command_queue.put((request_id, command))
            response = get_response_ignoring_thrash(
                responses_queue=managed_pipeline.responses_queue,
                matching_request_id=request_id,
                pipeline_process=managed_pipeline.pipeline_manager,
                pipeline_id=managed_pipeline.pipeline_id,
            )
        serialised_response = prepare_response(
            request_id=request_id,
            response=response,
            pipeline_id=managed_pipeline.pipeline_id,
        )
        send_data_trough_socket(
            target=self.request,
            header_size=HEADER_SIZE,
            data=serialised_response,
            request_id=request_id,
            pipeline_id=managed_pipeline.pipeline_id,
        )

    def _start_webrtc(self, request_id: str, command: dict):
        managed_pipeline = get_or_spawn_pipeline_process(
            processes_table=self._processes_table,
            host_descriptor=self._host_descriptor,
        )
        with managed_pipeline.operation_lock:
            managed_pipeline.command_queue.put((request_id, command))
            response = get_response_ignoring_thrash(
                responses_queue=managed_pipeline.responses_queue,
                matching_request_id=request_id,
                pipeline_process=managed_pipeline.pipeline_manager,
                pipeline_id=managed_pipeline.pipeline_id,
            )
        serialised_response = prepare_response(
            request_id=request_id,
            response=response,
            pipeline_id=managed_pipeline.pipeline_id,
        )
        send_data_trough_socket(
            target=self.request,
            header_size=HEADER_SIZE,
            data=serialised_response,
            request_id=request_id,
            pipeline_id=managed_pipeline.pipeline_id,
        )

    def _terminate_pipeline(
        self, request_id: str, pipeline_id: str, command: dict
    ) -> None:
        with PROCESSES_TABLE_LOCK:
            # signal termination to avoid deadlock with health check
            pipeline = self._processes_table[pipeline_id]
            pipeline.is_terminating = True
        try:
            response = handle_command(
                processes_table=self._processes_table,
                request_id=request_id,
                pipeline_id=pipeline_id,
                command=command,
            )
            if response[STATUS_KEY] is OperationStatus.SUCCESS:
                logger.info(
                    f"Joining inference pipeline. pipeline_id={pipeline_id} request_id={request_id}"
                )
                join_inference_pipeline(
                    processes_table=self._processes_table, pipeline_id=pipeline_id
                )
                logger.info(
                    f"Joined inference pipeline. pipeline_id={pipeline_id} request_id={request_id}"
                )
                with PROCESSES_TABLE_LOCK:
                    # termination ended
                    if pipeline_id not in self._processes_table:
                        logger.warning(
                            f"Pipeline {pipeline_id} already removed from processes table."
                        )
                    else:
                        pipeline = self._processes_table[pipeline_id]
                        pipeline.is_terminating = False
        finally:
            with PROCESSES_TABLE_LOCK:
                # health check never reaps pipelines marked as terminating
                if pipeline_id in self._processes_table:
                    self._processes_table[pipeline_id].is_terminating = False
        serialised_response = prepare_response(
            request_id=request_id, response=response, pipeline_id=pipeline_id
        )
        send_data_trough_socket(
            target=self.request,
            header_size=HEADER_SIZE,
            data=serialised_response,
            request_id=request_id,
            pipeline_id=pipeline_id,
        )


def handle_command(
    processes_table: Dict[str, ManagedInferencePipeline],
    request_id: str,
    pipeline_id: str,
    command: dict,
) -> dict:
    if pipeline_id not in processes_table:
        return describe_error(
            exception=None,
            error_type=ErrorType.NOT_FOUND,
            public_error_message=f"Could not find InferencePipeline with id={pipeline_id}.",
        )
    managed_pipeline = processes_table[pipeline_id]
    with managed_pipeline.operation_lock:
        managed_pipeline.command_queue.put((request_id, command))
        return get_response_ignoring_thrash(
            responses_queue=managed_pipeline.responses_queue,
            matching_request_id=request_id,
            pipeline_process=managed_pipeline.pipeline_manager,
            pipeline_id=pipeline_id,
        )


def get_response_ignoring_thrash(
    responses_queue: Queue,
    matching_request_id: str,
    *,
    pipeline_process: Optional[Process] = None,
    pipeline_id: Optional[str] = None,
) -> dict:
    """Wait for the response to a request, dropping responses to other requests.

    Args:
        responses_queue: Queue of ``(request_id, response)`` tuples.
        matching_request_id: Id of the request whose response is awaited.
        pipeline_process: Process expected to answer; the wait ends once it is dead.
            Without it the wait never ends.
        pipeline_id: Id of the pipeline, used in the error message.

    Returns:
        The matching response, or a ``NOT_FOUND`` error description when
        ``pipeline_process`` died without answering.
    """
    while True:
        try:
            response = responses_queue.get(timeout=RESPONSES_QUEUE_POLL_INTERVAL)
        except Empty:
            if pipeline_process is None or pipeline_process.is_alive():
                continue

            try:
                # A response written right before the process died is still delivered.
                response = responses_queue.get_nowait()
            except Empty:
                not_running_error = describe_error(
                    exception=None,
                    error_type=ErrorType.NOT_FOUND,
                    public_error_message=(
                        f"InferencePipeline with id={pipeline_id} is not running."
                    ),
                )
                return not_running_error

        if response[0] == matching_request_id:
            return response[1]
        logger.warning(
            f"Dropping response for request_id={response[0]} with payload={response[1]}"
        )


def execute_termination(
    signal_number: int,
    frame: FrameType,
    processes_table: Dict[str, ManagedInferencePipeline],
) -> None:
    with PROCESSES_TABLE_LOCK:
        pipeline_ids = list(processes_table.keys())
        for pipeline_id in pipeline_ids:
            managed_pipeline = processes_table[pipeline_id]
            # SIGTERM lets the pipeline process drain its pipeline and close its host.
            logger.info(f"Terminating pipeline: {pipeline_id}")
            managed_pipeline.pipeline_manager.terminate()
            logger.info(f"Pipeline: {pipeline_id} terminated.")
            logger.info(f"Joining pipeline: {pipeline_id}")
            managed_pipeline.pipeline_manager.join()
            logger.info(f"Pipeline: {pipeline_id} joined.")
            managed_pipeline.command_queue.close()
            managed_pipeline.responses_queue.close()
        logger.info("Termination handler completed.")
        sys.exit(0)


def join_inference_pipeline(
    processes_table: Dict[str, ManagedInferencePipeline], pipeline_id: str
) -> None:
    inference_pipeline_manager = processes_table[pipeline_id].pipeline_manager
    inference_pipeline_manager.join()
    del processes_table[pipeline_id]


def check_process_health() -> None:
    while True:
        total_ram_usage: int = _get_current_process_ram_usage_mb()
        with PROCESSES_TABLE_LOCK:
            for pipeline_id, managed_pipeline in list(PROCESSES_TABLE.items()):
                process = managed_pipeline.pipeline_manager
                process_ram_usage_mb = _get_process_memory_usage_mb(process=process)
                managed_pipeline.ram_usage_queue.append(process_ram_usage_mb)

                if managed_pipeline.is_terminating:
                    # skip pipelines that are receiving a termination command
                    continue

                if not process.is_alive():
                    logger.warning(
                        "Process for pipeline_id=%s is not alive. Terminating...",
                        pipeline_id,
                    )
                    process.terminate()
                    process.join()
                    del PROCESSES_TABLE[pipeline_id]
                    continue

                total_ram_usage += process_ram_usage_mb
                if (
                    STREAM_MANAGER_MAX_RAM_MB is not None
                    and total_ram_usage > STREAM_MANAGER_MAX_RAM_MB
                ):
                    logger.warning(
                        "Process for pipeline_id=%s is above RAM limit.", pipeline_id
                    )

                if managed_pipeline.is_idle:
                    # skipping idle pipelines in status probing
                    continue
                command = {
                    TYPE_KEY: CommandType.STATUS,
                    PIPELINE_ID_KEY: pipeline_id,
                }
                response = handle_command(
                    processes_table=PROCESSES_TABLE,
                    request_id=uuid.uuid4().hex,
                    pipeline_id=pipeline_id,
                    command=command,
                )
                if (
                    REPORT_KEY not in response
                    or SOURCES_METADATA_KEY not in response[REPORT_KEY]
                ):
                    continue
                all_sources_statues = set(
                    source_metadata[STATE_KEY]
                    for source_metadata in response[REPORT_KEY][SOURCES_METADATA_KEY]
                    if STATE_KEY in source_metadata
                )
                if not all_sources_statues:
                    continue
                if all_sources_statues.issubset({StreamState.ENDED, StreamState.ERROR}):
                    total_ram_usage -= process_ram_usage_mb
                    logger.info(
                        "All sources depleted in pipeline %s, terminating", pipeline_id
                    )

                    status_updates = response[REPORT_KEY].get(
                        VIDEO_SOURCE_STATUS_UPDATES_KEY, []
                    )
                    pipeline_status_updates = [
                        s
                        for s in status_updates
                        if s["context"] == "inference_pipeline"
                    ]
                    if not pipeline_status_updates:
                        continue

                    if (
                        pipeline_status_updates[-1]["event_type"]
                        == INFERENCE_THREAD_FINISHED_EVENT
                    ):
                        # pipeline was already terminated
                        process.terminate()
                        process.join()
                        del PROCESSES_TABLE[pipeline_id]
                        continue

                    command = {
                        TYPE_KEY: CommandType.TERMINATE,
                        PIPELINE_ID_KEY: pipeline_id,
                    }
                    response = handle_command(
                        processes_table=PROCESSES_TABLE,
                        request_id=uuid.uuid4().hex,
                        pipeline_id=pipeline_id,
                        command=command,
                    )
                    if not response.get(STATUS_KEY) == "success":
                        logger.error(
                            "Malformed response returned by termination command, '%s'",
                            response,
                        )
                        continue
                    process.join()
                    del PROCESSES_TABLE[pipeline_id]
        time.sleep(1)


def _get_current_process_ram_usage_mb() -> int:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def get_or_spawn_pipeline_process(
    processes_table: Dict[str, ManagedInferencePipeline],
    *,
    host_descriptor: PipelineHostDescriptor,
) -> ManagedInferencePipeline:
    with PROCESSES_TABLE_LOCK:
        idle_pipelines = get_idle_pipelines_id(processes_table=processes_table)
        if len(idle_pipelines) > 0:
            chosen_pipeline = processes_table[idle_pipelines[0]]
            chosen_pipeline.is_idle = False
            return chosen_pipeline

        if len(processes_table) >= STREAM_MANAGER_MAX_ACTIVE_PIPELINES:
            raise Exception(
                "Cannot spawn new pipeline due to active pipelines limit,"
                f" current number of pipelines: {len(processes_table)},"
                f" max: {STREAM_MANAGER_MAX_ACTIVE_PIPELINES}"
            )

        current_ram_usage = (
            sum(
                (
                    managed_pipeline.ram_usage_queue[-1]
                    if managed_pipeline.ram_usage_queue
                    else 0
                )
                for managed_pipeline in processes_table.values()
            )
            + _get_current_process_ram_usage_mb()
        )
        # Pipelines spawned since the last health sweep have no RAM samples yet.
        highest_pipeline_ram_usage = max(
            (
                max(managed_pipeline.ram_usage_queue, default=0)
                for managed_pipeline in processes_table.values()
            ),
            default=0,
        )

        if (
            STREAM_MANAGER_MAX_RAM_MB is not None
            and current_ram_usage + highest_pipeline_ram_usage
            > STREAM_MANAGER_MAX_RAM_MB
        ):
            raise Exception(
                "Cannot spawn new pipeline due to insufficient RAM,"
                f" current RAM usage: {current_ram_usage}MB,"
                f" predicted RAM required to spawn new pipeline: {highest_pipeline_ram_usage}MB,"
                f" max: {STREAM_MANAGER_MAX_RAM_MB}MB"
            )
        new_pipeline_id = spawn_managed_pipeline_process(
            processes_table=processes_table,
            mark_as_idle=False,
            host_descriptor=host_descriptor,
        )
        return processes_table[new_pipeline_id]


def ensure_idle_pipelines_warmed_up(
    expected_warmed_up_pipelines: int,
    *,
    host_descriptor: PipelineHostDescriptor,
) -> None:
    while True:
        with PROCESSES_TABLE_LOCK:
            idle_pipelines = len(get_idle_pipelines_id(processes_table=PROCESSES_TABLE))
            # The warm pool must not push past the same limit get_or_spawn enforces.
            if (
                idle_pipelines < expected_warmed_up_pipelines
                and len(PROCESSES_TABLE) < STREAM_MANAGER_MAX_ACTIVE_PIPELINES
            ):
                _ = spawn_managed_pipeline_process(
                    processes_table=PROCESSES_TABLE,
                    host_descriptor=host_descriptor,
                )
        time.sleep(5)


def get_idle_pipelines_id(
    processes_table: Dict[str, ManagedInferencePipeline],
) -> List[str]:
    return [
        pipeline_id
        for pipeline_id, managed_pipeline in processes_table.items()
        if managed_pipeline.is_idle
    ]


def spawn_managed_pipeline_process(
    processes_table: Dict[str, ManagedInferencePipeline],
    mark_as_idle: bool = True,
    *,
    host_descriptor: PipelineHostDescriptor,
) -> str:
    logger.info(
        f"Spawning new managed InferencePipeline process. Idle flag: {mark_as_idle}"
    )
    pipeline_id = str(uuid4())
    command_queue = Queue()
    responses_queue = Queue()
    # Imports the pipeline runtime only after installing config; safe under any start.
    inference_pipeline_manager = PipelineManagerProcess(
        pipeline_id=pipeline_id,
        command_queue=command_queue,
        responses_queue=responses_queue,
        configuration=get_configuration(),
        host_descriptor=host_descriptor,
        manager_class=(
            f"{InferencePipelineManager.__module__}:"
            f"{InferencePipelineManager.__qualname__}"
        ),
    )
    inference_pipeline_manager.start()
    processes_table[pipeline_id] = ManagedInferencePipeline(
        pipeline_id=pipeline_id,
        pipeline_manager=inference_pipeline_manager,
        command_queue=command_queue,
        responses_queue=responses_queue,
        operation_lock=Lock(),
        is_idle=mark_as_idle,
    )
    processes_table[pipeline_id].ram_usage_queue.append(
        _get_process_memory_usage_mb(process=inference_pipeline_manager)
    )
    logger.info(f"Spawned new InferencePipeline process with id: {pipeline_id}")
    return pipeline_id


def _get_process_memory_usage_mb(process: Process) -> int:
    try:
        return psutil.Process(process.pid).memory_info().rss / (1024 * 1024)
    except psutil.NoSuchProcess:
        return 0


def start(
    expected_warmed_up_pipelines: int = 0,
    host_descriptor: Optional[PipelineHostDescriptor] = None,
    ready_event=None,
) -> None:
    """Run the stream manager in this process until it is terminated.

    Args:
        expected_warmed_up_pipelines: Number of idle pipeline processes kept ready.
        ready_event: Optional startup notification for the owner process.
        host_descriptor: Descriptor of the pipeline host; the default installed
            for this process is used when `None`.

    Raises:
        PipelineHostNotConfiguredError: No descriptor was passed or installed.
    """
    host_descriptor = resolve_host_descriptor(host_descriptor)
    # Fails fast on a bad descriptor; forked pipelines inherit this import.
    import_attribute(host_descriptor.factory)

    signal.signal(
        signal.SIGINT, partial(execute_termination, processes_table=PROCESSES_TABLE)
    )
    signal.signal(
        signal.SIGTERM, partial(execute_termination, processes_table=PROCESSES_TABLE)
    )

    with RoboflowTCPServer(
        server_address=(HOST, PORT),
        handler_class=partial(
            InferencePipelinesManagerHandler,
            processes_table=PROCESSES_TABLE,
            host_descriptor=host_descriptor,
        ),
        socket_operations_timeout=SOCKET_TIMEOUT,
    ) as tcp_server:
        # check process health in daemon thread
        Thread(target=check_process_health, daemon=True).start()

        # keep expected number of processes ready for processing
        Thread(
            target=partial(
                ensure_idle_pipelines_warmed_up,
                expected_warmed_up_pipelines=expected_warmed_up_pipelines,
                host_descriptor=host_descriptor,
            ),
            daemon=True,
        ).start()

        logger.info(
            f"Inference Pipeline Processes Manager is ready to accept connections at {(HOST, PORT)}"
        )
        if ready_event is not None:
            ready_event.set()
        tcp_server.serve_forever()


if __name__ == "__main__":
    start()
