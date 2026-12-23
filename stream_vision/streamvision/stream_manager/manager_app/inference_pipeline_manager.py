import asyncio
import json
import logging
import os
import signal
import threading
import time
from dataclasses import asdict
from functools import partial
from multiprocessing import Process, Queue
from queue import Empty
from types import FrameType
from typing import Any, Dict, Optional, Tuple

import cv2 as cv
import numpy as np
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.serializers import serialise_sv_detections
from roboflow_workflows.errors import WorkflowSyntaxError
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPIConnectionError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPITimeoutError,
)
from streamvision.camera.entities import VideoFrame
from streamvision.camera.exceptions import StreamOperationNotAllowedError
from streamvision.stream.environment import (
    ENABLE_WORKFLOWS_PROFILING,
    WORKFLOWS_PROFILER_BUFFER_SIZE,
)
from streamvision.stream.exceptions import MissingApiKeyError
from streamvision.stream.pipeline import InferencePipeline, build_workflows_profiler
from streamvision.stream.sinks import InMemoryBufferSink, multi_sink
from streamvision.stream.support.async_queue import Queue as SyncAsyncQueue
from streamvision.stream.utils import materialise_video_frame_for_sink
from streamvision.stream.watchdog import BasePipelineWatchDog, PipelineWatchDog
from streamvision.stream_manager.manager_app.entities import (
    STATUS_KEY,
    TYPE_KEY,
    CommandType,
    ErrorType,
    InitialisePipelinePayload,
    InitialiseWebRTCPipelinePayload,
    OperationStatus,
    WorkflowConfiguration,
)
from streamvision.stream_manager.manager_app.host import (
    PipelineHost,
    PipelineHostDescriptor,
    create_pipeline_host,
    resolve_host_descriptor,
)
from streamvision.stream_manager.manager_app.result_serialization import (
    serialise_single_workflow_result_element,
)
from streamvision.stream_manager.manager_app.serialisation import describe_error
from streamvision.stream_manager.manager_app.webrtc import (
    RTCPeerConnectionWithFPS,
    WebRTCPipelineWatchDog,
    WebRTCVideoFrameProducer,
    get_frame_from_workflow_output,
    init_rtc_peer_connection,
)

logger = logging.getLogger(__name__)

PIPELINE_DRAIN_TIMEOUT = 10.0
PIPELINE_DRAIN_RETRY_INTERVAL = 0.05


def ignore_signal(signal_number: int, frame: FrameType) -> None:
    pid = os.getpid()
    logger.info(
        f"Ignoring signal {signal_number} in InferencePipelineManager in process:{pid}"
    )


class InferencePipelineManager(Process):
    @classmethod
    def init(
        cls,
        pipeline_id: str,
        command_queue: Queue,
        responses_queue: Queue,
        host_descriptor: Optional[PipelineHostDescriptor] = None,
    ) -> "InferencePipelineManager":
        return cls(
            pipeline_id=pipeline_id,
            command_queue=command_queue,
            responses_queue=responses_queue,
            host_descriptor=host_descriptor,
        )

    def __init__(
        self,
        pipeline_id: str,
        command_queue: Queue,
        responses_queue: Queue,
        host_descriptor: Optional[PipelineHostDescriptor] = None,
    ):
        super().__init__()
        self._pipeline_id = pipeline_id
        self._command_queue = command_queue
        self._responses_queue = responses_queue
        self._host_descriptor = resolve_host_descriptor(host_descriptor)
        # Built on first initialisation; closed by `run()` after draining the pipeline.
        self._host: Optional[PipelineHost] = None
        self._inference_pipeline: Optional[InferencePipeline] = None
        self._watchdog: Optional[PipelineWatchDog] = None
        self._serialize_result = serialise_single_workflow_result_element
        self._stop = False
        self._buffer_sink: Optional[InMemoryBufferSink] = None
        self._last_consume_time = (
            time.monotonic()
        )  # Track last consume time for the pipeline
        self._consumption_timeout: Optional[float] = (
            None  # Track zero consume timeout for the pipeline
        )

    def run(self) -> None:
        signal.signal(signal.SIGINT, ignore_signal)
        signal.signal(signal.SIGTERM, self._handle_termination_signal)

        try:
            while not self._stop:
                self._check_pipeline_timeout()
                # Handle commands from the queue
                try:
                    command: Optional[Tuple[str, dict]] = self._command_queue.get(
                        timeout=1
                    )
                except Empty:
                    continue
                if command is None:
                    break
                request_id, payload = command
                self._handle_command(request_id=request_id, payload=payload)
        finally:
            self._release_pipeline_resources()

    def _check_pipeline_timeout(self) -> None:
        if self._inference_pipeline and self._consumption_timeout is not None:
            time_since_last_consume = time.monotonic() - self._last_consume_time
            if time_since_last_consume > self._consumption_timeout:
                logger.info("Terminating pipeline due to zero consume timeout...")
                try:
                    pid = os.getpid()
                    logger.info(
                        f"Terminating pipeline due to timeout (no consumption):{pid}..."
                    )
                    if self._inference_pipeline is not None:
                        self._execute_termination()
                    self._stop = True
                    self._command_queue.put(None)
                    logger.info(f"Timeout Termination successful in process:{pid}...")
                except Exception as error:
                    logger.warning(
                        f"Could not terminate pipeline gracefully. Error: {error}"
                    )

    def _handle_command(self, request_id: str, payload: dict) -> None:
        try:
            logger.info(f"Processing request={request_id}...")
            command_type = CommandType(payload[TYPE_KEY])
            if command_type is CommandType.INIT:
                return self._initialise_pipeline(request_id=request_id, payload=payload)
            if command_type is CommandType.WEBRTC:
                return self._start_webrtc(request_id=request_id, payload=payload)
            if command_type is CommandType.TERMINATE:
                return self._terminate_pipeline(request_id=request_id)
            if command_type is CommandType.MUTE:
                return self._mute_pipeline(request_id=request_id)
            if command_type is CommandType.RESUME:
                return self._resume_pipeline(request_id=request_id)
            if command_type is CommandType.STATUS:
                return self._get_pipeline_status(request_id=request_id)
            if command_type is CommandType.CONSUME_RESULT:
                return self._consume_results(request_id=request_id, payload=payload)
            raise NotImplementedError(
                f"Command type `{command_type}` cannot be handled"
            )
        except KeyError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Invalid command sent to InferencePipeline manager - malformed payload",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        except NotImplementedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message=f"Invalid command sent to InferencePipeline manager - {error}",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        except Exception as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Unknown internal error. Raise this issue providing as "
                "much of a context as possible: https://github.com/roboflow/inference/issues",
                error_type=ErrorType.INTERNAL_ERROR,
            )

    def _initialise_pipeline(self, request_id: str, payload: dict) -> None:
        started = False
        try:
            self._watchdog = BasePipelineWatchDog()
            parsed_payload = InitialisePipelinePayload.model_validate(payload)
            buffer_sink = InMemoryBufferSink.init(
                queue_size=parsed_payload.sink_configuration.results_buffer_size,
            )
            self._buffer_sink = buffer_sink
            workflow_arguments = self._prepare_workflow(
                processing_configuration=parsed_payload.processing_configuration,
                api_key=parsed_payload.api_key,
                workflow_version_id=parsed_payload.processing_configuration.workflow_version_id,
            )
            self._inference_pipeline = self._build_pipeline(
                video_reference=parsed_payload.video_configuration.video_reference,
                **workflow_arguments,
                workflow_id=parsed_payload.processing_configuration.workflow_id,
                image_input_name=parsed_payload.processing_configuration.image_input_name,
                workflows_parameters=parsed_payload.processing_configuration.workflows_parameters,
                disable_sinks=parsed_payload.processing_configuration.disable_sinks,
                on_prediction=self._buffer_sink.on_prediction,
                max_fps=parsed_payload.video_configuration.max_fps,
                watchdog=self._watchdog,
                source_buffer_filling_strategy=parsed_payload.video_configuration.source_buffer_filling_strategy,
                source_buffer_consumption_strategy=parsed_payload.video_configuration.source_buffer_consumption_strategy,
                video_source_properties=parsed_payload.video_configuration.video_source_properties,
                workflows_thread_pool_workers=parsed_payload.processing_configuration.workflows_thread_pool_workers,
                execution_engine_thread_pool_workers=parsed_payload.processing_configuration.execution_engine_thread_pool_workers,
                cancel_thread_pool_tasks_on_exit=parsed_payload.processing_configuration.cancel_thread_pool_tasks_on_exit,
                video_metadata_input_name=parsed_payload.processing_configuration.video_metadata_input_name,
                batch_collection_timeout=parsed_payload.video_configuration.batch_collection_timeout,
                decoding_buffer_size=parsed_payload.decoding_buffer_size,
                predictions_queue_size=parsed_payload.predictions_queue_size,
            )
            self._consumption_timeout = parsed_payload.consumption_timeout
            self._last_consume_time = time.monotonic()
            self._inference_pipeline.start(use_main_thread=False)
            started = True
            self._responses_queue.put(
                (request_id, {STATUS_KEY: OperationStatus.SUCCESS})
            )
            logger.info(f"Pipeline initialised. request_id={request_id}...")
        except (
            ValidationError,
            MissingApiKeyError,
            KeyError,
            NotImplementedError,
        ) as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Could not decode InferencePipeline initialisation command payload.",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        except RoboflowAPINotAuthorizedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Invalid API key used or API key is missing. "
                "Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key",
                error_type=ErrorType.AUTHORISATION_ERROR,
            )
        except RoboflowAPINotNotFoundError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Requested Roboflow resources (models / workflows etc.) not available or "
                "wrong API key used.",
                error_type=ErrorType.NOT_FOUND,
            )
        except RoboflowAPITimeoutError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Timed out connecting to Roboflow API during pipeline initialisation. "
                "Set ROBOFLOW_API_REQUEST_TIMEOUT to control the timeout.",
                error_type=ErrorType.OPERATION_ERROR,
            )
        except RoboflowAPIConnectionError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Could not connect to Roboflow API during pipeline initialisation. "
                "Check network connectivity.",
                error_type=ErrorType.OPERATION_ERROR,
            )
        except WorkflowSyntaxError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Provided workflow configuration is not valid.",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        finally:
            if not started:
                self._release_failed_initialisation()

    def _start_webrtc(self, request_id: str, payload: dict):
        started = False
        try:
            parsed_payload = InitialiseWebRTCPipelinePayload.model_validate(payload)

            def start_loop(loop: asyncio.AbstractEventLoop):
                asyncio.set_event_loop(loop)
                loop.run_forever()

            loop = asyncio.new_event_loop()
            t = threading.Thread(target=start_loop, args=(loop,), daemon=True)
            t.start()

            webrtc_offer = parsed_payload.webrtc_offer
            webrtc_turn_config = parsed_payload.webrtc_turn_config
            webcam_fps = parsed_payload.webcam_fps
            to_inference_queue = SyncAsyncQueue(loop=loop, maxsize=10)
            from_inference_queue = SyncAsyncQueue(loop=loop, maxsize=10)

            stream_output = None
            if parsed_payload.stream_output:
                # A single null selects the first available image.
                stream_output = parsed_payload.stream_output[0] or ""
            data_output = None
            if parsed_payload.data_output:
                data_output = parsed_payload.data_output[0]

            future = asyncio.run_coroutine_threadsafe(
                init_rtc_peer_connection(
                    webrtc_offer=webrtc_offer,
                    webrtc_turn_config=webrtc_turn_config,
                    webrtc_realtime_processing=parsed_payload.webrtc_realtime_processing,
                    to_inference_queue=to_inference_queue,
                    from_inference_queue=from_inference_queue,
                    asyncio_loop=loop,
                    webcam_fps=webcam_fps,
                    fps_probe_frames=parsed_payload.fps_probe_frames,
                    data_output=data_output,
                    stream_output=stream_output,
                ),
                loop,
            )
            peer_connection: RTCPeerConnectionWithFPS = future.result()

            self._responses_queue.put(
                (
                    request_id,
                    {
                        STATUS_KEY: OperationStatus.SUCCESS,
                        "sdp": peer_connection.localDescription.sdp,
                        "type": peer_connection.localDescription.type,
                    },
                )
            )

            webrtc_producer = partial(
                WebRTCVideoFrameProducer,
                to_inference_queue=to_inference_queue,
                webrtc_video_transform_track=peer_connection.video_transform_track,
            )

            self._watchdog = WebRTCPipelineWatchDog(
                webrtc_peer_connection=peer_connection, asyncio_loop=loop
            )

            def close_peer_connection():
                asyncio.run_coroutine_threadsafe(peer_connection.close(), loop)
                while not peer_connection._consumers_signalled:
                    time.sleep(0.1)
                self._stop = True
                logger.debug(
                    "peer_connection closed and associated async loop terminated"
                )

            def webrtc_sink(
                prediction: Dict[str, WorkflowImageData], video_frame: VideoFrame
            ) -> None:
                try:
                    asyncio.get_event_loop()
                except RuntimeError:
                    asyncio.set_event_loop(loop)

                errors = []

                if (
                    peer_connection.data_output is not None
                    and peer_connection.data_channel
                    and peer_connection.data_channel.readyState == "open"
                ):
                    if peer_connection.data_output in prediction:
                        workflow_output = prediction[peer_connection.data_output]
                        serialized_data = None
                        if isinstance(workflow_output, WorkflowImageData):
                            errors.append(
                                f"Selected data output '{peer_connection.data_output}' contains image, please use video output instead"
                            )
                        elif isinstance(workflow_output, sv.Detections):
                            try:
                                parsed_detections = serialise_sv_detections(
                                    workflow_output
                                )
                                serialized_data = json.dumps(parsed_detections)
                            except Exception:
                                errors.append(
                                    f"Failed to serialise output: {peer_connection.data_output}"
                                )
                        elif isinstance(workflow_output, dict):
                            try:
                                serialized_data = json.dumps(workflow_output)
                            except Exception:
                                errors.append(
                                    f"Failed to serialise output: {peer_connection.data_output}"
                                )
                        else:
                            serialized_data = str(workflow_output)
                        if serialized_data is not None:
                            peer_connection.data_channel.send(serialized_data)
                    else:
                        errors.append(
                            f"Selected data output '{peer_connection.data_output}' not found in workflow outputs"
                        )

                if peer_connection.stream_output is not None:
                    frame: Optional[np.ndarray] = get_frame_from_workflow_output(
                        workflow_output=prediction,
                        frame_output_key=peer_connection.stream_output,
                    )
                    if frame is None:
                        for k in prediction.keys():
                            frame = get_frame_from_workflow_output(
                                workflow_output=prediction,
                                frame_output_key=k,
                            )
                            if frame is not None:
                                if peer_connection.stream_output:
                                    errors.append(
                                        f"'{peer_connection.stream_output}' not found in workflow outputs, using '{k}' instead"
                                    )
                                frame = frame.copy()
                                break
                    if frame is None:
                        errors.append("Visualisation blocks were not executed")
                        errors.append(
                            "or workflow was not configured to output visuals."
                        )
                        errors.append(
                            "Please try to adjust the scene so models detect objects"
                        )
                        errors.append("or stop preview, update workflow and try again.")
                        # WebRTC preview needs CPU pixels; materialise the tensor frame.
                        frame = materialise_video_frame_for_sink(
                            video_frame
                        ).image.copy()

                    for row, error in enumerate(errors):
                        frame = cv.putText(
                            frame,
                            error,
                            (10, 20 + 30 * row),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                    from_inference_queue.sync_put_latest(frame)

            buffer_sink = InMemoryBufferSink.init(
                queue_size=parsed_payload.sink_configuration.results_buffer_size,
            )
            self._buffer_sink = buffer_sink
            chained_sink = partial(
                multi_sink, sinks=[buffer_sink.on_prediction, webrtc_sink]
            )

            workflow_arguments = self._prepare_workflow(
                processing_configuration=parsed_payload.processing_configuration,
                api_key=parsed_payload.api_key,
                workflow_version_id=parsed_payload.processing_configuration.workflow_version_id,
            )
            self._inference_pipeline = self._build_pipeline(
                video_reference=webrtc_producer,
                preview=webrtc_sink,
                preview_fields=lambda: (
                    peer_connection.stream_output,
                    (
                        peer_connection.data_output
                        if peer_connection.data_channel
                        and peer_connection.data_channel.readyState == "open"
                        else None
                    ),
                ),
                **workflow_arguments,
                workflow_id=parsed_payload.processing_configuration.workflow_id,
                image_input_name=parsed_payload.processing_configuration.image_input_name,
                workflows_parameters=parsed_payload.processing_configuration.workflows_parameters,
                disable_sinks=parsed_payload.processing_configuration.disable_sinks,
                on_prediction=chained_sink,
                max_fps=parsed_payload.video_configuration.max_fps,
                watchdog=self._watchdog,
                source_buffer_filling_strategy=parsed_payload.video_configuration.source_buffer_filling_strategy,
                source_buffer_consumption_strategy=parsed_payload.video_configuration.source_buffer_consumption_strategy,
                video_source_properties=parsed_payload.video_configuration.video_source_properties,
                workflows_thread_pool_workers=parsed_payload.processing_configuration.workflows_thread_pool_workers,
                execution_engine_thread_pool_workers=parsed_payload.processing_configuration.execution_engine_thread_pool_workers,
                cancel_thread_pool_tasks_on_exit=parsed_payload.processing_configuration.cancel_thread_pool_tasks_on_exit,
                video_metadata_input_name=parsed_payload.processing_configuration.video_metadata_input_name,
                batch_collection_timeout=parsed_payload.video_configuration.batch_collection_timeout,
                predictions_queue_size=parsed_payload.predictions_queue_size,
                decoding_buffer_size=parsed_payload.decoding_buffer_size,
            )
            self._inference_pipeline.start(use_main_thread=False)
            started = True
            logger.info(f"WebRTC pipeline initialised. request_id={request_id}...")
        except (
            ValidationError,
            MissingApiKeyError,
            KeyError,
            NotImplementedError,
        ) as error:
            close_peer_connection()
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Could not decode InferencePipeline initialisation command payload.",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        except RoboflowAPINotAuthorizedError as error:
            close_peer_connection()
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Invalid API key used or API key is missing. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key",
                error_type=ErrorType.AUTHORISATION_ERROR,
            )
        except RoboflowAPINotNotFoundError as error:
            close_peer_connection()
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Requested Roboflow resources (models / workflows etc.) not available or wrong API key used.",
                error_type=ErrorType.NOT_FOUND,
            )
        except WorkflowSyntaxError as error:
            close_peer_connection()
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Provided workflow configuration is not valid.",
                error_type=ErrorType.INVALID_PAYLOAD,
            )
        finally:
            if not started:
                self._release_failed_initialisation()

    def _build_pipeline(self, *, preview=None, preview_fields=None, **options):
        # A host may own a different execution runtime while reusing the
        # manager's command loop, watchdog, WebRTC transport and result buffer.
        self._serialize_result = serialise_single_workflow_result_element
        if (options["workflow_specification"] or {}).get("version") in ("2.0", "2.0.0"):
            factory = getattr(self._host, "build_active_pipeline", None)
            if factory is not None:
                options["on_prediction"] = self._buffer_sink.on_prediction
                pipeline = factory(
                    preview=preview, preview_fields=preview_fields, **options
                )
                self._serialize_result = pipeline.serialize_result
                return pipeline

        return InferencePipeline.init_with_workflow(**options)

    def _prepare_workflow(
        self,
        processing_configuration: WorkflowConfiguration,
        *,
        api_key: Optional[str],
        workflow_version_id: Optional[str],
    ) -> Dict[str, Any]:
        # One profiler records both the definition fetch and every workflow run.
        profiler = build_workflows_profiler(
            enabled=ENABLE_WORKFLOWS_PROFILING,
            max_runs_in_buffer=WORKFLOWS_PROFILER_BUFFER_SIZE,
        )
        if self._host is None:
            self._host = create_pipeline_host(self._host_descriptor)
        workflow_specification, workflow_init_parameters, step_error_handler = (
            self._host.prepare_workflow(
                workflow_specification=processing_configuration.workflow_specification,
                workspace_name=processing_configuration.workspace_name,
                workflow_id=processing_configuration.workflow_id,
                workflow_version_id=workflow_version_id,
                api_key=api_key,
                profiler=profiler,
            )
        )

        return {
            "workflow_specification": workflow_specification,
            "workflow_init_parameters": workflow_init_parameters,
            "step_error_handler": step_error_handler,
            "profiler": profiler,
        }

    def _close_host(self) -> None:
        if self._host is None:
            return None

        host, self._host = self._host, None
        try:
            host.close()
        except Exception as error:
            logger.warning(f"Could not close pipeline host. Error: {error}")

    def _terminate_pipeline(self, request_id: str) -> None:
        if self._inference_pipeline is None:
            self._responses_queue.put(
                (request_id, {STATUS_KEY: OperationStatus.SUCCESS})
            )
            self._stop = True
            return None
        try:
            self._execute_termination()
            self._stop = True
            logger.info(f"Pipeline terminated. request_id={request_id}...")
            self._responses_queue.put(
                (request_id, {STATUS_KEY: OperationStatus.SUCCESS})
            )
        except StreamOperationNotAllowedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Cannot get pipeline status in the current state of InferencePipeline.",
                error_type=ErrorType.OPERATION_ERROR,
            )

    def _handle_termination_signal(self, signal_number: int, frame: FrameType) -> None:
        # Stops and wakes the command loop; a signal may land mid-init, so
        # `run()` drains only after the current command finishes building it.
        self._stop = True
        try:
            pid = os.getpid()
            logger.info(f"Terminating pipeline in process:{pid}...")
            self._command_queue.put(None)
        except Exception as error:
            logger.warning(f"Could not terminate pipeline gracefully. Error: {error}")

    def _execute_termination(self) -> None:
        # Kept until drained so a failed init can retry; caller owns termination.
        if self._inference_pipeline is not None:
            self._inference_pipeline.terminate()
            self._inference_pipeline.join()
            self._inference_pipeline = None

    def _release_pipeline_resources(self) -> None:
        # Single shutdown path: the host closes only after its pipeline drains.
        deadline = time.monotonic() + PIPELINE_DRAIN_TIMEOUT
        while self._inference_pipeline is not None:
            try:
                self._execute_termination()
            except StreamOperationNotAllowedError as error:
                # A just-started source can't terminate until it leaves INITIALISING.
                if time.monotonic() > deadline:
                    logger.warning(
                        f"Could not drain pipeline, leaving its host open. Error: {error}"
                    )
                    return None
                time.sleep(PIPELINE_DRAIN_RETRY_INTERVAL)
        self._close_host()

    def _release_failed_initialisation(self) -> None:
        # Sends no response of its own; on an uncaught error, cleanup runs first.
        # Doesn't stop the process, so what it created is released for a retry.
        try:
            self._release_pipeline_resources()
        except Exception as error:
            logger.warning(
                f"Could not release resources of failed initialisation. Error: {error}"
            )

    def _mute_pipeline(self, request_id: str) -> None:
        if self._inference_pipeline is None:
            return self._handle_error(
                request_id=request_id,
                public_error_message="Cannot retrieve InferencePipeline status. Internal Error. Service misconfigured.",
                error_type=ErrorType.OPERATION_ERROR,
            )
        try:
            self._inference_pipeline.mute_stream()
            logger.info(f"Pipeline muted. request_id={request_id}...")
            self._responses_queue.put(
                (request_id, {STATUS_KEY: OperationStatus.SUCCESS})
            )
        except StreamOperationNotAllowedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Cannot get pipeline status in the current state of InferencePipeline.",
                error_type=ErrorType.OPERATION_ERROR,
            )

    def _resume_pipeline(self, request_id: str) -> None:
        if self._inference_pipeline is None:
            return self._handle_error(
                request_id=request_id,
                public_error_message="Cannot retrieve InferencePipeline status. Internal Error. Service misconfigured.",
                error_type=ErrorType.OPERATION_ERROR,
            )
        try:
            self._inference_pipeline.resume_stream()
            logger.info(f"Pipeline resumed. request_id={request_id}...")
            self._responses_queue.put(
                (request_id, {STATUS_KEY: OperationStatus.SUCCESS})
            )
        except StreamOperationNotAllowedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Cannot get pipeline status in the current state of InferencePipeline.",
                error_type=ErrorType.OPERATION_ERROR,
            )

    def _get_pipeline_status(self, request_id: str) -> None:
        if self._watchdog is None:
            return self._handle_error(
                request_id=request_id,
                error_type=ErrorType.OPERATION_ERROR,
                public_error_message="Cannot retrieve InferencePipeline status. "
                "Try again later - Inference Pipeline not initialised.",
            )
        try:
            report = self._watchdog.get_report()
            if report is None:
                return self._handle_error(
                    request_id=request_id,
                    error_type=ErrorType.OPERATION_ERROR,
                    public_error_message="Cannot retrieve InferencePipeline status. Try again later.",
                )
            response_payload = {
                STATUS_KEY: OperationStatus.SUCCESS,
                "report": asdict(report),
            }
            self._responses_queue.put((request_id, response_payload))
            logger.info(f"Pipeline status returned. request_id={request_id}...")
        except StreamOperationNotAllowedError as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Cannot get pipeline status in the current state of InferencePipeline.",
                error_type=ErrorType.OPERATION_ERROR,
            )

    def _consume_results(self, request_id: str, payload: dict) -> None:
        try:
            if self._buffer_sink.empty():
                response_payload = {
                    STATUS_KEY: OperationStatus.SUCCESS,
                    "outputs": [],
                    "frames_metadata": [],
                }
                self._responses_queue.put((request_id, response_payload))
                return None
            excluded_fields = payload.get("excluded_fields")
            predictions, frames = self._buffer_sink.consume_prediction()
            self._last_consume_time = time.monotonic()
            predictions = [
                (
                    self._serialize_result(
                        result_element=result_element,
                        excluded_fields=excluded_fields,
                    )
                    if result_element is not None
                    else None
                )
                for result_element in predictions
            ]
            frames_metadata = []
            for frame in frames:
                if frame is None:
                    frames_metadata.append(None)
                else:
                    frames_metadata.append(
                        {
                            "frame_timestamp": frame.frame_timestamp.isoformat(),
                            "frame_id": frame.frame_id,
                            "source_id": frame.source_id,
                        }
                    )
            response_payload = {
                STATUS_KEY: OperationStatus.SUCCESS,
                "outputs": predictions,
                "frames_metadata": frames_metadata,
            }
            self._responses_queue.put((request_id, response_payload))
        except Exception as error:
            self._handle_error(
                request_id=request_id,
                error=error,
                public_error_message="Unexpected error with InferencePipeline results consumption.",
                error_type=ErrorType.OPERATION_ERROR,
            )

    def _handle_error(
        self,
        request_id: str,
        error: Optional[Exception] = None,
        public_error_message: Optional[str] = None,
        error_type: ErrorType = ErrorType.INTERNAL_ERROR,
    ):
        logger.exception(
            f"Could not handle Command. request_id={request_id}, "
            f"error={error}, error_type={error_type}, public_error_message={public_error_message}"
        )
        response_payload = describe_error(
            error, error_type=error_type, public_error_message=public_error_message
        )
        self._responses_queue.put((request_id, response_payload))
