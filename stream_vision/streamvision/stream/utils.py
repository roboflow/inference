import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

import numpy as np

try:
    from roboflow_workflows.execution_engine.profiling.core import WorkflowsProfiler
except ModuleNotFoundError as error:
    if error.name != "roboflow_workflows":
        raise
    WorkflowsProfiler = None

from streamvision.camera.entities import StatusUpdate, VideoFrame, VideoSourceIdentifier
from streamvision.camera.video_source import (
    BufferConsumptionStrategy,
    BufferFillingStrategy,
    VideoSource,
)
from streamvision.stream.environment import (
    DEFAULT_BUFFER_SIZE,
    ENABLE_WORKFLOWS_PROFILING,
    WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
VideoSourceOptions = Union[
    Dict[str, object],
    List[Optional[Dict[str, object]]],
]


def prepare_video_sources(
    video_reference: Union[VideoSourceIdentifier, List[VideoSourceIdentifier]],
    video_source_properties: Optional[
        Union[
            Dict[str, Union[float, str]], List[Optional[Dict[str, Union[float, str]]]]
        ]
    ],
    status_update_handlers: Optional[List[Callable[[StatusUpdate], None]]],
    source_buffer_filling_strategy: Optional[BufferFillingStrategy],
    source_buffer_consumption_strategy: Optional[BufferConsumptionStrategy],
    desired_source_fps: Optional[Union[float, int]] = None,
    decoding_buffer_size: int = DEFAULT_BUFFER_SIZE,
    allow_tensor_frames: bool = False,
    video_source_options: Optional[VideoSourceOptions] = None,
) -> List[VideoSource]:
    video_reference = wrap_in_list(element=video_reference)
    if len(video_reference) < 1:
        raise ValueError(
            "Cannot initialise `InferencePipeline` with empty `video_reference`"
        )
    video_source_properties = wrap_in_list(element=video_source_properties)
    video_source_properties = broadcast_elements(
        elements=video_source_properties,
        desired_length=len(video_reference),
        error_description="Cannot apply `video_source_properties` to video sources due to mismatch in "
        "number of entries in properties configuration.",
    )
    video_source_options = wrap_in_list(element=video_source_options)
    video_source_options = broadcast_elements(
        elements=video_source_options,
        desired_length=len(video_reference),
        error_description="Cannot apply `video_source_options` to video sources due to mismatch in "
        "number of entries in options configuration.",
    )
    return initialise_video_sources(
        video_reference=video_reference,
        video_source_properties=video_source_properties,
        video_source_options=video_source_options,
        status_update_handlers=status_update_handlers,
        source_buffer_filling_strategy=source_buffer_filling_strategy,
        source_buffer_consumption_strategy=source_buffer_consumption_strategy,
        desired_source_fps=desired_source_fps,
        decoding_buffer_size=decoding_buffer_size,
        allow_tensor_frames=allow_tensor_frames,
    )


def wrap_in_list(element: Union[T, List[T]]) -> List[T]:
    if not issubclass(type(element), list):
        element = [element]
    return element


def broadcast_elements(
    elements: List[T],
    desired_length: int,
    error_description: str,
) -> List[T]:
    if len(elements) == desired_length:
        return elements
    if len(elements) != 1:
        raise ValueError(error_description)
    return elements * desired_length


def initialise_video_sources(
    video_reference: List[VideoSourceIdentifier],
    video_source_properties: List[Optional[Dict[str, Union[float, str]]]],
    status_update_handlers: Optional[List[Callable[[StatusUpdate], None]]],
    source_buffer_filling_strategy: Optional[BufferFillingStrategy],
    source_buffer_consumption_strategy: Optional[BufferConsumptionStrategy],
    desired_source_fps: Optional[Union[float, int]] = None,
    decoding_buffer_size: int = DEFAULT_BUFFER_SIZE,
    allow_tensor_frames: bool = False,
    video_source_options: Optional[List[Optional[Dict[str, object]]]] = None,
) -> List[VideoSource]:
    if isinstance(source_buffer_filling_strategy, str):
        source_buffer_filling_strategy = BufferFillingStrategy(
            source_buffer_filling_strategy
        )
    if isinstance(source_buffer_consumption_strategy, str):
        source_buffer_consumption_strategy = BufferConsumptionStrategy(
            source_buffer_consumption_strategy
        )
    if video_source_options is None:
        video_source_options = [None] * len(video_reference)
    return [
        VideoSource.init(
            video_reference=reference,
            status_update_handlers=status_update_handlers,
            buffer_filling_strategy=source_buffer_filling_strategy,
            buffer_consumption_strategy=source_buffer_consumption_strategy,
            video_source_properties=source_properties,
            video_source_options=source_options,
            source_id=i,
            desired_fps=desired_source_fps,
            buffer_size=decoding_buffer_size,
            allow_tensor_frames=allow_tensor_frames,
        )
        for i, (reference, source_properties, source_options) in enumerate(
            zip(video_reference, video_source_properties, video_source_options)
        )
    ]


def materialise_video_frames_for_sink(
    video_frames: Union[VideoFrame, List[Optional[VideoFrame]]],
) -> Union[VideoFrame, List[Optional[VideoFrame]]]:
    if isinstance(video_frames, list):
        return [
            materialise_video_frame_for_sink(video_frame)
            for video_frame in video_frames
        ]
    return materialise_video_frame_for_sink(video_frames)


def materialise_video_frame_for_sink(
    video_frame: Optional[VideoFrame],
) -> Optional[VideoFrame]:
    """Convert a tensor video frame to a host BGR ``np.ndarray`` frame.

    Under ENABLE_TENSOR_DATA_REPRESENTATION the pipeline hands sinks the
    original on-device tensor frame — nothing materialises in dispatch. Sinks
    that actually consume pixels on CPU (visualisation, active learning, ...)
    call this at their own boundary and pay the device-to-host copy only when
    the pixels are genuinely needed. A numpy frame passes through untouched.
    """
    if video_frame is None or isinstance(video_frame.image, np.ndarray):
        return video_frame

    tensor_image = video_frame.image.detach().cpu()
    if tensor_image.ndim == 2:
        numpy_image = tensor_image.contiguous().numpy()
    elif tensor_image.ndim == 3 and tensor_image.shape[0] == 1:
        numpy_image = tensor_image[0].contiguous().numpy()
    elif tensor_image.ndim == 3 and tensor_image.shape[0] in {3, 4}:
        numpy_image = tensor_image.permute(1, 2, 0).contiguous().numpy()
        channel_order = [2, 1, 0]
        if tensor_image.shape[0] == 4:
            channel_order.append(3)
        numpy_image = np.ascontiguousarray(numpy_image[..., channel_order])
    else:
        raise ValueError("Tensor video frames must use HW, 1CHW, 3CHW, or 4CHW layout")
    return replace(video_frame, image=numpy_image)


def on_pipeline_end(
    thread_pool_executor: ThreadPoolExecutor,
    cancel_thread_pool_tasks_on_exit: bool,
    profiler: WorkflowsProfiler,
    profiling_directory: str,
    execution_engine_thread_pool_executor: Optional[ThreadPoolExecutor] = None,
    execution_engine: Optional[Any] = None,
    block_close_deadline_seconds: Optional[float] = None,
) -> None:
    """Save the profiler trace, stop the thread pools and close the workflow.

    Args:
        thread_pool_executor: The pool workflow blocks and sinks run their
            background tasks on.
        cancel_thread_pool_tasks_on_exit: Whether tasks not yet started are
            cancelled instead of run when the pools stop.
        profiler: The workflows profiler whose trace is saved when profiling is on.
        profiling_directory: Directory the profiler trace is written to.
        execution_engine_thread_pool_executor: The pool the Execution Engine runs
            steps on, if separate.
        execution_engine: The pipeline's Execution Engine, if any.
        block_close_deadline_seconds: Seconds the blocks get, from the start of
            the close, to finish their work; ``None`` uses
            ``WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS``.
    """
    if ENABLE_WORKFLOWS_PROFILING:
        try:
            save_workflows_profiler_trace(
                directory=profiling_directory,
                profiler_trace=profiler.export_trace(),
            )
        except OSError:
            logger.warning(
                f"Could not save workflows profiler trace to "
                f"'{profiling_directory}' - profiling data will be lost. "
                f"This may happen when the filesystem is read-only."
            )

    if block_close_deadline_seconds is None:
        block_close_deadline_seconds = WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS
    # Closing the workflow has two phases around the pool shutdown. First,
    # `prepare_close` lets blocks start finishing while the pools drain: a video
    # recorder stops ingesting and starts muxing pending clips, so the encode
    # overlaps the wait for sink tasks instead of following it. `getattr`: an
    # older roboflow-workflows engine has no `prepare_close()`.
    prepare_close_execution_engine = getattr(execution_engine, "prepare_close", None)
    if callable(prepare_close_execution_engine):
        try:
            prepare_close_execution_engine(block_close_deadline_seconds)
        except Exception as error:
            logger.warning(f"Could not prepare workflow blocks for close: {error}")

    executors = [thread_pool_executor]
    if execution_engine_thread_pool_executor is not None:
        executors.append(execution_engine_thread_pool_executor)
    for executor in executors:
        try:
            executor.shutdown(cancel_futures=cancel_thread_pool_tasks_on_exit)
        except TypeError:
            # we must support Python 3.8 which do not support `cancel_futures`
            executor.shutdown()
    # Second, `close()` after the pools, so sink tasks still running there finish
    # with their blocks intact; it is where blocks wait for work started by
    # `prepare_close` and release what they hold. A stopped pipeline that stays
    # referenced would otherwise keep the blocks' background resources (reader
    # threads, broker and server sessions) until it is garbage collected.
    # `getattr`: an older roboflow-workflows engine has no `close()`.
    close_execution_engine = getattr(execution_engine, "close", None)
    if callable(close_execution_engine):
        try:
            close_execution_engine()
        except Exception as error:
            logger.warning(f"Could not close workflow blocks: {error}")


def save_workflows_profiler_trace(
    directory: str,
    profiler_trace: List[dict],
) -> None:
    directory = os.path.abspath(directory)
    os.makedirs(directory, exist_ok=True)
    formatted_time = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    track_path = os.path.join(
        directory, f"inference_pipeline_workflow_execution_track_{formatted_time}.json"
    )
    with open(track_path, "w") as f:
        json.dump(profiler_trace, f)
