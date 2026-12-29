import math
import os.path
from collections import defaultdict
from copy import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from rich.progress import Progress, TaskID

from inference import InferencePipeline
from inference.core.env import API_KEY
from inference.core.interfaces.camera.entities import (
    StatusUpdate,
    UpdateSeverity,
    VideoFrame,
)
from inference.core.interfaces.camera.video_source import (
    StreamState,
    calculate_video_file_stride,
)
from inference.core.interfaces.stream.entities import SinkHandler
from inference.core.interfaces.stream.sinks import multi_sink
from inference.core.roboflow_api import get_workflow_specification
from inference.core.utils.image_utils import load_image_bgr
from inference_cli.lib.utils import dump_jsonl
from inference_cli.lib.workflows.common import (
    deduct_images,
    dump_objects_to_json,
    is_image_output,
)
from inference_cli.lib.workflows.entities import OutputFileType, VideoProcessingDetails


class _VideoReportPipeline(InferencePipeline):
    """Sample a single local file only after its frames reach the adapter."""

    sample_fps: Optional[float] = None

    def _generate_frames(self):
        next_sample = 1
        last = None
        for index, (frame,) in enumerate(super()._generate_frames(), 1):
            if (
                not frame.comes_from_video_file
                or not frame.total_frames
                or frame.frame_id != index
                or index > frame.total_frames
                or last is not None
            ):
                raise ValueError(
                    "Video reports require an ordered file with an accurate frame count"
                )

            # Hold the reported final frame until the decoder confirms exhaustion.
            if index == frame.total_frames:
                last = frame
            elif index == next_sample:
                yield [frame]
                next_sample += calculate_video_file_stride(
                    actual_fps=frame.fps, desired_fps=self.sample_fps
                )

        if (
            self._stop
            or self._video_sources[0].get_state() is StreamState.ERROR
            or last is None
        ):
            raise ValueError("Video ended before its final frame could be confirmed")

        yield [last]


def _required_report_outputs(steps: List[dict], outputs: List[dict]) -> set[str]:
    # Some statistics, such as last, can legitimately stay null on a quiet file.
    non_nullable = {
        "count",
        "sum",
        "collect",
        "distinct",
        "count_distinct",
        "values_counts",
    }
    required = {
        f"$steps.{step['name']}.{name}_{mode}"
        for step in steps
        for name, modes in step.get("aggregation_mode", {}).items()
        for mode in modes
        if name in step.get("group_by", {}) or mode in non_nullable
    }
    return {output["name"] for output in outputs if output.get("selector") in required}


def process_video_with_workflow(
    input_video_path: str,
    output_directory: str,
    output_file_type: OutputFileType,
    workflow_specification: Optional[dict] = None,
    workspace_name: Optional[str] = None,
    workflow_id: Optional[str] = None,
    workflow_version_id: Optional[str] = None,
    workflow_parameters: Optional[Dict[str, Any]] = None,
    image_input_name: str = "image",
    max_fps: Optional[float] = None,
    save_image_outputs_as_video: bool = True,
    api_key: Optional[str] = None,
    on_prediction: Optional[SinkHandler] = None,
    *,
    skip_empty_rows: bool = False,
) -> VideoProcessingDetails:
    """Process one file and save the selected workflow outputs.

    Args:
        input_video_path (str): Source video file.
        output_directory (str): Destination for artifacts.
        output_file_type (OutputFileType): Structured result format.
        workflow_specification (dict, optional): Inline workflow definition.
        workspace_name (str, optional): Owner of a saved workflow.
        workflow_id (str, optional): Saved workflow identifier.
        workflow_version_id (str, optional): Saved workflow version.
        workflow_parameters (dict, optional): Additional workflow inputs.
        image_input_name (str): Input receiving each video frame.
        max_fps (float, optional): Frame sampling cap.
        save_image_outputs_as_video (bool): Write image outputs to video files.
        api_key (str, optional): Roboflow credential.
        on_prediction (SinkHandler, optional): Callback for every processed frame.
        skip_empty_rows (bool): Omit JSONL rows with only nulls and images.

    Returns:
        Output paths and processing errors.

    Raises:
        ValueError: If filtering is requested for CSV.
    """
    if (
        workflow_specification is None
        and workspace_name is not None
        and workflow_id is not None
    ):
        key = API_KEY if api_key is None else api_key
        if key is not None:
            workflow_specification = get_workflow_specification(
                api_key=key,
                workspace_id=workspace_name,
                workflow_id=workflow_id,
                workflow_version_id=workflow_version_id,
            )

    reports = [
        step
        for step in (workflow_specification or {}).get("steps", [])
        if step.get("type") == "roboflow_core/data_aggregator@v2"
        and step.get("interval_unit") == "end_of_video"
    ]
    report = bool(reports)
    required = _required_report_outputs(
        reports, (workflow_specification or {}).get("outputs", [])
    )
    if report and not Path(input_video_path).is_file():
        raise ValueError("end_of_video requires a local video file")
    if report and max_fps is not None and (max_fps <= 0 or not math.isfinite(max_fps)):
        raise ValueError("max_fps must be positive and finite")

    structured_sink = WorkflowsStructuredDataSink(
        output_directory=output_directory,
        output_file_type=output_file_type,
        numbers_of_streams=1,
        skip_empty_rows=skip_empty_rows,
    )
    source = sv.VideoInfo.from_video_path(video_path=input_video_path)
    if report and (source.total_frames is None or source.total_frames <= 0):
        # A source with no count can otherwise be opened as a reconnecting stream.
        raise ValueError("end_of_video requires a known file frame count")

    progress_sink = ProgressSink(total_frames=source.total_frames)
    sinks = [progress_sink.on_prediction]
    if on_prediction:
        sinks.append(on_prediction)
    video_sink: Optional[WorkflowsVideoSink] = None
    if save_image_outputs_as_video:
        video_sink = WorkflowsVideoSink(
            source_video_info=source,
            output_directory=output_directory,
        )
        sinks.append(video_sink.on_prediction)

    terminal_received = False

    def dispatch(predictions: Optional[dict], frame: VideoFrame) -> None:
        nonlocal terminal_received
        # The pipeline records dispatch failures. multi_sink only logs them.
        try:
            structured_sink.on_prediction(predictions, frame)
            if report and frame.frame_id == frame.total_frames:
                terminal_received = predictions is not None and all(
                    predictions.get(name) is not None for name in required
                )
        finally:
            multi_sink(predictions, frame, sinks=sinks)

    errors_interceptor = ErrorsInterceptor()
    pipeline_class = _VideoReportPipeline if report else InferencePipeline
    pipeline = pipeline_class.init_with_workflow(
        video_reference=[input_video_path],
        workflow_specification=workflow_specification,
        workspace_name=workspace_name,
        workflow_id=workflow_id,
        workflow_version_id=workflow_version_id,
        api_key=api_key,
        on_prediction=dispatch,
        workflows_parameters=workflow_parameters,
        serialize_results=True,
        image_input_name=image_input_name,
        max_fps=None if report else max_fps,
        status_update_handlers=[errors_interceptor.status_handler],
    )
    if report:
        pipeline.sample_fps = max_fps

    progress_sink.start()
    pipeline.start(use_main_thread=True)
    pipeline.join()
    pipeline.terminate()
    progress_sink.stop()
    video_outputs = None
    if video_sink is not None:
        video_outputs = video_sink.release()
    structured_results_file = structured_sink.flush()[0]
    if not errors_interceptor.errors_detected:
        if report and not terminal_received:
            raise RuntimeError("The final video report is missing.")
        if skip_empty_rows and structured_results_file is None:
            raise RuntimeError("No workflow predictions were received for the video")

    return VideoProcessingDetails(
        structured_results_file=structured_results_file,
        video_outputs=video_outputs,
        processing_errors=errors_interceptor.error_update_payloads,
    )


class ErrorsInterceptor:

    def __init__(self):
        self._error_update_payloads = []

    def status_handler(self, status: StatusUpdate) -> None:
        if status.severity is not UpdateSeverity.ERROR:
            return None
        self._error_update_payloads.append(status.payload)

    @property
    def errors_detected(self) -> bool:
        return len(self._error_update_payloads) > 0

    @property
    def error_update_payloads(self) -> List[dict]:
        return copy(self._error_update_payloads)


def _has_structured_value(prediction: dict) -> bool:
    return any(
        value is not None and not is_image_output(value)
        for value in prediction.values()
    )


class WorkflowsStructuredDataSink:

    def __init__(
        self,
        output_directory: str,
        output_file_type: OutputFileType,
        numbers_of_streams: int = 1,
        *,
        skip_empty_rows: bool = False,
    ):
        self._output_directory = output_directory
        self._structured_results_buffer = defaultdict(list)
        self._output_file_type = output_file_type
        self._numbers_of_streams = numbers_of_streams
        if skip_empty_rows and output_file_type is not OutputFileType.JSONL:
            raise ValueError("skip_empty_rows requires JSONL output")

        self._skip_empty_rows = skip_empty_rows

    def on_prediction(
        self,
        predictions: Union[Optional[dict], List[Optional[dict]]],
        video_frames: Union[Optional[VideoFrame], List[Optional[VideoFrame]]],
    ) -> None:
        """Buffer structured values without mutating other sinks' inputs.

        Args:
            predictions (dict or list): Serialized results by source.
            video_frames (VideoFrame or list): Corresponding frames.
        """
        if not isinstance(predictions, list):
            predictions = [predictions]
        for stream_idx, prediction in enumerate(predictions):
            if prediction is None:
                continue
            if self._skip_empty_rows:
                # A processed stream with no records still produces an empty file.
                self._structured_results_buffer.setdefault(stream_idx, [])
                if not _has_structured_value(prediction):
                    continue

            prediction = deduct_images(result=prediction)
            if self._output_file_type is OutputFileType.CSV:
                prediction = {
                    k: dump_objects_to_json(value=v) for k, v in prediction.items()
                }
            self._structured_results_buffer[stream_idx].append(prediction)

    def flush(self) -> List[Optional[str]]:
        """Write the buffered streams once.

        Returns:
            File paths in source order, or None for missing streams.
        """
        stream_idx2file_path = {}
        for stream_idx in list(self._structured_results_buffer):
            file_path = self._flush_stream_buffer(stream_idx=stream_idx)
            stream_idx2file_path[stream_idx] = file_path
        return [
            stream_idx2file_path.get(stream_idx)
            for stream_idx in range(self._numbers_of_streams)
        ]

    def _flush_stream_buffer(self, stream_idx: int) -> Optional[str]:
        content = self._structured_results_buffer.pop(stream_idx)
        if not content and not self._skip_empty_rows:
            return None
        file_path = generate_results_file_name(
            output_directory=self._output_directory,
            results_log_type=self._output_file_type,
            stream_id=stream_idx,
        )
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if self._output_file_type is OutputFileType.CSV:
            data_frame = pd.DataFrame(content)
            data_frame.to_csv(file_path, index=False)
        else:
            dump_jsonl(path=file_path, content=content)
        return file_path

    def __del__(self):
        self.flush()


def generate_results_file_name(
    output_directory: str,
    results_log_type: OutputFileType,
    stream_id: int,
) -> str:
    output_directory = os.path.abspath(output_directory)
    return os.path.join(
        output_directory,
        f"workflow_results_source_{stream_id}.{results_log_type.value}",
    )


class WorkflowsVideoSink:

    @classmethod
    def init(
        cls,
        input_video_path: str,
        output_directory: str,
    ) -> "WorkflowsVideoSink":
        source_video_info = sv.VideoInfo.from_video_path(video_path=input_video_path)
        return cls(
            source_video_info=source_video_info,
            output_directory=output_directory,
        )

    def __init__(self, source_video_info: sv.VideoInfo, output_directory: str):
        self._video_sinks: Dict[int, Dict[str, VideoSink]] = defaultdict(dict)
        self._source_video_info = source_video_info
        self._output_directory = output_directory

    def on_prediction(
        self,
        predictions: Union[Optional[dict], List[Optional[dict]]],
        video_frames: Union[Optional[VideoFrame], List[Optional[VideoFrame]]],
    ) -> None:
        if not isinstance(predictions, list):
            predictions = [predictions]
        for stream_idx, prediction in enumerate(predictions):
            if prediction is None:
                continue
            stream_sinks = self._video_sinks[stream_idx]
            for key, value in prediction.items():
                if (
                    not isinstance(value, dict)
                    or "value" not in value
                    or value.get("type") != "base64"
                ):
                    continue
                if key not in stream_sinks:
                    video_target_path = _generate_target_path_for_video(
                        output_directory=self._output_directory,
                        source_id=stream_idx,
                        field_name=key,
                    )
                    stream_sinks[key] = VideoSink(
                        target_path=video_target_path,
                        video_info=self._source_video_info,
                    )
                    stream_sinks[key].start()
                image = load_image_bgr(value)
                stream_sinks[key].write_frame(frame=image)

    def release(self) -> Optional[Dict[str, str]]:
        stream_idx2keys_videos: Dict[int, Dict[str, str]] = defaultdict(dict)
        for stream_idx, stream_sinks in self._video_sinks.items():
            for key, sink in stream_sinks.items():
                sink.release()
                stream_idx2keys_videos[stream_idx][key] = sink.target_path
        self._video_sinks = defaultdict(dict)
        return stream_idx2keys_videos.get(0)

    def __del__(self):
        self.release()


class ProgressSink:

    @classmethod
    def init(
        cls,
        input_video_path: str,
    ) -> "ProgressSink":
        source_video_info = sv.VideoInfo.from_video_path(video_path=input_video_path)
        return cls(total_frames=source_video_info.total_frames)

    def __init__(self, total_frames: Optional[int]):
        self._total_frames = total_frames
        self._progress_bar = Progress()
        self._task: Optional[TaskID] = None

    def start(self) -> None:
        self._progress_bar.start()
        self._task = self._progress_bar.add_task(
            description="Processing video...",
            total=self._total_frames,
        )

    def on_prediction(
        self,
        predictions: Union[Optional[dict], List[Optional[dict]]],
        video_frames: Union[Optional[VideoFrame], List[Optional[VideoFrame]]],
    ) -> None:
        if video_frames is None:
            return None
        if isinstance(video_frames, list):
            raise NotImplementedError(
                "ProgressSink is only to be used against single video file"
            )
        self._progress_bar.update(
            self._task,
            completed=video_frames.frame_id,
        )

    def stop(self) -> None:
        self._progress_bar.stop()

    def __del__(self):
        self.stop()


class VideoSink:

    def __init__(self, target_path: str, video_info: sv.VideoInfo, codec: str = "mp4v"):
        self.target_path = target_path
        self.video_info = video_info
        self.__codec = codec
        self.__writer = None

    def start(self) -> None:
        try:
            self.__fourcc = cv2.VideoWriter_fourcc(*self.__codec)
        except TypeError as e:
            print(str(e) + ". Defaulting to mp4v...")
            self.__fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.__writer = cv2.VideoWriter(
            self.target_path,
            self.__fourcc,
            self.video_info.fps,
            self.video_info.resolution_wh,
        )

    def write_frame(self, frame: np.ndarray):
        self.__writer.write(frame)

    def release(self) -> None:
        self.__writer.release()


def _generate_target_path_for_video(
    output_directory: str, source_id: int, field_name: str
) -> str:
    os.makedirs(os.path.abspath(output_directory), exist_ok=True)
    return os.path.join(
        os.path.abspath(output_directory),
        f"source_{source_id}_output_{field_name}_preview.mp4",
    )
