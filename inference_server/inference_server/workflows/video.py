"""V2 active sessions behind the stream manager's existing pipeline commands."""

import logging
import threading
import time
from dataclasses import replace
from datetime import datetime
from math import isfinite

from fastapi import HTTPException
from roboflow_workflows.errors import WorkflowSyntaxError
from roboflow_workflows.v2.engine.errors import ActiveRunError
from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions
from streamvision.camera.entities import StatusUpdate, UpdateSeverity, VideoFrame
from streamvision.camera.exceptions import StreamOperationNotAllowedError
from streamvision.camera.video_source import VideoSource
from streamvision.stream.pipeline import INFERENCE_THREAD_FINISHED_EVENT

from inference_server.workflows import v2
from inference_server.workflows.compatibility import serialize_row

logger = logging.getLogger(__name__)


def _invalid():
    return WorkflowSyntaxError(
        public_message="Invalid active workflow or source configuration.",
        context="video",
    )


def _bind(spec, *, options, references):
    # Only the manager's validated video_configuration may select cameras.
    # An active definition supplies its graph and layout, never a second URI.
    if options["max_fps"] is not None and (
        not isfinite(options["max_fps"]) or options["max_fps"] <= 0
    ):
        raise _invalid()
    sources = spec.get("sources", [])
    outputs = spec.get("outputs", [])
    inputs = spec.get("inputs", [])
    if not all(
        isinstance(items, list) and all(isinstance(item, dict) for item in items)
        for items in (sources, outputs, inputs)
    ):
        raise _invalid()

    name = options["image_input_name"]
    if sources:
        if (
            len(sources) != 1
            or len(outputs) != 1
            or outputs[0].get("type") != "OutputGroup"
        ):
            raise _invalid()
        source = sources[0]
        if source.get("type") not in ("video/stream@v1", "video/stream_set@v1"):
            raise _invalid()
        source_name = source.get("name")
        group = outputs[0]
        fields = group.get("outputs", [])
        steps = spec.get("steps", [])
        single = source["type"] == "video/stream@v1"
    else:
        if not any(
            item.get("name") == name and item.get("type") == "WorkflowImage"
            for item in inputs
        ):
            raise _invalid()

        source_name = "camera"
        single = len(references) == 1
        inputs = [
            item
            for item in inputs
            if item.get("name") not in (name, options["video_metadata_input_name"])
        ]

        def substitute(value):
            if isinstance(value, dict):
                return {k: substitute(v) for k, v in value.items()}
            if isinstance(value, list):
                return [substitute(v) for v in value]
            if value == f"$inputs.{name}":
                return f"$sources.{source_name}.image"
            return value

        steps = substitute(spec.get("steps", []))
        fields = substitute(outputs)
        group = dict(
            type="OutputGroup", name="frames", anchor=f"$sources.{source_name}.image"
        )

    if (
        not references
        or (single and len(references) != 1)
        or not isinstance(fields, list)
    ):
        raise _invalid()
    if any(
        not isinstance(item, dict) or item.get("name") == "manager_frame"
        for item in fields
    ):
        raise _invalid()

    frame = dict(
        type="JsonField", name="manager_frame", selector=f"$sources.{source_name}.image"
    )
    camera = dict(
        name=source_name, buffer_size=options["decoding_buffer_size"], handoff_size=1
    )
    if single:
        camera.update(type="video/stream@v1", reference=references[0])
    else:
        camera.update(type="video/stream_set@v1", references=references)
        if options.get("batch_collection_timeout") is not None:
            camera["collection_timeout"] = options["batch_collection_timeout"]

    bound = dict(
        spec,
        inputs=inputs,
        sources=[camera],
        steps=steps,
        outputs=[dict(group, outputs=[*fields, frame])],
    )
    return bound


def _frame(image):
    meta = image.video_metadata
    identifier = meta.video_identifier.split("/")
    return VideoFrame(
        image=image.tensor_image,
        frame_id=meta.frame_number,
        frame_timestamp=meta.frame_timestamp,
        source_id=int(identifier[-1]) if len(identifier) > 1 else 0,
        fps=meta.fps,
        measured_fps=meta.measured_fps,
        comes_from_video_file=meta.comes_from_video_file,
        total_frames=meta.total_frames,
    )


class _CameraControl:
    """Expose the session's actual cameras to the manager watchdog and controls."""

    def __init__(self, options, *, count):
        self.options = options
        self.watchdog = options["watchdog"]
        self.sources = [None] * count
        self.lock = threading.Lock()
        self.registered = threading.Event()
        self.interval = 1 / options["max_fps"] if options.get("max_fps") else 0
        self.next_read = 0

    def factory(self, index):
        def create(**kwargs):
            kwargs.update(
                source_id=index,
                video_source_properties=self.options["video_source_properties"],
                desired_fps=self.options["max_fps"],
            )
            for strategy in ("buffer_filling_strategy", "buffer_consumption_strategy"):
                if self.options.get("source_" + strategy) is not None:
                    kwargs[strategy] = self.options["source_" + strategy]
            kwargs["status_update_handlers"].append(self.watchdog.on_status_update)
            source = VideoSource.init(**kwargs)
            with self.lock:
                self.sources[index] = source
                if all(item is not None for item in self.sources):
                    self.watchdog.register_video_sources(self.sources)
                    self.registered.set()
            return source

        return create

    def before_read(self, stop_event):
        delay = self.next_read - time.monotonic()
        if delay > 0:
            stop_event.wait(delay)

    def on_batch(self, batch):
        if not self.registered.wait(timeout=5):
            raise RuntimeError("Could not register all camera sources.")
        self.next_read = time.monotonic() + self.interval
        self.watchdog.on_model_inference_started(
            [_frame(image) for _, (image, _, _) in batch]
        )

    def change(self, *, mute):
        with self.lock:
            if not self.registered.is_set():
                raise StreamOperationNotAllowedError("Camera startup is in progress.")
            changed = []
            try:
                for source in self.sources:
                    source.mute() if mute else source.resume()
                    changed.append(source)
            except StreamOperationNotAllowedError:
                for source in changed:
                    source.resume() if mute else source.mute()
                raise


class ActivePipeline:
    """Own a V2 session in the manager's per-pipeline process.

    Args:
        **options: Validated manager options and server workflow resources.
    """

    def __init__(self, **options):
        reference = options["video_reference"]
        resources = v2.resources(
            options["workflow_init_parameters"]["workflows_core.model_manager"],
            disable_sinks=options["disable_sinks"],
        )
        if callable(reference):
            resources["video_producer_factories"] = {"webrtc": reference}
            reference = "webrtc"
        references = reference if isinstance(reference, list) else [reference]
        definition = _bind(
            options["workflow_specification"], options=options, references=references
        )
        try:
            self.plan = v2.prepare(definition, video=True)
        except HTTPException as error:
            raise _invalid() from error

        self.control = _CameraControl(options, count=len(references))
        resources["video_source_control"] = self.control
        self.session = self.plan.create_session(resources=resources)
        self.run = None
        self.options = options
        self.monitor = None

    def start(self, *, use_main_thread=False):
        """Start the native reader and driver threads.

        Args:
            use_main_thread: Manager compatibility argument. The session owns its threads.
        """
        parameters = dict(self.options["workflows_parameters"] or {})
        parameters.pop(self.options["image_input_name"], None)
        parameters.pop(self.options["video_metadata_input_name"], None)
        self.run = self.session.start(
            parameters,
            handlers={self.plan.output_groups[0].name: self._deliver},
            pipeline=PipelineOptions(max_in_flight=2, overload="latest"),
        )
        self.monitor = threading.Thread(target=self._observe, daemon=True)
        self.monitor.start()

    def _observe(self):
        try:
            self.run.wait()
        except ActiveRunError as error:
            logger.warning(
                "V2 pipeline failed at %s (%s)",
                error.stage,
                type(error.__cause__).__name__,
            )
            self._notify("workflow_failure", UpdateSeverity.ERROR)
        finally:
            self._notify(INFERENCE_THREAD_FINISHED_EVENT, UpdateSeverity.INFO)

    def _notify(self, event, severity):
        self.control.watchdog.on_status_update(
            StatusUpdate(
                timestamp=datetime.now(),
                severity=severity,
                event_type=event,
                payload={},
                context="workflow",
            )
        )

    def _deliver(self, result):
        count = len(self.control.sources)
        predictions = [None] * count
        frames = [None] * count
        for row in result.rows():
            image = row.pop("manager_frame")
            if image is None:
                continue
            frame = _frame(image)
            frames[frame.source_id] = frame
            predictions[frame.source_id] = row
            if self.options["preview"]:
                names = self.options["preview_fields"]()
                preview = serialize_row(
                    {k: v for k, v in row.items() if k in names}, preview=True
                )
                self.options["preview"](preview, frame)
        ready = [frame for frame in frames if frame is not None]
        if ready:
            self.control.watchdog.on_model_prediction_ready(ready)
            # Consumption only needs frame identity. Do not retain decoded
            # input pixels for every buffered prediction.
            metadata = [
                replace(frame, image=None) if frame is not None else None
                for frame in frames
            ]
            self.options["on_prediction"](predictions, metadata)
            self.control.watchdog.on_model_prediction_completed(ready)

    @staticmethod
    def serialize_result(result_element, *, excluded_fields=None):
        """Serialize a buffered row when a client consumes it.

        Args:
            result_element: Native output values for one frame.
            excluded_fields: Output names omitted by the caller.

        Returns:
            JSON-compatible V1 fields.
        """
        return serialize_row(result_element, excluded_fields=excluded_fields)

    def mute_stream(self):
        """Mute the session's cameras without resetting tracker state."""
        self.control.change(mute=True)

    def resume_stream(self):
        """Resume the same cameras after a mute."""
        self.control.change(mute=False)

    def terminate(self):
        """Request cooperative source and session shutdown."""
        if self.run and not self.run.done:
            self.run.stop()

    def join(self):
        """Wait for source closure before releasing the model gateway."""
        if self.monitor is not None:
            self.monitor.join(timeout=10)
            if self.monitor.is_alive():
                self.run.cancel()
                self.monitor.join(timeout=5)
            if self.monitor.is_alive():
                raise StreamOperationNotAllowedError("V2 session still draining.")
        self.session.close()
