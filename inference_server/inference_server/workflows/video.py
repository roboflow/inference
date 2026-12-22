"""V2 active sessions behind the stream manager's existing pipeline commands."""

import logging
import threading
import time
from dataclasses import replace
from datetime import datetime
from math import isfinite

from fastapi import HTTPException
from roboflow_workflows.errors import WorkflowSyntaxError
from roboflow_workflows.v2.blocks.sinks.runtime import BackgroundEffects
from roboflow_workflows.v2.engine.errors import ActiveRunError
from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions
from streamvision.camera.buffer_strategies import BufferFillingStrategy
from streamvision.camera.entities import StatusUpdate, UpdateSeverity, VideoFrame
from streamvision.camera.exceptions import StreamOperationNotAllowedError
from streamvision.camera.video_source import VideoSource
from streamvision.stream.pipeline import (
    INFERENCE_RESULTS_DISPATCHING_ERROR_EVENT,
    INFERENCE_THREAD_FINISHED_EVENT,
)

from inference_server.workflows import v2
from inference_server.workflows.compatibility import serialize_row

logger = logging.getLogger(__name__)


def _invalid():
    return WorkflowSyntaxError(
        public_message="Invalid active workflow or source configuration.",
        context="video",
    )


def _is_file_reference(reference):
    # Match the decoder's local-path convention without probing server files.
    return isinstance(reference, str) and (
        reference.lower().startswith("file://")
        or ("://" not in reference and not reference.startswith("/dev/video"))
    )


def _bind(spec, *, options, references):
    # Only the manager's validated video_configuration may select cameras.
    # An active definition supplies its graph and layout, never a second URI.
    if options["max_fps"] is not None and (
        not isfinite(options["max_fps"]) or options["max_fps"] <= 0
    ):
        raise _invalid()

    # Explicit null selects the file decoder's WAIT default in V1. V2 can
    # still evict frames at the reader handoff and at pipeline admission.
    strategy = options.get(
        "source_buffer_filling_strategy", BufferFillingStrategy.DROP_OLDEST
    )
    if (
        strategy in (None, BufferFillingStrategy.WAIT)
        and not callable(options.get("video_reference"))
        and any(_is_file_reference(ref) for ref in references)
    ):
        raise WorkflowSyntaxError(
            public_message=(
                "Workflows V2 cannot guarantee lossless file processing with WAIT. "
                "Use V1 with WAIT and LAZY or select DROP_OLDEST to allow frame loss."
            ),
            context="video",
        )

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
                # Inline children own their own input scope. Only bindings
                # into that scope can refer to this pipeline's camera.
                child = value.get("type") in (
                    "inner_workflow",
                    "roboflow_core/inner_workflow@v1",
                )
                return {
                    k: v if child and k == "workflow_definition" else substitute(v)
                    for k, v in value.items()
                }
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
    if sources:
        # Preserve acquisition policy, but keep camera selection and memory
        # limits under manager control, including for a WebRTC producer.
        for key in (
            "decoder",
            "stall_timeout",
            "stop_timeout",
            "on_failure",
            "on_member_failure",
            "reconnection",
            "end",
            "batch_size",
            "collection_timeout",
        ):
            if key in source:
                camera[key] = source[key]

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


def _pipeline_options(plan):
    # Stage gates serialize calls to each step separately. A read in the
    # following pulse can therefore precede the previous pulse's write.
    types = {step.spec.type for step in plan.steps}
    cache_pair = {"roboflow_core/cache_get@v1", "roboflow_core/cache_set@v1"} <= types
    state_pair = "roboflow_core/state_get@v1" in types and not types.isdisjoint(
        {
            "roboflow_core/state_set@v1",
            "roboflow_core/state_increment@v1",
            "roboflow_core/state_compare_and_set@v1",
        }
    )
    options = PipelineOptions(
        max_in_flight=1 if cache_pair or state_pair else 2, overload="latest"
    )

    return options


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
        provider = options["workflow_init_parameters"]["workflows_core.model_manager"]
        resources = v2.resources(
            provider, disable_sinks=options["disable_sinks"], video=True
        )
        if callable(reference):
            resources["video_producer_factories"] = {"webrtc": reference}
            reference = "webrtc"
        references = reference if isinstance(reference, list) else [reference]
        definition = _bind(
            options["workflow_specification"], options=options, references=references
        )
        try:
            self.plan = v2.prepare(
                definition, video=True, api_key=getattr(provider, "api_key", None)
            )
        except HTTPException as error:
            raise _invalid() from error

        self.control = _CameraControl(options, count=len(references))
        resources["video_source_control"] = self.control
        self.effects = BackgroundEffects(
            max_workers=options.get("workflows_thread_pool_workers", 4),
            when_full="reject",
            on_failure=self._sink_failure,
        )
        resources["sink_effects"] = self.effects
        try:
            self.session = self.plan.create_session(resources=resources)
        except BaseException:
            self.effects.close(timeout=0)
            raise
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
            pipeline=_pipeline_options(self.plan),
        )
        monitor = threading.Thread(target=self._monitor_run, daemon=True)
        monitor.start()
        self.monitor = monitor

    def _monitor_run(self):
        # A manager timeout must not strand the session. Only the monitor
        # knows when all admitted work is finished and close() is legal.
        try:
            self._observe()
        finally:
            self._close()

    def _observe(self):
        try:
            self.run.wait()
        except ActiveRunError as error:
            logger.warning(
                "V2 pipeline failed at %s (%s)",
                error.stage,
                type(error.__cause__).__name__,
            )
            self._notify(
                "workflow_failure",
                UpdateSeverity.ERROR,
                stage=error.stage,
                error_type=type(error.__cause__ or error).__name__,
                pulse=error.pulse,
            )
        finally:
            self._notify(INFERENCE_THREAD_FINISHED_EVENT, UpdateSeverity.INFO)

    def _notify(self, event, severity, **payload):
        self.control.watchdog.on_status_update(
            StatusUpdate(
                timestamp=datetime.now(),
                severity=severity,
                event_type=event,
                payload=payload,
                context="workflow",
            )
        )

    def _delivery_failure(self, error, *, destination):
        # Exception messages may contain source credentials or predictions.
        error_type = type(error).__name__
        logger.warning("V2 %s delivery failed (%s)", destination, error_type)
        self._notify(
            INFERENCE_RESULTS_DISPATCHING_ERROR_EVENT,
            UpdateSeverity.ERROR,
            error_type=error_type,
            error_context=destination,
        )

    def _sink_failure(self, failure):
        # A sink error may include a URL, message text or credentials.
        self._notify(
            INFERENCE_RESULTS_DISPATCHING_ERROR_EVENT,
            UpdateSeverity.ERROR,
            error_context="sink",
            failed=self.effects.stats().failed,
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
                try:
                    names = self.options["preview_fields"]()
                    selected = {k: v for k, v in row.items() if k in names}
                    if (
                        names
                        and names[0] is not None
                        and not isinstance(row.get(names[0]), v2.ImageData)
                    ):
                        # Preserve the manager's first-image fallback for
                        # wildcard, absent and non-image preview selectors.
                        for key, value in row.items():
                            if isinstance(value, v2.ImageData):
                                selected[key] = value
                                break
                    preview = serialize_row(selected, preview=True)
                    self.options["preview"](preview, frame)
                except Exception as error:
                    self._delivery_failure(error, destination="preview")
        ready = [frame for frame in frames if frame is not None]
        if ready:
            self.control.watchdog.on_model_prediction_ready(ready)
            # Consumption only needs frame identity. Do not retain decoded
            # input pixels for every buffered prediction.
            metadata = [
                replace(frame, image=None) if frame is not None else None
                for frame in frames
            ]
            try:
                self.options["on_prediction"](predictions, metadata)
            except Exception as error:
                self._delivery_failure(error, destination="on_prediction")
            else:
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
        if self.monitor is None:
            if self.run is not None:
                self.run.cancel()
                self._monitor_run()
            else:
                self._close()
            return

        # Keep graceful stop + cancellation within the manager's 10s budget.
        self.monitor.join(timeout=6)
        if self.monitor.is_alive():
            if not self.run.done:
                self.run.cancel()
            self.monitor.join(timeout=3)
        if self.monitor.is_alive():
            raise StreamOperationNotAllowedError("V2 session still draining.")

    def _close(self):
        try:
            self.session.close()
        finally:
            timeout = 0 if self.options.get("cancel_thread_pool_tasks_on_exit") else 2
            self.effects.close(timeout=timeout)
            stats = self.effects.stats()
            if stats.abandoned or stats.rejected or stats.pending:
                logger.warning(
                    "V2 sink effects at shutdown: %d rejected, %d abandoned, %d pending",
                    stats.rejected,
                    stats.abandoned,
                    stats.pending,
                )
