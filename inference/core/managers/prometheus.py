import asyncio
import concurrent.futures
import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import psutil
from fastapi import Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    GC_COLLECTOR,
    PLATFORM_COLLECTOR,
    PROCESS_COLLECTOR,
    generate_latest,
)
from prometheus_client.core import REGISTRY, CounterMetricFamily, GaugeMetricFamily
from prometheus_client.multiprocess import MultiProcessCollector, mark_process_dead
from prometheus_client.registry import Collector, CollectorRegistry
from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_fastapi_instrumentator.middleware import (
    PrometheusInstrumentatorMiddleware,
)

from inference.core.devices.utils import GLOBAL_INFERENCE_SERVER_ID
from inference.core.env import METRICS_INCLUDE_SOURCE_LABELS
from inference.core.interfaces.camera.source_reference_sanitizer import (
    sanitize_source_reference,
)
from inference.core.logger import logger
from inference.core.managers.metrics import get_model_metrics

MULTIPROCESS_DIR_ENV = "PROMETHEUS_MULTIPROC_DIR"
METRICS_NAMESPACE = "inference"
# Scrapes and probes are not traffic. The instrumentator matches these as
# regular expressions with ``search``, so they are anchored to the whole path.
EXCLUDED_HANDLERS = [
    f"^{re.escape(path)}$" for path in ("/metrics", "/healthz", "/readiness", "/info")
]
# Live gauge files are named gauge_<mode>_<pid>.db.
_LIVE_GAUGE_FILE_PID = re.compile(r"_(\d+)\.db$")


def get_multiprocess_dir() -> Optional[Path]:
    """Return the Prometheus multiprocess folder, creating it when it is missing.

    With several uvicorn workers, each worker is a separate process with its
    own metric values. When ``PROMETHEUS_MULTIPROC_DIR`` is set, every worker
    writes its values to that folder and ``/metrics`` adds them up, so the
    numbers cover the whole server instead of the worker that answered the
    scrape. The folder must be emptied before the workers start (see
    ``docker/entrypoint/run_uvicorn.sh``).

    Returns:
        The folder, or ``None`` when multiprocess mode is off.
    """
    # An empty value is "off" only through run_uvicorn.sh, which unsets it.
    # In a direct launch, unset it instead: prometheus_client treats an empty
    # value as multiprocess mode on (the legacy server then fails at startup,
    # the new server writes metric files to the working folder).
    raw_dir = os.environ.get(MULTIPROCESS_DIR_ENV)
    if not raw_dir:
        return None

    multiprocess_dir = Path(raw_dir)
    multiprocess_dir.mkdir(parents=True, exist_ok=True)

    return multiprocess_dir


def prune_dead_worker_gauges(multiprocess_dir: Path) -> None:
    """Delete the live gauge files of workers that are no longer running.

    A ``livesum`` gauge must leave the sum when its worker exits.
    ``prometheus_client`` does that in ``mark_process_dead``, which uvicorn
    never calls, so a worker that crashed and was restarted would keep adding
    its last values (for example a stuck queued request count).

    Args:
        multiprocess_dir: The Prometheus multiprocess folder.
    """
    for gauge_file in multiprocess_dir.glob("gauge_live*_*.db"):
        match = _LIVE_GAUGE_FILE_PID.search(gauge_file.name)
        if match is None:
            continue

        pid = int(match.group(1))
        if psutil.pid_exists(pid):
            continue

        try:
            mark_process_dead(pid, path=str(multiprocess_dir))
        except FileNotFoundError:
            # Another worker's scrape deleted it first.
            pass


def build_metrics_registry(collector: Collector) -> CollectorRegistry:
    """Build the registry that ``/metrics`` serves.

    Without multiprocess mode the process-global registry is served, with
    ``collector`` added to it.

    In multiprocess mode the registry reads every worker's values from the
    multiprocess folder. ``collector`` and the ``process_*`` and ``python_*``
    collectors are added on top; they report the worker that answers the
    scrape, because their values can't be added up across workers. The metric
    names are the same in both modes.

    Args:
        collector: Collector computed at scrape time by the answering worker.

    Returns:
        The registry to serve.
    """
    multiprocess_dir = get_multiprocess_dir()
    if multiprocess_dir is not None:
        registry = CollectorRegistry()
        MultiProcessCollector(registry, path=str(multiprocess_dir))
        for served_collector in (
            PROCESS_COLLECTOR,
            PLATFORM_COLLECTOR,
            GC_COLLECTOR,
            collector,
        ):
            registry.register(served_collector)

        return registry

    REGISTRY.register(collector)

    return REGISTRY


class _RouteTemplateMiddleware(PrometheusInstrumentatorMiddleware):
    """Report the requests that no route claims under the ``none`` handler.

    The landing page, mounted at ``/``, serves them. Since 8.1.1,
    prometheus-fastapi-instrumentator reports them under ``/``, which is not
    the path of any route here.
    """

    def _get_handler(self, request: Request) -> Tuple[str, bool]:
        handler, is_templated = super()._get_handler(request)
        if handler == "/":
            return request.url.path, False

        return handler, is_templated


class InferenceInstrumentator:
    """Prometheus metrics for the inference server.

    Instruments the app's HTTP requests and serves the metrics at
    ``endpoint``, for every uvicorn worker in multiprocess mode (see
    ``get_multiprocess_dir``).
    """

    def __init__(self, app, model_manager, endpoint: str = "/metrics"):
        # Must run before any metric is created: the instrumentator rejects a
        # multiprocess folder that does not exist yet.
        self._multiprocess_dir = get_multiprocess_dir()

        self.instrumentator = Instrumentator(
            should_group_untemplated=True,
            excluded_handlers=EXCLUDED_HANDLERS,
        )
        # Previous metric names, kept for a deprecation window.
        self.instrumentator.add(metrics.default())
        self.instrumentator.add(metrics.requests(metric_namespace=METRICS_NAMESPACE))
        # Same as self.instrumentator.instrument(app), with our middleware.
        app.add_middleware(
            _RouteTemplateMiddleware,
            should_group_untemplated=self.instrumentator.should_group_untemplated,
            excluded_handlers=self.instrumentator.excluded_handlers,
            instrumentations=self.instrumentator.instrumentations,
        )

        self.collector = CustomCollector(model_manager)
        self.registry = build_metrics_registry(self.collector)
        app.add_api_route(
            endpoint,
            self._serve_metrics,
            methods=["GET"],
            include_in_schema=False,
        )

    def _serve_metrics(self) -> Response:
        if self._multiprocess_dir is not None:
            prune_dead_worker_gauges(self._multiprocess_dir)
        content = generate_latest(self.registry)

        return Response(content=content, media_type=CONTENT_TYPE_LATEST)

    def set_stream_manager_client(self, stream_manager_client) -> None:
        self.collector.stream_manager_client = stream_manager_client


class CustomCollector(Collector):
    def __init__(self, model_manager, time_window: int = 10):
        super(CustomCollector, self).__init__()
        self.model_manager = model_manager
        self.time_window = time_window
        self.stream_manager_client = None

    def get_metrics(self, maxModels: int = 25):
        now = time.time()
        start = now - self.time_window
        count = 0
        results = {}
        if self.model_manager is None:
            logger.warning(
                "This inference server type does not support custom Prometheus metrics, skipping."
            )
            return results
        for model_id in self.model_manager.models():
            if count >= maxModels:
                break
            try:
                results[model_id] = get_model_metrics(
                    GLOBAL_INFERENCE_SERVER_ID, model_id, min=start, max=now
                )
            except Exception as e:
                logger.debug(
                    "Error getting metrics for model " + model_id + ": " + str(e)
                )
            count += 1
        return results

    async def _fetch_stream_metrics(self) -> Dict[str, dict]:
        # Pipeline status is fetched via TCP IPC to the stream manager process.
        # Pipelines run in separate subprocesses, so socket-based IPC is required.
        pipelines_response = await self.stream_manager_client.list_pipelines()
        pipeline_ids = pipelines_response.pipelines
        metrics = {}
        for pipeline_id in pipeline_ids:
            status_response = await self.stream_manager_client.get_status(pipeline_id)
            report = status_response.report
            latency_reports = report.get("latency_reports", [])
            sources_metadata = report.get("sources_metadata", [])
            camera_fps = self._average_source_fps(sources_metadata)
            source_label = self._extract_source_label(sources_metadata)
            metrics[pipeline_id] = {
                "inference_throughput": report.get("inference_throughput", 0.0),
                "camera_fps": camera_fps,
                "frame_decoding_latency": self._average_latency_field(
                    latency_reports, "frame_decoding_latency"
                ),
                "inference_latency": self._average_latency_field(
                    latency_reports, "inference_latency"
                ),
                "e2e_latency": self._average_latency_field(
                    latency_reports, "e2e_latency"
                ),
                "source": source_label,
            }
        return metrics

    def get_stream_metrics(self) -> Dict[str, dict]:
        if self.stream_manager_client is None:
            return {}
        try:
            try:
                return asyncio.run(self._fetch_stream_metrics())
            except RuntimeError:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    return pool.submit(
                        asyncio.run, self._fetch_stream_metrics()
                    ).result()
        except Exception:
            logger.debug("Failed to fetch stream metrics", exc_info=True)
            return {}

    @staticmethod
    def _average_latency_field(latency_reports: List[dict], field: str) -> float:
        values = [r[field] for r in latency_reports if r.get(field) is not None]
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _average_source_fps(sources_metadata: List[dict]) -> float:
        values = []
        for src in sources_metadata:
            props = src.get("source_properties") or {}
            fps = props.get("fps")
            if fps is not None and fps > 0:
                values.append(fps)
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _sanitize_source_reference(ref: str) -> str:
        return sanitize_source_reference(ref)

    @staticmethod
    def _extract_source_label(sources_metadata: List[dict]) -> str:
        if not METRICS_INCLUDE_SOURCE_LABELS:
            return ""
        refs = []
        for src in sources_metadata:
            ref = src.get("source_reference")
            if ref is not None:
                refs.append(CustomCollector._sanitize_source_reference(str(ref)))
        return ",".join(refs) if refs else ""

    def sanitize_string(self, input_string):
        sanitized_string = re.sub(r"[^a-zA-Z0-9_]", "_", input_string)
        return sanitized_string

    def collect(self):
        results = self.get_metrics()
        num_inferences_total = 0
        num_errors_total = 0
        avg_inference_time_total = 0
        for model_id, metrics in results.items():
            sane_model_id = self.sanitize_string(model_id)
            yield GaugeMetricFamily(
                f"num_inferences_{sane_model_id}",
                f"Number of inferences made in {self.time_window}s",
                value=metrics["num_inferences"],
            )
            yield GaugeMetricFamily(
                f"avg_inference_time_{sane_model_id}",
                f"Average inference time (over inferences completed in {self.time_window}s) to infer this model",
                value=metrics["avg_inference_time"],
            )
            yield GaugeMetricFamily(
                f"num_errors_{sane_model_id}",
                f"Number of errors in {self.time_window}s",
                value=metrics["num_errors"],
            )
            num_inferences_total += metrics["num_inferences"]
            num_errors_total += metrics["num_errors"]
            avg_inference_time_total += metrics["avg_inference_time"]
        yield GaugeMetricFamily(
            "num_inferences_total",
            f"Total number of inferences made in {self.time_window}s",
            value=num_inferences_total,
        )
        yield GaugeMetricFamily(
            "avg_inference_time_total",
            f"Average inference time (over inferences completed in {self.time_window}s) to infer all models.",
            value=avg_inference_time_total,
        )
        yield GaugeMetricFamily(
            "num_errors_total",
            f"Total number of errors in {self.time_window}s",
            value=num_errors_total,
        )

        stream_metrics = self.get_stream_metrics()
        pipeline_labels = ["pipeline_id", "source"]
        inference_fps = GaugeMetricFamily(
            "inference_pipeline_inference_fps",
            "Inference throughput FPS",
            labels=pipeline_labels,
        )
        camera_fps = GaugeMetricFamily(
            "inference_pipeline_camera_fps",
            "Camera source FPS",
            labels=pipeline_labels,
        )
        frame_decoding_latency = GaugeMetricFamily(
            "inference_pipeline_frame_decoding_latency",
            "Average frame decoding latency (seconds)",
            labels=pipeline_labels,
        )
        inference_latency = GaugeMetricFamily(
            "inference_pipeline_inference_latency",
            "Average inference latency (seconds)",
            labels=pipeline_labels,
        )
        e2e_latency = GaugeMetricFamily(
            "inference_pipeline_e2e_latency",
            "Average end-to-end latency (seconds)",
            labels=pipeline_labels,
        )
        for pipeline_id, pm in stream_metrics.items():
            label_values = [pipeline_id, pm["source"]]
            inference_fps.add_metric(label_values, pm["inference_throughput"])
            camera_fps.add_metric(label_values, pm["camera_fps"])
            frame_decoding_latency.add_metric(
                label_values, pm["frame_decoding_latency"]
            )
            inference_latency.add_metric(label_values, pm["inference_latency"])
            e2e_latency.add_metric(label_values, pm["e2e_latency"])
        yield inference_fps
        yield camera_fps
        yield frame_decoding_latency
        yield inference_latency
        yield e2e_latency
        yield GaugeMetricFamily(
            "inference_pipeline_active_streams",
            "Number of active inference pipelines",
            value=len(stream_metrics),
        )
