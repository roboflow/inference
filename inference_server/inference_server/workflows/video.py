"""Single-worker video jobs driven by V2 active sessions."""

import asyncio
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions
from streamvision.workflows_v2 import VideoStatistics

from inference_server import configuration
from inference_server.auth import extract_bearer
from inference_server.gateway_resolver import resolve_gateway
from inference_server.legacy.bridge import LegacyModelBridge, SyncLegacyBridge
from inference_server.workflows import host, v2
from inference_server.workflows.models_provider import GatewayModelsProvider

router = APIRouter(prefix="/workflows/video/jobs", tags=["workflows"])
_MAX_JOBS = 8
_MAX_CAMERAS = 16


def _bind_sources(specification, aliases):
    sources = specification.get("sources")
    if not isinstance(sources, list) or not sources:
        raise HTTPException(422, "Video jobs require declared sources.")
    resolved = []
    members = 0
    for source in sources:
        if not isinstance(source, dict):
            raise HTTPException(422, "Invalid source.")
        kind = source.get("type")
        if kind == "video/stream@v1":
            names = [source.get("reference")]
        elif kind == "video/stream_set@v1":
            names = source.get("references")
        else:
            raise HTTPException(422, "Unsupported video source.")
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(n, str) or n not in aliases for n in names)
        ):
            raise HTTPException(422, "Use configured video source aliases.")
        members += len(names)
        if members > _MAX_CAMERAS:
            raise HTTPException(422, "Too many cameras.")
        # Connection settings, decoder and buffer budgets are host policy.
        item = dict(
            type=kind,
            name=source.get("name"),
            buffer_size=1,
            handoff_size=1,
            stop_timeout=5.0,
        )
        if kind == "video/stream@v1":
            item["reference"] = aliases[names[0]]
        else:
            item["references"] = [aliases[n] for n in names]
            item["batch_size"] = source.get("batch_size")
        resolved.append(item)
    return dict(specification, sources=resolved)


class _Job:
    def __init__(self, owner):
        self.owner = owner
        self.id = uuid.uuid4().hex
        self.statistics = VideoStatistics()
        self.lock = threading.Lock()
        self.latest = {}
        self.delivered = 0
        self.run = None
        self.finished = None
        self.failure = None
        self.stop_requested = False
        self.cancel_requested = False

    def deliver(self, result):
        rows = result.rows(serialize=True)
        with self.lock:
            self.delivered += 1
            self.latest[result.group] = dict(
                cursor=self.delivered,
                source=result.source,
                sequence=result.pulse.sequence,
                outputs=rows,
            )

    def stop(self, *, cancel=False):
        self.stop_requested = True
        self.cancel_requested |= cancel
        if self.run is not None:
            if self.cancel_requested:
                self.run.cancel()
            else:
                self.run.stop()

    def status(self):
        state = self.run.state if self.run else "starting"
        if self.failure:
            state = "failed"
        members = {
            name: dict(
                consumed=m.consumed,
                dropped=m.evicted + m.video_source_dropped,
                closed=m.closed,
            )
            for name, m in self.statistics.members().items()
        }
        return dict(
            id=self.id,
            state=state,
            delivered=self.delivered,
            members=members,
            error=self.failure,
            done=self.finished is not None,
        )

    async def drive(self, plan, provider, inputs):
        session = None
        try:
            resources = v2.resources(provider)
            resources["video_statistics"] = self.statistics
            session = await asyncio.to_thread(plan.create_session, resources=resources)
            handlers = {group.name: self.deliver for group in plan.output_groups}
            self.run = await asyncio.to_thread(
                session.start,
                inputs,
                handlers=handlers,
                pipeline=PipelineOptions(max_in_flight=2, overload="latest"),
            )
            if self.stop_requested:
                self.stop()
            while not self.run.done:
                await asyncio.sleep(0.1)
            await asyncio.to_thread(self.run.wait)
        except Exception as error:
            # Raw reader errors may contain private addresses and credentials.
            self.failure = dict(
                type=type(error).__name__,
                stage=getattr(error, "stage", None),
                step=getattr(error, "step_path", None),
                cause=type(error.__cause__).__name__,
            )
        finally:
            try:
                if session is not None:
                    await asyncio.to_thread(session.close)
            except Exception as error:
                self.failure = dict(
                    type=type(error).__name__,
                    stage=getattr(error, "stage", None),
                    step=getattr(error, "step_path", None),
                    cause=type(error.__cause__).__name__,
                )
            self.finished = time.monotonic()


class VideoJobs:
    """Own video sessions and a gateway when video placement differs from HTTP."""

    def __init__(self):
        if configuration.NUM_WORKERS != 1:
            raise RuntimeError("V2 video requires one server worker.")
        if not configuration.ALLOW_API_KEY_FROM_HEADERS:
            raise RuntimeError("V2 video requires Bearer authentication.")
        try:
            self.token = (
                Path(os.environ["WORKFLOWS_V2_VIDEO_TOKEN_FILE"]).read_bytes().strip()
            )
            self.aliases = json.loads(os.environ["WORKFLOWS_V2_VIDEO_SOURCES"])
        except (KeyError, OSError, ValueError):
            raise RuntimeError(
                "Configure WORKFLOWS_V2_VIDEO_TOKEN_FILE and WORKFLOWS_V2_VIDEO_SOURCES."
            ) from None
        if not self.token or not isinstance(self.aliases, dict) or not self.aliases:
            raise RuntimeError("Configure a nonempty video token and source aliases.")
        if any(
            not name or not isinstance(value, str) or not value.strip()
            for name, value in self.aliases.items()
        ):
            raise RuntimeError("Each camera alias needs a source string.")
        self.backend = os.getenv("WORKFLOWS_V2_VIDEO_GATEWAY", "direct")
        if self.backend not in ("direct", "mmp"):
            raise RuntimeError("Unknown video gateway.")
        self.jobs = {}
        self.gateway = None
        self.bridge = None

    async def start(self, state):
        """Bind the video gateway to the running server loop.

        Args:
            state: Initialized FastAPI application state.
        """
        if self.backend == os.getenv(
            configuration.INFERENCE_GATEWAY_ENV, configuration.INFERENCE_GATEWAY_DEFAULT
        ):
            bridge = state.legacy_bridge
        else:
            self.gateway = resolve_gateway(name=self.backend)
            await self.gateway.start()
            bridge = LegacyModelBridge(self.gateway)
        self.bridge = SyncLegacyBridge(bridge, state.loop_bridge)

    async def close(self):
        """Drain active jobs before shutting down a dedicated gateway."""
        for job in self.jobs.values():
            if job.finished is None:
                job.stop()
        tasks = [job.task for job in self.jobs.values()]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=10)
            for job in self.jobs.values():
                if job.task in pending:
                    job.stop(cancel=True)
            await asyncio.gather(*tasks)
        if self.gateway is not None:
            await self.gateway.shutdown()


def _authorize(request):
    service = request.app.state.video_jobs
    token = request.headers.get("x-workflows-video-token", "").encode()
    if not hmac.compare_digest(token, service.token):
        raise HTTPException(403, "Video access denied.")
    key = extract_bearer(request.headers.get("authorization", ""))
    if not key:
        raise HTTPException(401, "A Roboflow API key is required.")
    owner = hashlib.sha256(key.encode()).digest()
    for name, job in list(service.jobs.items()):
        if job.finished is not None and time.monotonic() - job.finished > 60:
            del service.jobs[name]
    return service, key, owner


def _lookup(request, job_id):
    service, _, owner = _authorize(request)
    job = service.jobs.get(job_id)
    if job is None or job.owner != owner:
        raise HTTPException(404, "Unknown video job.")
    return job


@router.post("", status_code=202)
async def submit(request: Request, payload: dict):
    """Start an active workflow over configured camera aliases.

    Args:
        request: Authenticated server request.
        payload: Inline specification or saved workflow coordinates and static inputs.

    Returns:
        The job identifier and initial state.
    """
    service, key, owner = _authorize(request)
    spec = payload.get("specification")
    if spec is None and payload.get("workspace_name") and payload.get("workflow_id"):
        spec = await asyncio.to_thread(
            host.get_workflow_specification,
            api_key=key,
            workspace_id=payload["workspace_name"],
            workflow_id=payload["workflow_id"],
            use_cache=True,
            workflow_version_id=payload.get("workflow_version_id"),
        )
    if not isinstance(spec, dict):
        raise HTTPException(422, "Missing specification.")
    plan = await asyncio.to_thread(
        v2.prepare, _bind_sources(spec, service.aliases), video=True
    )
    if not plan.output_groups:
        raise HTTPException(422, "A video job needs output groups.")
    inputs = payload.get("inputs", {})
    if not isinstance(inputs, dict):
        raise HTTPException(422, "Expected an input mapping.")
    if len(service.jobs) >= _MAX_JOBS:
        finished = [job for job in service.jobs.values() if job.finished is not None]
        if not finished:
            raise HTTPException(503, "Video job capacity reached.")
        del service.jobs[min(finished, key=lambda job: job.finished).id]
    job = _Job(owner)
    service.jobs[job.id] = job
    provider = GatewayModelsProvider(service.bridge, key, request.url.path)
    job.task = asyncio.create_task(job.drive(plan, provider, inputs))
    return job.status()


@router.get("")
async def list_jobs(request: Request):
    """Return the caller's jobs."""
    service, _, owner = _authorize(request)
    return [job.status() for job in service.jobs.values() if job.owner == owner]


@router.get("/{job_id}")
async def status(request: Request, job_id: str):
    """Return counters and lifecycle state for the requested job."""
    return _lookup(request, job_id).status()


@router.get("/{job_id}/outputs")
async def outputs(request: Request, job_id: str, after: int = 0):
    """Return the latest output per group newer than the requested cursor."""
    job = _lookup(request, job_id)
    with job.lock:
        return [row for row in job.latest.values() if row["cursor"] > after]


@router.delete("/{job_id}")
async def terminate(request: Request, job_id: str, cancel: bool = False):
    """Request graceful stop or cooperative cancellation."""
    job = _lookup(request, job_id)
    if job.finished is None:
        job.stop(cancel=cancel)
    return job.status()
