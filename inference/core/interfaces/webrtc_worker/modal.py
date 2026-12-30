import os
import subprocess
import time
from pathlib import Path
from queue import Empty
from typing import Dict, Optional

from streamvision.webrtc_worker.modal_session import run_modal_session

from inference.core import logger
from inference.core.env import (
    ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS,
    ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES,
    API_BASE_URL,
    INTERNAL_WEIGHTS_URL_SUFFIX,
    LOG_LEVEL,
    MODAL_TOKEN_ID,
    MODAL_TOKEN_SECRET,
    MODAL_WEB_ENDPOINT_URL,
    MODAL_WORKSPACE_NAME,
    MODAL_WS_ENDPOINT_URL,
    MODEL_CACHE_DIR,
    MODELS_CACHE_AUTH_CACHE_MAX_SIZE,
    MODELS_CACHE_AUTH_CACHE_TTL,
    MODELS_CACHE_AUTH_ENABLED,
    PROJECT,
    ROBOFLOW_INTERNAL_SERVICE_SECRET,
    ROBOFLOW_REGION,
    WEBEXEC_TRANSPORT,
    WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS,
    WEBEXEC_WS_CONNECTION_POOL_SIZE,
    WEBEXEC_WS_FAIL_ON_SESSION_LOSS,
    WEBEXEC_WS_IDLE_RELEASE_SECONDS,
    WEBEXEC_WS_READ_TIMEOUT_SECONDS,
    WEBRTC_DATA_CHANNEL_ACK_WINDOW,
    WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT,
    WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION,
    WEBRTC_MODAL_APP_NAME,
    WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS,
    WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT,
    WEBRTC_MODAL_FUNCTION_GPU,
    WEBRTC_MODAL_FUNCTION_MAX_INPUTS,
    WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT,
    WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS,
    WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW,
    WEBRTC_MODAL_FUNCTION_STARTUP_TIMEOUT,
    WEBRTC_MODAL_FUNCTION_TIME_LIMIT,
    WEBRTC_MODAL_GCP_SECRET_NAME,
    WEBRTC_MODAL_IMAGE_NAME,
    WEBRTC_MODAL_IMAGE_TAG,
    WEBRTC_MODAL_MIN_CPU_CORES,
    WEBRTC_MODAL_MIN_RAM_MB,
    WEBRTC_MODAL_MODELS_PRELOAD_API_KEY,
    WEBRTC_MODAL_PRELOAD_HF_IDS,
    WEBRTC_MODAL_PRELOAD_MODELS,
    WEBRTC_MODAL_RESPONSE_TIMEOUT,
    WEBRTC_MODAL_ROBOFLOW_INTERNAL_SERVICE_NAME,
    WEBRTC_MODAL_ROUTING_REGION,
    WEBRTC_MODAL_RTSP_PLACEHOLDER,
    WEBRTC_MODAL_RTSP_PLACEHOLDER_URL,
    WEBRTC_MODAL_SHUTDOWN_RESERVE,
    WEBRTC_MODAL_TOKEN_ID,
    WEBRTC_MODAL_TOKEN_SECRET,
    WEBRTC_MODAL_USAGE_QUOTA_ENABLED,
    WEBRTC_MODAL_VOLUME_NAME,
    WEBRTC_MODAL_WATCHDOG_TIMEMOUT,
    WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS,
    WEBRTC_SESSION_HEARTBEAT_URL,
    WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE,
)
from inference.core.exceptions import (
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
)
from inference.core.interfaces.webrtc_worker.entities import (
    WebRTCWorkerRequest,
    WebRTCWorkerResult,
)
from inference.core.interfaces.webrtc_worker.request_utils import (
    reuse_resolved_workspace_id_for_webrtc_request,
)
from inference.core.interfaces.webrtc_worker.utils import (
    warmup_cuda,
    workflow_contains_instant_model,
    workflow_contains_preloaded_model,
)
from inference.core.managers.base import ModelManager
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.core.roboflow_api import get_workflow_specification
from inference.core.utils.regions import get_roboflow_environment
from inference.core.version import __version__
from inference.models.aliases import resolve_roboflow_model_alias
from inference.models.owlv2.owlv2 import PRELOADED_HF_MODELS, preload_owlv2_model
from inference.models.utils import ROBOFLOW_MODEL_TYPES
from inference.usage_tracking.collector import usage_collector
from inference.usage_tracking.plan_details import WebRTCPlan

try:
    import modal
except ImportError:
    modal = None


def check_nvidia_smi_gpu() -> str:
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.strip()
        return gpu
    except subprocess.CalledProcessError:
        return ""


if modal is not None:
    docker_tag: str = WEBRTC_MODAL_IMAGE_TAG if WEBRTC_MODAL_IMAGE_TAG else __version__
    if WEBRTC_MODAL_GCP_SECRET_NAME:
        # https://modal.com/docs/reference/modal.Secret#from_name
        secret = modal.Secret.from_name(WEBRTC_MODAL_GCP_SECRET_NAME)
        # https://modal.com/docs/reference/modal.Image#from_gcp_artifact_registry
        video_processing_image = modal.Image.from_gcp_artifact_registry(
            f"{WEBRTC_MODAL_IMAGE_NAME}:{docker_tag}",
            secret=secret,
        )
    else:
        video_processing_image = modal.Image.from_registry(
            f"{WEBRTC_MODAL_IMAGE_NAME}:{docker_tag}"
        )

    video_processing_image = video_processing_image.apt_install("ffmpeg").entrypoint([])

    # https://modal.com/docs/reference/modal.Volume
    rfcache_volume = modal.Volume.from_name(
        WEBRTC_MODAL_VOLUME_NAME, create_if_missing=True
    )

    # https://modal.com/docs/reference/modal.App
    app = modal.App(
        name=WEBRTC_MODAL_APP_NAME,
        image=video_processing_image,
        tags={"tag": docker_tag},
    )

    decorator_kwargs = {
        "min_containers": WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS,
        "buffer_containers": WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS,
        "scaledown_window": WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW,
        "memory": WEBRTC_MODAL_MIN_RAM_MB,
        "cpu": WEBRTC_MODAL_MIN_CPU_CORES,
        "timeout": WEBRTC_MODAL_FUNCTION_TIME_LIMIT,
        # with_options(timeout=...) only changes execution time, not startup.
        "startup_timeout": WEBRTC_MODAL_FUNCTION_STARTUP_TIMEOUT,
        "enable_memory_snapshot": WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT,
        "max_inputs": WEBRTC_MODAL_FUNCTION_MAX_INPUTS,
        "env": {
            "ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS": str(
                ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS
            ),
            "ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES": str(
                ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES
            ),
            "ALLOW_WORKFLOW_BLOCKS_ACCESSING_ENVIRONMENTAL_VARIABLES": "False",
            "DISABLE_INFERENCE_CACHE": "True",
            "DISABLE_VERSION_CHECK": "True",
            "HF_HOME": Path(MODEL_CACHE_DIR).joinpath("hf_home").as_posix(),
            "INTERNAL_WEIGHTS_URL_SUFFIX": INTERNAL_WEIGHTS_URL_SUFFIX,
            "METRICS_ENABLED": "False",
            "MODAL_TOKEN_ID": MODAL_TOKEN_ID,
            "MODAL_TOKEN_SECRET": MODAL_TOKEN_SECRET,
            "MODAL_WEB_ENDPOINT_URL": MODAL_WEB_ENDPOINT_URL,
            "MODAL_WORKSPACE_NAME": MODAL_WORKSPACE_NAME,
            "MODAL_WS_ENDPOINT_URL": MODAL_WS_ENDPOINT_URL,
            "MODEL_CACHE_DIR": MODEL_CACHE_DIR,
            "MODELS_CACHE_AUTH_CACHE_MAX_SIZE": str(MODELS_CACHE_AUTH_CACHE_MAX_SIZE),
            "MODELS_CACHE_AUTH_CACHE_TTL": str(MODELS_CACHE_AUTH_CACHE_TTL),
            "MODELS_CACHE_AUTH_ENABLED": str(MODELS_CACHE_AUTH_ENABLED),
            "LOG_LEVEL": LOG_LEVEL,
            "ONNXRUNTIME_EXECUTION_PROVIDERS": "[CUDAExecutionProvider,CPUExecutionProvider]",
            "PROJECT": PROJECT,
            "PYTHONASYNCIODEBUG": os.getenv("PYTHONASYNCIODEBUG", ""),
            # Resolve workflow grants and usage against the deployment's issuer.
            "API_BASE_URL": API_BASE_URL,
            "ROBOFLOW_REGION": ROBOFLOW_REGION,
            "ROBOFLOW_ENVIRONMENT": get_roboflow_environment(project=PROJECT),
            "ROBOFLOW_INTERNAL_SERVICE_NAME": WEBRTC_MODAL_ROBOFLOW_INTERNAL_SERVICE_NAME,
            "ROBOFLOW_INTERNAL_SERVICE_SECRET": ROBOFLOW_INTERNAL_SERVICE_SECRET,
            "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE": WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE,
            "WEBEXEC_TRANSPORT": WEBEXEC_TRANSPORT,
            "WEBEXEC_WS_CONNECTION_POOL_SIZE": str(WEBEXEC_WS_CONNECTION_POOL_SIZE),
            "WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS": str(
                WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS
            ),
            "WEBEXEC_WS_FAIL_ON_SESSION_LOSS": str(WEBEXEC_WS_FAIL_ON_SESSION_LOSS),
            "WEBEXEC_WS_IDLE_RELEASE_SECONDS": str(WEBEXEC_WS_IDLE_RELEASE_SECONDS),
            "WEBEXEC_WS_READ_TIMEOUT_SECONDS": str(WEBEXEC_WS_READ_TIMEOUT_SECONDS),
            "TELEMETRY_USE_PERSISTENT_QUEUE": "False",
            "TELEMETRY_API_PLAN_CACHE_TTL_SECONDS": str(
                os.getenv("TELEMETRY_API_PLAN_CACHE_TTL_SECONDS", 60)
            ),
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS": str(
                WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS
            ),
            "WEBRTC_MODAL_FUNCTION_GPU": WEBRTC_MODAL_FUNCTION_GPU,
            "WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS": str(
                WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS
            ),
            "WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW": str(
                WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW
            ),
            "WEBRTC_MODAL_FUNCTION_TIME_LIMIT": str(WEBRTC_MODAL_FUNCTION_TIME_LIMIT),
            "WEBRTC_MODAL_IMAGE_NAME": WEBRTC_MODAL_IMAGE_NAME,
            "WEBRTC_MODAL_IMAGE_TAG": WEBRTC_MODAL_IMAGE_TAG,
            "WEBRTC_MODAL_MIN_CPU_CORES": str(
                WEBRTC_MODAL_MIN_CPU_CORES if WEBRTC_MODAL_MIN_CPU_CORES else ""
            ),
            "WEBRTC_MODAL_MIN_RAM_MB": str(
                WEBRTC_MODAL_MIN_RAM_MB if WEBRTC_MODAL_MIN_RAM_MB else ""
            ),
            "WEBRTC_MODAL_MODELS_PRELOAD_API_KEY": (
                str(WEBRTC_MODAL_MODELS_PRELOAD_API_KEY)
                if WEBRTC_MODAL_MODELS_PRELOAD_API_KEY
                else ""
            ),
            "WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT": str(
                WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT
            ),
            "WEBRTC_DATA_CHANNEL_ACK_WINDOW": str(WEBRTC_DATA_CHANNEL_ACK_WINDOW),
            "WEBRTC_MODAL_RTSP_PLACEHOLDER": WEBRTC_MODAL_RTSP_PLACEHOLDER,
            "WEBRTC_MODAL_RTSP_PLACEHOLDER_URL": WEBRTC_MODAL_RTSP_PLACEHOLDER_URL,
            "WEBRTC_MODAL_SHUTDOWN_RESERVE": str(WEBRTC_MODAL_SHUTDOWN_RESERVE),
            "WEBRTC_MODAL_USAGE_QUOTA_ENABLED": str(WEBRTC_MODAL_USAGE_QUOTA_ENABLED),
            "WEBRTC_MODAL_WATCHDOG_TIMEMOUT": str(WEBRTC_MODAL_WATCHDOG_TIMEMOUT),
            "WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION": str(
                WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION
            ),
            "WEBRTC_SESSION_HEARTBEAT_URL": (
                WEBRTC_SESSION_HEARTBEAT_URL if WEBRTC_SESSION_HEARTBEAT_URL else ""
            ),
            "WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS": str(
                WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS
            ),
        },
        "volumes": {MODEL_CACHE_DIR: rfcache_volume},
    }

    # with_options() cannot set routing_region, so it must be baked into the
    # class decorator at deploy time
    if WEBRTC_MODAL_ROUTING_REGION:
        decorator_kwargs["routing_region"] = WEBRTC_MODAL_ROUTING_REGION

    class RTCPeerConnectionModal:
        _model_manager: Optional[ModelManager] = modal.parameter(
            default=None, init=False
        )
        _gpu: Optional[str] = modal.parameter(default=None, init=False)
        _container_startup_time_seconds: Optional[float] = modal.parameter(
            default=0, init=False
        )
        _function_call_number_on_container: Optional[int] = modal.parameter(
            default=0, init=False
        )
        _cold_start: Optional[bool] = modal.parameter(default=True, init=False)

        @modal.enter(snap=True)
        def _preload_workflow_dependencies(self) -> None:
            # Cancelling a first-session import can leave pandas submodules cached
            # without their parent. Finish imports before accepting any inputs.
            from inference.core.workflows.execution_engine.core import (  # noqa: F401
                ExecutionEngine,
            )

        @modal.method()
        def rtc_peer_connection_modal(
            self,
            webrtc_request: WebRTCWorkerRequest,
            q: modal.Queue,
            *,
            workflow_grant_expires_at: Optional[int] = None,
        ):
            """Start a worker after checking any delegated deadline.

            Args:
                webrtc_request: Session configuration from the hosted server.
                q: Queue for the answer and startup errors.
                workflow_grant_expires_at: Issuer deadline for a delegated session.
            """
            if (webrtc_request.api_key or "").startswith("wfgr_"):
                if not webrtc_request.bind_workflow_grant(workflow_grant_expires_at):
                    q.put(
                        WebRTCWorkerResult(
                            exception_type="RoboflowAPINotAuthorizedError",
                            error_message="Stream authorization expired",
                        ).model_dump(),
                        timeout=1,
                    )
                    return
                if not usage_collector.can_report_workflow_usage():
                    q.put(
                        WebRTCWorkerResult(
                            exception_type="WorkflowUsageReportingUnavailable",
                            error_message="Workflow usage reporting unavailable",
                        ).model_dump(),
                        timeout=1,
                    )
                    return
            _workspace_id = reuse_resolved_workspace_id_for_webrtc_request(
                webrtc_request
            )

            workflow_id = webrtc_request.workflow_configuration.workflow_id
            if not workflow_id:
                if webrtc_request.workflow_configuration.workflow_specification:
                    workflow_id = usage_collector._calculate_resource_hash(
                        resource_details=webrtc_request.workflow_configuration.workflow_specification
                    )
                else:
                    workflow_id = "unknown"

            self._function_call_number_on_container += 1
            logger.info("*** Spawning %s:", self.__class__.__name__)
            logger.info("Running on %s", self._gpu)
            logger.info("Inference tag: %s", docker_tag)
            logger.info("Workspace ID: %s", _workspace_id)
            logger.info("Workflow ID: %s", workflow_id)
            logger.info(
                "Preloaded models: %s",
                (
                    ", ".join(self._model_manager.models().keys())
                    if self._model_manager
                    else ""
                ),
            )
            logger.info(
                "Preloaded hf models: %s", ", ".join(PRELOADED_HF_MODELS.keys())
            )
            logger.info("Cold start: %s", self._cold_start)
            logger.info(
                "Function call number on container: %s",
                self._function_call_number_on_container,
            )
            logger.info(
                "Container startup time: %s", self._container_startup_time_seconds
            )
            run_modal_session(
                webrtc_request,
                q,
                workflow_id=workflow_id,
                model_manager=self._model_manager,
                cold_start=self._cold_start,
                function_call_number_on_container=self._function_call_number_on_container,
                container_startup_time_seconds=self._container_startup_time_seconds,
            )

        @modal.exit()
        def stop(self):
            logger.info("Stopping container")

    # Modal derives function name from class name
    # https://modal.com/docs/reference/modal.App#cls
    @app.cls(
        **decorator_kwargs,
    )
    class RTCPeerConnectionModalCPU(RTCPeerConnectionModal):
        # https://modal.com/docs/guide/parametrized-functions#parametrized-functions
        preload_models: str = modal.parameter(default="")
        preload_hf_ids: str = modal.parameter(default="")

        # https://modal.com/docs/reference/modal.enter
        @modal.enter(snap=True)
        def start(self):
            # TODO: pre-load models on CPU
            logger.info("Starting CPU container")
            self._gpu = "CPU"
            self._cold_start = False

    @app.cls(
        **{
            **decorator_kwargs,
            "gpu": WEBRTC_MODAL_FUNCTION_GPU,  # https://modal.com/docs/guide/gpu#specifying-gpu-type
            "experimental_options": {
                "enable_gpu_snapshot": WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT
            },
        }
    )
    class RTCPeerConnectionModalGPU(RTCPeerConnectionModal):
        # https://modal.com/docs/guide/parametrized-functions#parametrized-functions
        preload_models: str = modal.parameter(default="")
        preload_hf_ids: str = modal.parameter(default="")

        # https://modal.com/docs/reference/modal.enter
        # https://modal.com/docs/guide/memory-snapshot#gpu-memory-snapshot
        @modal.enter(snap=True)
        def start(self):
            self._cold_start = False
            time_start = time.time()
            warmup_cuda(max_retries=10, retry_delay=0.5)
            self._gpu = check_nvidia_smi_gpu()
            logger.info("Starting GPU container on %s", self._gpu)
            logger.info("Preload hf ids: %s", self.preload_hf_ids)
            logger.info("Preload models: %s", self.preload_models)
            if self.preload_hf_ids:
                preload_hf_ids = [m.strip() for m in self.preload_hf_ids.split(",")]
                for preload_hf_id in preload_hf_ids:
                    logger.info("Preloading owlv2 base model: %s", preload_hf_id)
                    preload_owlv2_model(preload_hf_id)
            if self.preload_models:
                preload_models = []
                if self.preload_models:
                    preload_models = [m.strip() for m in self.preload_models.split(",")]
                model_registry = RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)
                model_manager = ModelManager(model_registry=model_registry)
                for model_id in preload_models:
                    try:
                        de_aliased_model_id = resolve_roboflow_model_alias(
                            model_id=model_id
                        )
                        logger.info(f"Preloading model: {de_aliased_model_id}")
                        model_manager.add_model(
                            model_id=de_aliased_model_id,
                            api_key=WEBRTC_MODAL_MODELS_PRELOAD_API_KEY,
                            countinference=False,
                            service_secret=ROBOFLOW_INTERNAL_SERVICE_SECRET,
                        )
                    except Exception as exc:
                        logger.error(
                            "Failed to preload model %s: %s",
                            model_id,
                            exc,
                        )
                self._model_manager = model_manager
            time_end = time.time()
            self._container_startup_time_seconds = time_end - time_start

    def spawn_rtc_peer_connection_modal(
        webrtc_request: WebRTCWorkerRequest,
    ) -> WebRTCWorkerResult:
        requested_gpu: Optional[str] = None
        requested_ram_mb: Optional[int] = None
        requested_cpu_cores: Optional[int] = None
        webrtc_plans: Optional[Dict[str, WebRTCPlan]] = (
            usage_collector._plan_details.get_webrtc_plans(
                api_key=webrtc_request.api_key
            )
        )
        if webrtc_plans and webrtc_request.requested_plan:
            if webrtc_request.requested_plan not in webrtc_plans:
                raise RoboflowAPIUnsuccessfulRequestError(
                    f"Unknown requested plan {webrtc_request.requested_plan}, available plans: {', '.join(webrtc_plans.keys())}"
                )
            requested_gpu = webrtc_plans[webrtc_request.requested_plan].gpu
            requested_ram_mb = webrtc_plans[webrtc_request.requested_plan].ram_mb
            requested_cpu_cores = webrtc_plans[webrtc_request.requested_plan].cpu_cores

        # TODO: requested_gpu is replaced with requested_plan
        if (
            webrtc_plans
            and not webrtc_request.requested_plan
            and webrtc_request.requested_gpu
        ):
            gpu_to_plan = {v.gpu: k for k, v in webrtc_plans.items()}
            if webrtc_request.requested_gpu not in gpu_to_plan:
                raise RoboflowAPIUnsuccessfulRequestError(
                    f"Requested gpu {webrtc_request.requested_gpu} not associated with any plan, available gpus: {', '.join(gpu_to_plan.keys())}"
                )
            webrtc_request.requested_plan = gpu_to_plan[webrtc_request.requested_gpu]
            requested_gpu = webrtc_plans[webrtc_request.requested_plan].gpu

        # https://modal.com/docs/reference/modal.Client#from_credentials
        client = modal.Client.from_credentials(
            token_id=WEBRTC_MODAL_TOKEN_ID,
            token_secret=WEBRTC_MODAL_TOKEN_SECRET,
        )
        try:
            modal.App.lookup(
                name=WEBRTC_MODAL_APP_NAME, client=client, create_if_missing=False
            )
        except modal.exception.NotFoundError:
            logger.info("Deploying webrtc modal app %s", WEBRTC_MODAL_APP_NAME)
            app.deploy(name=WEBRTC_MODAL_APP_NAME, client=client, tag=docker_tag)

        workspace_id = reuse_resolved_workspace_id_for_webrtc_request(webrtc_request)
        if not webrtc_request.workflow_configuration.workflow_specification:
            webrtc_request.workflow_configuration.workflow_specification = get_workflow_specification(
                api_key=webrtc_request.api_key,
                workspace_id=webrtc_request.workflow_configuration.workspace_name,
                workflow_id=webrtc_request.workflow_configuration.workflow_id,
                workflow_version_id=webrtc_request.workflow_configuration.workflow_version_id,
            )
        tags = {"tag": docker_tag}
        if workspace_id:
            tags["workspace_id"] = workspace_id

        # TODO: tag function run

        # Modal parametrization
        preload_hf_ids = ""
        if WEBRTC_MODAL_PRELOAD_HF_IDS and workflow_contains_instant_model(
            workflow_specification=webrtc_request.workflow_configuration.workflow_specification
        ):
            logger.info("Parametrized preload hf ids: %s", WEBRTC_MODAL_PRELOAD_HF_IDS)
            preload_hf_ids = WEBRTC_MODAL_PRELOAD_HF_IDS

        preload_models = ""
        if WEBRTC_MODAL_PRELOAD_MODELS and workflow_contains_preloaded_model(
            workflow_specification=webrtc_request.workflow_configuration.workflow_specification,
            preload_models=[m.strip() for m in WEBRTC_MODAL_PRELOAD_MODELS.split(",")],
        ):
            logger.info("Parametrized preload models: %s", WEBRTC_MODAL_PRELOAD_MODELS)
            preload_models = WEBRTC_MODAL_PRELOAD_MODELS

        if requested_gpu:
            RTCPeerConnectionModal = RTCPeerConnectionModalGPU
        else:
            RTCPeerConnectionModal = RTCPeerConnectionModalCPU

        # https://modal.com/docs/reference/modal.Cls#from_name
        deployed_cls = modal.Cls.from_name(
            app_name=app.name,
            name=RTCPeerConnectionModal.__name__,
        )
        deployed_cls.hydrate(client=client)
        if webrtc_request.processing_timeout is None:
            webrtc_request.processing_timeout = WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT
            logger.warning("No timeout specified, using max timeout")
        logger.info(
            "Spawning webrtc modal function with timeout %s",
            webrtc_request.processing_timeout,
        )
        # https://modal.com/docs/reference/modal.Cls#with_options
        cls_with_options = deployed_cls.with_options(
            timeout=webrtc_request.processing_timeout,
        )
        if requested_gpu is not None:
            logger.info(
                "Spawning webrtc modal function with gpu %s",
                requested_gpu,
            )
            # Specify fallback GPU
            # TODO: with_options does not support gpu fallback
            # https://modal.com/docs/examples/gpu_fallbacks#set-fallback-gpus
            cls_with_options = cls_with_options.with_options(
                gpu=requested_gpu,
            )
        if webrtc_request.requested_region:
            logger.info(
                "Spawning webrtc modal function with region %s",
                webrtc_request.requested_region,
            )
            cls_with_options = cls_with_options.with_options(
                region=webrtc_request.requested_region,
            )
        if requested_ram_mb is not None:
            logger.info(
                "Spawning webrtc modal function with ram %s",
                requested_ram_mb,
            )
            cls_with_options = cls_with_options.with_options(
                memory=requested_ram_mb,
            )
        if requested_cpu_cores is not None:
            logger.info(
                "Spawning webrtc modal function with cpu cores %s",
                requested_cpu_cores,
            )
            cls_with_options = cls_with_options.with_options(
                cpu=requested_cpu_cores,
            )
        rtc_modal_obj: RTCPeerConnectionModal = cls_with_options(
            preload_hf_ids=preload_hf_ids,
            preload_models=preload_models,
        )
        # https://modal.com/docs/reference/modal.Queue#ephemeral
        with modal.Queue.ephemeral(client=client) as q:
            logger.info(
                "Spawning webrtc modal function from %s into modal app %s",
                RTCPeerConnectionModal.__name__,
                app.name,
            )
            # https://modal.com/docs/reference/modal.Function#spawn
            # Older workers reject this keyword before running the session.
            # Ordinary sessions still use the deployed two-argument contract.
            deadline = getattr(webrtc_request, "_workflow_grant_expires_at", None)
            options = (
                {"workflow_grant_expires_at": deadline} if deadline is not None else {}
            )
            function_call: modal.FunctionCall = (
                rtc_modal_obj.rtc_peer_connection_modal.spawn(
                    webrtc_request=webrtc_request, q=q, **options
                )
            )
            try:
                answer = WebRTCWorkerResult.model_validate(
                    q.get(block=True, timeout=WEBRTC_MODAL_RESPONSE_TIMEOUT)
                )
            except Empty:
                logger.error("Modal function call timed out, cancelling function call")
                try:
                    function_call.cancel()
                except Exception as cancel_exc:
                    logger.warning(
                        "Failed to cancel timed-out Modal function call: %s",
                        cancel_exc,
                    )
                raise RoboflowAPITimeoutError("Modal function call timed out")
            except Exception as exc:
                logger.error(exc)
                raise exc
            return answer
