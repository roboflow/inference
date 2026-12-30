import asyncio
import atexit
import json
import mimetypes
import numbers
import re
import socket
import sys
import time
from collections import defaultdict
from functools import wraps
from queue import Queue
from threading import Event, Lock, Thread
from typing import (
    Any,
    Callable,
    DefaultDict,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
)
from uuid import uuid4

from typing_extensions import ParamSpec

from inference.core.env import (
    API_BASE_URL,
    API_KEY,
    DEDICATED_DEPLOYMENT_ID,
    DEVICE_ID,
    GCP_SERVERLESS,
    LAMBDA,
    OFFLINE_MODE,
    REDIS_HOST,
    ROBOFLOW_INTERNAL_SERVICE_NAME,
    ROBOFLOW_INTERNAL_SERVICE_SECRET,
    ROBOFLOW_SERVICE_SECRET,
)
from inference.core.exceptions import RoboflowAPINotAuthorizedError
from inference.core.interfaces.http.api_key_resolution import header_api_key
from inference.core.logger import logger
from inference.core.roboflow_api import (
    assume_identity_authorised_workspace_db_id,
    build_roboflow_api_headers,
    sendable_service_secret,
)
from inference.core.version import __version__ as inference_version
from inference.core.workflow_credentials import (
    direct_workflow_endpoint,
    is_workflow_grant,
)

try:
    from inference_sdk.config import (
        apply_duration_minimum,
        execution_id,
        outbound_service_secret,
    )
except ImportError:
    apply_duration_minimum = None
    execution_id = None
    outbound_service_secret = None

from .config import TelemetrySettings, get_telemetry_settings
from .decorator_helpers import (
    bind_billing_suppression,
    bind_workflow_preview,
    call_carries_authenticated_non_billable_intent,
    get_model_api_key_from_kwargs,
    get_model_frames_and_input_hw,
    get_model_id_from_kwargs,
    get_model_megapixel_buckets,
    get_model_resource_details_from_kwargs,
    get_request_api_key_from_kwargs,
    get_request_resource_details_from_kwargs,
    get_request_resource_id_from_kwargs,
    get_source_info_from_kwargs,
    get_workflow_api_key_from_kwargs,
    get_workflow_block_api_key_from_kwargs,
    get_workflow_block_frames_from_kwargs,
    get_workflow_block_resource_details_from_kwargs,
    get_workflow_block_resource_id_from_kwargs,
    get_workflow_resource_details_from_kwargs,
    read_batch_billing_context,
    read_source_tags_bound_to_call,
    resolve_workflow_block_execution,
    usage_batch_billing_context,
    usage_billing_suppressed,
    usage_failure_status,
    usage_source_tags,
    usage_workflow_is_preview,
)
from .payload_helpers import (
    APIKey,
    APIKeyHash,
    APIKeyUsage,
    ResourceCategory,
    ResourceID,
    SystemDetails,
    UsagePayload,
    merge_megapixel_buckets,
    response_names_refused_credential,
    send_usage_payload,
    sha256_hash,
    zip_usage_payloads,
)
from .plan_details import PlanDetails
from .redis_queue import RedisQueue
from .sqlite_queue import SQLiteQueue
from .stream_session import stream_session_id as stream_session_id_var
from .utils import (
    collect_func_params,
    internal_service_secret_headers,
    ssl_verify_for_endpoint,
)

T = TypeVar("T")
P = ParamSpec("P")

SUCCESS_OUTCOME = "success"
ERROR_OUTCOME = "error"
UNKNOWN_ERROR_TYPE = "unknown"
ERROR_TYPE_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
ERROR_STATUS_CODE_KEY = "error_status_code"
ERROR_TYPE_KEY = "error_type"


def _zip_queued_payloads(
    usage_payloads: List[APIKeyUsage], ordinary_hashes: Optional[frozenset[APIKeyHash]]
) -> List[APIKeyUsage]:
    # A timed-out grant submission might already have been counted. Keep its
    # timestamps and counters intact even when the queue compacts a full batch.
    ordinary = []
    delegated = []
    for payload in usage_payloads:
        keys = {}
        grants = {}
        for key, rows in payload.items():
            can_merge = (
                key in ordinary_hashes
                if ordinary_hashes is not None
                else not is_workflow_grant(key)
            )
            if can_merge:
                keys[key] = rows
            else:
                grants[key] = rows
        if grants:
            delegated.extend(zip_usage_payloads([grants]))
        if keys:
            ordinary.append(keys)
    # Drain the coalesced ordinary batch before the individually retried windows.
    return zip_usage_payloads(ordinary) + delegated


def _platform_refused_the_credential(error: Exception) -> bool:
    # A 401 is not always about the key. A billing-restricted workspace gets a
    # 401 "AccessException" from validateWorkspaceAccess (for example on the
    # workflow specification fetch) for a key the platform accepted, and
    # /usage/inference does not run that check, so its usage is deliverable.
    # Only a 401 whose body names the credential counts. An error without a
    # readable body (async client, or re-raised without its cause) is recorded
    # as before.
    response = getattr(error.__cause__, "response", None)
    if response is None:
        return False

    credential_refused = response_names_refused_credential(response)

    return credential_refused


class UsageCollector:
    _lock = Lock()

    def __new__(cls, *args, **kwargs):
        with UsageCollector._lock:
            if not hasattr(cls, "_instance"):
                cls._instance = super().__new__(cls)
                cls._instance._queue = None
        return cls._instance

    def __init__(self):
        with UsageCollector._lock:
            if self._queue:
                return

        # Async lock only for async protection, should not be shared between threads
        self._async_lock = None
        try:
            self._async_lock = asyncio.Lock()
        except Exception as exc:
            logger.debug("Failed to create async lock %s", exc)

        self._exec_session_id = f"{time.time_ns()}_{uuid4().hex[:4]}"

        self._settings: TelemetrySettings = get_telemetry_settings()
        self._usage: APIKeyUsage = self.empty_usage_dict(
            exec_session_id=self._exec_session_id
        )

        self._hashed_api_keys: Dict[APIKey, APIKeyHash] = {}
        self._api_keys_hashing_enabled = True

        self._plan_details = PlanDetails(
            api_plan_endpoint_url=self._settings.api_plan_endpoint_url,
            webrtc_plans_endpoint_url=self._settings.webrtc_plans_endpoint_url,
            sqlite_cache_enabled=False,
            api_plan_cache_ttl_seconds=self._settings.api_plan_cache_ttl_seconds,
        )
        if (LAMBDA or GCP_SERVERLESS) and REDIS_HOST:
            logger.debug("Persistence through RedisQueue")
            self._queue: "Queue[UsagePayload]" = RedisQueue()
            self._api_keys_hashing_enabled = False
        elif (LAMBDA or GCP_SERVERLESS) or not self._settings.use_persistent_queue:
            logger.debug("No persistence")
            self._queue: "Queue[UsagePayload]" = Queue(
                maxsize=self._settings.queue_size
            )
            self._api_keys_hashing_enabled = False
        else:
            try:
                self._queue = SQLiteQueue()
                logger.debug("Persistence through SQLiteQueue")
            except Exception as exc:
                logger.debug("Unable to create instance of SQLiteQueue, %s", exc)
                logger.debug("No persistence")
                self._queue: "Queue[UsagePayload]" = Queue(
                    maxsize=self._settings.queue_size
                )
                self._api_keys_hashing_enabled = False
            try:
                self._plan_details = PlanDetails(
                    api_plan_endpoint_url=self._settings.api_plan_endpoint_url,
                    webrtc_plans_endpoint_url=self._settings.webrtc_plans_endpoint_url,
                    api_plan_cache_ttl_seconds=self._settings.api_plan_cache_ttl_seconds,
                )
                logger.debug("Cached plan details")
            except Exception as exc:
                logger.debug("Unable to create instance of SQLiteQueue, %s", exc)
        self._queue_lock = Lock()
        self._enqueue_lock = Lock()

        self._system_info_lock = Lock()
        self._system_info: Dict[str, Any] = {}
        self._resource_details_lock = Lock()
        self._resource_details: DefaultDict[
            APIKey,
            Dict[
                Tuple[
                    ResourceCategory,
                    ResourceID,
                    bool,
                    bool,
                    str,
                    Optional[str],
                    Optional[int],
                ],
                Dict[str, Any],
            ],
        ] = defaultdict(dict)

        self._terminate_collector_thread = Event()
        self._collector_thread = Thread(target=self._usage_collector, daemon=True)
        self._collector_thread.start()

        self._terminate_sender_thread = Event()
        self._sender_thread = Thread(target=self._usage_sender, daemon=True)
        self._sender_thread.start()

        atexit.register(self._cleanup)

    def can_report_workflow_usage(self) -> bool:
        """Check direct delivery before admitting a billable workflow.

        Returns:
            Whether the worker has a reporting secret and an available destination.
            Optional plan metadata is checked separately by the quota watchdog.
        """
        # Workers can be deployed separately from the server that approved the run.
        proof = sendable_service_secret(ROBOFLOW_INTERNAL_SERVICE_SECRET or "")
        if OFFLINE_MODE or not proof or proof != ROBOFLOW_INTERNAL_SERVICE_SECRET:
            return False
        if isinstance(self._queue, RedisQueue):
            return self._queue.is_available()
        return direct_workflow_endpoint(
            API_BASE_URL, self._settings.api_usage_endpoint_url, "usage/inference"
        )

    @staticmethod
    def empty_usage_dict(exec_session_id: str) -> APIKeyUsage:
        usage_dict = {
            "timestamp_start": None,
            "timestamp_stop": None,
            "exec_session_id": exec_session_id,
            "hostname": "",
            "ip_address_hash": "",
            "processed_frames": 0,
            "fps": 0,
            "source_duration": 0,
            "category": "",
            "resource_id": "",
            "resource_details": "{}",
            "hosted": bool(LAMBDA)
            or bool(DEDICATED_DEPLOYMENT_ID)
            or bool(GCP_SERVERLESS)
            or bool(ROBOFLOW_INTERNAL_SERVICE_SECRET),
            "api_key_hash": "",
            "is_gpu_available": False,
            "python_version": sys.version.split()[0],
            "inference_version": inference_version,
            "enterprise": False,
            "execution_duration": 0,
            "megapixel_buckets": {},
        }
        if ROBOFLOW_INTERNAL_SERVICE_SECRET:
            usage_dict["roboflow_internal_secret"] = ROBOFLOW_INTERNAL_SERVICE_SECRET
        if ROBOFLOW_INTERNAL_SERVICE_NAME:
            usage_dict["roboflow_service_name"] = ROBOFLOW_INTERNAL_SERVICE_NAME

        return defaultdict(  # api_key_hash
            lambda: defaultdict(lambda: {**usage_dict})  # category:resource_id
        )

    def _dump_usage_queue_no_lock(self) -> List[APIKeyUsage]:
        usage_payloads: List[APIKeyUsage] = []
        while self._queue:
            if self._queue.empty():
                break
            payload = self._queue.get_nowait()
            if not payload:
                continue
            if not isinstance(payload, list):
                payload = [payload]
            usage_payloads.extend(payload)
        return usage_payloads

    def _dump_usage_queue_with_lock(self) -> List[APIKeyUsage]:
        with self._queue_lock:
            usage_payloads = self._dump_usage_queue_no_lock()
        return usage_payloads

    def _calculate_api_key_hash(self, api_key: APIKey) -> APIKeyHash:
        api_key = api_key or API_KEY or ""
        # Memory and Redis rows already carry the key. Only SQLite needs a
        # process-local lookup to recover the credential from the stored hash.
        if not api_key or not self._api_keys_hashing_enabled:
            return api_key
        api_key_hash = self._hashed_api_keys.get(api_key)
        if not api_key_hash:
            api_key_hash = sha256_hash(api_key, length=-1)
            self._hashed_api_keys[api_key] = api_key_hash
        return api_key_hash

    @staticmethod
    def _calculate_resource_hash(resource_details: Dict[str, Any]) -> str:
        return sha256_hash(json.dumps(resource_details, sort_keys=True))

    @staticmethod
    def _is_billable(resource_details: Optional[Dict[str, Any]]) -> bool:
        """Normalize the pass-through billing flag for aggregation partitioning."""
        if not resource_details:
            return True
        billable = resource_details.get("billable")
        return not (
            billable is False
            or (isinstance(billable, str) and billable.lower() == "false")
        )

    @staticmethod
    def _is_preview(resource_details: Optional[Dict[str, Any]]) -> bool:
        """Normalize the preview flag for aggregation partitioning.

        Partitioned on for the same reason `billable` is: a preview run and a
        production run of the same resource inside one flush window would
        otherwise collapse into a single row whose `is_preview` is whichever was
        written last, making preview traffic indistinguishable from billed
        traffic.
        """
        if not resource_details:
            return False
        preview = resource_details.get("is_preview")
        return preview is True or (
            isinstance(preview, str) and preview.lower() == "true"
        )

    @staticmethod
    def _normalize_error_type(error_type: Any) -> str:
        if not isinstance(error_type, str):
            return UNKNOWN_ERROR_TYPE
        error_type = error_type.strip()
        if not ERROR_TYPE_PATTERN.fullmatch(error_type):
            return UNKNOWN_ERROR_TYPE
        return error_type

    @staticmethod
    def _normalize_error_status_code(status_code: Any) -> Optional[int]:
        if isinstance(status_code, bool) or not isinstance(
            status_code, numbers.Integral
        ):
            return None
        status_code = int(status_code)
        if not 400 <= status_code <= 599:
            return None
        return status_code

    @classmethod
    def _normalize_error_metadata(
        cls, resource_details: Dict[str, Any]
    ) -> Dict[str, Any]:
        resource_details = dict(resource_details)
        if "error" not in resource_details:
            resource_details.pop(ERROR_TYPE_KEY, None)
            resource_details.pop(ERROR_STATUS_CODE_KEY, None)
            return resource_details

        resource_details[ERROR_TYPE_KEY] = cls._normalize_error_type(
            resource_details.get(ERROR_TYPE_KEY)
        )
        error_status_code = cls._normalize_error_status_code(
            resource_details.get(ERROR_STATUS_CODE_KEY)
        )
        if error_status_code is None:
            resource_details.pop(ERROR_STATUS_CODE_KEY, None)
        else:
            resource_details[ERROR_STATUS_CODE_KEY] = error_status_code
        return resource_details

    @classmethod
    def _usage_outcome(
        cls, resource_details: Optional[Dict[str, Any]]
    ) -> Tuple[str, Optional[str], Optional[int]]:
        if not resource_details or "error" not in resource_details:
            return SUCCESS_OUTCOME, None, None
        error_type = cls._normalize_error_type(resource_details.get(ERROR_TYPE_KEY))
        error_status_code = cls._normalize_error_status_code(
            resource_details.get(ERROR_STATUS_CODE_KEY)
        )
        return ERROR_OUTCOME, error_type, error_status_code

    @classmethod
    def _resource_details_key(
        cls,
        category: ResourceCategory,
        resource_id: ResourceID,
        resource_details: Optional[Dict[str, Any]],
    ) -> Tuple[
        ResourceCategory,
        ResourceID,
        bool,
        bool,
        str,
        Optional[str],
        Optional[int],
    ]:
        outcome, error_type, error_status_code = cls._usage_outcome(resource_details)
        return (
            category,
            resource_id,
            cls._is_billable(resource_details),
            cls._is_preview(resource_details),
            outcome,
            error_type,
            error_status_code,
        )

    @classmethod
    def _usage_key(
        cls,
        category: ResourceCategory,
        resource_id: ResourceID,
        resource_details: Optional[Dict[str, Any]],
        stream_session_id: Optional[str] = None,
    ) -> str:
        billable = str(cls._is_billable(resource_details)).lower()
        outcome, error_type, error_status_code = cls._usage_outcome(resource_details)
        usage_key = f"{category}:{resource_id}:billable={billable}:outcome={outcome}"
        if cls._is_preview(resource_details):
            usage_key = f"{usage_key}:preview=true"
        if outcome == ERROR_OUTCOME:
            usage_key = f"{usage_key}:error_type={error_type}"
            if error_status_code is not None:
                usage_key = f"{usage_key}:error_status_code={error_status_code}"
        source_tags = [
            (resource_details or {}).get("source"),
            (resource_details or {}).get("source_info"),
        ]
        if any(tag is not None for tag in source_tags):
            usage_key = f"{usage_key}:source_tags={sha256_hash(json.dumps(source_tags), length=64)}"
        billing_context = (resource_details or {}).get("billing_context")
        if billing_context is not None:
            usage_key = (
                f"{usage_key}:billing_context={sha256_hash(billing_context, length=64)}"
            )
        if stream_session_id:
            usage_key = f"{usage_key}:{stream_session_id}"
        return usage_key

    def _ordinary_hashes(self) -> Optional[frozenset[APIKeyHash]]:
        if not self._api_keys_hashing_enabled:
            return None
        # After a restart an unknown SQLite hash could belong to a grant.
        return frozenset(
            digest
            for key, digest in self._hashed_api_keys.copy().items()
            if not is_workflow_grant(key)
        )

    def _enqueue_payload(self, payload: UsagePayload):
        logger.debug("Enqueuing usage payload")
        if not payload:
            return
        with self._queue_lock:
            if not self._queue.full():
                self._queue.put(payload)
            else:
                usage_payloads = self._dump_usage_queue_no_lock()
                usage_payloads.append(payload)
                merged_usage_payloads = _zip_queued_payloads(
                    usage_payloads, self._ordinary_hashes()
                )
                # Distinct sessions may not compress below the queue capacity.
                # Keep the merged payloads in one slot so enqueueing cannot
                # block while holding the lock needed by the queue consumer.
                self._queue.put(merged_usage_payloads)

    def record_resource_details(
        self,
        category: str,
        resource_details: Dict[str, Any],
        resource_id: str = "",
        api_key: str = "",
    ):
        """Cache reusable resource metadata for ordinary API keys.

        Workflow grants keep metadata on the usage row only. Origins and batch
        billing details also remain specific to each call.

        Args:
            category: Usage category owning the resource.
            resource_details: Metadata to cache; the caller's mapping is unchanged.
            resource_id: Resource identifier, derived from cacheable metadata
                when omitted.
            api_key: Credential for the resource. Workflow grants skip this cache.

        Raises:
            ValueError: The usage category is empty.
        """
        if not category:
            raise ValueError("Category is compulsory when recording resource details.")
        if is_workflow_grant(api_key):
            return
        if not resource_details or not isinstance(resource_details, dict):
            logger.debug(
                "Tried to record non-dict resource details, '%s'", resource_details
            )
            return
        resource_details = self._normalize_error_metadata(resource_details)
        # Origins and batch billing belong to the current call. Caching a job's
        # context would retain it indefinitely or attach it to another call.
        resource_details.pop("source", None)
        resource_details.pop("source_info", None)
        resource_details.pop("billing_context", None)

        if not resource_id:
            resource_id = UsageCollector._calculate_resource_hash(
                resource_details=resource_details
            )

        with self._resource_details_lock:
            api_key_resource_details = self._resource_details[api_key]
            resource_details_key = self._resource_details_key(
                category=category,
                resource_id=resource_id,
                resource_details=resource_details,
            )
            api_key_resource_details[resource_details_key] = dict(resource_details)

    @staticmethod
    def system_info(
        ip_address: Optional[str] = None,
        hostname: Optional[str] = None,
        dedicated_deployment_id: Optional[str] = None,
    ) -> SystemDetails:
        if not dedicated_deployment_id:
            dedicated_deployment_id = DEDICATED_DEPLOYMENT_ID
        if not hostname:
            try:
                hostname = socket.gethostname()
            except Exception as exc:
                logger.warning("Could not obtain hostname, %s", exc)
                hostname = ""
        if dedicated_deployment_id:
            hostname = f"{dedicated_deployment_id}:{hostname}"
        else:
            hostname = sha256_hash(hostname)

        if OFFLINE_MODE and not ip_address:
            # Avoid hostname resolution and the public 8.8.8.8 UDP route probe
            # even when this helper is called directly outside record_usage().
            ip_address = "127.0.0.1"
        if not ip_address:
            try:
                ip_address: str = socket.gethostbyname(socket.gethostname())
            except Exception as exc:
                logger.warning("Could not obtain IP address, %s", exc)
                s = None
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.connect(("8.8.8.8", 80))
                    ip_address = s.getsockname()[0]
                except:
                    ip_address: str = socket.gethostbyname("localhost")

                if s:
                    s.close()
        ip_address_hash_hex = sha256_hash(ip_address)

        return {
            "hostname": hostname,
            "ip_address_hash": ip_address_hash_hex,
            "is_gpu_available": False,  # TODO
        }

    def record_system_info(
        self,
        ip_address: Optional[str] = None,
    ):
        if self._system_info:
            return
        with self._system_info_lock:
            self._system_info = self.system_info(
                ip_address=ip_address,
            )
        logger.debug("Usage (system info): %s", self._system_info)

    @staticmethod
    def _guess_source_type(source: str) -> str:
        mime_type, _ = mimetypes.guess_type(source)
        stream_schemes = ["rtsp", "rtmp"]
        source_type = None
        if mime_type and mime_type.startswith("video"):
            source_type = "video"
        elif mime_type and mime_type.startswith("image"):
            source_type = "image"
        elif mime_type:
            logger.debug("Unhandled mime type")
            source_type = mime_type.split("/")[0]
        elif not mime_type and str.isnumeric(source):
            source_type = "camera"
        elif not mime_type and any(
            source.lower().startswith(s) for s in stream_schemes
        ):
            source_type = "stream"
        return source_type

    def _update_usage_payload(
        self,
        source: str,
        category: str,
        frames: int = 1,
        api_key: APIKey = "",
        resource_details: Optional[Dict[str, Any]] = None,
        resource_id: str = "",
        inference_test_run: bool = False,
        fps: float = 0,
        execution_duration: float = 0,
        roboflow_service_name: Optional[str] = None,
        roboflow_internal_secret: Optional[str] = None,
        megapixel_buckets: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        source = str(source) if source else ""
        try:
            frames = int(frames)
        except Exception:
            frames = 0
        api_key_hash = self._calculate_api_key_hash(api_key=api_key)
        provided_resource_details = self._normalize_error_metadata(
            resource_details or {}
        )
        if not resource_id and provided_resource_details:
            # Match the cache's resource ID; a batch job does not define a new
            # resource. Its context still partitions the usage key below.
            resource_id = UsageCollector._calculate_resource_hash(
                resource_details={
                    key: value
                    for key, value in provided_resource_details.items()
                    if key not in {"source", "source_info", "billing_context"}
                }
            )
        resource_details_key = self._resource_details_key(
            category=category,
            resource_id=resource_id,
            resource_details=provided_resource_details,
        )
        with self._resource_details_lock:
            cached_resource_details = self._resource_details.get(api_key, {}).get(
                resource_details_key
            )
            if cached_resource_details is not None:
                cached_resource_details = dict(cached_resource_details)
        # Cached details may contain stable resource metadata, but per-request
        # values such as billable and error must always remain authoritative.
        resource_details = {
            **(cached_resource_details or {}),
            **provided_resource_details,
        }
        resource_details = self._normalize_error_metadata(resource_details)
        with self._system_info_lock:
            ip_address_hash = self._system_info["ip_address_hash"]
            is_gpu_available = self._system_info["is_gpu_available"]
            hostname = self._system_info["hostname"]
        stream_session_id = stream_session_id_var.get()
        usage_key = self._usage_key(
            category=category,
            resource_id=resource_id,
            resource_details=resource_details,
            stream_session_id=stream_session_id,
        )
        with UsageCollector._lock:
            source_usage = self._usage[api_key_hash][usage_key]
            if not source_usage["timestamp_start"]:
                source_usage["timestamp_start"] = time.time_ns()
            source_usage["timestamp_stop"] = time.time_ns()
            source_usage["processed_frames"] += frames if not inference_test_run else 0
            source_usage["source_duration"] += (
                frames / fps if fps and not inference_test_run else 0
            )
            source_usage["fps"] = fps if isinstance(fps, numbers.Number) else 0
            source_usage["category"] = category
            source_usage["resource_id"] = resource_id
            source_usage["resource_details"] = json.dumps(resource_details)
            source_usage["api_key_hash"] = api_key_hash
            source_usage["hostname"] = hostname
            source_usage["ip_address_hash"] = ip_address_hash
            source_usage["is_gpu_available"] = is_gpu_available
            source_usage["execution_duration"] += execution_duration
            if megapixel_buckets and not inference_test_run:
                source_usage["megapixel_buckets"] = merge_megapixel_buckets(
                    source_usage.get("megapixel_buckets"),
                    megapixel_buckets,
                )
            if (
                roboflow_service_name
                and roboflow_service_name != "external"
                and roboflow_internal_secret
            ):
                source_usage["roboflow_service_name"] = roboflow_service_name
                source_usage["roboflow_internal_secret"] = roboflow_internal_secret

            if stream_session_id:
                source_usage["stream_session_id"] = stream_session_id

            exec_session_id = None
            if execution_id is not None:
                exec_session_id = execution_id.get()
            if exec_session_id:
                source_usage["exec_session_id"] = exec_session_id

    def record_usage(
        self,
        source: str,
        category: str,
        frames: int = 1,
        api_key: APIKey = "",
        resource_details: Optional[Dict[str, Any]] = None,
        resource_id: str = "",
        inference_test_run: bool = False,
        fps: float = 0,
        execution_duration: float = 0,
        roboflow_service_name: Optional[str] = None,
        roboflow_internal_secret: Optional[str] = None,
        megapixel_buckets: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        if OFFLINE_MODE:
            return
        if not api_key:
            return
        self.record_system_info()
        self.record_resource_details(
            category=category,
            resource_details=resource_details,
            resource_id=resource_id,
            api_key=api_key,
        )
        self._update_usage_payload(
            source=source,
            category=category,
            frames=frames,
            api_key=api_key,
            resource_details=resource_details,
            resource_id=resource_id,
            inference_test_run=inference_test_run,
            fps=fps,
            execution_duration=execution_duration,
            roboflow_service_name=roboflow_service_name,
            roboflow_internal_secret=roboflow_internal_secret,
            megapixel_buckets=megapixel_buckets,
        )

    async def async_record_usage(
        self,
        source: str,
        category: str,
        frames: int = 1,
        api_key: APIKey = "",
        resource_details: Optional[Dict[str, Any]] = None,
        resource_id: str = "",
        inference_test_run: bool = False,
        fps: float = 0,
        execution_duration: float = 0,
        roboflow_service_name: Optional[str] = None,
        roboflow_internal_secret: Optional[str] = None,
        megapixel_buckets: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        if self._async_lock:
            async with self._async_lock:
                self.record_usage(
                    source=source,
                    category=category,
                    frames=frames,
                    api_key=api_key,
                    resource_details=resource_details,
                    resource_id=resource_id,
                    inference_test_run=inference_test_run,
                    fps=fps,
                    execution_duration=execution_duration,
                    roboflow_service_name=roboflow_service_name,
                    roboflow_internal_secret=roboflow_internal_secret,
                    megapixel_buckets=megapixel_buckets,
                )
        else:
            self.record_usage(
                source=source,
                category=category,
                frames=frames,
                api_key=api_key,
                resource_details=resource_details,
                resource_id=resource_id,
                inference_test_run=inference_test_run,
                fps=fps,
                execution_duration=execution_duration,
                roboflow_service_name=roboflow_service_name,
                roboflow_internal_secret=roboflow_internal_secret,
                megapixel_buckets=megapixel_buckets,
            )

    def _usage_collector(self):
        while True:
            if self._terminate_collector_thread.wait(self._settings.flush_interval):
                break
            self._enqueue_usage_payload()
        logger.debug("Terminating collector thread")
        self._enqueue_usage_payload()

    def _enqueue_usage_payload(self):
        with self._enqueue_lock:
            if not self._usage:
                return
            with UsageCollector._lock:
                payload = self._usage
                self._usage = self.empty_usage_dict(
                    exec_session_id=self._exec_session_id
                )
            self._enqueue_payload(payload=payload)

    def _usage_sender(self):
        while True:
            if self._terminate_sender_thread.wait(self._settings.flush_interval):
                break
            self._flush_queue()
        logger.debug("Terminating sender thread")
        self._flush_queue()

    def _flush_queue(self):
        if OFFLINE_MODE:
            # Leave any usage persisted by an earlier online run untouched.
            # Draining before the sender-level guard would silently discard it.
            return
        usage_payloads = self._dump_usage_queue_with_lock()
        if not usage_payloads:
            return
        merged_payloads = _zip_queued_payloads(usage_payloads, self._ordinary_hashes())
        self._offload_to_api(payloads=merged_payloads)

    def _offload_to_api(self, payloads: List[APIKeyUsage]):
        if OFFLINE_MODE:
            return
        ssl_verify = ssl_verify_for_endpoint(self._settings.api_usage_endpoint_url)
        secret_headers = internal_service_secret_headers(
            self._settings.api_usage_endpoint_url
        )

        hashes_to_api_keys = {
            key_hash: key for key, key_hash in self._hashed_api_keys.copy().items()
        }

        for payload in payloads:
            if not self._api_keys_hashing_enabled:
                hashes_to_api_keys = {key: key for key in payload}
            for api_key_hash, resource_payloads in payload.items():
                if api_key_hash not in hashes_to_api_keys:
                    logger.debug(
                        "Cannot obtain plan details, api key hash cannot be resolved"
                    )
                    continue
                api_key = hashes_to_api_keys[api_key_hash]
                if is_workflow_grant(api_key) and not direct_workflow_endpoint(
                    API_BASE_URL,
                    self._settings.api_usage_endpoint_url,
                    "usage/inference",
                ):
                    # Leave this row unresolved for retry. Other keys in the
                    # same flush retain their configured telemetry endpoint.
                    del hashes_to_api_keys[api_key_hash]
                    continue
                api_key_plan_details = self._plan_details.get_api_key_plan(
                    api_key=api_key
                )

                for resource_payload in resource_payloads.values():
                    resource_payload["enterprise"] = api_key_plan_details[
                        self._plan_details._is_enterprise_col_name
                    ]

            api_keys_hashes_failed = send_usage_payload(
                payload=payload,
                api_usage_endpoint_url=self._settings.api_usage_endpoint_url,
                hashes_to_api_keys=hashes_to_api_keys,
                ssl_verify=ssl_verify,
                extra_headers=build_roboflow_api_headers(
                    explicit_headers=secret_headers
                ),
            )
            if api_keys_hashes_failed:
                logger.debug(
                    "Failed to send usage for %s API keys",
                    len(api_keys_hashes_failed),
                )
            for api_key_hash in list(payload.keys()):
                if api_key_hash not in api_keys_hashes_failed:
                    del payload[api_key_hash]
            if payload:
                # Rows queued by earlier versions can hold the API key.
                for resource_payloads in payload.values():
                    for resource_payload in resource_payloads.values():
                        resource_payload.pop("api_key", None)
                logger.debug("Enqueuing back unsent payload")
                self._enqueue_payload(payload=payload)

    def push_usage_payloads(self):
        self._enqueue_usage_payload()
        self._flush_queue()

    async def async_push_usage_payloads(self):
        if self._async_lock:
            async with self._async_lock:
                self.push_usage_payloads()
        else:
            self.push_usage_payloads()

    @staticmethod
    def _extract_usage_params_from_func_kwargs(
        usage_fps: float,
        usage_api_key: str,
        usage_workflow_id: str,
        usage_workflow_preview: bool,
        usage_inference_test_run: bool,
        usage_billable: bool,
        execution_duration: float,
        func: Callable[[Any], Any],
        category: Literal["model", "workflows", "workflow_block", "request", "modal"],
        error_details: Optional[Dict[str, Any]],
        args: List[Any],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        func_kwargs = collect_func_params(func, args, kwargs)
        # Downgrade-only: the request scope suppresses billing for rows recorded
        # on behalf of a caller who authenticated the intent, but never restores
        # it for a caller that opted out some other way.
        billable = usage_billable and not usage_billing_suppressed.get()
        resource_details = {
            "billable": billable,
        }
        if DEDICATED_DEPLOYMENT_ID:
            resource_details["dedicated_deployment_id"] = DEDICATED_DEPLOYMENT_ID
        if DEVICE_ID:
            resource_details["device_id"] = DEVICE_ID
        resource_id = ""
        frames = 1
        megapixel_buckets: Dict[str, Dict[str, Any]] = {}
        # TODO: add requires_api_key, True if workflow definition comes from platform or model comes from workspace
        if category == "workflows":
            workflow_api_key = get_workflow_api_key_from_kwargs(func_kwargs)
            if workflow_api_key:
                usage_api_key = workflow_api_key
            workflow_resource_details = get_workflow_resource_details_from_kwargs(
                func_kwargs
            )
            if not usage_workflow_id:
                if workflow_resource_details:
                    usage_workflow_id = UsageCollector._calculate_resource_hash(
                        resource_details=workflow_resource_details
                    )
                else:
                    usage_workflow_id = "unknown"
            resource_id = usage_workflow_id
            workflow_resource_details["is_preview"] = usage_workflow_preview
            resource_details = {**resource_details, **workflow_resource_details}
            source_tag = usage_source_tags.get().get("source")
            if source_tag:
                resource_details["source"] = source_tag
        elif category == "model":
            model_id = get_model_id_from_kwargs(func_kwargs)
            if model_id:
                resource_id = model_id
            else:
                resource_id = "unknown"
            model_resource_details = get_model_resource_details_from_kwargs(func_kwargs)
            if model_resource_details:
                resource_details = {**resource_details, **model_resource_details}
            if not usage_api_key:
                usage_api_key = get_model_api_key_from_kwargs(func_kwargs) or ""
            frames, input_hw = get_model_frames_and_input_hw(func_kwargs)
            megapixel_buckets = get_model_megapixel_buckets(
                frames=frames,
                input_hw=input_hw,
                execution_duration=execution_duration,
                inference_test_run=usage_inference_test_run,
            )
        elif category == "workflow_block":
            block_api_key = get_workflow_block_api_key_from_kwargs(func_kwargs)
            if not usage_api_key and block_api_key:
                usage_api_key = block_api_key
            resource_id = (
                get_workflow_block_resource_id_from_kwargs(func_kwargs) or "unknown"
            )
            block_resource_details = get_workflow_block_resource_details_from_kwargs(
                func_kwargs
            )
            frames = get_workflow_block_frames_from_kwargs(func_kwargs)
            execution_duration, execution_details = resolve_workflow_block_execution(
                execution_duration=execution_duration,
            )
            # The block's own measurement replaces the decorator's wall clock,
            # so it has not been through the serverless floor yet.
            execution_duration = UsageCollector._apply_duration_floor(
                execution_duration
            )
            resource_details = {
                **resource_details,
                **block_resource_details,
                **execution_details,
            }
            # Request-level flags the engine never passes into `step.run()`.
            # Preview is published by the parent `run_workflow` decorator;
            # `billable` is already inherited via `usage_billing_suppressed`.
            resource_details["is_preview"] = (
                usage_workflow_preview or usage_workflow_is_preview.get()
            )
            source_tag = usage_source_tags.get().get("source")
            if source_tag:
                resource_details["source"] = source_tag
        elif category == "request":
            request_api_key = get_request_api_key_from_kwargs(func_kwargs)
            request_resource_details = get_request_resource_details_from_kwargs(
                func_kwargs
            )
            request_resource_id = get_request_resource_id_from_kwargs(func_kwargs)
            if request_api_key:
                usage_api_key = request_api_key
            if request_resource_details:
                resource_details = {**resource_details, **request_resource_details}
            if request_resource_id:
                resource_id = request_resource_id
            else:
                resource_id = "unknown"
        else:
            resource_id = "unknown"
            category = "unknown"

        billing_context = usage_batch_billing_context.get()
        if billing_context is not None:
            resource_details["billing_context"] = billing_context

        source_info = get_source_info_from_kwargs(func_kwargs)
        if source_info:
            resource_details["source_info"] = source_info

        if error_details is not None:
            resource_details = {**resource_details, **error_details}

        source = None
        runtime_parameters = func_kwargs.get("runtime_parameters")
        if (
            isinstance(runtime_parameters, dict)
            and "image" in func_kwargs["runtime_parameters"]
        ):
            images = runtime_parameters["image"]
            if not isinstance(images, list):
                images = [images]
            image = images[0]
            if isinstance(image, dict):
                source = image.get("value")
            elif hasattr(image, "_image_reference"):
                source = image._image_reference

        if not usage_api_key:
            if "api_key" in func_kwargs and func_kwargs["api_key"]:
                usage_api_key = func_kwargs["api_key"]
            elif "self" in func_kwargs:
                _self = func_kwargs.get("self")
                if hasattr(_self, "api_key") and _self.api_key:
                    usage_api_key = _self.api_key
            if (
                not usage_api_key
                and "kwargs" in func_kwargs
                and isinstance(func_kwargs["kwargs"], dict)
                and "api_key" in func_kwargs["kwargs"]
                and func_kwargs["kwargs"]["api_key"]
            ):
                usage_api_key = func_kwargs["kwargs"]["api_key"]
            if not usage_api_key:
                # `Authorization: Bearer` key lives only in the request-scoped
                # ContextVar - routes that keep the resolved key in a local
                # variable never expose it through any bound parameter.
                usage_api_key = header_api_key.get() or ""

        # Only the explicit legacy parameter can override service identity;
        # inherited source_info identifies the caller's feature.
        roboflow_service_name = func_kwargs.get("source_info")
        request = func_kwargs.get("request")
        query_params = getattr(request, "query_params", {})
        if query_params.get("source_info_origin") == "context":
            roboflow_service_name = None

        roboflow_internal_secret = func_kwargs.get("service_secret")

        return {
            "source": source,
            "api_key": usage_api_key,
            "category": category,
            "resource_details": resource_details,
            "resource_id": resource_id,
            "inference_test_run": usage_inference_test_run,
            "fps": usage_fps,
            "execution_duration": execution_duration,
            "roboflow_service_name": roboflow_service_name,
            "roboflow_internal_secret": roboflow_internal_secret,
            "frames": frames,
            "megapixel_buckets": megapixel_buckets,
        }

    @staticmethod
    def _apply_duration_floor(raw: float) -> float:
        """Billing floor a duration is subject to on GCP serverless."""
        if not GCP_SERVERLESS:
            return raw
        if apply_duration_minimum is not None:
            try:
                if apply_duration_minimum.get():
                    return max(raw, 0.1)
                return raw
            except LookupError:
                pass
        return max(raw, 0.1)

    @classmethod
    def _compute_execution_duration(cls, t1: float, t2: float) -> float:
        return cls._apply_duration_floor(t2 - t1)

    @classmethod
    def _exception_error_details(cls, error: Exception) -> Dict[str, Any]:
        error_type = cls._normalize_error_type(type(error).__name__)
        inner_error_type = getattr(error, "inner_error_type", None)
        if inner_error_type:
            error_type = cls._normalize_error_type(inner_error_type)

        error_status_code = cls._normalize_error_status_code(
            getattr(error, "status_code", None)
        )
        inner_error = getattr(error, "inner_error", None)
        if error_status_code is None and inner_error is not None:
            error_status_code = cls._normalize_error_status_code(
                getattr(inner_error, "status_code", None)
            )
        status_of = usage_failure_status.get()
        if error_status_code is None and status_of is not None:
            error_status_code = cls._normalize_error_status_code(status_of(error))

        error_details = {
            "error": f"{error_type}: {str(error)}",
            ERROR_TYPE_KEY: error_type,
        }
        if error_status_code is not None:
            error_details[ERROR_STATUS_CODE_KEY] = error_status_code
        return error_details

    @staticmethod
    def _credential_was_refused(error: Exception) -> bool:
        # The platform answered 401 for the credential this call ran under.
        # /usage/inference authenticates with that same credential, so a usage
        # row recorded under it could never be accepted. Under assume-identity
        # the 401 may be about the service token instead, so it is recorded.
        if assume_identity_authorised_workspace_db_id.get() is not None:
            return False
        return any(
            isinstance(candidate, RoboflowAPINotAuthorizedError)
            and _platform_refused_the_credential(candidate)
            for candidate in (error, getattr(error, "inner_error", None))
        )

    @classmethod
    def _response_error(cls, response: Any) -> Optional[Dict[str, Any]]:
        status_code = getattr(response, "status_code", None)
        status_code = cls._normalize_error_status_code(status_code)
        if status_code is not None:
            return {
                "error": (
                    f"HTTPResponseError{status_code}: "
                    f"response returned status {status_code}"
                ),
                ERROR_TYPE_KEY: "HTTPResponseError",
                ERROR_STATUS_CODE_KEY: status_code,
            }
        return None

    def __call__(
        self, category: Literal["model", "workflows", "workflow_block", "request"]
    ) -> Callable[P, T]:
        def decorator(func: Callable[P, T]) -> Callable[P, T]:
            @wraps(func)
            def sync_wrapper(
                *args: P.args,
                usage_fps: float = 0,
                usage_api_key: APIKey = "",
                usage_workflow_id: str = "",
                usage_workflow_preview: bool = False,
                usage_inference_test_run: bool = False,
                usage_billable: bool = True,
                **kwargs: P.kwargs,
            ) -> T:
                # Bound once, then held for the call and its usage recording, so
                # nested decorators inherit the caller's billing intent.
                batch_context = read_batch_billing_context(func, args, kwargs)
                batch_token = (
                    usage_batch_billing_context.set(batch_context)
                    if batch_context is not None
                    else None
                )
                authenticated_opt_out = call_carries_authenticated_non_billable_intent(
                    func, args, kwargs
                )
                suppression_token = bind_billing_suppression(
                    authenticated_opt_out=authenticated_opt_out,
                    usage_billable=usage_billable,
                )
                preview_token = bind_workflow_preview(usage_workflow_preview)
                # Same inheritance rule as suppression: only a call that
                # carries tags of its own binds, so a nested decorator can
                # never strip what the request-level call published.
                source_tags = read_source_tags_bound_to_call(func, args, kwargs)
                source_token = (
                    usage_source_tags.set(source_tags) if source_tags else None
                )
                # Forwarding authority is published only for a call that proved
                # it, and only for that call's own duration: a call with no
                # billing arguments of its own must never touch this variable,
                # so a nested decorator that inherited it does not strip it
                # before a remote SDK call made inside that nested scope.
                outbound_token = None
                if authenticated_opt_out and outbound_service_secret is not None:
                    outbound_token = outbound_service_secret.set(
                        ROBOFLOW_SERVICE_SECRET
                    )
                try:
                    t1 = time.time()
                    try:
                        res = func(*args, **kwargs)
                    except Exception as exc:
                        t2 = time.time()
                        if self._credential_was_refused(exc):
                            raise
                        try:
                            self.record_usage(
                                **self._extract_usage_params_from_func_kwargs(
                                    usage_fps=usage_fps,
                                    usage_api_key=usage_api_key,
                                    usage_workflow_id=usage_workflow_id,
                                    usage_workflow_preview=usage_workflow_preview,
                                    usage_inference_test_run=usage_inference_test_run,
                                    usage_billable=usage_billable,
                                    execution_duration=self._compute_execution_duration(
                                        t1, t2
                                    ),
                                    func=func,
                                    category=category,
                                    error_details=self._exception_error_details(exc),
                                    args=args,
                                    kwargs=kwargs,
                                )
                            )
                        except Exception as usage_exc:
                            logger.debug("Failed to record usage - %s", usage_exc)
                        raise
                    t2 = time.time()
                    try:
                        self.record_usage(
                            **self._extract_usage_params_from_func_kwargs(
                                usage_fps=usage_fps,
                                usage_api_key=usage_api_key,
                                usage_workflow_id=usage_workflow_id,
                                usage_workflow_preview=usage_workflow_preview,
                                usage_inference_test_run=usage_inference_test_run,
                                usage_billable=usage_billable,
                                execution_duration=self._compute_execution_duration(
                                    t1, t2
                                ),
                                func=func,
                                category=category,
                                error_details=self._response_error(res),
                                args=args,
                                kwargs=kwargs,
                            )
                        )
                    except Exception as usage_exc:
                        logger.debug("Failed to record usage - %s", usage_exc)
                    return res
                finally:
                    if suppression_token is not None:
                        usage_billing_suppressed.reset(suppression_token)
                    if preview_token is not None:
                        usage_workflow_is_preview.reset(preview_token)
                    if outbound_token is not None:
                        outbound_service_secret.reset(outbound_token)
                    if batch_token is not None:
                        usage_batch_billing_context.reset(batch_token)
                    if source_token is not None:
                        usage_source_tags.reset(source_token)

            @wraps(func)
            async def async_wrapper(
                *args: P.args,
                usage_fps: float = 0,
                usage_api_key: APIKey = "",
                usage_workflow_id: str = "",
                usage_workflow_preview: bool = False,
                usage_inference_test_run: bool = False,
                usage_billable: bool = True,
                **kwargs: P.kwargs,
            ) -> T:
                # Bound once, then held for the call and its usage recording, so
                # nested decorators inherit the caller's billing intent.
                batch_context = read_batch_billing_context(func, args, kwargs)
                batch_token = (
                    usage_batch_billing_context.set(batch_context)
                    if batch_context is not None
                    else None
                )
                authenticated_opt_out = call_carries_authenticated_non_billable_intent(
                    func, args, kwargs
                )
                suppression_token = bind_billing_suppression(
                    authenticated_opt_out=authenticated_opt_out,
                    usage_billable=usage_billable,
                )
                preview_token = bind_workflow_preview(usage_workflow_preview)
                # Same inheritance rule as suppression: only a call that
                # carries tags of its own binds, so a nested decorator can
                # never strip what the request-level call published.
                source_tags = read_source_tags_bound_to_call(func, args, kwargs)
                source_token = (
                    usage_source_tags.set(source_tags) if source_tags else None
                )
                # Forwarding authority is published only for a call that proved
                # it, and only for that call's own duration: a call with no
                # billing arguments of its own must never touch this variable,
                # so a nested decorator that inherited it does not strip it
                # before a remote SDK call made inside that nested scope.
                outbound_token = None
                if authenticated_opt_out and outbound_service_secret is not None:
                    outbound_token = outbound_service_secret.set(
                        ROBOFLOW_SERVICE_SECRET
                    )
                try:
                    t1 = time.time()
                    try:
                        res = await func(*args, **kwargs)
                    except Exception as exc:
                        t2 = time.time()
                        if self._credential_was_refused(exc):
                            raise
                        try:
                            await self.async_record_usage(
                                **self._extract_usage_params_from_func_kwargs(
                                    usage_fps=usage_fps,
                                    usage_api_key=usage_api_key,
                                    usage_workflow_id=usage_workflow_id,
                                    usage_workflow_preview=usage_workflow_preview,
                                    usage_inference_test_run=usage_inference_test_run,
                                    usage_billable=usage_billable,
                                    execution_duration=self._compute_execution_duration(
                                        t1, t2
                                    ),
                                    func=func,
                                    category=category,
                                    error_details=self._exception_error_details(exc),
                                    args=args,
                                    kwargs=kwargs,
                                )
                            )
                        except Exception as usage_exc:
                            logger.debug("Failed to record usage - %s", usage_exc)
                        raise
                    t2 = time.time()
                    try:
                        await self.async_record_usage(
                            **self._extract_usage_params_from_func_kwargs(
                                usage_fps=usage_fps,
                                usage_api_key=usage_api_key,
                                usage_workflow_id=usage_workflow_id,
                                usage_workflow_preview=usage_workflow_preview,
                                usage_inference_test_run=usage_inference_test_run,
                                usage_billable=usage_billable,
                                execution_duration=self._compute_execution_duration(
                                    t1, t2
                                ),
                                func=func,
                                category=category,
                                error_details=self._response_error(res),
                                args=args,
                                kwargs=kwargs,
                            )
                        )
                    except Exception as usage_exc:
                        logger.debug("Failed to record usage - %s", usage_exc)
                    return res
                finally:
                    if suppression_token is not None:
                        usage_billing_suppressed.reset(suppression_token)
                    if preview_token is not None:
                        usage_workflow_is_preview.reset(preview_token)
                    if outbound_token is not None:
                        outbound_service_secret.reset(outbound_token)
                    if batch_token is not None:
                        usage_batch_billing_context.reset(batch_token)
                    if source_token is not None:
                        usage_source_tags.reset(source_token)

            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper

        return decorator

    def _cleanup(self):
        self._terminate_collector_thread.set()
        self._collector_thread.join()
        self._terminate_sender_thread.set()
        self._sender_thread.join()


usage_collector = UsageCollector()
