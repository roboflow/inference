"""Deployment-selected services for V2 HTTP and video sessions."""

from datetime import datetime
from importlib.util import find_spec

import cv2
import requests
from roboflow_workflows.v2.blocks.roboflow_platform.ports import PlatformRequestError
from roboflow_workflows.v2.blocks.sinks.webhook_sink.v1 import HttpWebhookClient
from roboflow_workflows.v2.data.secrets import Secret

from inference_server import configuration
from inference_server.workflows import host

# Only constructor defaults with working, fixed vendor endpoints. Never
# expose an arbitrary OpenAI-compatible base URL or the environment store.
EXTERNAL_DEFAULTS = frozenset(
    {
        "openai_base_url",
        "openai_http_client",
        "gemini_base_url",
        "gemini_http_client",
        "openrouter_base_url",
        "openrouter_http_client",
        "anthropic_base_url",
        "anthropic_http_client",
        "xai_base_url",
        "xai_http_client",
        "cooldown_clock",
        "slack_api_url",
        "model_monitoring_clock",
        "model_monitoring_max_entries",
        "smtp_connect",
        "media_uploader",
        "twilio_http_client",
    }
)


class _Platform:
    """Adapt V2's secret-aware operations to the existing platform client."""

    concurrent_search = True

    @staticmethod
    def _call(operation, **kwargs):
        try:
            return operation(**kwargs)
        except Exception as error:
            name = f"{type(error).__module__}.{type(error).__qualname__}"

        # Raise outside the handler. Even __context__ must not retain
        # a request exception containing credentials.
        raise PlatformRequestError("Platform request failed.", error_type=name)

    def get_workspace(self, *, api_key):
        return self._call(
            host.PLATFORM_CLIENT.get_roboflow_workspace, api_key=api_key.reveal()
        )

    def add_custom_metadata(
        self, *, api_key, workspace_id, inference_ids, field_name, field_value
    ):
        self._call(
            host.PLATFORM_CLIENT.add_custom_metadata,
            api_key=api_key.reveal(),
            workspace_id=workspace_id,
            inference_ids=list(inference_ids),
            field_name=field_name,
            field_value=field_value,
        )

    def update_attributes(self, *, api_key, workspace_id, updates):
        if not updates:
            return
        if len(updates) == 1:
            item = updates[0]
            self._call(
                host.PLATFORM_CLIENT.update_image_metadata_at_roboflow,
                api_key=api_key.reveal(),
                workspace_id=workspace_id,
                image_id=item["imageId"],
                metadata=item.get("metadata"),
                add_tags=item.get("addTags"),
            )
            return

        result = self._call(
            host.PLATFORM_CLIENT.batch_update_image_metadata_at_roboflow,
            api_key=api_key.reveal(),
            workspace_id=workspace_id,
            updates=list(updates),
        )

        if not result.get("taskId"):
            raise PlatformRequestError(
                "Missing metadata update task id.", error_type="ValueError"
            )

    def send_report(self, *, api_key, workspace_id, predictions):
        client = host.PLATFORM_CLIENT
        data = {
            "timestamp": datetime.now().isoformat(),
            "source": "workflow",
            "source_info": "ModelMonitoringInferenceAggregatorBlockV1",
            "device_id": client.get_device_id(),
            "inference_server_version": client.get_server_version(),
            **(client.get_system_info() or {}),
            "inference_results": predictions,
        }
        self._call(
            client.send_inference_results_to_model_monitoring,
            api_key=api_key.reveal(),
            workspace_id=workspace_id,
            inference_data=data,
        )

    def search_project_images(
        self, *, api_key, workspace, project, image_base64, limit, fields=None
    ):
        return self._call(
            host.PLATFORM_CLIENT.search_project_images_at_roboflow,
            api_key=api_key.reveal(),
            workspace=workspace,
            project=project,
            image_base64=image_base64,
            limit=limit,
            fields=None if fields is None else list(fields),
        )

    def load_candidate_image(self, url):
        bgr = self._call(host.GUARDED_IMAGE_CODEC.fetch_url, value=url)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class _DatasetClient:
    """Sanitize platform failures before the V1 quota owner logs any error."""

    def __getattr__(self, name):
        return getattr(host.PLATFORM_CLIENT, name)

    def register_image_at_roboflow(self, **kwargs):
        result = _Platform._call(
            host.PLATFORM_CLIENT.register_image_at_roboflow, **kwargs
        )
        # The V1 duplicate diagnostic logs the entire returned mapping.
        return {"duplicate": True} if result.get("duplicate") else result

    def annotate_image_at_roboflow(self, **kwargs):
        return _Platform._call(
            host.PLATFORM_CLIENT.annotate_image_at_roboflow, **kwargs
        )


class _UploadImage:
    """Materialize pixels only after the registration operation reserves quota."""

    def __init__(self, source):
        self._source = source

    @property
    def numpy_image(self):
        return self._source.to_numpy_bgr()


class _Uploads:
    borrow_inline = True

    def upload(self, request, *, api_key):
        from roboflow_workflows.core_steps.sinks.roboflow.dataset_upload.v1_tensor import (
            execute_registration,
        )

        # V2 already sampled and dispatched the effect. The synchronous V1
        # operation owns reservation, duplicate handling, refund and encoding.
        failed, message = _Platform._call(
            execute_registration,
            image=_UploadImage(request.image),
            prediction=request.prediction,
            persist_predictions=request.prediction is not None,
            target_project=request.target_project,
            usage_quota_name=request.usage_quota_name,
            minutely_usage_limit=request.minutely_usage_limit,
            hourly_usage_limit=request.hourly_usage_limit,
            daily_usage_limit=request.daily_usage_limit,
            max_image_size=request.max_image_size,
            compression_level=request.compression_level,
            registration_tags=request.registration_tags,
            labeling_batch_prefix=request.labeling_batch_prefix,
            new_labeling_batch_frequency=request.labeling_batches_recreation_frequency,
            cache=host.WORKFLOWS_CACHE,
            api_key=api_key.reveal(),
            image_name=request.image_name,
            metadata=request.metadata,
            platform_client=_DatasetClient(),
        )

        return failed, "Dataset registration failed." if failed else message


class _CloudEvents:
    @staticmethod
    def _post(path, *, key, **kwargs):
        from roboflow_workflows.core_steps.sinks.roboflow.vision_events.v1 import (
            _build_cloud_request_headers,
        )

        client = host.PLATFORM_CLIENT
        response = requests.post(
            client.wrap_url(
                f"{configuration.API_BASE_URL.rstrip('/')}/vision-events{path}"
            ),
            headers=_build_cloud_request_headers(
                api_key=key,
                platform_client=client,
                explicit_headers=(
                    {"Content-Type": "application/json"} if "json" in kwargs else None
                ),
            ),
            timeout=30,
            allow_redirects=False,
            **kwargs,
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError("Vision Events request rejected.")

        return response

    def submit(self, request, *, api_key, write_to_event_store, event_store_url):
        if write_to_event_store or api_key is None:
            raise ValueError("Vision Events requires an authorized cloud destination.")

        return _Platform._call(self._submit, request=request, key=api_key.reveal())

    def _submit(self, *, request, key):
        from roboflow_workflows.core_steps.sinks.roboflow.vision_events.v1_tensor import (
            _build_event_payload,
            _convert_predictions_to_annotations,
            encode_image_to_jpeg_bytes,
        )

        annotations = _convert_predictions_to_annotations(request.predictions)
        sources = {}
        for field, image, quality in (
            ("sourceId", request.output_image, 85),
            ("inputSourceId", request.input_image, 95),
        ):
            if image is None:
                continue
            content = encode_image_to_jpeg_bytes(
                image.to_numpy_bgr(), jpeg_quality=quality
            )
            response = self._post(
                "/upload", key=key, files={"file": ("image.jpg", content, "image/jpeg")}
            )
            sources[field] = response.json()["sourceId"]
        payload = _build_event_payload(
            event_type=request.event_type,
            solution=request.solution,
            event_data=request.event_data,
            custom_metadata=request.custom_metadata,
            images=[{"label": "workflow", **sources, **annotations}] if sources else [],
        )
        self._post("", key=key, json=payload)

        return payload["eventId"]


class _GoogleVisionTransport:
    @staticmethod
    def post(url, *, params, json, timeout):
        return requests.post(
            url, params=params, json=json, timeout=timeout, allow_redirects=False
        )


def external_enabled():
    """Whether this deployment permits external V2 integrations."""
    return (
        configuration.ENABLE_WORKFLOWS_V2_EXTERNAL_SERVICES
        and not configuration.LEGACY_OFFLINE_MODE
    )


def enterprise_enabled():
    """Whether the host opted into the installed enterprise V2 package."""
    return (
        configuration.LOAD_ENTERPRISE_BLOCKS
        and configuration.ENABLE_WORKFLOWS_V2_ENTERPRISE
    )


def service_bindings(*, api_key=None):
    """Build borrowing-only bindings, without opening connections.

    Args:
        api_key: The current caller's credential, absent during discovery.

    Returns:
        Session-scoped ports. Discovery only retains the resource names.
    """
    engine = host.SERVER_WORKFLOWS_CONFIGURATION.engine
    bindings = {}
    if engine.allow_blocks_accessing_local_storage and engine.blocks_write_directory:
        bindings.update(
            allow_access_to_file_system=True,
            allowed_write_directory=engine.blocks_write_directory,
        )
    if not external_enabled():
        return bindings

    platform = _Platform()
    bindings.update(
        api_key=Secret(api_key, name="api_key") if api_key else None,
        platform_client=host.PLATFORM_CLIENT,
        custom_metadata_port=platform,
        asset_library_port=platform,
        dataset_upload_port=_Uploads(),
        vision_events_port=_CloudEvents(),
        model_monitoring_port=platform,
        model_monitoring_cache=host.WORKFLOWS_CACHE,
        google_vision_base_url="https://vision.googleapis.com",
        google_vision_transport=_GoogleVisionTransport(),
        webhook_client=HttpWebhookClient(
            # V1 defaults to allowing private addresses. Require explicit
            # operator opt-in for a deployment enabling the V2 integrations.
            allow_non_global_addresses=(
                engine.allow_webhook_sink_to_non_global_addresses
                and configuration.WORKFLOWS_V2_ALLOW_PRIVATE_WEBHOOKS
            )
        ),
    )
    if configuration.ALLOW_URL_INPUT:
        bindings["visual_search_port"] = platform
    if enterprise_enabled() and find_spec("psycopg") is not None:
        from workflows_enterprise.blocks.industrial._shared.sql import (
            AddressPolicy,
            PsycopgClient,
        )

        policy = AddressPolicy.from_environment()
        if policy.active:
            bindings["postgresql_client"] = PsycopgClient(policy=policy)

    return bindings
