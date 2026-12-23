"""Offline conformance probes for credential-scoped V2 host bindings."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from fastapi import HTTPException
from roboflow_workflows.v2.data.image import ImageData

from inference_models.models.base.object_detection import Detections
from inference_server import configuration
from inference_server.workflows import host, v2


def _graph(block, field, output, **params):
    return {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "frame"}],
        "steps": [
            {
                "type": "roboflow_core/" + block,
                "name": "model",
                field: "$inputs.frame",
                **params,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "value", "selector": "$steps.model." + output}
        ],
    }


def _run(graph, provider, *, disable_sinks=True):
    image = ImageData.from_tensor(torch.zeros((3, 10, 10), dtype=torch.uint8))
    plan = v2.prepare(graph)
    with plan.create_session(
        resources=v2.resources(provider, disable_sinks=disable_sinks)
    ) as session:
        return session.run({"frame": [image]}).rows()[0]["value"]


def _provider(task):
    return SimpleNamespace(
        api_key="caller-key",
        task_type=lambda _: task,
        get_class_names=lambda _: ["text"],
        run_tensor_native_inference=Mock(),
    )


def _boxes():
    return Detections(
        xyxy=torch.tensor([[0, 0, 8, 8]], dtype=torch.float32),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.75]),
        bboxes_metadata=[{"text": "ABC", "polygon": [[0, 0], [8, 0], [8, 8], [0, 8]]}],
    )


def test_clip_comparison_calls_image_and_text_actions():
    provider = _provider("embedding")

    def embed(model_id, *, action, **kwargs):
        if action == "embed-text":
            assert kwargs["texts"] == ["one", "two"]
            return torch.eye(2)

        assert action == "embed-image"
        assert kwargs["input_color_format"] == "rgb"
        return torch.tensor([[0.0, 1.0]])

    provider.run_tensor_native_inference.side_effect = embed
    graph = _graph(
        "clip_comparison@v2", "images", "most_similar_class", classes=["one", "two"]
    )

    assert _run(graph, provider) == "two"


@pytest.mark.parametrize("block", ["clip@v1", "perception_encoder@v1"])
def test_image_embeddings(block):
    provider = _provider("embedding")
    provider.run_tensor_native_inference.return_value = torch.ones((1, 2))
    output = _run(_graph(block, "data", "embedding"), provider)
    assert torch.equal(output, torch.ones(2))


@pytest.mark.parametrize("block", ["easy_ocr@v1", "ocr_model@v1"])
def test_structured_ocr(block):
    provider = _provider("structured-ocr")
    provider.run_tensor_native_inference.return_value = (["ABC"], [_boxes()])
    assert _run(_graph(block, "image", "result"), provider) == "ABC"


def test_pp_ocr_uses_screened_gateway_for_both_stages():
    provider = _provider("structured-ocr")
    provider.run_tensor_native_inference.side_effect = [
        ([""], [_boxes()]),
        (["123"], []),
    ]
    graph = _graph(
        "pp_ocr@v1", "image", "result", text_detection="tiny", text_recognition="medium"
    )
    assert _run(graph, provider) == "123"
    first, second = provider.run_tensor_native_inference.call_args_list
    assert first.args == ("pp_ocr/tiny-none",)
    assert first.kwargs["input_color_format"] == "rgb"
    assert second.args == ("pp_ocr/none-medium",)
    assert second.kwargs["input_color_format"] == "bgr"


@pytest.mark.parametrize(
    "block", ["glm_ocr@v1", "qwen3_5vl@v2", "smolvlm2@v1", "cosmos3_edge@v1"]
)
def test_local_prompts(block):
    provider = _provider("vlm")
    provider.run_tensor_native_inference.return_value = ["answer"]
    options = {} if block == "glm_ocr@v1" else {"prompt": "read"}
    field = "output" if block == "cosmos3_edge@v1" else "parsed_output"
    assert (
        _run(_graph(block, "image", field, max_new_tokens=121, **options), provider)
        == "answer"
    )
    call = provider.run_tensor_native_inference.call_args
    assert call.kwargs["max_new_tokens"] == 121
    assert call.kwargs["input_color_format"] == "rgb"


def test_moondream_detector():
    provider = _provider("vlm")
    provider.run_tensor_native_inference.return_value = [_boxes()]
    output = _run(
        _graph("moondream2@v1", "image", "predictions", prompt="car"), provider
    )
    assert len(output) == 1
    assert provider.run_tensor_native_inference.call_args.kwargs["classes"] == ["car"]


def test_platform_services_require_deployment_opt_in(monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_EXTERNAL_SERVICES", True)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    active = v2._catalogue(False).block_types
    external = {
        "roboflow_core/" + name
        for name in [
            "google_vision_ocr@v1",
            "open_ai@v7",
            "anthropic_claude@v5",
            "roboflow_custom_metadata@v1",
            "webhook_sink@v1",
        ]
    }
    assert external.issubset(active)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", True)
    assert external.isdisjoint(v2._catalogue(False).block_types)
    assert "api_key" not in v2.resources(_provider("vlm"), disable_sinks=True)


def test_managed_openai_uses_current_request_credential(monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_EXTERNAL_SERVICES", True)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    send = Mock(
        return_value={
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "read"}],
                }
            ]
        }
    )
    monkeypatch.setattr(host.PLATFORM_CLIENT, "post", send)
    graph = _graph("open_ai@v7", "images", "output", prompt="Read this")
    provider = _provider("vlm")
    for key in ["caller-1", "caller-2"]:
        provider.api_key = key
        assert _run(graph, provider) == "read"
        assert send.call_args.kwargs["api_key"] == key
        assert send.call_args.kwargs["endpoint"] == "apiproxy/openai/v2"
        assert key not in str(v2.resources(provider, disable_sinks=False))


def test_pp_ocr_explicit_packages_are_unavailable():
    graph = _graph(
        "pp_ocr@v1", "image", "result", text_recognition_package_id="package"
    )
    with pytest.raises(HTTPException, match="Explicit model packages"):
        v2.prepare(graph)


@pytest.fixture
def external(monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_EXTERNAL_SERVICES", True)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    return _provider("vlm")


def test_sam3_text_prompts():
    provider = _provider("interactive-instance-segmentation")
    provider.run_tensor_native_inference.return_value = [
        [{"masks": torch.ones((1, 10, 10)), "scores": [0.8]}]
    ]
    graph = _graph("sam3@v3", "image", "predictions", class_names=["car"])
    output = _run(graph, provider)

    assert len(output) == 1
    assert provider.run_tensor_native_inference.call_args.kwargs["prompts"] == [
        {"text": "car"}
    ]


def test_florence_caption():
    provider = _provider("vlm")
    provider.run_tensor_native_inference.return_value = [{"<CAPTION>": "a truck"}]
    graph = _graph("florence_2@v2", "image", "text", task_type="caption")
    assert _run(graph, provider) == "a truck"


def test_action_model_uses_gateway_proxy():
    from roboflow_workflows.v2.blocks.models.cache import ModelRequest

    provider = _provider("action-recognition")
    provider.load_action_recognition_model = Mock()
    models = v2.resources(provider, disable_sinks=True)["models"]
    proxy = models.get(ModelRequest("clip-action/1"))
    assert proxy is provider.load_action_recognition_model.return_value
    provider.load_action_recognition_model.assert_called_once_with("clip-action/1")


def test_dataset_uses_host_quota_and_respects_disabled_sinks(monkeypatch, external):
    from roboflow_workflows.core_steps.sinks.roboflow.dataset_upload import v1_tensor

    upload = Mock(return_value=(False, "done"))
    monkeypatch.setattr(v1_tensor, "execute_registration", upload)
    graph = _graph(
        "roboflow_dataset_upload@v2",
        "images",
        "message",
        target_project="project",
        usage_quota_name="quota",
        data_percentage=100.0,
        fire_and_forget=False,
    )
    _run(graph, external)
    upload.assert_not_called()
    assert _run(graph, external, disable_sinks=False) == "done"
    options = upload.call_args.kwargs
    assert options["image"].numpy_image.shape == (10, 10, 3)
    assert options["cache"] is host.WORKFLOWS_CACHE
    assert options["usage_quota_name"] == "quota"
    assert options["api_key"] == "caller-key"


def test_cloud_events_only_post_to_configured_platform(monkeypatch, external):
    from inference_server.workflows import v2_services

    post = Mock(
        return_value=SimpleNamespace(
            status_code=200, json=lambda: {"sourceId": "image1"}
        )
    )
    monkeypatch.setattr(v2_services.requests, "post", post)
    graph = _graph(
        "roboflow_vision_events@v1",
        "input_image",
        "event_id",
        event_type="quality_check",
        solution="test",
        fire_and_forget=False,
    )
    _run(graph, external)
    post.assert_not_called()
    event_id = _run(graph, external, disable_sinks=False)
    upload, send = post.call_args_list
    assert upload.args[0].endswith("/vision-events/upload")
    assert send.args[0].endswith("/vision-events")
    assert send.kwargs["allow_redirects"] is False
    assert send.kwargs["json"]["eventId"] == event_id
    assert send.kwargs["json"]["images"][0]["inputSourceId"] == "image1"
    assert "caller-key" not in send.args[0]


@pytest.mark.parametrize(
    "kind,params",
    [
        ("roboflow_core/twilio_sms_notification@v2", {"sms_provider": "Custom Twilio"}),
        ("roboflow_core/email_notification@v2", {"email_provider": "Custom SMTP"}),
        ("RoboflowVisionEvents", {"write_to_event_store": "$inputs.from_user"}),
    ],
)
def test_unapproved_destinations_refused_before_execution(external, kind, params):
    step = {"type": kind, "name": "send", **params}
    with pytest.raises(HTTPException) as error:
        v2.prepare({"version": "2.0", "steps": [step]})
    assert error.value.status_code == 422


@pytest.mark.parametrize(
    "block,params",
    [
        (
            "email_notification@v2",
            {"receiver_email": ["demo@example.com"], "subject": "test"},
        ),
        ("twilio_sms_notification@v2", {"receiver_number": "+12025550123"}),
    ],
)
def test_managed_notifications(monkeypatch, external, block, params):
    send = Mock(return_value={})
    monkeypatch.setattr(host.PLATFORM_CLIENT, "post", send)
    graph = {
        "version": "2.0",
        "steps": [
            {
                "type": "roboflow_core/" + block,
                "name": "send",
                "message": "hi",
                "fire_and_forget": False,
                **params,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "failed",
                "selector": "$steps.send.error_status",
            }
        ],
    }
    plan = v2.prepare(graph)
    with plan.create_session(
        resources=v2.resources(external, disable_sinks=False)
    ) as session:
        result = session.run({}).rows()
    assert result == [{"failed": False}]
    assert send.call_args.kwargs["api_key"] == "caller-key"


def test_local_storage_requires_access_and_write_root(monkeypatch, tmp_path):
    from dataclasses import replace

    cfg = host.SERVER_WORKFLOWS_CONFIGURATION
    block = "roboflow_core/local_file_sink@v1"
    for enabled in (True, False):
        engine = replace(
            cfg.engine,
            allow_blocks_accessing_local_storage=enabled,
            blocks_write_directory=str(tmp_path),
        )
        monkeypatch.setattr(
            host, "SERVER_WORKFLOWS_CONFIGURATION", replace(cfg, engine=engine)
        )
        assert (block in v2._catalogue(False).block_types) == enabled


@pytest.mark.parametrize(
    "kind,status",
    [(kind, status) for status, (kind, _) in host._PLATFORM_API_ERRORS.items()]
    + [(host.RoboflowAPIConnectionError, 503), (host.RoboflowAPITimeoutError, 504)],
)
def test_managed_openai_preserves_platform_status_without_raw_error(
    monkeypatch, external, kind, status
):
    monkeypatch.setattr(host.PLATFORM_CLIENT, "post", Mock(side_effect=kind("private")))
    image = ImageData.from_tensor(torch.zeros((3, 10, 10), dtype=torch.uint8))
    monkeypatch.setattr(v2, "_images", lambda values, name: [image])
    graph = _graph("open_ai@v7", "images", "output", prompt="Read this")
    payload = SimpleNamespace(
        inputs={"frame": ["image"]},
        debug=False,
        enable_profiling=False,
        workflow_id=None,
        excluded_fields=[],
        disable_sinks=True,
    )
    with pytest.raises(HTTPException) as exc:
        v2.execute(graph, payload=payload, provider=external)

    assert exc.value.status_code == status
    assert "private" not in str(exc.value.detail)


def test_platform_error_discards_credential_even_from_context(monkeypatch, external):
    from roboflow_workflows.v2.blocks.roboflow_platform.ports import (
        PlatformRequestError,
    )

    monkeypatch.setattr(
        host.PLATFORM_CLIENT,
        "get_roboflow_workspace",
        Mock(side_effect=RuntimeError(external.api_key)),
    )
    services = v2.resources(external, disable_sinks=True)
    with pytest.raises(PlatformRequestError) as error:
        services["custom_metadata_port"].get_workspace(api_key=services["api_key"])

    assert error.value.__cause__ is error.value.__context__ is None
    assert external.api_key not in str(error.value)


def test_enterprise_postgresql_requires_driver_and_active_address_policy(
    monkeypatch, external
):
    from dataclasses import replace

    from inference_server.workflows import v2_services

    sql = pytest.importorskip("workflows_enterprise.blocks.industrial._shared.sql")
    block = "roboflow_core/postgresql_sink@v1"
    monkeypatch.setattr(configuration, "LOAD_ENTERPRISE_BLOCKS", True)
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_ENTERPRISE", True)
    monkeypatch.setattr(v2_services, "find_spec", lambda name: None)
    assert block not in v2._catalogue(False).block_types

    monkeypatch.setattr(v2_services, "find_spec", lambda name: object())
    policy = sql.AddressPolicy()
    monkeypatch.setattr(
        sql.AddressPolicy, "from_environment", staticmethod(lambda: policy)
    )
    assert block not in v2._catalogue(False).block_types

    policy = sql.AddressPolicy(allow_non_global_addresses=False)
    assert block in v2._catalogue(False).block_types
    assert "postgresql_client" in v2.resources(external, disable_sinks=True)

    cfg = host.SERVER_WORKFLOWS_CONFIGURATION
    engine = replace(cfg.engine, disabled_block_types=("sink",))
    monkeypatch.setattr(
        host, "SERVER_WORKFLOWS_CONFIGURATION", replace(cfg, engine=engine)
    )
    assert block not in v2._catalogue(False).block_types


def test_plugin_activation_runs_after_policy_and_supplies_session_resources(
    monkeypatch,
):
    import sys

    from roboflow_workflows.v2.engine import CompileOptions

    activate = Mock()

    def plugin(catalogue):
        return SimpleNamespace(
            catalogue=catalogue,
            target=CompileOptions().target,
            session_resources=lambda: {"route_counts": "counts"},
        )

    activate.side_effect = plugin
    monkeypatch.setitem(
        sys.modules, "workflows_plugins", SimpleNamespace(activate=activate)
    )
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_PLUGINS", True)
    v2._compose.cache_clear()
    try:
        v2.prepare({"version": "2.0", "steps": []})
        assert v2.resources(None, disable_sinks=True)["route_counts"] == "counts"
        activate.assert_called_once()
        assert (
            "roboflow_core/segment_anything@v1"
            not in activate.call_args.args[0].block_types
        )
    finally:
        v2._compose.cache_clear()


def test_classification_prediction_and_step_share_the_same_id():
    from uuid import UUID

    from inference_models.models.base.classification import ClassificationPrediction

    provider = _provider("classification")
    provider.resolved_model = lambda model_id: {"model_id": model_id}
    provider.run_tensor_native_inference.return_value = ClassificationPrediction(
        confidence=torch.tensor([[0.7]]), class_id=torch.tensor([0])
    )
    graph = _graph(
        "roboflow_classification_model@v3", "image", "predictions", model_id="breed/1"
    )
    graph["outputs"].append({"name": "id", "selector": "$steps.model.inference_id"})
    frame = ImageData.from_tensor(torch.zeros((3, 4, 4), dtype=torch.uint8))
    with v2.prepare(graph).create_session(
        resources=v2.resources(provider, disable_sinks=True)
    ) as session:
        row = v2.serialize_row(session.run({"frame": [frame]}).rows()[0])
    assert row["value"]["inference_id"] == row["id"] == str(UUID(row["id"]))


def test_gateway_rejects_ignored_yolonas_option_before_inference():
    from roboflow_workflows.v2.blocks.models.cache import ModelRequest
    from roboflow_workflows.v2.blocks.models.common import (
        nms_options,
        post_process_options,
    )

    provider = _provider("object-detection")
    provider.model_class_name = lambda model_id: "YOLONasForObjectDetectionTRT"
    request = ModelRequest("test/1")
    model = v2.resources(provider, disable_sinks=True)["models"].get(request)
    options = nms_options(
        confidence="default",
        iou_threshold=None,
        max_detections=None,
        class_agnostic_nms=True,
    )
    with pytest.raises(ValueError, match="class_agnostic_nms"):
        post_process_options(
            model.post_process, options, block="detect", request=request
        )
    provider.run_tensor_native_inference.assert_not_called()


def test_gateway_binds_the_same_keywords_as_a_loaded_model():
    from roboflow_workflows.v2.blocks.models.cache import ModelRequest
    from roboflow_workflows.v2.blocks.models.common import (
        nms_options,
        post_process_options,
    )

    from inference_model_manager.marshalling import post_process_capabilities
    from inference_server.legacy.bridge import Route, _apply_metadata
    from inference_server.workflows.models_provider import GatewayModelsProvider

    class ConfidenceOnlyModel:
        def post_process(self, batch, metadata, *, confidence, **kwargs):
            raise AssertionError("binding must not call the model")

    native = ConfidenceOnlyModel()
    route = Route("test/1", "registry", "object-detection", "infer")
    _apply_metadata(
        route, {"post_process_capabilities": post_process_capabilities(native)}
    )
    provider = _provider("object-detection")
    provider._route_for = lambda _: route
    provider.post_process_capabilities = (
        lambda model_id: GatewayModelsProvider.post_process_capabilities(
            provider, model_id
        )
    )
    request = ModelRequest("test/1")
    gateway = v2._GatewayModel(request, provider=provider)
    for model in (native, gateway):
        for iou in (None, 0.5):
            options = nms_options(
                confidence=0.7,
                iou_threshold=iou,
                max_detections=None,
                class_agnostic_nms=None,
            )
            if iou is None:
                assert post_process_options(
                    model.post_process, options, block="det", request=request
                ) == {"confidence": 0.7}
            else:
                with pytest.raises(ValueError, match="does not read 'iou_threshold'"):
                    post_process_options(
                        model.post_process, options, block="det", request=request
                    )
    provider.run_tensor_native_inference.assert_not_called()


def test_gateway_grid_mask_transport_does_not_expand_to_image_resolution():
    from inference_model_manager.marshalling import (
        post_process_capabilities,
        tensors_to_numpy,
    )
    from inference_models.models.base.instance_segmentation import InstanceDetections
    from inference_models.models.base.types import InstanceSegmentationGrid
    from inference_server.workflows.tensor_native import (
        assemble_native_result,
        native_params,
    )

    class CompactModel:
        supported_mask_formats = {"dense", "grid", "rle"}

        def post_process(self, batch, metadata, *, mask_format, **kwargs):
            pass

    provider = _provider("instance-segmentation")
    provider.post_process_capabilities = lambda _: post_process_capabilities(
        CompactModel()
    )
    grid = InstanceSegmentationGrid(
        scores=torch.ones(3, 5, 6),
        score_type="probabilities",
        threshold=0.5,
        grid_padding_ltrb=(0, 0, 0, 0),
        image_crop_xywh=(0, 0, 10, 10),
    )
    pred = InstanceDetections(
        xyxy=torch.tensor([[0.0, 0.0, 10.0, 10.0]]).repeat(3, 1),
        confidence=torch.full((3,), 0.75),
        class_id=torch.zeros(3, dtype=torch.long),
        mask=grid,
        image_size=(10, 10),
    )

    def infer(model_id, **kwargs):
        params = native_params("instance-segmentation", kwargs)
        assert params["mask_format"] == "grid"
        assert not kwargs["enforce_dense_masks_in_inference_models"]
        return assemble_native_result(
            "instance-segmentation", tensors_to_numpy([pred]), "cpu"
        )

    provider.run_tensor_native_inference.side_effect = infer
    graph = _graph(
        "roboflow_instance_segmentation_model@v4",
        "image",
        "predictions",
        model_id="test/1",
    )
    view = _run(graph, provider)
    assert view.mask.shape == (3, 10, 10)
    provider.run_tensor_native_inference.assert_called_once()


def test_enterprise_discovery_preserves_exclusion_after_server_filtering(monkeypatch):
    import sys

    from roboflow_workflows.v2.engine import Block, Catalogue

    class Incompatible(Block):
        type = "test/newer@v1"
        engine_compatibility = ">=3"

        def run(self):
            return {}

    module = SimpleNamespace(WORKFLOWS_V2_CATALOGUE=lambda: Catalogue([Incompatible]))
    monkeypatch.setitem(sys.modules, "workflows_enterprise", module)
    catalogue, _ = v2._compose.__wrapped__(
        video=False,
        types=(),
        patterns=(),
        available=frozenset(),
        enterprise=True,
        plugins=False,
    )
    assert catalogue.block_types
    assert Incompatible.type not in catalogue
    assert "requires engine >=3" in catalogue.exclusion_reason(
        "block", Incompatible.type
    )
    assert v2.describe_catalogue(catalogue)["excluded"][0]["type"] == Incompatible.type
    monkeypatch.setattr(v2, "_deployment", lambda video: (catalogue, None))
    with pytest.raises(HTTPException) as caught:
        v2.prepare(
            {
                "version": "2.0",
                "steps": [
                    {
                        "type": Incompatible.type,
                        "name": "newer",
                        "prompt": "private text",
                    }
                ],
            }
        )
    assert caught.value.status_code == 400
    assert caught.value.detail["message"] == catalogue.exclusion_reason(
        "block", Incompatible.type
    )
    assert caught.value.detail["step_path"] == ["newer"]
    assert "private text" not in str(caught.value.detail)
