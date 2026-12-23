"""Frame delivery policy at the V2 stream manager boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from roboflow_workflows.errors import WorkflowSyntaxError
from roboflow_workflows.v2.engine.errors import ActiveRunError
from streamvision.camera.buffer_strategies import BufferFillingStrategy
from streamvision.camera.exceptions import StreamOperationNotAllowedError

from inference_server.workflows import v2
from inference_server.workflows.video import ActivePipeline, _bind, _pipeline_options

SPEC = {
    "version": "2.0",
    "sources": [{"type": "video/stream_set@v1", "name": "camera"}],
    "outputs": [{"type": "OutputGroup", "name": "frames", "outputs": []}],
}
OPTIONS = {"max_fps": None, "image_input_name": "image", "decoding_buffer_size": 4}


@pytest.mark.parametrize("strategy", [BufferFillingStrategy.WAIT, None])
@pytest.mark.parametrize("use_uri", [True, False])
def test_file_wait_rejected_before_startup_even_in_a_mixed_set(
    tmp_path, strategy, use_uri
):
    path = tmp_path / "input.mp4"
    path.touch()
    references = ["rtsp://camera/live", path.as_uri() if use_uri else str(path)]
    options = dict(OPTIONS, source_buffer_filling_strategy=strategy)

    with pytest.raises(WorkflowSyntaxError, match="lossless file processing with WAIT"):
        _bind(SPEC, options=options, references=references)


@pytest.mark.parametrize("strategy", [BufferFillingStrategy.WAIT, None])
def test_live_sources_still_accept_wait(strategy):
    references = ["rtsp://camera/live", 0, "/dev/video0"]
    options = dict(OPTIONS, source_buffer_filling_strategy=strategy)

    bound = _bind(SPEC, options=options, references=references)

    assert bound["sources"][0]["references"] == references


def test_webrtc_factory_is_not_a_file():
    options = dict(
        OPTIONS,
        video_reference=lambda: None,
        source_buffer_filling_strategy=BufferFillingStrategy.WAIT,
    )

    bound = _bind(SPEC, options=options, references=["webrtc"])

    assert bound["sources"][0]["references"] == ["webrtc"]


def test_file_still_accepts_default_drop_policy(tmp_path):
    path = tmp_path / "input.mp4"
    path.touch()
    options = dict(
        OPTIONS, source_buffer_filling_strategy=BufferFillingStrategy.DROP_OLDEST
    )

    bound = _bind(SPEC, options=options, references=[str(path)])

    assert bound["sources"][0]["references"] == [str(path)]


def _pipeline():
    pipeline = ActivePipeline.__new__(ActivePipeline)
    pipeline.control = SimpleNamespace(sources=[None, None], watchdog=Mock())
    pipeline.options = {
        "preview": Mock(),
        "preview_fields": lambda: [],
        "on_prediction": Mock(),
    }
    return pipeline


def _result():
    rows = []
    for index in range(2):
        image = Mock()
        image.video_metadata.video_identifier = f"cam/{index}"
        rows.append({"manager_frame": image, "id": index})

    return SimpleNamespace(rows=lambda: rows)


@pytest.mark.parametrize("destination", ["preview", "on_prediction"])
def test_failed_sink_reports_and_later_deliveries_continue(destination, caplog):
    pipeline = _pipeline()
    pipeline.options[destination].side_effect = [
        RuntimeError("secret"),
        None,
        None,
        None,
    ]

    pipeline._deliver(_result())
    pipeline._deliver(_result())

    assert pipeline.options["preview"].call_count == 4
    assert pipeline.options["on_prediction"].call_count == 2
    watchdog = pipeline.control.watchdog
    assert watchdog.on_model_prediction_completed.call_count == (
        2 if destination == "preview" else 1
    )
    watchdog.on_status_update.assert_called_once()
    update = watchdog.on_status_update.call_args.args[0]
    assert update.payload == {
        "error_type": "RuntimeError",
        "error_context": destination,
    }
    assert "secret" not in caplog.text


def test_failed_run_reports_stage_type_and_pulse_without_error_text(caplog):
    pipeline = _pipeline()
    pipeline.run = Mock()
    error = ActiveRunError("secret", stage="step", pulse=3)
    error.__cause__ = ValueError("secret")
    pipeline.run.wait.side_effect = error

    pipeline._observe()

    failure, finished = pipeline.control.watchdog.on_status_update.call_args_list
    assert failure.args[0].payload == {
        "stage": "step",
        "error_type": "ValueError",
        "pulse": 3,
    }
    assert finished.args[0].event_type == "INFERENCE_THREAD_FINISHED"
    assert "secret" not in caplog.text


@pytest.mark.parametrize("policy", ["end_member", "reconnect"])
def test_explicit_member_policies_survive_manager_binding_and_compilation(policy):
    source = {
        "type": "video/stream_set@v1",
        "name": "camera",
        "references": ["rtsp://ignored/live"],
        "on_member_failure": policy,
        "reconnection": {"max_attempts": 4},
        "end": "all",
        "stall_timeout": 4,
        "stop_timeout": 3,
        "batch_size": 1,
        "collection_timeout": 0.3,
        "decoder": "opencv",
        "buffer_size": 10,
        "handoff_size": 20,
    }
    spec = dict(
        SPEC,
        sources=[source],
        outputs=[dict(SPEC["outputs"][0], anchor="$sources.camera.image")],
    )
    refs = ["rtsp://first/live", "rtsp://second/live"]
    options = dict(OPTIONS, batch_collection_timeout=0.1)
    bound = _bind(spec, options=options, references=refs)
    plan = v2.prepare(bound, video=True)

    params = plan.sources["camera"].params
    assert list(params.references) == refs
    assert params.on_member_failure == policy
    assert params.reconnection.max_attempts == 4
    assert params.end == "all"
    assert params.stall_timeout == 4
    assert params.stop_timeout == 3
    assert params.batch_size == 1
    assert params.collection_timeout == 0.1
    assert params.decoder == "opencv"
    assert params.buffer_size == OPTIONS["decoding_buffer_size"]
    assert params.handoff_size == 1
    assert _pipeline_options(plan).max_in_flight == 2


def test_single_source_failure_policy_survives_binding():
    source = {
        "type": "video/stream@v1",
        "name": "camera",
        "reference": "rtsp://ignored/live",
        "on_failure": "end_member",
    }
    bound = _bind(dict(SPEC, sources=[source]), options=OPTIONS, references=[1])

    assert bound["sources"][0]["reference"] == 1
    assert bound["sources"][0]["on_failure"] == "end_member"


@pytest.mark.parametrize(
    "steps,workers",
    [
        (["cache_get", "cache_set"], 1),
        (["state_get", "state_set"], 1),
        (["state_get", "state_increment"], 1),
        (["state_get", "state_compare_and_set"], 1),
        (["cache_get"], 2),
        (["cache_set", "state_get"], 2),
    ],
)
def test_cross_step_state_feedback_runs_one_pulse_at_a_time(steps, workers):
    plan = SimpleNamespace(
        steps=[
            SimpleNamespace(spec=SimpleNamespace(type=f"roboflow_core/{name}@v1"))
            for name in steps
        ]
    )

    options = _pipeline_options(plan)

    assert options.max_in_flight == workers
    assert options.overload == "latest"


def test_pipeline_owns_background_effects_and_reports_failure(monkeypatch):
    plan = Mock()
    prepare = Mock(return_value=plan)
    monkeypatch.setattr(v2, "prepare", prepare)
    watchdog = Mock()
    provider = SimpleNamespace(api_key="scope")
    pipeline = ActivePipeline(
        **OPTIONS,
        video_reference=0,
        workflow_init_parameters={"workflows_core.model_manager": provider},
        disable_sinks=False,
        workflow_specification=SPEC,
        watchdog=watchdog,
        workflows_thread_pool_workers=2,
    )
    effects = plan.create_session.call_args.kwargs["resources"]["sink_effects"]
    assert prepare.call_args.kwargs["api_key"] == "scope"
    assert effects.deliver(lambda: (True, "failure details"), label="fake")[0] is False

    pipeline.join()

    assert effects.stats().failed == 1
    assert watchdog.on_status_update.call_args.args[0].payload == {
        "error_context": "sink",
        "failed": 1,
    }
    with pytest.raises(RuntimeError, match="closed"):
        effects.deliver(lambda: (False, ""), label="closed")


@pytest.mark.parametrize(
    "compact,height,width,count",
    [(True, 4, 4, 1), (False, 4, 4, 1), (True, 1080, 1920, 12)],
)
def test_gateway_preserves_dense_masks_across_both_transports(
    compact, height, width, count
):
    import numpy as np
    import torch
    from pycocotools import mask as coco

    from inference_models.models.base.instance_segmentation import InstanceDetections
    from inference_models.models.base.types import InstancesRLEMasks
    from inference_server.workflows.models_provider import GatewayModelsProvider

    provider = Mock()
    provider._bridge = SimpleNamespace(accepts_ndarray=not compact)
    provider.prefers_encoded_masks = GatewayModelsProvider.prefers_encoded_masks.fget(
        provider
    )
    provider.task_type.return_value = "instance-segmentation"
    model = v2._GatewayModel(
        SimpleNamespace(model_package_id=None, model_id="segment/1"), provider=provider
    )
    expected = torch.zeros(count, height, width, dtype=torch.bool)
    for index in range(count):
        expected[index, index::32, index::32] = True
    encoded = InstancesRLEMasks(
        image_size=(height, width),
        masks=[
            coco.encode(np.asfortranarray(mask.numpy(), dtype=np.uint8))["counts"]
            for mask in expected
        ],
    )
    predictions = InstanceDetections(
        xyxy=torch.tensor([[0, 0, width, height]]).repeat(count, 1),
        confidence=torch.full((count,), 0.75),
        class_id=torch.zeros(count, dtype=torch.long),
        mask=encoded if compact else expected,
    )
    provider.run_tensor_native_inference.return_value = [predictions]
    result = model.post_process(
        [torch.zeros(3, height, width, dtype=torch.uint8)], mask_format="dense"
    )
    options = provider.run_tensor_native_inference.call_args.kwargs
    assert options["enforce_dense_masks_in_inference_models"] is (not compact)
    assert torch.equal(result[0].mask, expected)
    assert result[0].mask.device == result[0].xyxy.device


def test_gateway_model_uses_frame_device_for_predictions():
    provider = Mock()
    model = v2._GatewayModel(
        SimpleNamespace(model_package_id=None, model_id="detector/1"), provider=provider
    )
    image = SimpleNamespace(device="cuda:1")

    model.post_process([image])

    assert (
        provider.run_tensor_native_inference.call_args.kwargs["output_device"]
        == image.device
    )


def test_camera_binding_preserves_child_scope():
    child = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/invert@v1",
                "name": "invert",
                "image": "$inputs.image",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "value", "selector": "$steps.invert.image"}
        ],
    }
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "inner_workflow",
                "name": "nested",
                "workflow_definition": child,
                "parameter_bindings": {"image": "$inputs.image"},
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "value", "selector": "$steps.nested.value"}
        ],
    }
    bound = _bind(
        definition,
        options=dict(OPTIONS, video_metadata_input_name="metadata"),
        references=[0],
    )

    nested = bound["steps"][0]
    assert nested["parameter_bindings"]["image"] == "$sources.camera.image"
    assert nested["workflow_definition"]["steps"][0]["image"] == "$inputs.image"
    assert v2.prepare(bound, video=True).is_active


def test_monitor_closes_session_after_a_timed_out_join():
    pipeline = _pipeline()
    pipeline.session = Mock()
    pipeline.effects = Mock()
    pipeline.effects.stats.return_value = SimpleNamespace(
        abandoned=0, rejected=0, pending=0
    )
    pipeline.run = Mock(done=False)
    pipeline.monitor = Mock()
    pipeline.monitor.is_alive.return_value = True

    with pytest.raises(StreamOperationNotAllowedError, match="still draining"):
        pipeline.join()

    pipeline.run.cancel.assert_called_once()
    pipeline.session.close.assert_not_called()
    pipeline._monitor_run()
    pipeline.session.close.assert_called_once()
    pipeline.effects.close.assert_called_once_with(timeout=2)


@pytest.mark.parametrize("name", ["", "missing", "id"])
def test_preview_keeps_first_image_for_fallback(name):
    import torch

    pipeline = _pipeline()
    pipeline.options["preview_fields"] = lambda: (name, None)
    result = _result()
    for row in result.rows():
        row["visual"] = v2.ImageData.from_tensor(
            torch.zeros((3, 4, 4), dtype=torch.uint8)
        )
    pipeline._deliver(result)
    assert pipeline.options["preview"].call_count == 2
    preview = pipeline.options["preview"].call_args.args[0]
    assert preview["visual"].numpy_image.shape == (4, 4, 3)
