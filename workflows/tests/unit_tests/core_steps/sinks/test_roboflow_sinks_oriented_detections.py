"""Roboflow sinks and oriented detections.

* Vision Events and Vision Event Bundle record the upright bounds of oriented
  detections, as before, and log one warning for each recorded event.
* Dataset Upload v1 and v2 upload the oriented box. The tensor blocks reject
  one case: a non-empty oriented prediction for an image larger than
  ``max_image_size``, because they downscale the image and not the box.
* Custom Metadata and Model Monitoring Inference Aggregator accept the output
  of the Oriented Object Detection Model block directly.

The fixture is one 120x40 px box turned by 30 degrees, centred at (200, 150)
in a 400x300 px image. Every test runs in the representation selected by
``ENABLE_TENSOR_DATA_REPRESENTATION``.
"""

import importlib
import json
import logging
import math
import tarfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union
from unittest import mock

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_obb_from_inference,
    native_obb_to_tensor,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    CLASSIFICATION_PREDICTION_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    STRING_KIND,
)
from roboflow_workflows.prototypes.block import BlockResult, WorkflowBlock
from roboflow_workflows.utils.in_memory_cache import InMemoryWorkflowsCache

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
WIDTH, HEIGHT = 400, 300
# centre x, centre y, width, height, angle
TILTED_OBB = [200.0, 150.0, 120.0, 40.0, math.radians(30)]
# The same box in the image downscaled by 2 to 200x150 px.
HALVED_OBB = [100.0, 75.0, 60.0, 20.0, math.radians(30)]
# Upright bounds of the tilted box: half extents 61.962 x 47.321 px.
TILTED_BOUNDS = [138.038, 102.679, 261.962, 197.321]
INFERENCE_ID = "inference-1"
SINKS = "roboflow_workflows.core_steps.sinks.roboflow"


def _module(path: str) -> ModuleType:
    return importlib.import_module(f"{SINKS}.{path}" + ("_tensor" if TENSOR else ""))


def _response(empty: bool = False) -> dict:
    return {
        "task_type": "oriented-object-detection",
        "inference_id": INFERENCE_ID,
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": {"forklift": True},
        "predictions": (
            []
            if empty
            else [
                {
                    "obb": list(TILTED_OBB),
                    "confidence": 0.9,
                    "class_id": 0,
                    "heading": True,
                    "detection_id": "forklift-0",
                    "class": "forklift",
                }
            ]
        ),
    }


def _image(width: int = WIDTH, height: int = HEIGHT) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def _oriented(empty: bool = False) -> Union[sv.Detections, TensorNativeDetections]:
    """Build the carrier the Oriented Object Detection Model block emits."""
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(_response(empty=empty)), _image()
    )
    detections = native_obb_to_tensor(detections) if TENSOR else detections
    assert is_native_obb(detections)
    assert_native_invariants(detections)
    return detections


def _upright() -> Union[sv.Detections, TensorNativeDetections]:
    """Build an ordinary detection whose box is the bounds of the tilted box."""
    if not TENSOR:
        return sv.Detections(
            xyxy=np.array([TILTED_BOUNDS]),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            data={
                "class_name": np.array(["forklift"]),
                "detection_id": np.array(["forklift-0"]),
                "inference_id": np.array([INFERENCE_ID]),
                "prediction_type": np.array(["object-detection"]),
                "image_dimensions": np.array([[HEIGHT, WIDTH]]),
            },
        )
    from inference_models.models.base.object_detection import Detections

    return Detections(
        xyxy=torch.tensor([TILTED_BOUNDS]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.9]),
        image_metadata={
            "class_names": {0: "forklift"},
            "inference_id": INFERENCE_ID,
            "prediction_type": "object-detection",
            "image_dimensions": np.array([HEIGHT, WIDTH]),
        },
        bboxes_metadata=[{"detection_id": "forklift-0"}],
    )


def _platform_client() -> mock.MagicMock:
    client = mock.MagicMock()
    client.get_roboflow_workspace.return_value = "workspace"
    client.register_image_at_roboflow.return_value = {"id": "image-1"}
    client.get_device_id.return_value = "device"
    client.get_server_version.return_value = "version"
    client.get_system_info.return_value = {}
    return client


class _OrientedModel:
    """Stands in for the model manager behind the oriented model block."""

    def __init__(self, empty: bool = False) -> None:
        self._empty = empty

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(self, **_: Any) -> List[dict]:
        return [_response(empty=self._empty)]


_DETECT = {
    "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
    "name": "detect",
    "images": "$inputs.image",
    "model_id": "forklifts/1",
}
# A pass-through block: its output keeps the oriented carrier and is accepted
# by sinks that do not list the oriented kind.
_FILTER = {
    "type": "roboflow_core/detections_filter@v1",
    "name": "filter",
    "predictions": "$steps.detect.predictions",
    "operations": [
        {
            "type": "DetectionsFilter",
            "filter_operation": {
                "type": "StatementGroup",
                "statements": [
                    {
                        "type": "BinaryStatement",
                        "left_operand": {
                            "type": "DynamicOperand",
                            "operations": [
                                {
                                    "type": "ExtractDetectionProperty",
                                    "property_name": "confidence",
                                }
                            ],
                        },
                        "comparator": {"type": "(Number) >="},
                        "right_operand": {"type": "StaticOperand", "value": 0.1},
                    }
                ],
            },
        }
    ],
}


def _run_workflow(
    steps: list,
    client: mock.MagicMock,
    *,
    empty: bool = False,
    cache: InMemoryWorkflowsCache = None,
    image_size: tuple = (WIDTH, HEIGHT),
    init_parameters: dict = None,
) -> dict:
    """Compile and run `image -> steps` and return the outputs of the last step."""
    sink = steps[-1]["name"]
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {"type": "WorkflowParameter", "name": "model_id"},
            ],
            "steps": steps,
            "outputs": [
                {"type": "JsonField", "name": "sink", "selector": f"$steps.{sink}.*"}
            ],
        },
        init_parameters={
            "workflows_core.model_manager": _OrientedModel(empty=empty),
            "workflows_core.api_key": "key",
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.platform_client": client,
            "workflows_core.cache": cache or InMemoryWorkflowsCache(),
            **(init_parameters or {}),
        },
    )
    try:
        [result] = engine.run(
            runtime_parameters={
                "image": np.zeros((image_size[1], image_size[0], 3), dtype=np.uint8),
                "model_id": "forklifts/1",
            },
            serialize_results=True,
        )
    finally:
        engine.close()
    return result["sink"]


# --------------------------------------------------------------------------
# Vision Events and Vision Event Bundle: oriented detections are recorded as
# their upright bounds, with one warning for each recorded event
# --------------------------------------------------------------------------


def _vision_events_block() -> Tuple[ModuleType, WorkflowBlock]:
    module = _module("vision_events.v1")
    return module, module.RoboflowVisionEventsBlockV1(
        api_key="key",
        background_tasks=None,
        thread_pool_executor=None,
        platform_client=_platform_client(),
    )


def _run_vision_events(
    block: WorkflowBlock,
    predictions: Optional[Union[sv.Detections, TensorNativeDetections]],
    disable_sink: bool,
    cooldown_seconds: int = 0,
) -> BlockResult:
    return block.run(
        input_image=_image(),
        output_image=None,
        predictions=predictions,
        event_type="quality_check",
        solution="solution",
        custom_metadata={},
        fire_and_forget=False,
        disable_sink=disable_sink,
        cooldown_seconds=cooldown_seconds,
        qc_result="pass",
    )


def _post_response() -> mock.MagicMock:
    response = mock.MagicMock(status_code=200)
    response.json.return_value = {"sourceId": "source-1", "url": "url"}
    return response


def _sent_event(post: mock.MagicMock) -> dict:
    """Return the JSON body of the one event sent through the mocked client."""
    [event] = [
        call.kwargs["json"] for call in post.call_args_list if "json" in call.kwargs
    ]
    return event


def _oriented_warnings(
    caplog: pytest.LogCaptureFixture, module: ModuleType
) -> List[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == module.__name__
        and record.levelno == logging.WARNING
        and "oriented" in record.getMessage()
    ]


def _assert_upright_bounds_of_the_tilted_box(box: dict) -> None:
    assert set(box) == {"class", "x", "y", "width", "height", "confidence"}
    assert box["class"] == "forklift"
    assert box["confidence"] == pytest.approx(0.9)
    assert (box["x"], box["y"]) == pytest.approx((200.0, 150.0), abs=1e-2)
    assert (box["width"], box["height"]) == pytest.approx((123.923, 94.641), abs=1e-2)


def test_vision_events_records_the_upright_bounds_of_oriented_detections(
    caplog: pytest.LogCaptureFixture,
) -> None:
    module, block = _vision_events_block()

    with caplog.at_level(logging.WARNING), mock.patch.object(
        module.requests, "post", return_value=_post_response()
    ) as post:
        result = _run_vision_events(block, _oriented(), disable_sink=False)

    assert result["error_status"] is False, result
    assert result["message"] == "Vision event sent successfully"
    [image] = _sent_event(post)["images"]
    [box] = image["objectDetections"]
    _assert_upright_bounds_of_the_tilted_box(box)
    assert _oriented_warnings(caplog, module) == [
        "`roboflow_core/roboflow_vision_events@v1` received oriented detections. "
        "The event does not record the oriented shape of the boxes: it records "
        "only their upright bounds."
    ]


def test_vision_events_sends_the_same_event_for_oriented_and_upright_detections() -> (
    None
):
    module, _ = _vision_events_block()
    events = []

    for predictions in [_oriented(), _upright()]:
        _, block = _vision_events_block()
        with mock.patch.object(
            module.requests, "post", return_value=_post_response()
        ) as post:
            _run_vision_events(block, predictions, disable_sink=False)
        event = _sent_event(post)
        [box] = event["images"][0].pop("objectDetections")
        _assert_upright_bounds_of_the_tilted_box(box)
        del event["eventId"], event["timestamp"]
        events.append(event)

    assert events[0] == events[1]


@pytest.mark.parametrize("empty", [False, True])
def test_vision_events_with_a_disabled_sink_returns_as_for_upright_detections(
    empty: bool, caplog: pytest.LogCaptureFixture
) -> None:
    module, block = _vision_events_block()

    with caplog.at_level(logging.WARNING), mock.patch.object(
        module.requests, "post"
    ) as post:
        result = _run_vision_events(block, _oriented(empty=empty), disable_sink=True)
        expected = _run_vision_events(block, _upright(), disable_sink=True)

    assert result == expected
    assert result == {
        "error_status": False,
        "throttling_status": False,
        "event_id": "",
        "message": "Sink was disabled by parameter `disable_sink`",
        "videos": [],
    }
    assert post.call_count == 0
    assert _oriented_warnings(caplog, module) == []


def test_vision_events_warns_once_for_each_recorded_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    module, block = _vision_events_block()

    with caplog.at_level(logging.WARNING), mock.patch.object(
        module.requests, "post", return_value=_post_response()
    ):
        first = _run_vision_events(
            block, _oriented(), disable_sink=False, cooldown_seconds=1000
        )
        second = _run_vision_events(
            block, _oriented(), disable_sink=False, cooldown_seconds=1000
        )

    assert first["throttling_status"] is False
    assert second["throttling_status"] is True
    assert len(_oriented_warnings(caplog, module)) == 1


@pytest.mark.parametrize("predictions", ["upright", "empty oriented", None])
def test_vision_events_does_not_warn_without_an_oriented_box(
    predictions: Optional[str], caplog: pytest.LogCaptureFixture
) -> None:
    module, block = _vision_events_block()
    has_box = predictions == "upright"
    predictions = {
        "upright": _upright,
        "empty oriented": lambda: _oriented(empty=True),
        None: lambda: None,
    }[predictions]()

    with caplog.at_level(logging.WARNING), mock.patch.object(
        module.requests, "post", return_value=_post_response()
    ) as post:
        result = _run_vision_events(block, predictions, disable_sink=False)

    assert result["error_status"] is False, result
    assert ("objectDetections" in _sent_event(post)["images"][0]) is has_box
    assert _oriented_warnings(caplog, module) == []


@pytest.mark.parametrize("predictions", ["upright", None])
def test_vision_events_keeps_accepting_other_predictions(
    predictions: Optional[str],
) -> None:
    module, block = _vision_events_block()
    predictions = _upright() if predictions == "upright" else None

    result = _run_vision_events(block, predictions, disable_sink=True)

    assert result["error_status"] is False
    assert result["throttling_status"] is False
    if predictions is not None:
        [box] = module._convert_predictions_to_annotations(predictions)[
            "objectDetections"
        ]
        assert (box["x"], box["y"]) == pytest.approx((200.0, 150.0), abs=1e-2)
        assert (box["width"], box["height"]) == pytest.approx(
            (123.923, 94.641), abs=1e-2
        )


def _run_bundle(
    predictions: Union[sv.Detections, TensorNativeDetections],
    directory: Path,
    disable_sink: bool = False,
) -> BlockResult:
    module = _module("vision_events_bundle.v1")
    [block_class] = [
        value
        for name, value in vars(module).items()
        if name.endswith("BlockV1") and value.__module__ == module.__name__
    ]
    block = block_class(
        background_tasks=None,
        thread_pool_executor=None,
        allow_access_to_file_system=True,
        allowed_write_directory=None,
        disable_sinks=False,
    )
    return block.run(
        target_directory=str(directory),
        input_image=_image(),
        output_image=None,
        predictions=predictions,
        event_type="quality_check",
        custom_metadata={},
        fire_and_forget=False,
        disable_sink=disable_sink,
        solution=None,
        cooldown_seconds=0,
        qc_result="pass",
    )


def _bundle_image_entry(result: BlockResult) -> dict:
    assert result["error_status"] is False, result
    with tarfile.open(result["bundle_path"], mode="r:gz") as bundle:
        payload = json.loads(bundle.extractfile("payload.json").read())
    [entry] = payload["images"]
    return entry


def test_vision_event_bundle_records_the_upright_bounds_of_oriented_detections(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    module = _module("vision_events_bundle.v1")

    with caplog.at_level(logging.WARNING):
        result = _run_bundle(_oriented(), tmp_path)

    [box] = _bundle_image_entry(result)["objectDetections"]
    _assert_upright_bounds_of_the_tilted_box(box)
    assert _oriented_warnings(caplog, module) == [
        "`roboflow_core/vision_event_bundle@v1` received oriented detections. "
        "The bundle does not record the oriented shape of the boxes: it records "
        "only their upright bounds."
    ]


@pytest.mark.parametrize("empty", [False, True])
def test_vision_event_bundle_with_a_disabled_sink_returns_as_for_upright_detections(
    empty: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    module = _module("vision_events_bundle.v1")

    with caplog.at_level(logging.WARNING):
        result = _run_bundle(_oriented(empty=empty), tmp_path, disable_sink=True)
        expected = _run_bundle(_upright(), tmp_path, disable_sink=True)

    assert result == expected
    assert result == {
        "error_status": False,
        "throttling_status": False,
        "event_id": "",
        "bundle_path": "",
        "message": "Sink was disabled by parameter `disable_sink`",
    }
    assert list(tmp_path.iterdir()) == []
    assert _oriented_warnings(caplog, module) == []


def test_vision_event_bundle_for_an_empty_oriented_prediction(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    module = _module("vision_events_bundle.v1")

    with caplog.at_level(logging.WARNING):
        result = _run_bundle(_oriented(empty=True), tmp_path)

    assert "objectDetections" not in _bundle_image_entry(result)
    assert _oriented_warnings(caplog, module) == []


def test_vision_event_bundle_keeps_writing_upright_detections(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    module = _module("vision_events_bundle.v1")

    with caplog.at_level(logging.WARNING):
        result = _run_bundle(_upright(), tmp_path)

    [box] = _bundle_image_entry(result)["objectDetections"]
    _assert_upright_bounds_of_the_tilted_box(box)
    assert _oriented_warnings(caplog, module) == []


def _vision_events_step() -> dict:
    return {
        "type": "roboflow_core/roboflow_vision_events@v1",
        "name": "event",
        "input_image": "$inputs.image",
        "predictions": "$steps.filter.predictions",
        "event_type": "quality_check",
        "solution": "solution",
        "qc_result": "pass",
        "fire_and_forget": False,
    }


def _bundle_step(directory: Path) -> dict:
    return {
        "type": "roboflow_core/vision_event_bundle@v1",
        "name": "bundle",
        "target_directory": str(directory),
        "input_image": "$inputs.image",
        "predictions": "$steps.filter.predictions",
        "event_type": "quality_check",
        "qc_result": "pass",
        "fire_and_forget": False,
    }


@pytest.mark.parametrize("sink", ["event", "bundle"])
def test_workflow_with_oriented_detections_records_the_upright_bounds(
    sink: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    step = _vision_events_step() if sink == "event" else _bundle_step(tmp_path)
    events_module = _module("vision_events.v1")
    module = events_module if sink == "event" else _module("vision_events_bundle.v1")

    with caplog.at_level(logging.WARNING), mock.patch.object(
        events_module.requests, "post", return_value=_post_response()
    ) as post:
        result = _run_workflow(
            [_DETECT, _FILTER, step],
            _platform_client(),
            init_parameters={
                "workflows_core.allow_access_to_file_system": True,
                "workflows_core.allowed_write_directory": None,
            },
        )

    assert result["error_status"] is False, result
    if sink == "event":
        [image] = _sent_event(post)["images"]
        assert list(tmp_path.iterdir()) == []
    else:
        image = _bundle_image_entry(result)
        assert post.call_count == 0
    [box] = image["objectDetections"]
    _assert_upright_bounds_of_the_tilted_box(box)
    assert len(_oriented_warnings(caplog, module)) == 1


# --------------------------------------------------------------------------
# Dataset Upload v1 and v2
# --------------------------------------------------------------------------


def _upload(
    version: str,
    predictions: Union[
        Union[sv.Detections, TensorNativeDetections],
        List[Union[sv.Detections, TensorNativeDetections]],
    ],
    client: mock.MagicMock,
    *,
    cache: InMemoryWorkflowsCache = None,
    thread_pool_executor: Optional[mock.MagicMock] = None,
    real_quota: bool = False,
    **parameters: Any,
) -> BlockResult:
    module = _module(f"dataset_upload.{version}")
    implementation = _module("dataset_upload.v1")
    [block_class] = [
        value
        for name, value in vars(module).items()
        if name.startswith("RoboflowDatasetUploadBlock")
        and value.__module__ == module.__name__
    ]
    block = block_class(
        cache=InMemoryWorkflowsCache() if cache is None else cache,
        api_key="key",
        background_tasks=None,
        thread_pool_executor=thread_pool_executor,
        disable_sinks=False,
        platform_client=client,
    )
    arguments = dict(
        images=[_image()],
        predictions=predictions if isinstance(predictions, list) else [predictions],
        target_project="project",
        usage_quota_name="quota",
        minutely_usage_limit=10,
        hourly_usage_limit=100,
        daily_usage_limit=1000,
        persist_predictions=True,
        max_image_size=(1920, 1080),
        compression_level=75,
        registration_tags=[],
        disable_sink=False,
        fire_and_forget=False,
        labeling_batch_prefix="batch",
        labeling_batches_recreation_frequency="never",
        image_name=None,
    )
    if version == "v2":
        arguments.update(data_percentage=100.0, metadata=None)
    arguments.update(parameters)
    if real_quota:
        return block.run(**arguments)
    with mock.patch.object(
        implementation, "use_credit_of_matching_strategy", return_value="quota"
    ), mock.patch.object(implementation, "return_strategy_credit"):
        return block.run(**arguments)


def _annotation(client: mock.MagicMock) -> dict:
    upload = client.annotate_image_at_roboflow.call_args.kwargs
    assert upload["annotation_file_type"] == "json"
    return json.loads(upload["annotation_content"])


_REGISTERED = [
    {"error_status": False, "message": "Successfully registered image and annotation"}
]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_sends_the_oriented_box(version: str) -> None:
    client = _platform_client()

    result = _upload(version, _oriented(), client)

    assert result == _REGISTERED
    annotation = _annotation(client)
    assert annotation["task_type"] == "oriented-object-detection"
    assert annotation["image"] == {"width": WIDTH, "height": HEIGHT}
    assert annotation["class_heading"] == {"forklift": True}
    [row] = annotation["predictions"]
    assert row["obb"] == pytest.approx(TILTED_OBB)
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["detection_id"] == "forklift-0"
    registered = client.register_image_at_roboflow.call_args.kwargs
    assert registered["inference_id"] == INFERENCE_ID


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_of_an_oriented_box_for_a_downscaled_image(
    version: str,
) -> None:
    client = _platform_client()
    half = (WIDTH // 2, HEIGHT // 2)

    if TENSOR:
        # The tensor block scales `xyxy` and the image size, not the corners.
        with pytest.raises(RuntimeInputError) as error:
            _upload(version, _oriented(), client, max_image_size=half)
        message = str(error.value)
        assert "oriented detections" in message
        assert "400x300" in message and "(200, 150)" in message
        assert client.register_image_at_roboflow.call_count == 0
        assert client.annotate_image_at_roboflow.call_count == 0
        return

    assert _upload(version, _oriented(), client, max_image_size=half) == _REGISTERED
    annotation = _annotation(client)
    assert annotation["image"] == {"width": half[0], "height": half[1]}
    [row] = annotation["predictions"]
    assert row["obb"] == pytest.approx(HALVED_OBB)
    assert row["heading"] is True


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize(
    "case", ["empty prediction", "predictions not persisted", "image fits exactly"]
)
def test_dataset_upload_does_not_reject_what_it_uploads_correctly(
    version: str, case: str
) -> None:
    client = _platform_client()
    half = (WIDTH // 2, HEIGHT // 2)

    if case == "empty prediction":
        result = _upload(version, _oriented(empty=True), client, max_image_size=half)
    elif case == "predictions not persisted":
        result = _upload(
            version,
            _oriented(),
            client,
            max_image_size=half,
            persist_predictions=False,
        )
    else:
        result = _upload(version, _oriented(), client, max_image_size=(WIDTH, HEIGHT))

    assert client.register_image_at_roboflow.call_count == 1
    if case == "image fits exactly":
        assert result == _REGISTERED
        assert _annotation(client)["predictions"][0]["obb"] == pytest.approx(TILTED_OBB)
    else:
        assert result == [
            {"error_status": False, "message": "Successfully registered image"}
        ]
        assert client.annotate_image_at_roboflow.call_count == 0


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_keeps_scaling_upright_boxes_of_a_downscaled_image(
    version: str,
) -> None:
    client = _platform_client()
    half = (WIDTH // 2, HEIGHT // 2)

    assert _upload(version, _upright(), client, max_image_size=half) == _REGISTERED

    annotation = _annotation(client)
    assert annotation["image"] == {"width": half[0], "height": half[1]}
    [row] = annotation["predictions"]
    # Bounds halved and rounded to whole pixels: (69, 51, 131, 99).
    assert (row["x"], row["y"]) == pytest.approx((100.0, 75.0))
    assert (row["width"], row["height"]) == pytest.approx((62.0, 48.0))


def _two_model_runs_combined_and_filtered(
    kept_rows: list,
) -> Union[sv.Detections, TensorNativeDetections]:
    """Join two oriented model runs with Detections Combine v1 and keep some rows.

    Row 0 comes from ``inference-1`` and row 1 from ``inference-2``. The tensor
    header states ``inference-1``, the id of row 0, also when row 0 is removed.
    """
    second_response = {**_response(), "inference_id": "inference-2"}
    second_response["predictions"] = [
        {**second_response["predictions"][0], "detection_id": "forklift-1"}
    ]
    second = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(second_response), _image()
    )
    combine = importlib.import_module(
        "roboflow_workflows.core_steps.transformations.detections_combine."
        + ("v1_tensor" if TENSOR else "v1")
    )
    second = native_obb_to_tensor(second) if TENSOR else second
    combined = combine.DetectionsCombineBlockV1().run(_oriented(), second)[
        "predictions"
    ]
    if TENSOR:
        return take_detections_by_indices(combined, kept_rows)
    return combined[kept_rows]


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize(
    "kept_rows, expected_id",
    [([0, 1], "inference-1"), ([0], "inference-1"), ([1], "inference-2"), ([], None)],
)
def test_dataset_upload_registers_the_inference_of_the_first_kept_oriented_row(
    version: str, kept_rows: List[int], expected_id: Optional[str]
) -> None:
    # Same root cause as finding R01: the tensor blocks read the header id, the
    # id of a row the filter may have removed. The NumPy blocks read row 0.
    client = _platform_client()
    predictions = _two_model_runs_combined_and_filtered(kept_rows)

    result = _upload(version, predictions, client)

    registered = client.register_image_at_roboflow.call_args.kwargs
    assert registered["inference_id"] == expected_id
    if kept_rows:
        assert result == _REGISTERED
    else:
        assert result == [
            {"error_status": False, "message": "Successfully registered image"}
        ]
        assert client.annotate_image_at_roboflow.call_count == 0


# The rejection applies only to an item the block is about to upload. The
# tests below use the real usage quota code on a real cache.
_HALF = (WIDTH // 2, HEIGHT // 2)
_QUOTA_SKIP = [
    {
        "error_status": False,
        "message": "Registration skipped due to usage quota exceeded",
    }
]
_tensor_only = pytest.mark.skipif(
    not TENSOR, reason="Only the tensor blocks reject this upload"
)


def test_dataset_upload_v2_skipped_by_sampling_is_still_skipped() -> None:
    client = _platform_client()

    result = _upload(
        "v2",
        _oriented(),
        client,
        real_quota=True,
        max_image_size=_HALF,
        data_percentage=0.0,
    )

    assert result == [
        {
            "error_status": False,
            "message": "Registration skipped due to sampling settings",
        }
    ]
    assert client.mock_calls == []


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_skipped_by_the_usage_quota_is_still_skipped(
    version: str,
) -> None:
    client = _platform_client()

    result = _upload(
        version,
        _oriented(),
        client,
        real_quota=True,
        max_image_size=_HALF,
        minutely_usage_limit=0,
    )

    assert result == _QUOTA_SKIP
    assert client.register_image_at_roboflow.call_count == 0
    assert client.annotate_image_at_roboflow.call_count == 0


@_tensor_only
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_returns_the_quota_credit_of_a_rejected_item(
    version: str,
) -> None:
    client, cache = _platform_client(), InMemoryWorkflowsCache()
    one_credit = dict(cache=cache, real_quota=True, minutely_usage_limit=1)

    with pytest.raises(RuntimeInputError, match="oriented detections"):
        _upload(version, _oriented(), client, max_image_size=_HALF, **one_credit)
    assert client.register_image_at_roboflow.call_count == 0

    # The only credit of this minute is free again: an image that fits uses it.
    assert _upload(version, _oriented(), client, **one_credit) == _REGISTERED
    assert client.register_image_at_roboflow.call_count == 1


@_tensor_only
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_in_the_background_rejects_before_scheduling(
    version: str,
) -> None:
    client, executor = _platform_client(), mock.MagicMock()

    with pytest.raises(RuntimeInputError, match="oriented detections"):
        _upload(
            version,
            _oriented(),
            client,
            real_quota=True,
            thread_pool_executor=executor,
            fire_and_forget=True,
            max_image_size=_HALF,
        )

    assert executor.submit.call_count == 0
    assert client.mock_calls == []


# The whole batch is checked before the first item of it is registered. The
# second image is 800x300 px and does not fit in `_LIMIT`; the first one does.
_WIDE = 2 * WIDTH
_LIMIT = (512, 512)
_SAMPLING_SKIP = {
    "error_status": False,
    "message": "Registration skipped due to sampling settings",
}


def _usage(cache: InMemoryWorkflowsCache) -> Optional[int]:
    active_learning = importlib.import_module(f"{SINKS}.dataset_upload.active_learning")
    return active_learning.get_current_strategy_limit_usage(
        cache=cache,
        workspace="workspace",
        project="project",
        strategy_name="quota",
        limit_type=active_learning.StrategyLimitType.MINUTELY,
    )


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("widths", [(WIDTH, _WIDE), (_WIDE, WIDTH)])
@pytest.mark.parametrize("background", [False, True])
def test_dataset_upload_rejects_the_batch_before_the_first_upload(
    version: str, widths: Tuple[int, int], background: bool
) -> None:
    client, cache = _platform_client(), InMemoryWorkflowsCache()
    executor = mock.MagicMock() if background else None
    arguments = dict(
        images=[_image(width=width) for width in widths],
        cache=cache,
        real_quota=True,
        max_image_size=_LIMIT,
        thread_pool_executor=executor,
        fire_and_forget=background,
    )

    if not TENSOR:
        result = _upload(version, [_oriented(), _oriented()], client, **arguments)
        if background:
            assert executor.submit.call_count == 2
        else:
            assert result == 2 * _REGISTERED
        return

    with pytest.raises(RuntimeInputError, match="oriented detections"):
        _upload(version, [_oriented(), _oriented()], client, **arguments)

    assert client.register_image_at_roboflow.call_count == 0
    assert client.annotate_image_at_roboflow.call_count == 0
    assert executor is None or executor.submit.call_count == 0
    # No credit of the usage quota stays taken.
    assert not _usage(cache)


def test_dataset_upload_v2_samples_each_item_of_a_checked_batch_once() -> None:
    client = _platform_client()
    module = _module("dataset_upload.v2")

    # The draws: 0.0 keeps the image that fits, 0.99 drops the wide one.
    with mock.patch.object(module.random, "random", side_effect=[0.0, 0.99]) as draw:
        result = _upload(
            "v2",
            [_oriented(), _oriented()],
            client,
            images=[_image(), _image(width=_WIDE)],
            real_quota=True,
            max_image_size=_LIMIT,
            data_percentage=50.0,
        )

    assert result == [_REGISTERED[0], _SAMPLING_SKIP]
    assert draw.call_count == 2
    assert client.register_image_at_roboflow.call_count == 1


@_tensor_only
def test_dataset_upload_v2_rejects_the_batch_for_a_sampled_item() -> None:
    client = _platform_client()
    module = _module("dataset_upload.v2")

    with mock.patch.object(module.random, "random", side_effect=[0.0, 0.0]):
        with pytest.raises(RuntimeInputError, match="oriented detections"):
            _upload(
                "v2",
                [_oriented(), _oriented()],
                client,
                images=[_image(), _image(width=_WIDE)],
                real_quota=True,
                max_image_size=_LIMIT,
                data_percentage=50.0,
            )

    assert client.register_image_at_roboflow.call_count == 0


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_does_not_reject_a_batch_item_the_quota_skips(
    version: str,
) -> None:
    client, cache = _platform_client(), InMemoryWorkflowsCache()

    result = _upload(
        version,
        [_oriented(), _oriented()],
        client,
        images=[_image(), _image(width=_WIDE)],
        cache=cache,
        real_quota=True,
        max_image_size=_LIMIT,
        minutely_usage_limit=1,
    )

    # The only credit goes to the first image, as without the batch check.
    assert result == _REGISTERED + _QUOTA_SKIP
    assert client.register_image_at_roboflow.call_count == 1
    assert _usage(cache) == 1


def _client_with_second_registration(
    second: Union[Dict[str, bool], RuntimeError],
) -> mock.MagicMock:
    client = _platform_client()
    client.register_image_at_roboflow.side_effect = [{"id": "a"}, second, {"id": "c"}]
    return client


# The second registration gives its credit back: it is a duplicate, or it fails.
_SECOND_REGISTRATIONS = [{"duplicate": True}, RuntimeError("registration failed")]


@_tensor_only
@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("second", _SECOND_REGISTRATIONS)
def test_dataset_upload_keeps_the_quota_skip_when_a_credit_is_given_back(
    version: str, second: Union[Dict[str, bool], RuntimeError]
) -> None:
    client, widths = _client_with_second_registration(second), (WIDTH, WIDTH, _WIDE)

    # Two credits: the wide third image is the one the quota skips.
    result = _upload(
        version,
        [_oriented() for _ in widths],
        client,
        images=[_image(width=width) for width in widths],
        real_quota=True,
        max_image_size=_LIMIT,
        minutely_usage_limit=2,
    )

    assert result[0] == _REGISTERED[0]
    assert result[1]["error_status"] is isinstance(second, Exception)
    assert result[2] == _QUOTA_SKIP[0]
    assert client.register_image_at_roboflow.call_count == 2
    assert client.annotate_image_at_roboflow.call_count == 1


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_of_an_upright_batch_does_not_touch_the_quota_early(
    version: str,
) -> None:
    client = _platform_client()
    implementation = _module("dataset_upload.v1")
    order = mock.MagicMock()
    order.attach_mock(client.register_image_at_roboflow, "register")

    with mock.patch.object(
        implementation, "use_credit_of_matching_strategy", return_value="quota"
    ) as take, mock.patch.object(implementation, "return_strategy_credit"):
        order.attach_mock(take, "take")
        result = _upload(
            version,
            [_upright(), _upright()],
            client,
            images=[_image(), _image(width=_WIDE)],
            real_quota=True,
            max_image_size=_LIMIT,
        )

    assert result == 2 * _REGISTERED
    # One credit per item, taken right before that item is registered.
    assert [call[0] for call in order.mock_calls] == 2 * ["take", "register"]


# The tensor blocks read the image size from the tensor shape. An upload that
# is skipped must not copy the image to NumPy; an upload that happens copies it
# once, to encode it.
_tensor_images_only = pytest.mark.skipif(
    not TENSOR, reason="Only the tensor blocks receive images held as tensors"
)
_BATCH = 4


def _tensor_images(width: int = WIDTH, height: int = HEIGHT) -> List[WorkflowImageData]:
    return [
        WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="image"),
            tensor_image=torch.zeros((3, height, width), dtype=torch.uint8),
        )
        for _ in range(_BATCH)
    ]


@contextmanager
def _images_read_as_numpy() -> Iterator[Set[int]]:
    """Collect the ids of the images whose NumPy form is read inside the block."""
    read_images: Set[int] = set()
    numpy_image = WorkflowImageData.numpy_image

    def read(image: WorkflowImageData) -> np.ndarray:
        read_images.add(id(image))
        return numpy_image.fget(image)

    with mock.patch.object(WorkflowImageData, "numpy_image", property(read)):
        yield read_images


def _upload_counting_numpy_images(
    version: str,
    images: List[WorkflowImageData],
    client: mock.MagicMock,
    **parameters: Any,
) -> Tuple[BlockResult, int]:
    """Run the upload and count the images whose NumPy form was read."""
    predictions = [_oriented() for _ in images]
    with _images_read_as_numpy() as read_images:
        result = _upload(
            version,
            predictions,
            client,
            images=images,
            real_quota=True,
            **parameters,
        )
    return result, len(read_images)


_SKIPPED_UPLOADS = [
    ("v2", "sampling", dict(data_percentage=0.0)),
    ("v2", "sampling", dict(data_percentage=0.0, max_image_size=_HALF)),
    ("v1", "usage quota", dict(minutely_usage_limit=0)),
    ("v2", "usage quota", dict(minutely_usage_limit=0)),
    ("v1", "usage quota", dict(minutely_usage_limit=0, max_image_size=_HALF)),
    ("v2", "usage quota", dict(minutely_usage_limit=0, max_image_size=_HALF)),
    ("v1", "disabled", dict(disable_sink=True)),
    ("v2", "disabled", dict(disable_sink=True)),
]


@_tensor_images_only
@pytest.mark.parametrize("version, reason, parameters", _SKIPPED_UPLOADS)
def test_dataset_upload_does_not_convert_the_image_of_a_skipped_upload(
    version: str, reason: str, parameters: Dict[str, Any]
) -> None:
    client = _platform_client()

    result, converted = _upload_counting_numpy_images(
        version, _tensor_images(), client, **parameters
    )

    assert len(result) == _BATCH
    assert all(reason in item["message"] for item in result), result
    assert client.register_image_at_roboflow.call_count == 0
    assert converted == 0


@_tensor_images_only
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_does_not_convert_the_image_before_a_background_upload(
    version: str,
) -> None:
    client, executor = _platform_client(), mock.MagicMock()

    result, converted = _upload_counting_numpy_images(
        version,
        _tensor_images(),
        client,
        thread_pool_executor=executor,
        fire_and_forget=True,
    )

    assert len(result) == _BATCH
    assert executor.submit.call_count == _BATCH
    assert client.register_image_at_roboflow.call_count == 0
    assert converted == 0


@_tensor_images_only
@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("credits", [_BATCH, 2])
def test_dataset_upload_converts_only_the_images_it_uploads(
    version: str, credits: int
) -> None:
    client = _platform_client()

    result, converted = _upload_counting_numpy_images(
        version, _tensor_images(), client, minutely_usage_limit=credits
    )

    assert result == credits * _REGISTERED + (_BATCH - credits) * _QUOTA_SKIP
    assert client.register_image_at_roboflow.call_count == credits
    assert converted == credits


@_tensor_images_only
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_dataset_upload_rejects_a_downscaled_tensor_image_without_converting_it(
    version: str,
) -> None:
    client = _platform_client()
    images = _tensor_images(width=_WIDE)
    predictions = [_oriented() for _ in images]

    with _images_read_as_numpy() as read_images:
        with pytest.raises(RuntimeInputError, match=f"{_WIDE}x{HEIGHT}"):
            _upload(
                version,
                predictions,
                client,
                images=images,
                real_quota=True,
                max_image_size=_LIMIT,
            )

    assert client.register_image_at_roboflow.call_count == 0
    assert len(read_images) == 0


def _upload_step(version: str, max_image_size: tuple) -> dict:
    return {
        "type": f"roboflow_core/roboflow_dataset_upload@{version}",
        "name": "upload",
        "images": "$inputs.image",
        "predictions": "$steps.filter.predictions",
        "target_project": "project",
        "usage_quota_name": "quota",
        "max_image_size": list(max_image_size),
        "fire_and_forget": False,
    }


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_workflow_uploads_oriented_detections_to_a_dataset(version: str) -> None:
    client = _platform_client()

    result = _run_workflow(
        [_DETECT, _FILTER, _upload_step(version, (1920, 1080))], client
    )

    assert result == _REGISTERED[0]
    [row] = _annotation(client)["predictions"]
    assert row["obb"] == pytest.approx(TILTED_OBB)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_workflow_with_a_downscaled_image_and_oriented_detections(
    version: str,
) -> None:
    client = _platform_client()
    steps = [_DETECT, _FILTER, _upload_step(version, (WIDTH // 2, HEIGHT // 2))]

    if TENSOR:
        with pytest.raises(RuntimeInputError, match="oriented detections"):
            _run_workflow(steps, client)
        assert client.register_image_at_roboflow.call_count == 0
        return

    assert _run_workflow(steps, client) == _REGISTERED[0]
    [row] = _annotation(client)["predictions"]
    assert row["obb"] == pytest.approx(HALVED_OBB)


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("widths", [(WIDTH, _WIDE), (_WIDE, WIDTH)])
def test_workflow_rejects_the_batch_before_the_first_upload(
    version: str, widths: Tuple[int, int]
) -> None:
    client = _platform_client()
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {
                    "type": "WorkflowBatchInput",
                    "name": "predictions",
                    "kind": ["oriented_object_detection_prediction"],
                },
            ],
            "steps": [
                dict(_FILTER, predictions="$inputs.predictions"),
                _upload_step(version, _LIMIT),
            ],
            "outputs": [
                {"type": "JsonField", "name": "sink", "selector": "$steps.upload.*"}
            ],
        },
        init_parameters={
            "workflows_core.api_key": "key",
            "workflows_core.platform_client": client,
            "workflows_core.cache": InMemoryWorkflowsCache(),
        },
    )
    parameters = {
        "image": [np.zeros((HEIGHT, width, 3), dtype=np.uint8) for width in widths],
        "predictions": [_response(), _response()],
    }

    try:
        if TENSOR:
            with pytest.raises(RuntimeInputError, match="oriented detections"):
                engine.run(runtime_parameters=parameters)
            assert client.register_image_at_roboflow.call_count == 0
            assert client.annotate_image_at_roboflow.call_count == 0
            return
        result = engine.run(runtime_parameters=parameters, serialize_results=True)
    finally:
        engine.close()

    assert [item["sink"] for item in result] == 2 * _REGISTERED
    assert client.register_image_at_roboflow.call_count == 2


@_tensor_only
@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("second", _SECOND_REGISTRATIONS)
def test_workflow_keeps_the_quota_skip_when_a_credit_is_given_back(
    version: str, second: Union[Dict[str, bool], RuntimeError]
) -> None:
    client, widths = _client_with_second_registration(second), (WIDTH, WIDTH, _WIDE)
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {
                    "type": "WorkflowBatchInput",
                    "name": "predictions",
                    "kind": ["oriented_object_detection_prediction"],
                },
            ],
            "steps": [
                dict(_FILTER, predictions="$inputs.predictions"),
                dict(_upload_step(version, _LIMIT), minutely_usage_limit=2),
            ],
            "outputs": [
                {"type": "JsonField", "name": "sink", "selector": "$steps.upload.*"}
            ],
        },
        init_parameters={
            "workflows_core.api_key": "key",
            "workflows_core.platform_client": client,
            "workflows_core.cache": InMemoryWorkflowsCache(),
        },
    )

    try:
        result = engine.run(
            runtime_parameters={
                "image": [
                    np.zeros((HEIGHT, width, 3), dtype=np.uint8) for width in widths
                ],
                "predictions": [_response() for _ in widths],
            },
            serialize_results=True,
        )
    finally:
        engine.close()

    assert result[0]["sink"] == _REGISTERED[0]
    assert result[2]["sink"] == _QUOTA_SKIP[0]
    assert client.register_image_at_roboflow.call_count == 2
    assert client.annotate_image_at_roboflow.call_count == 1


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_workflow_uploads_a_fitting_image_with_a_credit_given_back(
    version: str,
) -> None:
    client, widths = _platform_client(), (WIDTH, WIDTH, WIDTH, _WIDE)
    client.register_image_at_roboflow.side_effect = [
        {"id": "a"},
        {"duplicate": True},
        {"id": "c"},
    ]
    step = dict(_upload_step(version, _LIMIT), minutely_usage_limit=2)
    if version == "v2":
        step["data_percentage"] = 100
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {
                    "type": "WorkflowBatchInput",
                    "name": "predictions",
                    "kind": ["oriented_object_detection_prediction"],
                },
            ],
            "steps": [dict(_FILTER, predictions="$inputs.predictions"), step],
            "outputs": [
                {"type": "JsonField", "name": "sink", "selector": "$steps.upload.*"}
            ],
        },
        init_parameters={
            "workflows_core.api_key": "key",
            "workflows_core.platform_client": client,
            "workflows_core.cache": InMemoryWorkflowsCache(),
        },
    )

    try:
        result = engine.run(
            runtime_parameters={
                "image": [
                    np.zeros((HEIGHT, width, 3), dtype=np.uint8) for width in widths
                ],
                "predictions": [_response() for _ in widths],
            },
            serialize_results=True,
        )
    finally:
        engine.close()

    # The duplicate gives its credit back, so the third image, which fits the
    # size limit, is uploaded. The wide fourth image is skipped by the quota.
    assert [item["sink"]["message"] for item in result] == [
        _REGISTERED[0]["message"],
        "Duplicated image",
        _REGISTERED[0]["message"],
        _QUOTA_SKIP[0]["message"],
    ]
    assert client.register_image_at_roboflow.call_count == 3
    assert client.annotate_image_at_roboflow.call_count == 2


# --------------------------------------------------------------------------
# Custom Metadata and Model Monitoring Inference Aggregator
# --------------------------------------------------------------------------

_PREVIOUS_KINDS = (
    [
        TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
        TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
        TENSOR_NATIVE_CLASSIFICATION_PREDICTION_KIND,
    ]
    if TENSOR
    else [
        OBJECT_DETECTION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
        KEYPOINT_DETECTION_PREDICTION_KIND,
        CLASSIFICATION_PREDICTION_KIND,
    ]
)
_ORIENTED_KIND = (
    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND
    if TENSOR
    else ORIENTED_OBJECT_DETECTION_PREDICTION_KIND
)


@pytest.mark.parametrize(
    "path, type_literals",
    [
        (
            "custom_metadata.v1",
            ("roboflow_core/roboflow_custom_metadata@v1", "RoboflowCustomMetadata"),
        ),
        (
            "model_monitoring_inference_aggregator.v1",
            ("roboflow_core/model_monitoring_inference_aggregator@v1",),
        ),
    ],
)
def test_manifest_accepts_the_oriented_kind_next_to_the_previous_kinds(
    path: str, type_literals: Tuple[str, ...]
) -> None:
    manifest = _module(path).BlockManifest

    schema = manifest.model_json_schema()
    type_schema = schema["properties"]["type"]
    assert tuple(type_schema.get("enum") or [type_schema["const"]]) == type_literals
    accepted = schema["properties"]["predictions"]["kind"]
    assert [kind["name"] for kind in accepted] == [
        kind.name for kind in _PREVIOUS_KINDS + [_ORIENTED_KIND]
    ]
    assert accepted[-1]["name"] == "oriented_object_detection_prediction"
    outputs = manifest.describe_outputs()
    assert [(output.name, output.kind) for output in outputs] == [
        ("error_status", [BOOLEAN_KIND]),
        ("message", [STRING_KIND]),
    ]


def _custom_metadata_step() -> dict:
    return {
        "type": "roboflow_core/roboflow_custom_metadata@v1",
        "name": "metadata",
        "predictions": "$steps.detect.predictions",
        "field_name": "location",
        "field_value": "dock-3",
        "fire_and_forget": False,
    }


def test_workflow_wires_the_oriented_model_to_custom_metadata() -> None:
    client = _platform_client()

    result = _run_workflow([_DETECT, _custom_metadata_step()], client)

    assert result == {
        "error_status": False,
        "message": "Custom metadata upload was successful",
    }
    client.add_custom_metadata.assert_called_once_with(
        api_key="key",
        workspace_id="workspace",
        inference_ids=[INFERENCE_ID],
        field_name="location",
        field_value="dock-3",
    )


def test_custom_metadata_for_an_empty_oriented_prediction() -> None:
    client = _platform_client()

    result = _run_workflow([_DETECT, _custom_metadata_step()], client, empty=True)

    # An empty oriented prediction carries no inference id in either
    # representation, so the block reports its "no inference ids" error.
    assert result["error_status"] is True
    assert "no inference_ids were received" in result["message"]
    assert client.add_custom_metadata.call_count == 0


_AGGREGATOR_KEY = "session-1"
_LAST_REPORT_KEY = (
    "workflows:steps_cache:roboflow_core/model_monitoring_inference_aggregator@v1:"
    f"{_AGGREGATOR_KEY}:last_report_time"
)


# `model_id` of the aggregator accepts a step output only, and the oriented
# model block has no `model_id` output, so the id comes from a formatter step.
_MODEL_ID = {
    "type": "roboflow_core/first_non_empty_or_default@v1",
    "name": "model_id",
    "data": ["$inputs.model_id"],
    "default": "forklifts/1",
}


def _model_monitoring_step() -> dict:
    return {
        "type": "roboflow_core/model_monitoring_inference_aggregator@v1",
        "name": "monitoring",
        "predictions": "$steps.detect.predictions",
        "model_id": "$steps.model_id.output",
        "frequency": 1,
        "unique_aggregator_key": _AGGREGATOR_KEY,
        "fire_and_forget": False,
    }


def _cache_with_a_report_due() -> InMemoryWorkflowsCache:
    cache = InMemoryWorkflowsCache()
    cache.set(_LAST_REPORT_KEY, (datetime.now() - timedelta(seconds=60)).isoformat())
    return cache


def test_workflow_wires_the_oriented_model_to_model_monitoring() -> None:
    client = _platform_client()

    result = _run_workflow(
        [_DETECT, _MODEL_ID, _model_monitoring_step()],
        client,
        cache=_cache_with_a_report_due(),
    )

    assert result == {"error_status": False, "message": "Data sent successfully"}
    client.send_inference_results_to_model_monitoring.assert_called_once()
    api_key, workspace, report = (
        client.send_inference_results_to_model_monitoring.call_args.args
    )
    assert (api_key, workspace) == ("key", "workspace")
    [row] = report["inference_results"]
    assert row["confidence"] == pytest.approx(0.9)
    assert {key: value for key, value in row.items() if key != "confidence"} == {
        "model_id": "forklifts/1",
        "class_name": "forklift",
        "inference_id": INFERENCE_ID,
        "model_type": "oriented-object-detection",
    }


def test_model_monitoring_reports_nothing_for_an_empty_oriented_prediction() -> None:
    client = _platform_client()

    result = _run_workflow(
        [_DETECT, _MODEL_ID, _model_monitoring_step()],
        client,
        empty=True,
        cache=_cache_with_a_report_due(),
    )

    assert result == {"error_status": False, "message": "Data sent successfully"}
    [_, _, report] = client.send_inference_results_to_model_monitoring.call_args.args
    assert report["inference_results"] == []
