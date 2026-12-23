from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from inference_models.errors import (
    ForbiddenModelAccessError,
    ModelNotFoundError,
    PaymentRequiredModelAccessError,
    UsagePausedModelAccessError,
)
from inference_server.framework import model_stat
from inference_server.framework.entities import CommonRequestParams
from inference_server.routers.v2_models import (
    _interface_from_registry,
    v2_load_model,
    v2_model_interface,
)

_STAGE_TASK_TYPES = {
    "pp-ocrv6-det/small": "object-detection",
    "pp-ocrv6-rec/medium": "text-only-ocr",
}


@pytest.fixture(autouse=True)
def _reset():
    model_stat._reset_cache_for_tests()
    yield
    model_stat._reset_cache_for_tests()


def _registry(calls: list):
    def _metadata(model_id, api_key=None, **_):
        calls.append((model_id, api_key))
        if model_id not in _STAGE_TASK_TYPES:
            raise ModelNotFoundError(message=model_id, help_url="")
        return MagicMock(task_type=_STAGE_TASK_TYPES[model_id])

    return patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    )


@pytest.mark.asyncio
async def test_load_answers_503_server_busy_when_server_is_full():
    mm = MagicMock()
    mm.load = AsyncMock(return_value=("server_full", 1))
    response = await v2_load_model(
        request=MagicMock(query_params={"model_id": "acme/1"}),
        api_key="key-1",
        mm=mm,
    )
    assert response.status_code == 503
    assert b"SERVER_BUSY" in response.body
    assert response.headers["Retry-After"] == "1"
    assert response.headers["X-Inference-Refusal"] == "no_room"


async def _interface(loaded_actions, stat):
    mm = MagicMock()
    if loaded_actions is None:
        mm.interface = AsyncMock(side_effect=RuntimeError("not loaded"))
    else:
        mm.interface = AsyncMock(
            return_value={"model_id": "acme/1", "actions": loaded_actions}
        )

    async def _details(common):
        return model_stat.ModelStat(*await stat(common))

    with patch(
        "inference_server.routers.v2_models.stat_model_details_while_checking_auth",
        new=_details,
    ):
        response = await v2_model_interface(
            request=MagicMock(query_params={"model_id": "acme/1"}),
            api_key="key-1",
            mm=mm,
        )

    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded", [False, True])
async def test_fast_plate_ocr_advertises_only_infer_before_and_after_load(loaded):
    from inference_model_manager.dispatch import discover_actions_by_mro
    from inference_model_manager.registry_defaults import FAST_PLATE_OCR_ACTION

    # The manager keeps the structured action for the Workflow bridge.
    runtime_actions = discover_actions_by_mro(["FastPlateOCRModel", "TextOnlyOCRModel"])
    assert FAST_PLATE_OCR_ACTION in runtime_actions

    response = await _interface(
        runtime_actions if loaded else None,
        AsyncMock(return_value=("text-only-ocr", "infer")),
    )

    assert response.status_code == 200
    assert set(json.loads(response.body)["actions"]) == {"infer"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stat, status",
    [
        (AsyncMock(return_value=("task-type-without-handler", "infer")), 200),
        (AsyncMock(side_effect=LookupError("unknown")), 404),
        (AsyncMock(side_effect=PermissionError("denied")), 401),
    ],
)
async def test_loaded_model_advertises_no_action_http_cannot_dispatch(stat, status):
    response = await _interface({"infer": {}, "recognize_plates": {}}, stat)

    assert response.status_code == status
    if status == 200:
        assert json.loads(response.body)["actions"] == {}


@pytest.mark.asyncio
async def test_model_unknown_to_the_registry_gets_the_same_404_loaded_or_not():
    stat = AsyncMock(side_effect=LookupError("unknown"))

    loaded = await _interface({"infer": {}}, stat)
    unloaded = await _interface(None, stat)

    assert loaded.status_code == unloaded.status_code == 404
    assert loaded.body == unloaded.body


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded_actions", [None, {"infer": {}}])
async def test_interface_answers_503_while_the_registry_is_unavailable(loaded_actions):
    response = await _interface(
        loaded_actions, AsyncMock(side_effect=RuntimeError("registry down"))
    )

    body = json.loads(response.body)
    assert response.status_code == 503
    assert body["error_code"] == "REGISTRY_UNAVAILABLE"
    assert body["actionable_follow_up"] == "retry shortly"


@pytest.mark.asyncio
async def test_interface_of_a_pipeline_id_resolves_without_statting_it():
    calls: list = []
    with _registry(calls):
        response = await _interface_from_registry(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="key-1")
        )
    assert response is not None and response.status_code == 200
    body = json.loads(response.body)
    assert body["model_id"] == "pp_ocr/small-medium"
    assert body["model_type"] == "structured-ocr"
    assert "infer" in body["actions"]
    assert sorted(calls) == [
        ("pp-ocrv6-det/small", "key-1"),
        ("pp-ocrv6-rec/medium", "key-1"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised, status, error_code",
    [
        (PaymentRequiredModelAccessError, 402, "PAYMENT_REQUIRED"),
        (ForbiddenModelAccessError, 403, "FORBIDDEN"),
        (UsagePausedModelAccessError, 423, "USAGE_PAUSED"),
    ],
)
@pytest.mark.parametrize("loaded", [False, True])
async def test_interface_answers_a_registry_refusal_with_the_legacy_status(
    raised, status, error_code, loaded
):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=raised(message="refused", help_url=""),
    ):
        response = await _interface_from_registry(
            CommonRequestParams(model_id="acme/1", api_key="key-1"),
            {"model_id": "acme/1", "actions": {"infer": {}}} if loaded else None,
        )

    assert response is not None
    assert response.status_code == status
    assert json.loads(response.body)["error_code"] == error_code


@pytest.mark.asyncio
async def test_interface_of_a_pipeline_id_with_a_denied_stage_is_401():
    from inference_models.errors import UnauthorizedModelAccessError

    def _metadata(model_id, api_key=None, **_):
        if model_id == "pp-ocrv6-rec/medium":
            raise UnauthorizedModelAccessError(message=model_id, help_url="")
        return MagicMock(task_type="object-detection")

    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        side_effect=_metadata,
    ):
        response = await _interface_from_registry(
            CommonRequestParams(model_id="pp_ocr/small-medium", api_key="key-1")
        )
    assert response is not None and response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_type, action, mro_names",
    [
        ("object-detection", "infer", ["ObjectDetectionModel"]),
        (
            "object-detection",
            "infer",
            ["RFDetrForObjectDetectionONNX", "ObjectDetectionModel"],
        ),
        (
            "object-detection",
            "infer",
            ["YOLOv10ForObjectDetectionOnnx", "ObjectDetectionModel"],
        ),
        ("object-detection", "infer", ["RoboflowInstantHF", "ObjectDetectionModel"]),
        ("instance-segmentation", "infer", ["InstanceSegmentationModel"]),
        (
            "instance-segmentation",
            "infer",
            ["YOLO26ForInstanceSegmentationOnnx", "InstanceSegmentationModel"],
        ),
        (
            "instance-segmentation",
            "infer",
            ["RFDetrForInstanceSegmentationONNX", "InstanceSegmentationModel"],
        ),
        (
            "instance-segmentation",
            "infer",
            ["YOLOv5ForInstanceSegmentationOnnx", "InstanceSegmentationModel"],
        ),
        ("keypoint-detection", "infer", ["KeyPointsDetectionModel"]),
        (
            "keypoint-detection",
            "infer",
            ["RFDetrForKeyPointsONNX", "KeyPointsDetectionModel"],
        ),
        ("multi-label-classification", "infer", ["MultiLabelClassificationModel"]),
        ("semantic-segmentation", "infer", ["SemanticSegmentationModel"]),
        (
            "open-vocabulary-object-detection",
            "infer",
            ["OWLv2HF", "OpenVocabularyObjectDetectionModel"],
        ),
        (
            "open-vocabulary-object-detection",
            "infer_with_reference_examples",
            ["OWLv2HF", "OpenVocabularyObjectDetectionModel"],
        ),
    ],
)
async def test_confidence_type_is_the_same_before_and_after_load(
    task_type, action, mro_names
):
    from inference_model_manager.dispatch import discover_actions_by_mro

    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=MagicMock(task_type=task_type),
    ):
        response = await _interface_from_registry(
            CommonRequestParams(model_id="acme/1", api_key="key-1")
        )
    before_load = json.loads(response.body)["actions"][action]["params"]
    after_load = discover_actions_by_mro(mro_names)[action]["params"]

    assert before_load["confidence"]["type"] == after_load["confidence"]["type"]


async def _registry_interface(task_type, architecture, loaded=None):
    with patch(
        "inference_server.framework.model_stat.get_one_page_of_model_metadata",
        return_value=MagicMock(task_type=task_type, model_architecture=architecture),
    ):
        response = await _interface_from_registry(
            CommonRequestParams(model_id="acme/1", api_key="key-1"), loaded
        )

    body = json.loads(response.body)

    return body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_type, architecture, mro_names",
    [
        ("interactive-instance-segmentation", "sam3", ["SAM3Torch"]),
        ("interactive-instance-segmentation", "sam", ["SAMTorch"]),
        ("vlm", "florence-2", ["Florence2HF"]),
        ("vlm", "moondream2", ["MoonDream2HF"]),
        ("vlm", "paligemma", ["PaliGemmaHF"]),
    ],
)
async def test_loaded_and_unloaded_model_advertise_the_same_actions(
    task_type, architecture, mro_names
):
    from inference_model_manager.dispatch import discover_actions_by_mro

    loaded = {"model_id": "acme/1", "actions": discover_actions_by_mro(mro_names)}
    before_load = await _registry_interface(task_type, architecture)
    model_stat._reset_cache_for_tests()
    after_load = await _registry_interface(task_type, architecture, loaded)

    assert set(before_load["actions"]) == set(after_load["actions"])
    assert "actions_scope" not in before_load
    for action, before in before_load["actions"].items():
        after = after_load["actions"][action]
        assert before["output_schema"] == after["output_schema"], action
        assert after["response_type"] == after["output_schema"]["type"], action


@pytest.mark.asyncio
async def test_unloaded_model_of_an_unknown_family_lists_task_type_actions_marked_so():
    from inference_server.framework.registry import supported_actions_for

    body = await _registry_interface("vlm", "unknown-architecture")

    assert set(body["actions"]) == set(supported_actions_for("vlm"))
    assert body["actions_scope"] == "task_type"


@pytest.mark.asyncio
async def test_loaded_segment_phrase_advertises_the_type_it_serializes():
    from inference_model_manager.dispatch import discover_actions_by_mro
    from inference_server.framework.registry import DYNAMIC_MODELS_HANDLERS

    loaded = {"model_id": "acme/1", "actions": discover_actions_by_mro(["Florence2HF"])}
    body = await _registry_interface("vlm", "florence-2", loaded)
    prediction = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.9]),
        mask=torch.ones(1, 2, 2, dtype=torch.uint8),
    )
    serialized = DYNAMIC_MODELS_HANDLERS[("vlm", "segment_phrase")].output_serializer(
        [prediction], CommonRequestParams(model_id="acme/1", api_key="")
    )

    served_type = json.loads(serialized.body)["predictions"][0]["type"]
    assert body["actions"]["segment_phrase"]["response_type"] == served_type
    assert body["actions"]["segment_phrase"]["output_schema"]["type"] == served_type
