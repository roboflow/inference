"""FastPlateOCR after a detector and Dynamic Crop, through the server provider.

The detector and the plate reader are mocked at the `ModelManager` boundary, so
the execution engine, Dynamic Crop, the block and `ModelManagerModelsProvider`
all run for real.
"""

from unittest import mock

import numpy as np
import pytest

from inference.core.entities.requests.inference import ObjectDetectionInferenceRequest
from inference.core.entities.responses.inference import (
    InferenceResponseImage,
    ObjectDetectionInferenceResponse,
    ObjectDetectionPrediction,
)
from inference.core.env import (
    ENABLE_TENSOR_DATA_REPRESENTATION,
    WORKFLOWS_MAX_CONCURRENT_STEPS,
)
from inference.core.managers.base import ModelManager
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.errors import InvalidReferenceTargetError
from inference.core.workflows.execution_engine.core import ExecutionEngine

# The detector block reads through `infer_from_request_sync` only in NumPy mode;
# the block's tensor path is covered by the package unit tests.
pytestmark = pytest.mark.skipif(
    ENABLE_TENSOR_DATA_REPRESENTATION,
    reason="mocks the NumPy object-detection request path",
)

FRAME_WITH_PLATES_SHAPE = (200, 400, 3)
FRAME_WITHOUT_PLATES_SHAPE = (100, 100, 3)
READS_BY_CROP_WIDTH = {
    60: {
        "result": "AB12CD",
        "char_probs": [0.9, 0.8, 0.95, 0.7, 0.99, 0.6, 0.5],
        "region": "Argentina",
        "region_prob": 0.75,
    },
    80: {
        "result": "",
        "char_probs": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
        "region": "Brazil",
        "region_prob": 0.25,
    },
}


def _workflow(reader_options: dict, outputs: dict) -> dict:
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "plates",
                "images": "$inputs.image",
                "model_id": "plates/1",
            },
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "crops",
                "images": "$inputs.image",
                "predictions": "$steps.plates.predictions",
            },
            {
                "type": "roboflow_core/fast_plate_ocr@v1",
                "name": "reader",
                "images": "$steps.crops.crops",
                **reader_options,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": name, "selector": selector}
            for name, selector in outputs.items()
        ],
    }


def _detect(model_id: str, request: ObjectDetectionInferenceRequest):
    images = request.image if isinstance(request.image, list) else [request.image]
    responses = [_detect_one(image.value.shape[:2]) for image in images]

    return responses


def _detect_one(shape: tuple) -> ObjectDetectionInferenceResponse:
    height, width = shape
    predictions = []
    if (height, width) == FRAME_WITH_PLATES_SHAPE[:2]:
        predictions = [
            ObjectDetectionPrediction(
                x=50,
                y=50,
                width=60,
                height=20,
                confidence=0.9,
                class_id=0,
                detection_id="plate-left",
                **{"class": "plate"},
            ),
            ObjectDetectionPrediction(
                x=300,
                y=100,
                width=80,
                height=30,
                confidence=0.8,
                class_id=0,
                detection_id="plate-right",
                **{"class": "plate"},
            ),
        ]

    response = ObjectDetectionInferenceResponse(
        image=InferenceResponseImage(width=width, height=height),
        predictions=predictions,
    )

    return response


def _recognize(model_id: str, **kwargs):
    assert model_id == "fast-plate-ocr/xs-v2-global"
    assert kwargs["input_color_format"] == "bgr"
    assert all(isinstance(image, np.ndarray) for image in kwargs["images"])
    reads = [dict(READS_BY_CROP_WIDTH[image.shape[1]]) for image in kwargs["images"]]

    return reads


def _run(model_manager, workflow: dict, images: list) -> tuple:
    recognize = mock.MagicMock(side_effect=_recognize)
    with mock.patch.object(ModelManager, "add_model"), mock.patch.object(
        ModelManager, "infer_from_request_sync", side_effect=_detect
    ), mock.patch.object(ModelManager, "run_tensor_native_inference", new=recognize):
        engine = ExecutionEngine.init(
            workflow_definition=workflow,
            init_parameters={
                "workflows_core.model_manager": model_manager,
                "workflows_core.api_key": None,
                "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            },
            max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
        )
        result = engine.run(runtime_parameters={"image": images})

    return result, recognize


def test_reads_each_crop_with_lineage_and_extras(model_manager) -> None:
    # given
    workflow = _workflow(
        reader_options={
            "include_region": True,
            "include_region_confidence": True,
            "include_character_confidences": True,
        },
        outputs={
            "plates": "$steps.reader.result",
            "parents": "$steps.reader.parent_id",
            "regions": "$steps.reader.region",
            "region_confidences": "$steps.reader.region_confidence",
            "character_confidences": "$steps.reader.character_confidences",
        },
    )
    frames = [
        np.zeros(FRAME_WITH_PLATES_SHAPE, dtype=np.uint8),
        np.zeros(FRAME_WITHOUT_PLATES_SHAPE, dtype=np.uint8),
    ]

    # when
    result, recognize = _run(model_manager, workflow, frames)

    # then
    recognize.assert_called_once()
    call = recognize.call_args.kwargs
    assert [image.shape for image in call["images"]] == [(20, 60, 3), (30, 80, 3)]
    assert call["return_region"] is True
    assert call["return_confidence"] is True
    assert call["remove_pad_char"] is True
    with_plates, without_plates = result
    assert with_plates["plates"] == ["AB12CD", ""]
    assert with_plates["parents"] == ["plate-left", "plate-right"]
    assert with_plates["regions"] == ["Argentina", "Brazil"]
    assert with_plates["region_confidences"] == [0.75, 0.25]
    assert with_plates["character_confidences"][0] == pytest.approx(
        READS_BY_CROP_WIDTH[60]["char_probs"]
    )
    assert without_plates == {
        "plates": [],
        "parents": [],
        "regions": [],
        "region_confidences": [],
        "character_confidences": [],
    }


def test_default_step_outputs_text_only(model_manager) -> None:
    # given
    workflow = _workflow(
        reader_options={},
        outputs={"reader": "$steps.reader.*"},
    )
    frames = [np.zeros(FRAME_WITH_PLATES_SHAPE, dtype=np.uint8)]

    # when
    result, recognize = _run(model_manager, workflow, frames)

    # then
    call = recognize.call_args.kwargs
    assert call["return_region"] is False
    assert call["return_confidence"] is False
    reads = result[0]["reader"]
    assert [read["result"] for read in reads] == ["AB12CD", ""]
    assert {key for read in reads for key in read} == {
        "result",
        "parent_id",
        "root_parent_id",
        "prediction_type",
    }


def test_disabled_extra_output_cannot_be_referenced(model_manager) -> None:
    # given
    workflow = _workflow(
        reader_options={"include_region_confidence": True},
        outputs={"regions": "$steps.reader.region"},
    )

    # when
    with pytest.raises(InvalidReferenceTargetError, match="reader.region"):
        _ = ExecutionEngine.init(
            workflow_definition=workflow,
            init_parameters={
                "workflows_core.model_manager": model_manager,
                "workflows_core.api_key": None,
                "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            },
            max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
        )
