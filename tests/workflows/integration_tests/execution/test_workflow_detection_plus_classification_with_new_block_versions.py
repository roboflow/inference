"""Copy of `test_workflow_detection_plus_classification.py` with block types bumped to the versions that accept oriented detections.

Only the `type` of the bumped steps differs from the original file, so these tests show that the
new versions keep the behaviour of the previous ones for the inputs the original tests use.
Tests of the original file that do not use a bumped block are left out. The copies are not
registered in the Workflows gallery.

Bumped here: `roboflow_core/detections_consensus@v1` to `roboflow_core/detections_consensus@v2`.
"""

import numpy as np
import pytest

from inference.core.env import (
    ENABLE_TENSOR_DATA_REPRESENTATION,
    WORKFLOWS_MAX_CONCURRENT_STEPS,
)
from inference.core.managers.base import ModelManager
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.execution_engine.constants import CLASS_NAMES_KEY
from inference.core.workflows.execution_engine.core import ExecutionEngine
from inference_models.models.base.classification import ClassificationPrediction
from tests.workflows.integration_tests.execution.tensor_input_utils import (
    numpy_image_as_tensor,
)

# Under ENABLE_TENSOR_DATA_REPRESENTATION the classification block emits a list of native
# inference_models.ClassificationPrediction objects instead of sv-shaped dicts. The
# numpy-shaped assertions below run only with the flag off; an equivalent *_tensor_native
# test asserts the same facts against the native carrier with the flag on.
_NUMPY_ONLY = pytest.mark.skipif(
    ENABLE_TENSOR_DATA_REPRESENTATION,
    reason="classification dict output; native ClassificationPrediction under "
    "ENABLE_TENSOR_DATA_REPRESENTATION — see the *_tensor_native parity test",
)
_TENSOR_ONLY = pytest.mark.skipif(
    not ENABLE_TENSOR_DATA_REPRESENTATION,
    reason="tensor-native variant; runs only with ENABLE_TENSOR_DATA_REPRESENTATION=True",
)

LEGACY_DETECTION_PLUS_CLASSIFICATION_WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "ObjectDetectionModel",
            "name": "general_detection",
            "image": "$inputs.image",
            "model_id": "yolov8n-640",
            "class_filter": ["dog"],
        },
        {
            "type": "Crop",
            "name": "cropping",
            "image": "$inputs.image",
            "predictions": "$steps.general_detection.predictions",
        },
        {
            "type": "ClassificationModel",
            "name": "breds_classification",
            "image": "$steps.cropping.crops",
            "model_id": "dog-breed-xpaq6/1",
            "confidence": 0.09,
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.breds_classification.predictions",
        },
    ],
}


# Matched pairs only — OD and classification blocks are bumped together.
DETECTION_PLUS_CLASSIFICATION_BLOCK_PAIRS = [
    (
        "roboflow_core/roboflow_object_detection_model@v2",
        "roboflow_core/roboflow_classification_model@v2",
    ),
    (
        "roboflow_core/roboflow_object_detection_model@v3",
        "roboflow_core/roboflow_classification_model@v3",
    ),
]


def _build_detection_plus_classification_workflow(
    od_block_type: str, cls_block_type: str
) -> dict:
    if cls_block_type.endswith("@v3"):
        cls_step_confidence = {
            "confidence_mode": "custom",
            "custom_confidence": 0.09,
        }
    else:
        cls_step_confidence = {"confidence": 0.09}
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": od_block_type,
                "name": "general_detection",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "cropping",
                "image": "$inputs.image",
                "predictions": "$steps.general_detection.predictions",
            },
            {
                "type": cls_block_type,
                "name": "breds_classification",
                "image": "$steps.cropping.crops",
                "model_id": "dog-breed-xpaq6/1",
                **cls_step_confidence,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.breds_classification.predictions",
            },
        ],
    }


# Gallery registration uses the latest block pair.
DETECTION_PLUS_CLASSIFICATION_WORKFLOW_V2_BLOCKS = (
    _build_detection_plus_classification_workflow(
        *DETECTION_PLUS_CLASSIFICATION_BLOCK_PAIRS[-1]
    )
)


def _build_detection_plus_classification_plus_consensus_workflow(
    od_block_type: str, cls_block_type: str
) -> dict:
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": od_block_type,
                "name": "general_detection",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "type": "roboflow_core/detections_consensus@v2",
                "name": "detections_consensus",
                "predictions_batches": [
                    "$steps.general_detection.predictions",
                ],
                "required_votes": 1,
            },
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "cropping",
                "image": "$inputs.image",
                "predictions": "$steps.detections_consensus.predictions",
            },
            {
                "type": cls_block_type,
                "name": "breds_classification",
                "image": "$steps.cropping.crops",
                "model_id": "dog-breed-xpaq6/1",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.breds_classification.predictions",
            },
        ],
    }


@pytest.mark.parametrize(
    "od_block_type, cls_block_type", DETECTION_PLUS_CLASSIFICATION_BLOCK_PAIRS
)
def test_detection_plus_classification_workflow_when_nothing_gets_predicted_and_empty_sv_detections_produced_without_metadata(
    model_manager: ModelManager,
    crowd_image: np.ndarray,
    roboflow_api_key: str,
    od_block_type: str,
    cls_block_type: str,
) -> None:
    # given
    workflow_init_parameters = {
        "workflows_core.model_manager": model_manager,
        "workflows_core.api_key": roboflow_api_key,
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
    }
    execution_engine = ExecutionEngine.init(
        workflow_definition=_build_detection_plus_classification_plus_consensus_workflow(
            od_block_type, cls_block_type
        ),
        init_parameters=workflow_init_parameters,
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "image": crowd_image,
        }
    )

    assert isinstance(result, list), "Expected list to be delivered"
    assert len(result) == 1, "Expected 1 element in the output for one input image"
    assert set(result[0].keys()) == {
        "predictions",
    }, "Expected all declared outputs to be delivered"
    assert (
        len(result[0]["predictions"]) == 0
    ), "Expected no prediction from 2nd model, as no dogs detected"


@pytest.mark.parametrize(
    "od_block_type, cls_block_type", DETECTION_PLUS_CLASSIFICATION_BLOCK_PAIRS
)
def test_detection_plus_classification_workflow_when_nothing_gets_predicted_and_serialization_requested(
    model_manager: ModelManager,
    crowd_image: np.ndarray,
    roboflow_api_key: str,
    od_block_type: str,
    cls_block_type: str,
) -> None:
    # given
    workflow_init_parameters = {
        "workflows_core.model_manager": model_manager,
        "workflows_core.api_key": roboflow_api_key,
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
    }
    execution_engine = ExecutionEngine.init(
        workflow_definition=_build_detection_plus_classification_plus_consensus_workflow(
            od_block_type, cls_block_type
        ),
        init_parameters=workflow_init_parameters,
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "image": crowd_image,
        },
        serialize_results=True,
    )

    assert isinstance(result, list), "Expected list to be delivered"
    assert len(result) == 1, "Expected 1 element in the output for one input image"
    assert set(result[0].keys()) == {
        "predictions",
    }, "Expected all declared outputs to be delivered"
    assert (
        len(result[0]["predictions"]) == 0
    ), "Expected no prediction from 2nd model, as no dogs detected"
