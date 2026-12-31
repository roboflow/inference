"""Copy of `test_workflow_with_florence2.py` with block types bumped to the versions that accept oriented detections.

Only the `type` of the bumped steps differs from the original file, so these tests show that the
new versions keep the behaviour of the previous ones for the inputs the original tests use.
Tests of the original file that do not use a bumped block are left out. The copies are not
registered in the Workflows gallery.

Bumped here: `roboflow_core/bounding_box_visualization@v1` to `roboflow_core/bounding_box_visualization@v2`.
"""

import copy
import json
import os

import numpy as np
import pytest

from inference.core.env import WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.managers.base import ModelManager
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.execution_engine.core import ExecutionEngine
from inference.core.workflows.execution_engine.entities.base import WorkflowImageData
from tests.workflows.integration_tests.execution.conftest import bool_env

FLORENCE2_GROUNDED_CLASSIFICATION_WORKFLOW_DEFINITION = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.4},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v3",
            "name": "model_1",
            "images": "$inputs.image",
            "model_id": "yolov8n-640",
            "confidence_mode": "custom",
            "custom_confidence": "$inputs.confidence",
        },
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "detection-grounded-classification",
            "grounding_detection": "$steps.model_1.predictions",
            "grounding_selection_mode": "most-confident",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "model_predictions",
            "coordinates_system": "own",
            "selector": "$steps.model.*",
        }
    ],
}


FLORENCE2_GROUNDED_INSTANCE_SEGMENTATION_WORKFLOW_DEFINITION = {
    "version": "1.0",
    "inputs": [{"type": "InferenceImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v3",
            "name": "model_1",
            "images": "$inputs.image",
            "model_id": "yolov8n-640",
        },
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "detection-grounded-instance-segmentation",
            "grounding_detection": "$steps.model_1.predictions",
            "grounding_selection_mode": "most-confident",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "model_predictions",
            "coordinates_system": "own",
            "selector": "$steps.model.*",
        }
    ],
}


FLORENCE2_GROUNDED_INSTANCE_SEGMENTATION_GROUNDED_BY_INPUT_WORKFLOW_DEFINITION = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "bounding_box"},
    ],
    "steps": [
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "detection-grounded-instance-segmentation",
            "grounding_detection": "$inputs.bounding_box",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "model_predictions",
            "coordinates_system": "own",
            "selector": "$steps.model.*",
        }
    ],
}


FLORENCE2_GROUNDED_CAPTION_WORKFLOW_DEFINITION = {
    "version": "1.0",
    "inputs": [{"type": "InferenceImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v3",
            "name": "model_1",
            "images": "$inputs.image",
            "model_id": "yolov8n-640",
        },
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "detection-grounded-caption",
            "grounding_detection": "$steps.model_1.predictions",
            "grounding_selection_mode": "most-confident",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "model_predictions",
            "coordinates_system": "own",
            "selector": "$steps.model.*",
        }
    ],
}


FLORENCE_OBJECT_DETECTION_WORKFLOW_LEGACY_PARSER = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "open-vocabulary-object-detection",
            "classes": "$inputs.classes",
        },
        {
            "type": "roboflow_core/vlm_as_detector@v1",
            "name": "vlm_as_detector",
            "image": "$inputs.image",
            "vlm_output": "$steps.model.raw_output",
            "classes": "$steps.model.classes",
            "model_type": "florence-2",
            "task_type": "open-vocabulary-object-detection",
        },
        {
            "type": "roboflow_core/bounding_box_visualization@v2",
            "name": "bounding_box_visualization",
            "image": "$inputs.image",
            "predictions": "$steps.vlm_as_detector.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.vlm_as_detector.predictions",
        },
        {
            "type": "JsonField",
            "name": "bounding_box_visualization",
            "coordinates_system": "own",
            "selector": "$steps.bounding_box_visualization.image",
        },
    ],
}


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_FLORENCE2_TEST", True)), reason="Skipping Florence 2 test"
)
def test_florence2_object_detection_when_legacy_parser_is_in_use(
    model_manager: ModelManager,
    dogs_image: np.ndarray,
    roboflow_api_key: str,
) -> None:
    # given
    workflow_init_parameters = {
        "workflows_core.model_manager": model_manager,
        "workflows_core.api_key": roboflow_api_key,
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
    }
    execution_engine = ExecutionEngine.init(
        workflow_definition=FLORENCE_OBJECT_DETECTION_WORKFLOW_LEGACY_PARSER,
        init_parameters=workflow_init_parameters,
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={"image": dogs_image, "classes": ["dog"]}
    )

    assert isinstance(result, list), "Expected list to be delivered"
    assert len(result) == 1, "Expected 1 element in the output for one input image"
    assert set(result[0].keys()) == {
        "predictions",
        "bounding_box_visualization",
    }, "Expected all declared outputs to be delivered"
    assert len(result[0]["predictions"]) == 2, "Expected two predictions"
    assert result[0]["predictions"].data["class_name"].tolist() == [
        "dog",
        "dog",
    ], "Expected two dogs to be found"


FLORENCE_OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "open-vocabulary-object-detection",
            "classes": "$inputs.classes",
        },
        {
            "type": "roboflow_core/vlm_as_detector@v2",
            "name": "vlm_as_detector",
            "image": "$inputs.image",
            "vlm_output": "$steps.model.raw_output",
            "classes": "$steps.model.classes",
            "model_type": "florence-2",
            "task_type": "open-vocabulary-object-detection",
        },
        {
            "type": "roboflow_core/bounding_box_visualization@v2",
            "name": "bounding_box_visualization",
            "image": "$inputs.image",
            "predictions": "$steps.vlm_as_detector.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.vlm_as_detector.predictions",
        },
        {
            "type": "JsonField",
            "name": "bounding_box_visualization",
            "coordinates_system": "own",
            "selector": "$steps.bounding_box_visualization.image",
        },
    ],
}


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_FLORENCE2_TEST", True)), reason="Skipping Florence 2 test"
)
def test_florence2_object_detection(
    model_manager: ModelManager,
    dogs_image: np.ndarray,
    roboflow_api_key: str,
) -> None:
    # given
    workflow_init_parameters = {
        "workflows_core.model_manager": model_manager,
        "workflows_core.api_key": roboflow_api_key,
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
    }
    execution_engine = ExecutionEngine.init(
        workflow_definition=FLORENCE_OBJECT_DETECTION_WORKFLOW,
        init_parameters=workflow_init_parameters,
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={"image": dogs_image, "classes": ["dog"]}
    )

    assert isinstance(result, list), "Expected list to be delivered"
    assert len(result) == 1, "Expected 1 element in the output for one input image"
    assert set(result[0].keys()) == {
        "predictions",
        "bounding_box_visualization",
    }, "Expected all declared outputs to be delivered"
    assert len(result[0]["predictions"]) == 2, "Expected two predictions"
    assert result[0]["predictions"].data["class_name"].tolist() == [
        "dog",
        "dog",
    ], "Expected two dogs to be found"


FLORENCE_OD_TASK_TYPES = [
    "object-detection",
    "open-vocabulary-object-detection",
    "object-detection-and-caption",
    "phrase-grounded-object-detection",
    "region-proposal",
    "ocr-with-text-detection",
]


FLORENCE_VLM_AS_DET_VISUALIZE_DEF = {
    "version": "1.0",
    "inputs": [{"type": "InferenceImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/florence_2@v1",
            "name": "model",
            "images": "$inputs.image",
            "task_type": "object-detection",
        },
        {
            "type": "roboflow_core/vlm_as_detector@v2",
            "name": "vlm_as_detector",
            "image": "$inputs.image",
            "vlm_output": "$steps.model.raw_output",
            "classes": "$steps.model.classes",
            "model_type": "florence-2",
            "task_type": "object-detection",
        },
        {
            "type": "roboflow_core/bounding_box_visualization@v2",
            "name": "bounding_box_visualization",
            "image": "$inputs.image",
            "predictions": "$steps.vlm_as_detector.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "model_predictions",
            "coordinates_system": "own",
            "selector": "$steps.model.*",
        },
        {
            "type": "JsonField",
            "name": "vlm_as_detector",
            "coordinates_system": "own",
            "selector": "$steps.vlm_as_detector.*",
        },
        {
            "type": "JsonField",
            "name": "bounding_box_visualization",
            "coordinates_system": "own",
            "selector": "$steps.bounding_box_visualization.image",
        },
    ],
}


def make_visualize_workflow(task_type):
    wf_def = copy.deepcopy(FLORENCE_VLM_AS_DET_VISUALIZE_DEF)
    if task_type == "phrase-grounded-object-detection":
        wf_def["steps"][0]["prompt"] = "dog"
    elif task_type == "open-vocabulary-object-detection":
        wf_def["steps"][0]["classes"] = ["dog"]
    wf_def["steps"][0]["task_type"] = task_type
    wf_def["steps"][1]["task_type"] = task_type
    return wf_def


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_FLORENCE2_TEST", True)), reason="Skipping Florence 2 test"
)
@pytest.mark.parametrize("task_type", FLORENCE_OD_TASK_TYPES)
def test_florence_visualization_with_vlm_as_detector_all_variations(
    task_type,
    model_manager: ModelManager,
    dogs_image: np.ndarray,
    roboflow_api_key: str,
) -> None:
    # given
    workflow_init_parameters = {
        "workflows_core.model_manager": model_manager,
        "workflows_core.api_key": roboflow_api_key,
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
    }
    execution_engine = ExecutionEngine.init(
        workflow_definition=make_visualize_workflow(task_type),
        init_parameters=workflow_init_parameters,
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "image": dogs_image,
        }
    )

    assert isinstance(result, list), "Expected list to be delivered"
    assert len(result) == 1, "Expected 1 element in the output for one input image"
    assert isinstance(result[0]["bounding_box_visualization"], WorkflowImageData)
