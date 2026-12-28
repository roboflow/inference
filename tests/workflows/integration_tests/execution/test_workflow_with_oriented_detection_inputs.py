import numpy as np
import pytest
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine


@pytest.mark.parametrize(
    ("source", "consumer", "blocked"),
    [
        ("ordinary", "bounding_box_visualization", False),
        ("oriented", "bounding_box_visualization", True),
        ("oriented", "label_visualization", True),
        ("oriented", "byte_tracker", True),
        ("oriented", "detection_offset", True),
        ("oriented", "oriented_box_visualization", False),
        ("oriented", "detections_consensus", True),
        ("wildcard", "bounding_box_visualization", True),
        ("wildcard_json", "bounding_box_visualization", True),
        ("serialized", "bounding_box_visualization", True),
    ],
)
def test_native_obb_requires_a_compatible_consumer(source, consumer, blocked):
    kinds = {
        "ordinary": "object_detection_prediction",
        "oriented": "oriented_object_detection_prediction",
        "wildcard": "*",
        "wildcard_json": "*",
        "serialized": "oriented_object_detection_prediction",
    }
    steps = []
    prediction_selector = "$inputs.predictions"
    predictions = {
        "task_type": "oriented-object-detection",
        "image": {"width": 101, "height": 79},
        "class_heading": {"plane": True},
        "predictions": [
            {
                "class": "plane",
                "class_id": 7,
                "confidence": 0.9,
                "detection_id": "plane0",
                "obb": [40.25, 30.75, 12.5, 25.75, -2.9],
                "heading": True,
            }
        ],
    }
    if source == "wildcard":
        # A wildcard can forward a real carrier whose type cannot be checked at compile time.
        predictions = native_obb_from_inference(predictions)
        if ENABLE_TENSOR_DATA_REPRESENTATION:
            predictions = native_obb_to_tensor(predictions)
    elif source == "serialized":
        steps.append(
            {
                "type": "roboflow_core/property_definition@v1",
                "name": "serialize",
                "data": prediction_selector,
                "operations": [{"type": "DetectionsToDictionary"}],
            }
        )
        prediction_selector = "$steps.serialize.output"
    elif source in {"ordinary", "oriented"}:
        steps.append(
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": prediction_selector,
                "operations": [],
            }
        )
        prediction_selector = "$steps.filter.predictions"
        if source == "ordinary":
            predictions = {
                "image": predictions["image"],
                "predictions": [
                    {
                        "x": 40.25,
                        "y": 30.75,
                        "width": 12.5,
                        "height": 25.75,
                        "class": "plane",
                        "class_id": 7,
                        "confidence": 0.9,
                        "detection_id": "plane0",
                    }
                ],
            }
    step = {"type": f"roboflow_core/{consumer}@v1", "name": "consumer"}
    if consumer == "byte_tracker":
        input_name, output_name = "detections", "tracked_detections"
        step.update(
            type="roboflow_core/byte_tracker@v3",
            image="$inputs.image",
            detections=prediction_selector,
        )
    elif consumer == "detections_consensus":
        input_name, output_name = "predictions_batches", "predictions"
        step.update({input_name: [prediction_selector], "required_votes": 1})
    elif consumer == "detection_offset":
        input_name, output_name = "predictions", "predictions"
        step.update(predictions=prediction_selector, offset_width=10, offset_height=10)
    else:
        input_name, output_name = "predictions", "image"
        step.update({input_name: prediction_selector, "image": "$inputs.image"})
    steps.append(step)
    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "InferenceImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": [kinds[source]],
            },
        ],
        "steps": steps,
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": f"$steps.consumer.{output_name}",
            }
        ],
    }
    inputs = {
        "image": np.zeros((79, 101, 3), dtype=np.uint8),
        "predictions": [predictions],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        if blocked:
            with pytest.raises(
                RuntimeInputError,
                match=f"{input_name}.*consumer.*does not support oriented detections",
            ):
                engine.run(runtime_parameters=inputs)
        else:
            result = engine.run(runtime_parameters=inputs)[0]["result"]
            assert np.any(result.numpy_image)
    finally:
        engine.close()


@pytest.mark.parametrize(
    "kinds", [["dictionary"], ["dictionary", "string"], ["object_detection_prediction"]]
)
def test_serialized_response_on_a_non_batch_workflow_parameter(monkeypatch, kinds):
    from roboflow_workflows.execution_engine.v1.dynamic_blocks import block_assembler

    monkeypatch.setattr(
        block_assembler, "ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", True
    )
    reader = {
        "type": "DynamicBlockDefinition",
        "manifest": {
            "type": "ManifestDescription",
            "block_type": "ReadTaskType",
            "inputs": {
                "data": {
                    "type": "DynamicInputDefinition",
                    "selector_types": ["input_parameter"],
                    "selector_data_kind": {"input_parameter": kinds},
                }
            },
            "outputs": {
                "task": {"type": "DynamicOutputDefinition", "kind": ["string"]}
            },
        },
        "code": {
            "type": "PythonCode",
            "run_function_code": 'def run(self, data: dict) -> BlockResult:\n    return {"task": data["task_type"]}',
        },
    }
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "dynamic_blocks_definitions": [reader],
            "inputs": [{"type": "WorkflowParameter", "name": "response"}],
            "steps": [
                {"type": "ReadTaskType", "name": "read", "data": "$inputs.response"}
            ],
            "outputs": [
                {"type": "JsonField", "name": "task", "selector": "$steps.read.task"}
            ],
        }
    )
    try:
        payload = {
            "task_type": "oriented-object-detection",
            "image": {"width": 101, "height": 79},
            "class_heading": {"plane": True},
            "predictions": [],
        }
        if "dictionary" in kinds:
            assert engine.run(runtime_parameters={"response": payload}) == [
                {"task": payload["task_type"]}
            ]
        else:
            with pytest.raises(
                RuntimeInputError, match="does not support oriented detections"
            ):
                engine.run(runtime_parameters={"response": payload})
    finally:
        engine.close()
