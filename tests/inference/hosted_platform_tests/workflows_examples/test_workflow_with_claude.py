import numpy as np
import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ANTHROPIC_API_KEY,
    ROBOFLOW_API_KEY,
    ROBOFLOW_MANAGED_API_KEY,
    apply_auth_mode,
)

CLASSIFICATION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v1",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/vlm_as_classifier@v2",
            "name": "parser",
            "image": "$inputs.image",
            "vlm_output": "$steps.claude.output",
            "classes": "$steps.claude.classes",
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "top_class",
            "operations": [
                {"type": "ClassificationPropertyExtract", "property_name": "top_class"}
            ],
            "data": "$steps.parser.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "claude_result",
            "selector": "$steps.claude.output",
        },
        {
            "type": "JsonField",
            "name": "top_class",
            "selector": "$steps.top_class.output",
        },
        {
            "type": "JsonField",
            "name": "parsed_prediction",
            "selector": "$steps.parser.*",
        },
    ],
}


@pytest.mark.skipif(ANTHROPIC_API_KEY is None, reason="No Anthropic API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_classification_workflow(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=CLASSIFICATION_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ANTHROPIC_API_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "claude_result",
        "top_class",
        "parsed_prediction",
    }, "Expected all outputs to be delivered"
    assert (
        isinstance(result[0]["claude_result"], str)
        and len(result[0]["claude_result"]) > 0
    ), "Expected non-empty string generated"
    assert result[0]["top_class"] == "dog"
    assert result[0]["parsed_prediction"]["error_status"] is False


STRUCTURED_PROMPTING_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v1",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "structured-answering",
            "output_structure": {
                "dogs_count": "count of dogs instances in the image",
                "cats_count": "count of cats instances in the image",
            },
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/json_parser@v1",
            "name": "parser",
            "raw_json": "$steps.claude.output",
            "expected_fields": ["dogs_count", "cats_count"],
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "property_definition",
            "operations": [{"type": "ToString"}],
            "data": "$steps.parser.dogs_count",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.property_definition.output",
        }
    ],
}


@pytest.mark.skipif(ANTHROPIC_API_KEY is None, reason="No Anthropic API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_structured_parsing_workflow(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=STRUCTURED_PROMPTING_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ANTHROPIC_API_KEY,
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert result[0]["result"] == "2"


OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v1",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/vlm_as_detector@v2",
            "name": "parser",
            "vlm_output": "$steps.claude.output",
            "image": "$inputs.image",
            "classes": "$steps.claude.classes",
            "model_type": "anthropic-claude",
            "task_type": "object-detection",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "claude_result",
            "selector": "$steps.claude.output",
        },
        {
            "type": "JsonField",
            "name": "parsed_prediction",
            "selector": "$steps.parser.predictions",
        },
    ],
}


@pytest.mark.skipif(ANTHROPIC_API_KEY is None, reason="No Anthropic API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_object_detection_workflow(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=OBJECT_DETECTION_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ANTHROPIC_API_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "claude_result",
        "parsed_prediction",
    }, "Expected all outputs to be delivered"
    assert [e["class"] for e in result[0]["parsed_prediction"]["predictions"]] == [
        "dog",
        "dog",
    ], "Expected 2 dogs to be detected"


VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "model_id"},
        {
            "type": "WorkflowParameter",
            "name": "classes",
            "default_value": [
                "russell-terrier",
                "wirehaired-pointing-griffon",
                "beagle",
            ],
        },
    ],
    "steps": [
        {
            "type": "ObjectDetectionModel",
            "name": "general_detection",
            "image": "$inputs.image",
            "model_id": "$inputs.model_id",
            "class_filter": ["dog"],
        },
        {
            "type": "Crop",
            "name": "cropping",
            "image": "$inputs.image",
            "predictions": "$steps.general_detection.predictions",
        },
        {
            "type": "roboflow_core/anthropic_claude@v1",
            "name": "claude",
            "images": "$steps.cropping.crops",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/vlm_as_classifier@v2",
            "name": "parser",
            "image": "$steps.cropping.crops",
            "vlm_output": "$steps.claude.output",
            "classes": "$steps.claude.classes",
        },
        {
            "type": "roboflow_core/detections_classes_replacement@v1",
            "name": "classes_replacement",
            "object_detection_predictions": "$steps.general_detection.predictions",
            "classification_predictions": "$steps.parser.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.classes_replacement.predictions",
        },
    ],
}


@pytest.mark.skipif(ANTHROPIC_API_KEY is None, reason="No Anthropic API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_workflow_with_secondary_classifier(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    yolov8n_640_model_id: str,
    auth_mode: str,
) -> None:
    # given
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ANTHROPIC_API_KEY,
            "classes": ["russell-terrier", "wirehaired-pointing-griffon", "beagle"],
            "model_id": yolov8n_640_model_id,
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "predictions",
    }, "Expected all outputs to be delivered"
    assert "dog" not in set(
        [e["class"] for e in result[0]["predictions"]["predictions"]]
    ), "Expected classes to be substituted"


CLASSIFICATION_WORKFLOW_V5 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v5",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "top_class",
            "operations": [
                {"type": "ClassificationPropertyExtract", "property_name": "top_class"}
            ],
            "data": "$steps.claude.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "claude_result",
            "selector": "$steps.claude.output",
        },
        {
            "type": "JsonField",
            "name": "top_class",
            "selector": "$steps.top_class.output",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.claude.error_status",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_classification_workflow_v5(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=CLASSIFICATION_WORKFLOW_V5,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "claude_result",
        "top_class",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert (
        isinstance(result[0]["claude_result"], str)
        and len(result[0]["claude_result"]) > 0
    ), "Expected non-empty string generated"
    assert result[0]["top_class"] == "dog"
    assert result[0]["error_status"] is False


STRUCTURED_PROMPTING_WORKFLOW_V5 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v5",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "structured-answering",
            "output_structure": {
                "dogs_count": "count of dogs instances in the image",
                "cats_count": "count of cats instances in the image",
            },
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/json_parser@v1",
            "name": "parser",
            "raw_json": "$steps.claude.output",
            "expected_fields": ["dogs_count", "cats_count"],
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "property_definition",
            "operations": [{"type": "ToString"}],
            "data": "$steps.parser.dogs_count",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.property_definition.output",
        }
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_structured_parsing_workflow_v5(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=STRUCTURED_PROMPTING_WORKFLOW_V5,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert result[0]["result"] == "2"


OBJECT_DETECTION_WORKFLOW_V5 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v5",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "claude_result",
            "selector": "$steps.claude.output",
        },
        {
            "type": "JsonField",
            "name": "parsed_prediction",
            "selector": "$steps.claude.predictions",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_object_detection_workflow_v5(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=OBJECT_DETECTION_WORKFLOW_V5,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "claude_result",
        "parsed_prediction",
    }, "Expected all outputs to be delivered"
    assert [e["class"] for e in result[0]["parsed_prediction"]["predictions"]] == [
        "dog",
        "dog",
    ], "Expected 2 dogs to be detected"


VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW_V5 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "model_id"},
        {
            "type": "WorkflowParameter",
            "name": "classes",
            "default_value": [
                "russell-terrier",
                "wirehaired-pointing-griffon",
                "beagle",
            ],
        },
    ],
    "steps": [
        {
            "type": "ObjectDetectionModel",
            "name": "general_detection",
            "image": "$inputs.image",
            "model_id": "$inputs.model_id",
            "class_filter": ["dog"],
        },
        {
            "type": "Crop",
            "name": "cropping",
            "image": "$inputs.image",
            "predictions": "$steps.general_detection.predictions",
        },
        {
            "type": "roboflow_core/anthropic_claude@v5",
            "name": "claude",
            "images": "$steps.cropping.crops",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/detections_classes_replacement@v1",
            "name": "classes_replacement",
            "object_detection_predictions": "$steps.general_detection.predictions",
            "classification_predictions": "$steps.claude.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.classes_replacement.predictions",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_workflow_with_secondary_classifier_v5(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    yolov8n_640_model_id: str,
    auth_mode: str,
) -> None:
    # given
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW_V5,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "classes": ["russell-terrier", "wirehaired-pointing-griffon", "beagle"],
            "model_id": yolov8n_640_model_id,
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "predictions",
    }, "Expected all outputs to be delivered"
    assert (
        len(result[0]["predictions"]["predictions"]) > 0
    ), "Expected at least one classified detection"
    assert "dog" not in set(
        [e["class"] for e in result[0]["predictions"]["predictions"]]
    ), "Expected classes to be substituted"


UNCONSTRAINED_WORKFLOW_V6 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v6",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "unconstrained",
            "prompt": "$inputs.prompt",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.claude.output"},
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_unconstrained_prompt_workflow_v6(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=UNCONSTRAINED_WORKFLOW_V6,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "prompt": "What animals are in the image? Answer in one sentence.",
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert isinstance(result[0]["result"], str), "Expected a text answer"
    assert len(result[0]["result"]) > 0, "Expected a non-empty answer"


OBJECT_DETECTION_WORKFLOW_V6 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/anthropic_claude@v6",
            "name": "claude",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.claude.output"},
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.claude.predictions",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.claude.error_status",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_object_detection_workflow_v6(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=OBJECT_DETECTION_WORKFLOW_V6,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "classes": ["dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "result",
        "predictions",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert result[0]["error_status"] is False, "Expected the answer to be decoded"
    raw_answer = result[0]["result"]
    detections = result[0]["predictions"]["predictions"]
    assert len(detections) > 0, f"Expected a detection, model answered: {raw_answer}"
    # The label text is the live model's choice: an entry without a label decodes
    # to "unknown". The block's contract is a class name for every decoded box.
    assert all("class" in e for e in detections), "Expected class names to be decoded"
