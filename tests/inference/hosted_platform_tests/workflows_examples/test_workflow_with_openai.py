import numpy as np
import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    OPENAI_KEY,
    ROBOFLOW_API_KEY,
    ROBOFLOW_MANAGED_API_KEY,
    apply_auth_mode,
)

DESCRIPTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "detection_model_id"},
        {"type": "InferenceParameter", "name": "prompt"},
        {"type": "WorkflowParameter", "name": "open_ai_key"},
    ],
    "steps": [
        {
            "type": "ObjectDetectionModel",
            "name": "general_detection",
            "image": "$inputs.image",
            "model_id": "$inputs.detection_model_id",
            "class_filter": ["dog"],
        },
        {
            "type": "Crop",
            "name": "cropping",
            "image": "$inputs.image",
            "predictions": "$steps.general_detection.predictions",
        },
        {
            "type": "roboflow_core/open_ai@v1",
            "name": "open_ai",
            "image": "$inputs.image",
            "prompt": "$inputs.prompt",
            "json_output_format": {
                "description": "This is the field to inject produced description",
            },
            "openai_model": "gpt-4o",
            "openai_api_key": "$inputs.open_ai_key",
            "max_tokens": 100,
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "detection_predictions",
            "selector": "$steps.general_detection.predictions",
        },
        {
            "type": "JsonField",
            "name": "description",
            "selector": "$steps.open_ai.description",
        },
    ],
}


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_image_description_workflow(
    object_detection_service_url: str,
    yolov8n_640_model_id: str,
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
        specification=DESCRIPTION_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "detection_model_id": yolov8n_640_model_id,
            "open_ai_key": OPENAI_KEY,
            "prompt": "Provide a very short description for the image given.",
        },
    )

    # then
    assert len(result) == 1, "1 image submitted, expected one output"
    assert set(result[0].keys()) == {
        "detection_predictions",
        "description",
    }, "Expected all outputs to be registered"
    assert (
        len(result[0]["detection_predictions"]["predictions"]) == 2
    ), "Expected 2 dogs detected"
    detection_confidences = [
        p["confidence"] for p in result[0]["detection_predictions"]["predictions"]
    ]
    assert np.allclose(
        detection_confidences, [0.856178879737854, 0.5191817283630371], atol=5e-2
    ), "Expected predictions to match what was observed while test creation"
    assert len(result[0]["description"]) > 0, "Expected some description"


CLASSIFICATION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v2",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/vlm_as_classifier@v2",
            "name": "parser",
            "image": "$inputs.image",
            "vlm_output": "$steps.gpt.output",
            "classes": "$steps.gpt.classes",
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
            "name": "gpt_result",
            "selector": "$steps.gpt.output",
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


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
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
            "api_key": OPENAI_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "gpt_result",
        "top_class",
        "parsed_prediction",
    }, "Expected all outputs to be delivered"
    assert (
        isinstance(result[0]["gpt_result"], str) and len(result[0]["gpt_result"]) > 0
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
            "type": "roboflow_core/open_ai@v2",
            "name": "gpt",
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
            "raw_json": "$steps.gpt.output",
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


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_structured_prompting_workflow(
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
            "api_key": OPENAI_KEY,
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert result[0]["result"] == "2"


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
            "type": "roboflow_core/open_ai@v2",
            "name": "gpt",
            "images": "$steps.cropping.crops",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/vlm_as_classifier@v2",
            "name": "parser",
            "image": "$steps.cropping.crops",
            "vlm_output": "$steps.gpt.output",
            "classes": "$steps.gpt.classes",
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


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_structured_prompting_workflow(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    yolov8n_640_model_id: str,
    auth_mode: str,
) -> None:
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
            "api_key": OPENAI_KEY,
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


GPT_6_1_SOL_OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
            "model_version": "gpt-6.1-sol",
            "reasoning_effort": "low",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.gpt.predictions",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.gpt.error_status",
        },
    ],
}


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_gpt_6_1_sol_object_detection_workflow(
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
        specification=GPT_6_1_SOL_OBJECT_DETECTION_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": OPENAI_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "predictions",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert result[0]["error_status"] is False, "Expected the answer to decode"
    predictions = result[0]["predictions"]["predictions"]
    assert 1 <= len(predictions) <= 2, "Expected the two dogs, no cats"
    assert {p["class"] for p in predictions} == {"dog"}, "Expected only dogs"
    image_height, image_width = dogs_image.shape[:2]
    for prediction in predictions:
        assert 0 < prediction["width"] <= image_width
        assert 0 < prediction["height"] <= image_height
        assert 0 <= prediction["x"] <= image_width
        assert 0 <= prediction["y"] <= image_height


GPT_6_1_SOL_INSTANCE_SEGMENTATION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "instance-segmentation",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
            "model_version": "gpt-6.1-sol",
            "reasoning_effort": "low",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.gpt.predictions",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.gpt.error_status",
        },
    ],
}


@pytest.mark.skipif(OPENAI_KEY is None, reason="No OpenAI API key provided")
@pytest.mark.flaky(retries=4, delay=1)
def test_gpt_6_1_sol_instance_segmentation_workflow(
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
        specification=GPT_6_1_SOL_INSTANCE_SEGMENTATION_WORKFLOW,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": OPENAI_KEY,
            "classes": ["cat", "dog"],
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "predictions",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert result[0]["error_status"] is False, "Expected the answer to decode"
    predictions = result[0]["predictions"]["predictions"]
    assert 1 <= len(predictions) <= 2, "Expected the two dogs, no cats"
    assert {p["class"] for p in predictions} == {"dog"}, "Expected only dogs"
    image_height, image_width = dogs_image.shape[:2]
    for prediction in predictions:
        rle_mask = prediction["rle_mask"]
        assert rle_mask["size"] == [
            image_height,
            image_width,
        ], "Expected the mask to be rasterised at the original resolution"
        assert len(rle_mask["counts"]) > 0, "Expected a non-empty mask"


CLASSIFICATION_WORKFLOW_V7 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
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
            "data": "$steps.gpt.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "gpt_result",
            "selector": "$steps.gpt.output",
        },
        {
            "type": "JsonField",
            "name": "top_class",
            "selector": "$steps.top_class.output",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.gpt.error_status",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_classification_workflow_v7(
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
        specification=CLASSIFICATION_WORKFLOW_V7,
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
        "gpt_result",
        "top_class",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert (
        isinstance(result[0]["gpt_result"], str) and len(result[0]["gpt_result"]) > 0
    ), "Expected non-empty string generated"
    assert result[0]["top_class"] == "dog"
    assert result[0]["error_status"] is False


STRUCTURED_PROMPTING_WORKFLOW_V7 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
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
            "raw_json": "$steps.gpt.output",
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
def test_structured_parsing_workflow_v7(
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
        specification=STRUCTURED_PROMPTING_WORKFLOW_V7,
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


OBJECT_DETECTION_WORKFLOW_V7 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "gpt_result",
            "selector": "$steps.gpt.output",
        },
        {
            "type": "JsonField",
            "name": "parsed_prediction",
            "selector": "$steps.gpt.predictions",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_object_detection_workflow_v7(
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
        specification=OBJECT_DETECTION_WORKFLOW_V7,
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
        "gpt_result",
        "parsed_prediction",
    }, "Expected all outputs to be delivered"
    assert [e["class"] for e in result[0]["parsed_prediction"]["predictions"]] == [
        "dog",
        "dog",
    ], "Expected 2 dogs to be detected"


VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW_V7 = {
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
            "type": "roboflow_core/open_ai@v7",
            "name": "gpt",
            "images": "$steps.cropping.crops",
            "task_type": "classification",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
        {
            "type": "roboflow_core/detections_classes_replacement@v1",
            "name": "classes_replacement",
            "object_detection_predictions": "$steps.general_detection.predictions",
            "classification_predictions": "$steps.gpt.predictions",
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
def test_workflow_with_secondary_classifier_v7(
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
        specification=VLM_AS_SECONDARY_CLASSIFIER_WORKFLOW_V7,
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


UNCONSTRAINED_WORKFLOW_V8 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v8",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "unconstrained",
            "prompt": "$inputs.prompt",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.gpt.output"},
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_unconstrained_prompt_workflow_v8(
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
        specification=UNCONSTRAINED_WORKFLOW_V8,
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


OBJECT_DETECTION_WORKFLOW_V8 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/open_ai@v8",
            "name": "gpt",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.gpt.output"},
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.gpt.predictions",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.gpt.error_status",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_object_detection_workflow_v8(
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
        specification=OBJECT_DETECTION_WORKFLOW_V8,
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
