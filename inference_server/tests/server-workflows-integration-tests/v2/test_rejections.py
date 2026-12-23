"""Distinguish invalid inputs and definitions from unsupported server features."""

from scenarios import fixture_image, request_workflow


def test_reject_block():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/unknown_block@v1",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    request_workflow(
        definition,
        inputs={"image": fixture_image("dogs")},
        expected=400,
        enable_profiling=False,
    )


def test_reject_selector():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.missing.predictions",
            }
        ],
    }

    request_workflow(
        definition,
        inputs={"image": fixture_image("dogs")},
        expected=400,
        enable_profiling=False,
    )


def test_reject_missing_image():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    request_workflow(definition, inputs={}, expected=400, enable_profiling=False)


def test_reject_duplicate_step():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    request_workflow(
        definition,
        inputs={"image": fixture_image("dogs")},
        expected=400,
        enable_profiling=False,
    )


def test_reject_explicit_package():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "model_package_id": "unavailable",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    request_workflow(
        definition,
        inputs={"image": fixture_image("dogs")},
        expected=422,
        enable_profiling=False,
    )


def test_reject_profiling():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    request_workflow(
        definition,
        inputs={"image": fixture_image("dogs")},
        expected=422,
        enable_profiling=True,
    )
