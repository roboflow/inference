"""Workflows V1 routing over HTTP."""

from scenarios import fixture_image, request_workflow


def test_switch_detect():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "route"},
        ],
        "steps": [
            {
                "name": "switch",
                "type": "roboflow_core/switch_case@v1",
                "value": "$inputs.route",
                "cases": {"detect": "$steps.model", "focus": "$steps.focus"},
                "default_next_steps": ["$steps.gray"],
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "focus",
                "type": "roboflow_core/camera_focus@v2",
                "image": "$inputs.image",
            },
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detect",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "focus",
                "selector": "$steps.focus.focus_measure",
            },
            {"type": "JsonField", "name": "unknown", "selector": "$steps.gray.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "route": "detect"}
    )

    assert set(row) == {"detect", "focus", "unknown"}
    assert [key for key, value in row.items() if value is not None] == ["detect"]


def test_switch_focus():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "route"},
        ],
        "steps": [
            {
                "name": "switch",
                "type": "roboflow_core/switch_case@v1",
                "value": "$inputs.route",
                "cases": {"detect": "$steps.model", "focus": "$steps.focus"},
                "default_next_steps": ["$steps.gray"],
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "focus",
                "type": "roboflow_core/camera_focus@v2",
                "image": "$inputs.image",
            },
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detect",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "focus",
                "selector": "$steps.focus.focus_measure",
            },
            {"type": "JsonField", "name": "unknown", "selector": "$steps.gray.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "route": "focus"}
    )

    assert set(row) == {"detect", "focus", "unknown"}
    assert [key for key, value in row.items() if value is not None] == ["focus"]


def test_switch_unknown():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "route"},
        ],
        "steps": [
            {
                "name": "switch",
                "type": "roboflow_core/switch_case@v1",
                "value": "$inputs.route",
                "cases": {"detect": "$steps.model", "focus": "$steps.focus"},
                "default_next_steps": ["$steps.gray"],
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "focus",
                "type": "roboflow_core/camera_focus@v2",
                "image": "$inputs.image",
            },
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detect",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "focus",
                "selector": "$steps.focus.focus_measure",
            },
            {"type": "JsonField", "name": "unknown", "selector": "$steps.gray.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "route": "unknown"}
    )

    assert set(row) == {"detect", "focus", "unknown"}
    assert [key for key, value in row.items() if value is not None] == ["unknown"]


def test_properties_dogs():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "name": "count",
                "type": "roboflow_core/property_definition@v1",
                "data": "$steps.model.predictions",
                "operations": [{"type": "SequenceLength"}],
            },
            {
                "name": "names",
                "type": "roboflow_core/property_definition@v1",
                "data": "$steps.model.predictions",
                "operations": [
                    {"type": "DetectionsPropertyExtract", "property_name": "class_name"}
                ],
            },
            {
                "name": "message",
                "type": "roboflow_core/string_template@v1",
                "template": "{count} dogs",
                "data": {"count": "$steps.count.output"},
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "classes", "selector": "$steps.names.output"},
            {
                "type": "JsonField",
                "name": "message",
                "selector": "$steps.message.output",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"classes", "message"}
    assert row["classes"] == ["dog", "dog"]
    assert row["message"] == "2 dogs"


def test_properties_empty():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["cat"],
            },
            {
                "name": "count",
                "type": "roboflow_core/property_definition@v1",
                "data": "$steps.model.predictions",
                "operations": [{"type": "SequenceLength"}],
            },
            {
                "name": "names",
                "type": "roboflow_core/property_definition@v1",
                "data": "$steps.model.predictions",
                "operations": [
                    {"type": "DetectionsPropertyExtract", "property_name": "class_name"}
                ],
            },
            {
                "name": "message",
                "type": "roboflow_core/string_template@v1",
                "template": "{count} dogs",
                "data": {"count": "$steps.count.output"},
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "classes", "selector": "$steps.names.output"},
            {
                "type": "JsonField",
                "name": "message",
                "selector": "$steps.message.output",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"classes", "message"}
    assert row["classes"] == []
    assert row["message"] == "0 dogs"


def test_parameter_max_detections():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "setting"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "max_detections": "$inputs.setting",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "setting": 1}
    )

    assert set(row) == {"boxes"}
    assert len(row["boxes"]["predictions"]) == 1


def test_parameter_confidence():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "setting"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "confidence_mode": "custom",
                "custom_confidence": "$inputs.setting",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "setting": 1.0}
    )

    assert set(row) == {"boxes"}
    assert len(row["boxes"]["predictions"]) == 0


def test_parameter_class_filter():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "setting"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": "$inputs.setting",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "setting": ["dog"]}
    )

    assert set(row) == {"boxes"}
    assert len(row["boxes"]["predictions"]) == 2
