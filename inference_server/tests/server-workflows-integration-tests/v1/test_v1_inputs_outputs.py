"""Workflows V1 inputs outputs over HTTP."""

from scenarios import fixture_image, request_workflow


def test_two_inputs():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowImage", "name": "second"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "other",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.second",
                "model_id": "yolov8n-640",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "dogs",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "car",
                "selector": "$steps.other.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition,
        inputs={"image": fixture_image("dogs"), "second": fixture_image("car")},
    )

    assert set(row) == {"dogs", "car"}
    assert {x["class"] for x in row["dogs"]["predictions"]} == {"dog"}
    assert "car" in {x["class"] for x in row["car"]["predictions"]}


def test_batch_segmentation():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "item",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    first, middle, last = request_workflow(
        definition,
        inputs={
            "image": [
                fixture_image("dogs"),
                fixture_image("car"),
                fixture_image("dogs"),
            ]
        },
    )
    for row in (first, middle, last):
        assert set(row) == {"item"}
    values = [r["item"] for r in (first, middle, last)]
    classes = [[x["class"] for x in item["predictions"]] for item in values]
    assert classes[0] == classes[2] == ["dog", "dog"]
    assert "car" in classes[1]


def test_batch_classification():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_classification_model@v3",
                "image": "$inputs.image",
                "model_id": "dog-breed-xpaq6/1",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "item",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    first, middle, last = request_workflow(
        definition,
        inputs={
            "image": [
                fixture_image("dogs"),
                fixture_image("car"),
                fixture_image("dogs"),
            ]
        },
    )
    for row in (first, middle, last):
        assert set(row) == {"item"}
    values = [r["item"] for r in (first, middle, last)]
    assert values[0]["top"] == values[2]["top"]
    assert all((item["inference_id"] for item in values))
    assert values[0]["image"] != values[1]["image"]


def test_batch_crops():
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
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "item", "selector": "$steps.crop.crops"}
        ],
    }

    first, middle, last = request_workflow(
        definition,
        inputs={
            "image": [
                fixture_image("dogs"),
                fixture_image("car"),
                fixture_image("dogs"),
            ]
        },
    )
    for row in (first, middle, last):
        assert set(row) == {"item"}
    values = [r["item"] for r in (first, middle, last)]
    assert list(map(len, values)) == [2, 0, 2]


def test_exclusion_image():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
            {
                "name": "paint",
                "type": "roboflow_core/bounding_box_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs")}, excluded_fields=["image"]
    )

    assert set(row) == {"boxes", "crops"}
    assert all(row.values())


def test_exclusion_boxes():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
            {
                "name": "paint",
                "type": "roboflow_core/bounding_box_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs")}, excluded_fields=["boxes"]
    )

    assert set(row) == {"crops", "image"}
    assert all(row.values())


def test_exclusion_crops():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
            {
                "name": "paint",
                "type": "roboflow_core/bounding_box_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"},
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs")}, excluded_fields=["crops"]
    )

    assert set(row) == {"boxes", "image"}
    assert all(row.values())
