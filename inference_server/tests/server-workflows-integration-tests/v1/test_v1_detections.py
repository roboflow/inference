"""Workflows V1 detections over HTTP."""

import pytest
from scenarios import fixture_image, request_workflow


def test_per_class_threshold_drop():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "thresholds"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "filter",
                "type": "roboflow_core/per_class_confidence_filter@v1",
                "predictions": "$steps.model.predictions",
                "class_thresholds": "$inputs.thresholds",
                "default_threshold": 0.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.filter.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "thresholds": {"dog": 1.0}}
    )

    assert set(row) == {"before", "after"}
    assert len(row["before"]["predictions"]) == 2
    assert len(row["after"]["predictions"]) == 0


def test_per_class_threshold_keep():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "thresholds"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "filter",
                "type": "roboflow_core/per_class_confidence_filter@v1",
                "predictions": "$steps.model.predictions",
                "class_thresholds": "$inputs.thresholds",
                "default_threshold": 1.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.filter.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "thresholds": {"dog": 0.0}}
    )

    assert set(row) == {"before", "after"}
    assert len(row["before"]["predictions"]) == 2
    assert len(row["after"]["predictions"]) == 2


def test_per_class_threshold_fallback():
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "thresholds"},
        ],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "filter",
                "type": "roboflow_core/per_class_confidence_filter@v1",
                "predictions": "$steps.model.predictions",
                "class_thresholds": "$inputs.thresholds",
                "default_threshold": 1.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.filter.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "thresholds": {"cat": 0.1}}
    )

    assert set(row) == {"before", "after"}
    assert len(row["before"]["predictions"]) == 2
    assert len(row["after"]["predictions"]) == 0


def test_sort_confidence_ascending():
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
                "name": "sort",
                "type": "roboflow_core/detections_transformation@v1",
                "predictions": "$steps.model.predictions",
                "operations": [
                    {"type": "SortDetections", "mode": "confidence", "ascending": True}
                ],
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.sort.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    items = row["after"]["predictions"]
    assert {box["detection_id"] for box in items} == {
        box["detection_id"] for box in row["before"]["predictions"]
    }
    values = [box["confidence"] for box in items]
    assert len(set(values)) == 2
    assert values == sorted(values, reverse=False)


def test_sort_center_x_descending():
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
                "name": "sort",
                "type": "roboflow_core/detections_transformation@v1",
                "predictions": "$steps.model.predictions",
                "operations": [
                    {"type": "SortDetections", "mode": "center_x", "ascending": False}
                ],
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.sort.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    items = row["after"]["predictions"]
    assert {box["detection_id"] for box in items} == {
        box["detection_id"] for box in row["before"]["predictions"]
    }
    values = [box["x"] for box in items]
    assert len(set(values)) == 2
    assert values == sorted(values, reverse=True)


def test_sort_size_ascending():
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
                "name": "sort",
                "type": "roboflow_core/detections_transformation@v1",
                "predictions": "$steps.model.predictions",
                "operations": [
                    {"type": "SortDetections", "mode": "size", "ascending": True}
                ],
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.sort.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    items = row["after"]["predictions"]
    assert {box["detection_id"] for box in items} == {
        box["detection_id"] for box in row["before"]["predictions"]
    }
    values = [box["width"] * box["height"] for box in items]
    assert len(set(values)) == 2
    assert values == sorted(values, reverse=False)


def test_rename():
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
                "name": "rename",
                "type": "roboflow_core/detections_transformation@v1",
                "predictions": "$steps.model.predictions",
                "operations": [
                    {
                        "type": "DetectionsRename",
                        "class_map": {"dog": "pet"},
                        "strict": True,
                    }
                ],
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.rename.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    assert [x["class"] for x in row["before"]["predictions"]] == ["dog", "dog"]
    assert [x["class"] for x in row["after"]["predictions"]] == ["pet", "pet"]


def test_offset_pixels():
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
                "name": "offset",
                "type": "roboflow_core/detection_offset@v1",
                "predictions": "$steps.model.predictions",
                "offset_width": 10,
                "offset_height": 10,
                "units": "Pixels",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.offset.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    assert len(row["before"]["predictions"]) == 2
    for a, b in zip(
        row["before"]["predictions"], row["after"]["predictions"], strict=True
    ):
        for field in ("width", "height"):
            expected = a[field] + 10
            assert b[field] == pytest.approx(expected, abs=2)


def test_offset_percent():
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
                "name": "offset",
                "type": "roboflow_core/detection_offset@v1",
                "predictions": "$steps.model.predictions",
                "offset_width": 10,
                "offset_height": 10,
                "units": "Percent (%)",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.offset.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    assert len(row["before"]["predictions"]) == 2
    for a, b in zip(
        row["before"]["predictions"], row["after"]["predictions"], strict=True
    ):
        for field in ("width", "height"):
            expected = a[field] * 1.1
            assert b[field] == pytest.approx(expected, abs=2)


def test_merge_dogs():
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
                "name": "merge",
                "type": "roboflow_core/detections_merge@v1",
                "predictions": "$steps.model.predictions",
                "class_name": "pack",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.merge.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    merged = row["after"]["predictions"]
    (box,) = merged
    assert box["class"] == "pack"
    assert box["width"] > max((item["width"] for item in row["before"]["predictions"]))


def test_merge_empty():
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
                "name": "merge",
                "type": "roboflow_core/detections_merge@v1",
                "predictions": "$steps.model.predictions",
                "class_name": "pack",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "before",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "after",
                "selector": "$steps.merge.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"before", "after"}
    merged = row["after"]["predictions"]
    assert merged == []


def test_fusion_combine():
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
                "name": "second",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "name": "fuse",
                "type": "roboflow_core/detections_combine@v1",
                "prediction_one": "$steps.model.predictions",
                "prediction_two": "$steps.second.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.fuse.predictions",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result"}
    assert len(row["result"]["predictions"]) == 4


def test_fusion_consensus():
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
                "name": "second",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "name": "fuse",
                "type": "roboflow_core/detections_consensus@v1",
                "predictions_batches": [
                    "$steps.model.predictions",
                    "$steps.second.predictions",
                ],
                "required_votes": 2,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.fuse.predictions",
            },
            {
                "type": "JsonField",
                "name": "present",
                "selector": "$steps.fuse.object_present",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result", "present"}
    assert len(row["result"]["predictions"]) == 2
    assert row["present"]


def test_fusion_difference():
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
                "name": "second",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["cat"],
            },
            {
                "name": "fuse",
                "type": "roboflow_core/detections_difference@v1",
                "reference_predictions": "$steps.model.predictions",
                "candidate_predictions": "$steps.second.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.fuse.removed_detections",
            },
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.fuse.removed_count",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result", "count"}
    assert len(row["result"]["predictions"]) == 2
    assert row["count"] == 2


def test_mask_rectangle():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "rect",
                "type": "roboflow_core/bounding_rect@v1",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.rect.detections_with_rect",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"boxes"}
    items = row["boxes"]["predictions"]
    assert len(items) == 2
    for item in items:
        assert len(item["rect"]) == 4
        assert -90 <= item["angle"] <= 90
        assert "rle_mask" not in item
