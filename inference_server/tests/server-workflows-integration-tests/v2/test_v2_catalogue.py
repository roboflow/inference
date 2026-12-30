"""Catalogue coverage for V2 using local models and images."""

import csv

import cv2
import numpy as np
import pytest
from scenarios import (
    DOGS,
    assert_image_matches,
    decode_image,
    fixture_image,
    request_workflow,
)


def test_slice_overlapping_images():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "slice",
                "type": "roboflow_core/image_slicer@v2",
                "image": "$inputs.image",
                "slice_width": 384,
                "slice_height": 427,
                "overlap_ratio_width": 0.25,
                "overlap_ratio_height": 0.0,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "tiles", "selector": "$steps.slice.slices"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"tiles"}
    left, right = row["tiles"]
    assert_image_matches(left, DOGS[:, :384])
    assert_image_matches(right, DOGS[:, -384:])


def test_sahi_detection_and_stitch():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "slice",
                "type": "roboflow_core/image_slicer@v2",
                "image": "$inputs.image",
                "slice_width": 384,
                "slice_height": 427,
                "overlap_ratio_width": 0.25,
                "overlap_ratio_height": 0.0,
            },
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$steps.slice.slices",
                "model_id": "yolov8n-640",
            },
            {
                "name": "join",
                "type": "roboflow_core/detections_stitch@v1",
                "reference_image": "$inputs.image",
                "predictions": "$steps.detect.predictions",
                "overlap_filtering_strategy": "nms",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "stitched",
                "selector": "$steps.join.predictions",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"stitched"}
    assert row["stitched"]["image"] == {"width": 640, "height": 427}
    dogs = [box for box in row["stitched"]["predictions"] if box["class"] == "dog"]
    assert len(dogs) == 2
    assert min(box["x"] for box in dogs) < 320 < max(box["x"] for box in dogs)


def test_template_matching_crop():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/absolute_static_crop@v1",
                "image": "$inputs.image",
                "x_center": 150,
                "y_center": 120,
                "width": 100,
                "height": 100,
            },
            {
                "name": "match",
                "type": "roboflow_core/template_matching@v1",
                "image": "$inputs.image",
                "template": "$steps.crop.crops",
                "matching_threshold": 0.99999,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.match.number_of_matches",
            },
            {
                "type": "JsonField",
                "name": "matches",
                "selector": "$steps.match.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"count", "matches"}
    assert row["count"] == 1
    (box,) = row["matches"]["predictions"]
    assert (box["x"], box["y"]) == pytest.approx((150, 120), abs=1)


def test_sift_self_match():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "match",
                "type": "roboflow_core/sift_comparison@v2",
                "input_1": "$inputs.image",
                "input_2": "$inputs.image",
                "good_matches_threshold": 10,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "match",
                "selector": "$steps.match.images_match",
            },
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.match.good_matches_count",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"match", "count"}
    assert row["match"] is True
    assert row["count"] >= 10


def test_calibrate_without_distortion():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "camera",
                "type": "roboflow_core/camera-calibration@v1",
                "image": "$inputs.image",
                "fx": 600.0,
                "fy": 600.0,
                "cx": 320.0,
                "cy": 213.0,
                "k1": 0.0,
                "k2": 0.0,
                "k3": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "corrected",
                "selector": "$steps.camera.calibrated_image",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"corrected"}
    assert_image_matches(row["corrected"], DOGS)


def test_nearest_matching_boxes():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "neighbors",
                "type": "roboflow_core/detections_nearest_neighbor@v1",
                "query_predictions": "$steps.detect.predictions",
                "target_predictions": "$steps.detect.predictions",
                "max_distance": 640,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "matches",
                "selector": "$steps.neighbors.matched_query_detections",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"matches"}
    assert [box["class"] for box in row["matches"]["predictions"]] == ["dog", "dog"]


def test_area_in_calibrated_units():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "measure",
                "type": "roboflow_core/mask_area_measurement@v1",
                "predictions": "$steps.detect.predictions",
                "pixels_per_unit": 2.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "measured",
                "selector": "$steps.measure.predictions",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"measured"}
    items = row["measured"]["predictions"]
    assert len(items) == 2
    for item in items:
        assert item["area_px"] > 0
        assert item["area_converted"] == pytest.approx(item["area_px"] / 4, abs=0.1)


def test_render_two_inputs_in_grid():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "mirror",
                "type": "roboflow_core/image_preprocessing@v1",
                "image": "$inputs.image",
                "task_type": "flip",
                "flip_type": "horizontal",
            },
            {
                "name": "grid",
                "type": "roboflow_core/grid_visualization@v1",
                "images": ["$inputs.image", "$steps.mirror.image"],
                "width": 640,
                "height": 480,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "grid", "selector": "$steps.grid.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"grid"}
    grid = decode_image(row["grid"])
    assert grid.shape == (480, 640, 3)
    assert grid[:240, :320].mean() > 10
    assert grid[:240, 320:].mean() > 10
    assert cv2.absdiff(grid[:240, :320], cv2.flip(grid[:240, 320:], 1)).mean() < 8


def test_halo_visualization():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/halo_visualization@v2",
                "image": "$inputs.image",
                "predictions": "$steps.detect.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "overlay", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"overlay"}
    pixels = decode_image(row["overlay"])
    assert pixels.shape == DOGS.shape
    assert (cv2.absdiff(pixels, DOGS).max(axis=2) > 45).sum() > 40


def test_rich_label_visualization():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/rich_label_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.detect.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "overlay", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"overlay"}
    pixels = decode_image(row["overlay"])
    assert pixels.shape == DOGS.shape
    assert (cv2.absdiff(pixels, DOGS).max(axis=2) > 45).sum() > 40


def test_json_selects_detector():
    definition = {
        "version": "2.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "config"},
        ],
        "steps": [
            {
                "name": "config",
                "type": "roboflow_core/json_parser@v1",
                "raw_json": "$inputs.config",
                "expected_fields": ["model_id"],
            },
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "$steps.config.model_id",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "model",
                "selector": "$steps.config.model_id",
            },
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.detect.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition,
        inputs={"image": fixture_image("dogs"), "config": '{"model_id":"yolov8n-640"}'},
    )

    assert set(row) == {"model", "boxes"}
    assert row["model"] == "yolov8n-640"
    assert [box["class"] for box in row["boxes"]["predictions"]] == ["dog", "dog"]


def test_csv_detection_count():
    definition = {
        "version": "2.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "camera"},
        ],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "table",
                "type": "roboflow_core/csv_formatter@v1",
                "columns_data": {
                    "objects": "$steps.detect.predictions",
                    "camera": "$inputs.camera",
                },
                "columns_operations": {"objects": [{"type": "SequenceLength"}]},
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "csv", "selector": "$steps.table.csv_content"}
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "camera": "front, west"}
    )

    assert set(row) == {"csv"}
    records = list(csv.DictReader(row["csv"].splitlines()))
    (record,) = records
    assert record["objects"] == "2"
    assert record["camera"] == "front, west"
    assert record["timestamp"]


def test_expression_routing():
    definition = {
        "version": "2.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "kind"},
        ],
        "steps": [
            {
                "name": "decide",
                "type": "roboflow_core/expression@v1",
                "data": {"value": "$inputs.kind"},
                "switch": {
                    "type": "CasesDefinition",
                    "cases": [],
                    "default": {"type": "StaticCaseResult", "value": "detect"},
                },
            },
            {
                "name": "switch",
                "type": "roboflow_core/switch_case@v1",
                "value": "$steps.decide.output",
                "cases": {"detect": "$steps.detect"},
                "default_next_steps": ["$steps.focus"],
            },
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "focus",
                "type": "roboflow_core/camera_focus@v2",
                "image": "$inputs.image",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.detect.predictions",
            },
            {
                "type": "JsonField",
                "name": "focus",
                "selector": "$steps.focus.focus_measure",
            },
        ],
    }

    (row,) = request_workflow(
        definition, inputs={"image": fixture_image("dogs"), "kind": "fallback"}
    )

    assert set(row) == {"boxes", "focus"}
    assert row["focus"] is None
    assert len(row["boxes"]["predictions"]) == 2


def test_qr_generation():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowParameter", "name": "text"}],
        "steps": [
            {
                "name": "code",
                "type": "roboflow_core/qr_code_generator@v1",
                "text": "$inputs.text",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "qr", "selector": "$steps.code.qr_code"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"text": "workflow-test-42"})

    assert set(row) == {"qr"}
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(decode_image(row["qr"]))
    assert text == "workflow-test-42"


def test_branch_fallback():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowParameter", "name": "route"}],
        "steps": [
            {
                "name": "choose",
                "type": "roboflow_core/switch_case@v1",
                "value": "$inputs.route",
                "cases": {"a": "$steps.first", "b": "$steps.second"},
            },
            {
                "name": "first",
                "type": "roboflow_core/string_template@v1",
                "template": "A {route}",
                "data": {"route": "$inputs.route"},
            },
            {
                "name": "second",
                "type": "roboflow_core/string_template@v1",
                "template": "B {route}",
                "data": {"route": "$inputs.route"},
            },
            {
                "name": "fallback",
                "type": "roboflow_core/first_non_empty_or_default@v1",
                "data": ["$steps.first.output", "$steps.second.output"],
                "default": "skipped",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "value", "selector": "$steps.fallback.output"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"route": "b"})

    assert set(row) == {"value"}
    assert row["value"] == "B b"


def test_brightness_gate_and_invert():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "brightness",
                "type": "roboflow_core/has_brightness@v1",
                "image": "$inputs.image",
                "minimum": 10.0,
            },
            {
                "name": "gate",
                "type": "roboflow_core/continue_if_boolean@v1",
                "condition": "$steps.brightness.keep",
                "next_steps": ["$steps.invert"],
            },
            {
                "name": "invert",
                "type": "roboflow_core/invert@v1",
                "image": "$inputs.image",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.invert.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    assert_image_matches(row["image"], 255 - DOGS)


def test_skip_dark_branch():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "brightness",
                "type": "roboflow_core/has_brightness@v1",
                "image": "$inputs.image",
                "minimum": 255.0,
            },
            {
                "name": "gate",
                "type": "roboflow_core/continue_if_boolean@v1",
                "condition": "$steps.brightness.keep",
                "next_steps": ["$steps.resize"],
            },
            {
                "name": "resize",
                "type": "roboflow_core/resize@v1",
                "image": "$inputs.image",
                "width": 64,
                "height": 64,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.resize.image"},
            {"type": "JsonField", "name": "keep", "selector": "$steps.brightness.keep"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image", "keep"}
    assert row == {"image": None, "keep": False}


def test_mosaic_regions():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/static_crop@v1",
                "image": "$inputs.image",
                "regions": [[0, 0, 96, 96], [128, 128, 224, 224]],
            },
            {
                "name": "tiles",
                "type": "roboflow_core/mosaic@v1",
                "images": "$steps.crop.crops",
                "tile_size": 96,
                "columns": 2,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "mosaic", "selector": "$steps.tiles.image"},
            {"type": "JsonField", "name": "count", "selector": "$steps.tiles.count"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"mosaic", "count"}
    assert row["count"] == 2
    assert_image_matches(
        row["mosaic"], np.hstack([DOGS[:96, :96], DOGS[128:224, 128:224]])
    )


def test_resize_nested_workflow():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "child",
                "type": "roboflow_core/inner_workflow@v1",
                "workflow_definition": {
                    "version": "2.0",
                    "inputs": [{"type": "WorkflowImage", "name": "source"}],
                    "steps": [
                        {
                            "name": "resize",
                            "type": "roboflow_core/resize@v1",
                            "image": "$inputs.source",
                            "width": 112,
                            "height": 96,
                        }
                    ],
                    "outputs": [
                        {
                            "type": "JsonField",
                            "name": "output",
                            "selector": "$steps.resize.image",
                        }
                    ],
                },
                "parameter_bindings": {"source": "$inputs.image"},
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "resized", "selector": "$steps.child.output"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"resized"}
    assert decode_image(row["resized"]).shape == (96, 112, 3)


def test_disabled_file_sink():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowParameter", "name": "text"}],
        "steps": [
            {
                "name": "sink",
                "type": "roboflow_core/local_file_sink@v1",
                "content": "$inputs.text",
                "target_directory": "unused",
                "output_mode": "separate_files",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "error",
                "selector": "$steps.sink.error_status",
            },
            {"type": "JsonField", "name": "message", "selector": "$steps.sink.message"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"text": "test"})

    assert set(row) == {"error", "message"}
    assert row["error"] is False
    assert row["message"] == "Sink was disabled by workflow execution policy"
