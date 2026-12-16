"""Paired HTTP cases derived from tests/workflows/integration_tests/execution."""

import base64
import os
from functools import lru_cache
from pathlib import Path

import requests

ASSETS = (
    Path(__file__).resolve().parents[3]
    / "tests/workflows/integration_tests/execution/assets"
)
SMOKE_CASES = (
    "focus",
    "contours",
    "pose",
    "grayscale",
    "detection",
    "boxes",
    "labels",
    "segmentation",
    "masks",
    "classification",
    "dog_breeds",
    "empty",
    "batch",
)


def specification(case, *, version):
    """Build the same logical graph for the requested engine."""
    image = "$inputs.image"
    classification = (
        dict(confidence_mode="custom", custom_confidence=0.0)
        if version == "1.0"
        else {}
    )
    steps = []
    fields = {}

    def add(name, kind, **params):
        steps.append(dict(name=name, type=f"roboflow_core/{kind}", **params))

    if case == "focus":
        add("focus", "camera_focus@v2", image=image)
        fields["focus"] = "$steps.focus.focus_measure"
    elif case == "pose":
        add(
            "pose",
            "roboflow_keypoint_detection_model@v3",
            image=image,
            model_id="yolov8n-pose-640",
        )
        add(
            "paint",
            "keypoint_visualization@v1",
            image=image,
            predictions="$steps.pose.predictions",
        )
        fields["pose"] = "$steps.pose.predictions"
        fields["rendered"] = "$steps.paint.image"
    elif case in ("grayscale", "contours"):
        add("gray", "convert_grayscale@v1", image=image)
        add("blur", "image_blur@v1", image="$steps.gray.image")
        fields["rendered"] = "$steps.blur.image"
        if case == "contours":
            add(
                "threshold",
                "threshold@v1",
                image="$steps.blur.image",
                thresh_value=200,
                threshold_type="binary_inv",
            )
            extra = {"raw_image": image} if version == "1.0" else {}
            add(
                "contours",
                "contours_detection@v1",
                image="$steps.threshold.image",
                line_thickness=5,
                **extra,
            )
            fields["count"] = "$steps.contours.number_contours"
    elif case == "classification":
        add(
            "breed",
            "roboflow_classification_model@v3",
            image=image,
            model_id="dog-breed-xpaq6/1",
            **classification,
        )
        fields["breed"] = "$steps.breed.predictions"
    else:
        segment = case in ("segmentation", "masks")
        options = {}
        if case in ("dog_breeds", "empty"):
            options["class_filter"] = ["dog" if case == "dog_breeds" else "toaster"]
        add(
            "model",
            (
                "roboflow_instance_segmentation_model@v4"
                if segment
                else "roboflow_object_detection_model@v3"
            ),
            image=image,
            model_id="yolov8n-seg-640" if segment else "yolov8n-640",
            **options,
        )
        predictions = "$steps.model.predictions"
        fields["detections"] = predictions
        if case in ("boxes", "labels", "masks"):
            painter = {
                "boxes": "bounding_box_visualization@v1",
                "labels": "label_visualization@v2",
                "masks": "mask_visualization@v1",
            }[case]
            add("paint", painter, image=image, predictions=predictions)
            fields["rendered"] = "$steps.paint.image"
        if case == "dog_breeds":
            add("crop", "dynamic_crop@v1", image=image, predictions=predictions)
            add(
                "breed",
                "roboflow_classification_model@v3",
                image="$steps.crop.crops",
                model_id="dog-breed-xpaq6/1",
                **classification,
            )
            fields["breeds"] = "$steps.breed.predictions"
    return dict(
        version=version,
        inputs=[dict(type="WorkflowImage", name="image")],
        steps=steps,
        outputs=[
            dict(type="JsonField", name=name, selector=selector)
            for name, selector in fields.items()
        ],
    )


@lru_cache
def _image(name):
    value = base64.b64encode((ASSETS / f"{name}.jpg").read_bytes()).decode()
    return dict(type="base64", value=value)


def request_workflow(
    definition, *, inputs, post=requests.post, expected=200, **options
):
    """Submit an inline workflow without logging its request body.

    Args:
        definition: Workflow graph including its engine version.
        inputs: Runtime images and parameters.
        post: HTTP transport, optionally synchronized for load checks.
        expected: Required HTTP status.
        **options: Extra API request fields.

    Returns:
        Output rows for success or None for expected failures.

    Raises:
        AssertionError: If the server responds with an unexpected status.
    """
    url = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    key = (
        Path(os.getenv("WORKFLOWS_TEST_KEY_FILE", "/run/secrets/rf_api_key"))
        .read_text()
        .strip()
    )
    response = post(
        url + "/workflows/run",
        json=dict(
            api_key=key,
            specification=definition,
            inputs=inputs,
            disable_sinks=True,
            **options,
        ),
        timeout=(5, 180),
        allow_redirects=False,
    )
    if response.status_code != expected:
        raise AssertionError(f"Expected HTTP {expected}, got {response.status_code}")
    if expected == 200:
        return response.json()["outputs"]


def execute(case, *, version, post=requests.post):
    """Run one real HTTP request without including credentials in diagnostics."""
    image = (
        [_image("dogs"), _image("car")]
        if case == "batch"
        else _image("crowd" if case == "pose" else "dogs")
    )
    definition = specification(case, version=version)
    rows = request_workflow(definition, inputs={"image": image}, post=post)
    assert len(rows) == (2 if case == "batch" else 1)
    for index, row in enumerate(rows):
        assert set(row) == {output["name"] for output in definition["outputs"]}
        if "rendered" in row:
            import cv2
            import numpy as np

            assert set(row["rendered"]) == {"type", "value", "video_metadata"}
            data = base64.b64decode(row["rendered"]["value"], validate=True)
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            original = cv2.imread(
                str(ASSETS / ("crowd.jpg" if case == "pose" else "dogs.jpg"))
            )
            assert image.shape == original.shape
            assert not np.array_equal(image, original)
            if case == "grayscale":
                assert np.array_equal(image[:, :, 0], image[:, :, 1])
        if case == "focus":
            assert row["focus"] > 0
        if case == "contours":
            assert row["count"] > 0
        if case == "pose":
            poses = row["pose"]["predictions"]
            assert poses and poses[0]["keypoints"]
            assert {"class_id", "class", "confidence", "x", "y"} <= poses[0][
                "keypoints"
            ][0].keys()
        if "detections" in row:
            pred = row["detections"]
            assert set(pred) == {"image", "predictions"}
            assert pred["image"]["width"] > 0 and pred["image"]["height"] > 0
            ids = [item["class_id"] for item in pred["predictions"]]
            for item in pred["predictions"]:
                assert {
                    "x",
                    "y",
                    "width",
                    "height",
                    "confidence",
                    "class",
                    "detection_id",
                    "parent_id",
                } <= item.keys()
                assert item["width"] > 0 and item["height"] > 0
                if case in ("segmentation", "masks"):
                    assert item["rle_mask"]["size"] == [427, 640]
                    assert item["rle_mask"]["counts"]
            if index == 1:
                assert ids and ids != [16, 16]
            else:
                assert ids == ([] if case == "empty" else [16, 16])
        if "breeds" in row:
            assert len(row["breeds"]) == 2
            assert [b["parent_id"] for b in row["breeds"]] == [
                item["detection_id"] for item in row["detections"]["predictions"]
            ]
        for breed in row.get("breeds", []) + ([row["breed"]] if "breed" in row else []):
            assert breed["top"] == breed["predictions"][0]["class"]
            assert breed["confidence"] == breed["predictions"][0]["confidence"]
            assert {
                "image",
                "prediction_type",
                "inference_id",
                "parent_id",
                "root_parent_id",
            } <= breed.keys()
    return rows
