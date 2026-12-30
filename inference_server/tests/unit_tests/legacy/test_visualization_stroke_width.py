import base64
import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from tests.unit_tests.legacy.conftest import FakeGateway

FORM_CONTENT_TYPE = {"Content-Type": "application/x-www-form-urlencoded"}


def _jpeg(width=32, height=32):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _image_field():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _keypoint_gateway():
    keypoints = SimpleNamespace(
        xy=np.array([[[10.0, 12.0], [20.0, 22.0]]]),
        class_id=np.array([0]),
        confidence=np.array([[0.9, 0.8]]),
    )
    detections = SimpleNamespace(
        xyxy=np.array([[4, 4, 28, 28]], dtype=float),
        confidence=np.array([0.8]),
        class_id=np.array([0]),
    )
    return FakeGateway(
        predictions={("ds/1", "infer"): ([keypoints], [detections])},
        model_info={
            "ds/1": {
                "class_names": ["person"],
                "key_points_classes": [["nose", "eye"]],
                "actions": {"infer": {}},
            }
        },
    )


def _classification_gateway():
    return FakeGateway(
        predictions={
            ("ds/1", "infer"): SimpleNamespace(confidence=np.array([[0.1, 0.9]]))
        },
        model_info={"ds/1": {"class_names": ["cat", "dog"], "actions": {"infer": {}}}},
    )


@pytest.fixture
def circle_radii(monkeypatch):
    radii = []
    original = cv2.circle

    def _spy(image, center, radius, *args, **kwargs):
        radii.append(radius)
        return original(image, center, radius, *args, **kwargs)

    monkeypatch.setattr(cv2, "circle", _spy)
    return radii


@pytest.fixture
def border_widths(monkeypatch):
    widths = []
    original = ImageDraw.ImageDraw.rectangle

    def _spy(self, xy, fill=None, outline=None, width=1):
        widths.append(width)
        return original(self, xy, fill=fill, outline=outline, width=width)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", _spy)
    return widths


@pytest.mark.parametrize("stroke_width", [0, None])
def test_keypoint_dots_use_given_stroke_width(
    legacy_client, fake_stat, circle_radii, stroke_width
):
    fake_stat["ds/1"] = ("keypoint-detection", "infer")
    response = legacy_client(_keypoint_gateway()).post(
        "/infer/keypoints_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image_field(),
            "visualize_predictions": True,
            "visualization_stroke_width": stroke_width,
        },
    )
    assert response.status_code == 200, response.text
    assert circle_radii == [stroke_width, stroke_width]


def test_keypoint_dots_default_stroke_width_is_one(
    legacy_client, fake_stat, circle_radii
):
    fake_stat["ds/1"] = ("keypoint-detection", "infer")
    response = legacy_client(_keypoint_gateway()).post(
        "/infer/keypoints_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image_field(),
            "visualize_predictions": True,
        },
    )
    assert response.status_code == 200, response.text
    assert circle_radii == [1, 1]


def test_classification_border_uses_zero_stroke_width(
    legacy_client, fake_stat, border_widths
):
    fake_stat["ds/1"] = ("classification", "infer")
    response = legacy_client(_classification_gateway()).post(
        "/infer/classification",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image_field(),
            "visualize_predictions": True,
            "visualization_stroke_width": 0,
        },
    )
    assert response.status_code == 200, response.text
    assert border_widths == [0]


def test_classification_border_falls_back_to_one_for_null_stroke_width(
    legacy_client, fake_stat, border_widths
):
    fake_stat["ds/1"] = ("classification", "infer")
    response = legacy_client(_classification_gateway()).post(
        "/infer/classification",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image_field(),
            "visualize_predictions": True,
            "visualization_stroke_width": None,
        },
    )
    assert response.status_code == 200, response.text
    assert border_widths == [1]


@pytest.mark.parametrize("image_format", ["image", "image_and_json"])
def test_catch_all_keypoint_dots_use_zero_stroke(
    legacy_client, fake_stat, circle_radii, image_format
):
    fake_stat["ds/1"] = ("keypoint-detection", "infer")
    response = legacy_client(_keypoint_gateway()).post(
        f"/ds/1?api_key=k&format={image_format}&stroke=0",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )
    assert response.status_code == 200, response.text
    assert circle_radii == [0, 0]


@pytest.mark.parametrize("image_format", ["image", "image_and_json"])
def test_catch_all_classification_border_uses_zero_stroke(
    legacy_client, fake_stat, border_widths, image_format
):
    fake_stat["ds/1"] = ("classification", "infer")
    response = legacy_client(_classification_gateway()).post(
        f"/ds/1?api_key=k&format={image_format}&stroke=0",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )
    assert response.status_code == 200, response.text
    assert border_widths == [0]
