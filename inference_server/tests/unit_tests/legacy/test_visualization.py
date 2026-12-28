import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_models.models.base.object_detection import (
    ObjectDetectionModelWithOrientedBoxes,
    OrientedDetections,
)
from inference_server.legacy.bridge import Route
from inference_server.legacy.common import ImagePayload
from inference_server.legacy.entities import (
    ClassificationInferenceRequest,
    ClassificationInferenceResponse,
    InferenceResponseImage,
    InstanceSegmentationInferenceRequest,
    InstanceSegmentationInferenceResponse,
    KeypointsDetectionInferenceRequest,
    KeypointsDetectionInferenceResponse,
    MultiLabelClassificationInferenceResponse,
    ObjectDetectionInferenceRequest,
    ObjectDetectionInferenceResponse,
    OrientedObjectDetectionInferenceRequest,
    OrientedObjectDetectionInferenceResponse,
)
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.legacy.visualization import render_visualization
from tests.unit_tests.legacy.conftest import FakeGateway

JPEG_MAGIC = b"\xff\xd8"
BLANK = (10, 20, 30)
DEFAULT_CAT_COLOR = (0x48, 0x92, 0xEA)
DEFAULT_DOG_COLOR = (0x00, 0xEE, 0xC3)


def _jpeg(width=32, height=32):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _payload(width=32, height=32):
    return ImagePayload(_jpeg(width, height), width, height)


def _decode(data, size=(32, 32)):
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG"
    assert image.size == size
    return np.asarray(image.convert("RGB")).astype(int)


def _window(pixels, x, y, radius=1):
    return pixels[
        max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1
    ].reshape(-1, 3)


def _assert_drawn(pixels, x, y, color=None, blank=BLANK, tolerance=80):
    window = _window(pixels, x, y)
    if color is None:
        assert np.abs(window - np.array(blank)).max() > 60, (x, y)
        return
    distance = np.abs(window - np.array(color)).max(axis=1).min()
    assert distance <= tolerance, (x, y, window.tolist())


def _white_pixels(pixels, x0, x1, y0, y1):
    region = pixels[y0:y1, x0:x1]
    return int((region.min(axis=2) > 200).sum())


def _off_fill_pixels(pixels, x0, x1, y0, y1, fill):
    region = pixels[y0:y1, x0:x1]
    return int((np.abs(region - np.array(fill)).max(axis=2) > 60).sum())


def _assert_untouched(pixels, x, y, blank=BLANK, tolerance=50):
    window = _window(pixels, x, y)
    assert np.abs(window - np.array(blank)).max() <= tolerance, (x, y)


def _image_field():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _route(task_type, class_names=None, class_colors=None):
    return Route(
        model_id="ds/1",
        registry_id="ds/1",
        task_type=task_type,
        action="infer",
        class_names=class_names if class_names is not None else ["cat", "dog"],
        class_colors=class_colors,
    )


def _od_response():
    return ObjectDetectionInferenceResponse(
        image=InferenceResponseImage(width=32, height=32),
        predictions=[
            {
                "x": 16.0,
                "y": 16.0,
                "width": 10.0,
                "height": 12.0,
                "confidence": 0.9,
                "class": "cat",
                "class_id": 0,
            }
        ],
    )


def _od_request(**kwargs):
    return ObjectDetectionInferenceRequest(
        model_id="ds/1", image=_image_field(), **kwargs
    )


def _classification_request(**kwargs):
    return ClassificationInferenceRequest(
        model_id="ds/1", image=_image_field(), visualize_predictions=True, **kwargs
    )


def test_render_visualization_object_detection_draws_box_outline():
    rendered = render_visualization(
        _route("object-detection"),
        _od_request(visualize_predictions=True, visualization_stroke_width=2),
        _od_response(),
        _payload(),
    )
    assert isinstance(rendered, bytes)
    assert rendered.startswith(JPEG_MAGIC)
    pixels = _decode(rendered)
    _assert_drawn(pixels, 11, 16, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 21, 16, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 16, 10, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 16, 22, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 16, 16)
    _assert_untouched(pixels, 3, 3)
    _assert_untouched(pixels, 28, 28)


def test_render_visualization_without_predictions_keeps_image_unchanged():
    response = ObjectDetectionInferenceResponse(
        image=InferenceResponseImage(width=32, height=32), predictions=[]
    )
    rendered = render_visualization(
        _route("object-detection"),
        _od_request(visualize_predictions=True),
        response,
        _payload(),
    )
    pixels = _decode(rendered)
    assert np.abs(pixels - np.array(BLANK)).max() <= 50


@pytest.mark.parametrize("labels", [True, False])
def test_render_visualization_object_detection_labels_toggle(labels):
    rendered = render_visualization(
        _route("object-detection"),
        _od_request(visualize_predictions=True, visualization_labels=labels),
        _od_response(),
        _payload(),
    )
    pixels = _decode(rendered)
    _assert_untouched(pixels, 3, 3)
    if labels:
        _assert_drawn(pixels, 11, 16)
        _assert_drawn(pixels, 16, 16, DEFAULT_CAT_COLOR)
        _assert_drawn(pixels, 26, 14)
    else:
        _assert_drawn(pixels, 11, 16, DEFAULT_CAT_COLOR)
        _assert_untouched(pixels, 16, 16)
        _assert_untouched(pixels, 26, 14)


def test_render_visualization_label_background_has_the_color_of_its_box():
    route = _route("object-detection", class_colors={"cat": "#FF0000"})
    rendered = render_visualization(
        route,
        _od_request(visualize_predictions=True, visualization_labels=True),
        _od_response(),
        _payload(),
    )

    pixels = _decode(rendered)

    _assert_drawn(pixels, 11, 16, (255, 0, 0))
    _assert_drawn(pixels, 16, 16, (255, 0, 0))


def test_render_visualization_accepts_ndarray_payload():
    array = np.full((32, 32, 3), 40, dtype=np.uint8)
    rendered = render_visualization(
        _route("object-detection"),
        _od_request(visualize_predictions=True),
        _od_response(),
        ImagePayload(array, 32, 32),
    )
    pixels = _decode(rendered)
    _assert_drawn(pixels, 11, 16, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 21, 16, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 16, 16, blank=(40, 40, 40))
    _assert_untouched(pixels, 3, 3, blank=(40, 40, 40))
    _assert_untouched(pixels, 28, 28, blank=(40, 40, 40))


def test_render_visualization_instance_segmentation_draws_points():
    response = InstanceSegmentationInferenceResponse(
        image=InferenceResponseImage(width=32, height=32),
        predictions=[
            {
                "x": 16.0,
                "y": 16.0,
                "width": 10.0,
                "height": 12.0,
                "confidence": 0.9,
                "class": "cat",
                "class_id": 0,
                "points": [
                    {"x": 13.0, "y": 13.0},
                    {"x": 19.0, "y": 13.0},
                    {"x": 16.0, "y": 20.0},
                ],
            }
        ],
    )
    request = InstanceSegmentationInferenceRequest(
        model_id="ds/1",
        image=_image_field(),
        visualize_predictions=True,
        visualization_labels=False,
    )
    rendered = render_visualization(
        _route("instance-segmentation"), request, response, _payload()
    )
    pixels = _decode(rendered)
    _assert_drawn(pixels, 11, 16, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 16, 13, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 14, 16, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 16, 15)
    _assert_untouched(pixels, 3, 3)


def test_render_visualization_keypoints_draws_circles():
    response = KeypointsDetectionInferenceResponse(
        image=InferenceResponseImage(width=32, height=32),
        predictions=[
            {
                "x": 16.0,
                "y": 16.0,
                "width": 10.0,
                "height": 12.0,
                "confidence": 0.9,
                "class": "cat",
                "class_id": 0,
                "keypoints": [
                    {
                        "x": 14.0,
                        "y": 14.0,
                        "confidence": 0.8,
                        "class_id": 0,
                        "class": "nose",
                    }
                ],
            }
        ],
    )
    request = KeypointsDetectionInferenceRequest(
        model_id="ds/1",
        image=_image_field(),
        visualize_predictions=True,
        visualization_stroke_width=2,
    )
    rendered = render_visualization(
        _route("keypoint-detection"), request, response, _payload()
    )
    pixels = _decode(rendered)
    _assert_drawn(pixels, 14, 14, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 11, 16, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 17, 18)
    _assert_untouched(pixels, 3, 3)


def test_render_visualization_classification_draws_border_and_label():
    response = ClassificationInferenceResponse(
        image=InferenceResponseImage(width=96, height=96),
        predictions=[{"class": "cat", "class_id": 0, "confidence": 0.9}],
        top="cat",
        confidence=0.9,
    )
    rendered = render_visualization(
        _route("classification"),
        _classification_request(),
        response,
        _payload(96, 96),
    )
    pixels = _decode(rendered, size=(96, 96))
    _assert_drawn(pixels, 0, 70, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 40, 0, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 3, 5, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 40, 70)
    _assert_untouched(pixels, 80, 80)


def test_render_visualization_multi_label_classification_stacks_labels():
    response = MultiLabelClassificationInferenceResponse(
        image=InferenceResponseImage(width=96, height=96),
        predictions={
            "cat": {"confidence": 0.9, "class_id": 0},
            "dog": {"confidence": 0.7, "class_id": 1},
        },
        predicted_classes=["cat"],
    )
    rendered = render_visualization(
        _route("multi-label-classification"),
        _classification_request(),
        response,
        _payload(96, 96),
    )
    pixels = _decode(rendered, size=(96, 96))
    _assert_drawn(pixels, 3, 5, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 3, 40, DEFAULT_DOG_COLOR)
    _assert_drawn(pixels, 0, 80, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 40, 80)


@pytest.mark.parametrize("labels", [True, False])
def test_render_visualization_object_detection_label_text_is_drawn(labels):
    response = ObjectDetectionInferenceResponse(
        image=InferenceResponseImage(width=128, height=128),
        predictions=[
            {
                "x": 64.0,
                "y": 64.0,
                "width": 40.0,
                "height": 40.0,
                "confidence": 0.9,
                "class": "cat",
                "class_id": 0,
            }
        ],
    )
    rendered = render_visualization(
        _route("object-detection"),
        _od_request(visualize_predictions=True, visualization_labels=labels),
        response,
        _payload(128, 128),
    )
    pixels = _decode(rendered, size=(128, 128))
    white = _white_pixels(pixels, 54, 110, 54, 68)
    if labels:
        assert white >= 15, white
    else:
        assert white == 0, white


def test_render_visualization_classification_label_text_is_drawn():
    response = ClassificationInferenceResponse(
        image=InferenceResponseImage(width=128, height=128),
        predictions=[{"class": "cat", "class_id": 0, "confidence": 0.9}],
        top="cat",
        confidence=0.9,
    )
    rendered = render_visualization(
        _route("classification"),
        _classification_request(),
        response,
        _payload(128, 128),
    )
    pixels = _decode(rendered, size=(128, 128))
    assert _off_fill_pixels(pixels, 10, 60, 10, 22, DEFAULT_CAT_COLOR) >= 15


def test_render_visualization_multi_label_classification_text_is_drawn_per_row():
    response = MultiLabelClassificationInferenceResponse(
        image=InferenceResponseImage(width=128, height=128),
        predictions={
            "cat": {"confidence": 0.9, "class_id": 0},
            "dog": {"confidence": 0.7, "class_id": 1},
        },
        predicted_classes=["cat"],
    )
    rendered = render_visualization(
        _route("multi-label-classification"),
        _classification_request(),
        response,
        _payload(128, 128),
    )
    pixels = _decode(rendered, size=(128, 128))
    assert _off_fill_pixels(pixels, 10, 60, 10, 22, DEFAULT_CAT_COLOR) >= 15
    assert _off_fill_pixels(pixels, 10, 60, 41, 52, DEFAULT_DOG_COLOR) >= 8


def test_render_visualization_uses_route_class_colors():
    route = _route("object-detection", class_colors={"cat": "#FF0000"})
    rendered = render_visualization(
        route,
        _od_request(visualize_predictions=True, visualization_stroke_width=3),
        _od_response(),
        _payload(),
    )
    pixels = _decode(rendered)
    _assert_drawn(pixels, 11, 16, (255, 0, 0))
    _assert_drawn(pixels, 21, 16, (255, 0, 0))
    _assert_untouched(pixels, 16, 16)


def test_render_visualization_semantic_segmentation_is_501():
    with pytest.raises(LegacyHTTPError) as error:
        render_visualization(
            _route("semantic-segmentation"),
            _od_request(),
            _od_response(),
            _payload(),
        )
    assert error.value.status_code == 501
    assert "semantic-segmentation" in error.value.message


OUTLINE_COLOR = (0xA3, 0x51, 0xFB)
HEADING_COLOR = (0xFF, 0xB6, 0x33)
OBB = [32.0, 32.0, 30.0, 12.0, 0.6]


def _oriented_response(heading):
    response = OrientedObjectDetectionInferenceResponse(
        image=InferenceResponseImage(width=64, height=64),
        predictions=[
            {
                "obb": OBB,
                "confidence": 0.9,
                "class": "forklift",
                "class_id": 0,
                "heading": heading,
                "detection_id": "d-1",
            }
        ],
        class_heading={"forklift": heading},
    )

    return response


def _render_oriented(heading):
    rendered = render_visualization(
        _route("oriented-object-detection", class_names=["forklift"]),
        OrientedObjectDetectionInferenceRequest(
            model_id="ds/1", image=_image_field(), visualize_predictions=True
        ),
        _oriented_response(heading),
        _payload(64, 64),
    )
    pixels = _decode(rendered, size=(64, 64))

    return pixels


def test_render_visualization_oriented_boxes_draws_the_rotated_outline():
    pixels = _render_oriented(heading=False)

    _assert_drawn(pixels, 44, 40, OUTLINE_COLOR)
    _assert_drawn(pixels, 20, 24, OUTLINE_COLOR)
    _assert_drawn(pixels, 35, 27, OUTLINE_COLOR)
    _assert_drawn(pixels, 29, 37, OUTLINE_COLOR)
    _assert_untouched(pixels, 44, 24)
    _assert_untouched(pixels, 20, 40)
    _assert_untouched(pixels, 47, 26)
    _assert_untouched(pixels, 17, 38)
    _assert_untouched(pixels, 32, 32)
    _assert_untouched(pixels, 3, 3)


def test_render_visualization_oriented_boxes_draws_the_heading_when_set():
    pixels = _render_oriented(heading=True)

    _assert_drawn(pixels, 38, 36, HEADING_COLOR)
    _assert_untouched(pixels, 26, 28)
    _assert_drawn(pixels, 20, 24, OUTLINE_COLOR)


def test_render_visualization_oriented_boxes_without_heading_draws_no_front():
    pixels = _render_oriented(heading=False)

    _assert_untouched(pixels, 38, 36)


def _oriented_gateway():
    prediction = OrientedDetections(
        obb=np.array([OBB], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
        confidence=np.array([0.9], dtype=np.float32),
        heading=np.array([False]),
        image_metadata={"native_obb": True, "class_heading": {"forklift": False}},
    )
    gateway = FakeGateway(
        predictions={("obb/viz", "infer"): prediction},
        model_info={
            "obb/viz": {
                "class_names": ["forklift"],
                "model_class_name": "RFDetrForOrientedObjectDetectionONNX",
                "model_mro_names": [
                    "RFDetrForOrientedObjectDetectionONNX",
                    *(
                        cls.__name__
                        for cls in ObjectDetectionModelWithOrientedBoxes.__mro__
                    ),
                ],
                "actions": {"infer": {}},
            }
        },
    )

    return gateway


def _assert_oriented_outline(pixels):
    _assert_drawn(pixels, 44, 40, OUTLINE_COLOR)
    _assert_drawn(pixels, 20, 24, OUTLINE_COLOR)
    _assert_untouched(pixels, 44, 24)
    _assert_untouched(pixels, 32, 32)


def test_catch_all_oriented_format_image_returns_the_drawn_jpeg(
    legacy_client, fake_stat
):
    fake_stat["obb/viz"] = ("oriented-object-detection", "infer")
    response = legacy_client(_oriented_gateway()).post(
        "/obb/viz?api_key=k&format=image",
        content=base64.b64encode(_jpeg(64, 64)),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/jpeg"
    _assert_oriented_outline(_decode(response.content, size=(64, 64)))


def test_catch_all_oriented_format_image_and_json_returns_base64_visualization(
    legacy_client, fake_stat
):
    fake_stat["obb/viz"] = ("oriented-object-detection", "infer")
    response = legacy_client(_oriented_gateway()).post(
        "/obb/viz?api_key=k&format=image_and_json",
        content=base64.b64encode(_jpeg(64, 64)),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predictions"][0]["obb"] == pytest.approx(OBB, abs=1e-3)
    _assert_oriented_outline(
        _decode(base64.b64decode(body["visualization"]), size=(64, 64))
    )


def _detection_gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[2, 2, 20, 24]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    return FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )


def test_catch_all_format_image_returns_jpeg(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    response = legacy_client(_detection_gateway()).post(
        "/ds/1?api_key=k&format=image&labels=true",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content.startswith(JPEG_MAGIC)
    pixels = _decode(response.content)
    _assert_drawn(pixels, 2, 13)
    _assert_drawn(pixels, 10, 10)
    _assert_untouched(pixels, 0, 0)


def test_catch_all_format_image_and_json_returns_base64_visualization(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    response = legacy_client(_detection_gateway()).post(
        "/ds/1?api_key=k&format=image_and_json",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predictions"][0]["class"] == "cat"
    visualization = base64.b64decode(body["visualization"])
    assert visualization.startswith(JPEG_MAGIC)
    pixels = _decode(visualization)
    _assert_drawn(pixels, 2, 13, DEFAULT_CAT_COLOR)
    _assert_drawn(pixels, 20, 13, DEFAULT_CAT_COLOR)
    _assert_untouched(pixels, 11, 13)
    _assert_untouched(pixels, 28, 28)


def test_catch_all_format_json_has_no_visualization(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    response = legacy_client(_detection_gateway()).post(
        "/ds/1?api_key=k",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 200
    assert "visualization" not in response.json()


@pytest.mark.parametrize("image_format", ["image", "image_and_json"])
def test_catch_all_semantic_segmentation_visualization_is_501(
    legacy_client, fake_stat, image_format
):
    fake_stat["ds/1"] = ("semantic-segmentation", "infer")
    segmentation = SimpleNamespace(
        segmentation_map=np.zeros((32, 32), dtype=np.uint8),
        confidence=np.zeros((32, 32), dtype=float),
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): segmentation},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )
    response = legacy_client(gateway).post(
        f"/ds/1?api_key=k&format={image_format}",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 501
    assert "semantic-segmentation" in response.json()["message"]


def test_typed_object_detection_visualize_predictions(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    response = legacy_client(_detection_gateway()).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image_field(),
            "visualize_predictions": True,
            "visualization_labels": True,
        },
    )
    assert response.status_code == 200
    visualization = base64.b64decode(response.json()["visualization"])
    assert visualization.startswith(JPEG_MAGIC)
    pixels = _decode(visualization)
    _assert_drawn(pixels, 2, 13)
    _assert_drawn(pixels, 10, 10)
    _assert_untouched(pixels, 0, 0)
