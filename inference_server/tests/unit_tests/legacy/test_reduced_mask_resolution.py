import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mask_utils

from inference_models.models.base.types import InstancesRLEMasks
from inference_server.legacy import active_learning_registration as registration_module
from inference_server.legacy import visualization as visualization_module
from inference_server.legacy.common import ImagePayload
from inference_server.legacy.entities import (
    InstanceSegmentationPrediction,
    InstanceSegmentationRLEPrediction,
    Point,
)
from inference_server.legacy.visualization import (
    draw_detection_predictions,
    payload_to_rgb,
)
from tests.unit_tests.legacy import (
    test_active_learning_registration as registration_tests,
)
from tests.unit_tests.legacy.conftest import FakeGateway

FORM_CONTENT_TYPE = {"Content-Type": "application/x-www-form-urlencoded"}
IMAGE_WIDTH, IMAGE_HEIGHT = 10, 6
GRID_HEIGHT, GRID_WIDTH = 3, 4
GRID_BLOCK_CORNERS = {(1.0, 0.0), (1.0, 1.0), (2.0, 1.0), (2.0, 0.0)}
VOLATILE_KEYS = ("time", "inference_id")


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT)).save(buf, format="JPEG")
    return buf.getvalue()


def _grid_mask():
    mask = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=np.uint8)
    mask[0:2, 1:3] = 1
    return mask


def _grid_counts():
    encoded = mask_utils.encode(np.asfortranarray(_grid_mask()))
    return encoded["counts"]


def _grid_prediction():
    return SimpleNamespace(
        xyxy=np.array([[1.0, 0.0, 3.0, 2.0]]),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=InstancesRLEMasks(
            image_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
            masks=[_grid_counts()],
            mask_size=(GRID_HEIGHT, GRID_WIDTH),
        ),
        mask_size=(GRID_HEIGHT, GRID_WIDTH),
    )


def _dense_grid_prediction():
    return SimpleNamespace(
        xyxy=np.array([[1.0, 0.0, 3.0, 2.0]]),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=_grid_mask()[None].astype(bool),
        mask_size=(GRID_HEIGHT, GRID_WIDTH),
    )


def _full_size_prediction():
    mask = np.zeros((1, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool)
    mask[0, 1:5, 2:7] = True
    return SimpleNamespace(
        xyxy=np.array([[2.0, 1.0, 7.0, 5.0]]),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=mask,
        mask_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    )


def _gateway(prediction):
    return FakeGateway(
        predictions={("ds/1", "infer"): prediction},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _post_json(legacy_client, fake_stat, prediction, **fields):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway(prediction)
    body = {"model_id": "ds/1", "api_key": "k", "image": _image(), **fields}
    response = legacy_client(gateway).post("/infer/instance_segmentation", json=body)
    return response, gateway


def _post_catch_all(legacy_client, fake_stat, prediction, query):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway(prediction)
    response = legacy_client(gateway).post(
        f"/ds/1?api_key=k{query}",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )
    return response, gateway


def _infer_params(gateway):
    return [call[3] for call in gateway.calls if call[0] == "infer"]


def _stable(body):
    stable = {key: value for key, value in body.items() if key not in VOLATILE_KEYS}
    stable["predictions"] = [
        {key: value for key, value in p.items() if key != "detection_id"}
        for p in body["predictions"]
    ]
    return stable


def _assert_grid_response(body):
    assert body["image"] == {"width": 4, "height": 3}
    assert body["original_image"] == {"width": 10, "height": 6}
    assert body["mask_metadata"] == {
        "coordinate_system": "mask_grid",
        "width": 4,
        "height": 3,
        "scale_x": 2.5,
        "scale_y": 2.0,
    }
    prediction = body["predictions"][0]
    assert (
        prediction["x"],
        prediction["y"],
        prediction["width"],
        prediction["height"],
    ) == (2.0, 1.0, 2.0, 2.0)


def test_typed_route_reports_polygons_on_the_mask_grid(legacy_client, fake_stat):
    response, gateway = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        allow_reduced_mask_resolution=True,
        mask_decode_mode="fast",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    points = {(p["x"], p["y"]) for p in body["predictions"][0]["points"]}
    assert points == GRID_BLOCK_CORNERS
    assert _infer_params(gateway)[0]["masks_resolution_factor"] == 0.0


def test_typed_route_reports_dense_polygons_on_the_mask_grid(legacy_client, fake_stat):
    response, _ = _post_json(
        legacy_client,
        fake_stat,
        _dense_grid_prediction(),
        allow_reduced_mask_resolution=True,
        mask_decode_mode="fast",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    points = {(p["x"], p["y"]) for p in body["predictions"][0]["points"]}
    assert points == GRID_BLOCK_CORNERS


def test_typed_route_reports_rle_on_the_mask_grid(legacy_client, fake_stat):
    response, _ = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        allow_reduced_mask_resolution=True,
        mask_decode_mode="fast",
        response_mask_format="rle",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    assert body["predictions"][0]["rle"] == {
        "size": [3, 4],
        "counts": _grid_counts().decode("ascii"),
    }


def test_catch_all_reports_the_mask_grid(legacy_client, fake_stat):
    response, gateway = _post_catch_all(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        "&allow_reduced_mask_resolution=true&mask_decode_mode=fast",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    points = {(p["x"], p["y"]) for p in body["predictions"][0]["points"]}
    assert points == GRID_BLOCK_CORNERS
    assert _infer_params(gateway)[0]["masks_resolution_factor"] == 0.0


def test_batch_reports_the_mask_grid_per_image(legacy_client, fake_stat):
    response, gateway = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        image=[_image(), _image()],
        allow_reduced_mask_resolution=True,
        mask_decode_mode="fast",
    )

    assert response.status_code == 200, response.text
    bodies = response.json()
    assert len(bodies) == 2
    for body in bodies:
        _assert_grid_response(body)
    assert [p["masks_resolution_factor"] for p in _infer_params(gateway)] == [
        0.0,
        0.0,
    ]


def test_accurate_mode_reports_unit_scale(legacy_client, fake_stat):
    response, gateway = _post_json(
        legacy_client,
        fake_stat,
        _full_size_prediction(),
        allow_reduced_mask_resolution=True,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image"] == {"width": 10, "height": 6}
    assert body["original_image"] == {"width": 10, "height": 6}
    assert body["mask_metadata"] == {
        "coordinate_system": "mask_grid",
        "width": 10,
        "height": 6,
        "scale_x": 1.0,
        "scale_y": 1.0,
    }
    assert _infer_params(gateway)[0]["masks_resolution_factor"] == 1.0


@pytest.mark.parametrize(
    "fields, factor",
    [
        ({}, 1.0),
        ({"mask_decode_mode": None}, 1.0),
        ({"mask_decode_mode": "accurate", "tradeoff_factor": 0.3}, 1.0),
        ({"mask_decode_mode": "fast", "tradeoff_factor": 0.3}, 0.0),
        ({"mask_decode_mode": "tradeoff", "tradeoff_factor": 0.25}, 0.25),
        ({"mask_decode_mode": "tradeoff", "tradeoff_factor": None}, 0.0),
        ({"mask_decode_mode": "tradeoff"}, 0.0),
        ({"mask_decode_mode": "tradeoff", "tradeoff_factor": 1}, 1.0),
    ],
)
def test_mask_decode_mode_selects_the_resolution_factor(
    legacy_client, fake_stat, fields, factor
):
    response, gateway = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        allow_reduced_mask_resolution=True,
        **fields,
    )

    assert response.status_code == 200, response.text
    assert _infer_params(gateway)[0]["masks_resolution_factor"] == factor


@pytest.mark.parametrize(
    "query, factor",
    [
        ("", 1.0),
        ("&mask_decode_mode=accurate", 1.0),
        ("&mask_decode_mode=fast", 0.0),
        ("&mask_decode_mode=tradeoff&tradeoff_factor=0.75", 0.75),
        ("&mask_decode_mode=tradeoff", 0.0),
    ],
)
def test_catch_all_mask_decode_mode_selects_the_resolution_factor(
    legacy_client, fake_stat, query, factor
):
    response, gateway = _post_catch_all(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        f"&allow_reduced_mask_resolution=true{query}",
    )

    assert response.status_code == 200, response.text
    assert _infer_params(gateway)[0]["masks_resolution_factor"] == factor


@pytest.mark.parametrize(
    "fields",
    [
        {"allow_reduced_mask_resolution": False},
        {"allow_reduced_mask_resolution": False, "mask_decode_mode": "fast"},
        {
            "allow_reduced_mask_resolution": False,
            "mask_decode_mode": "tradeoff",
            "tradeoff_factor": 0.5,
        },
    ],
)
def test_flag_off_leaves_request_and_response_unchanged(
    legacy_client, fake_stat, fields
):
    baseline, baseline_gateway = _post_json(
        legacy_client, fake_stat, _full_size_prediction()
    )
    response, gateway = _post_json(
        legacy_client, fake_stat, _full_size_prediction(), **fields
    )

    assert response.status_code == 200, response.text
    assert _infer_params(gateway) == _infer_params(baseline_gateway)
    assert "masks_resolution_factor" not in _infer_params(gateway)[0]
    body = response.json()
    assert _stable(body) == _stable(baseline.json())
    assert "original_image" not in body
    assert "mask_metadata" not in body
    assert body["image"] == {"width": 10, "height": 6}


def test_catch_all_flag_off_leaves_request_and_response_unchanged(
    legacy_client, fake_stat
):
    baseline, baseline_gateway = _post_catch_all(
        legacy_client, fake_stat, _full_size_prediction(), "&mask_decode_mode=fast"
    )
    response, gateway = _post_catch_all(
        legacy_client,
        fake_stat,
        _full_size_prediction(),
        "&allow_reduced_mask_resolution=false&mask_decode_mode=fast",
    )

    assert response.status_code == 200, response.text
    assert _infer_params(gateway) == _infer_params(baseline_gateway)
    assert "masks_resolution_factor" not in _infer_params(gateway)[0]
    body = response.json()
    assert _stable(body) == _stable(baseline.json())
    assert "original_image" not in body
    assert "mask_metadata" not in body


def test_typed_route_rejects_a_non_boolean_flag(legacy_client, fake_stat):
    response, gateway = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        allow_reduced_mask_resolution="xx",
    )

    assert response.status_code == 422, response.text
    assert _infer_params(gateway) == []


def test_catch_all_rejects_a_non_boolean_flag(legacy_client, fake_stat):
    response, gateway = _post_catch_all(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        "&allow_reduced_mask_resolution=xx",
    )

    assert response.status_code == 422, response.text
    assert _infer_params(gateway) == []


active_learning = registration_tests.active_learning

PROJECTED_CORNERS = [
    {"x": 2.5, "y": 0.0},
    {"x": 2.5, "y": 2.0},
    {"x": 5.0, "y": 2.0},
    {"x": 5.0, "y": 0.0},
]


def _projected_box(prediction):
    return (
        prediction["x"],
        prediction["y"],
        prediction["width"],
        prediction["height"],
    )


@pytest.mark.parametrize("entry_point", ["typed", "catch_all"])
@pytest.mark.parametrize("mask_format", ["polygon", "rle"])
def test_registration_gets_image_space_predictions(
    legacy_client, fake_stat, active_learning, entry_point, mask_format
):
    if entry_point == "typed":
        response, _ = _post_json(
            legacy_client,
            fake_stat,
            _grid_prediction(),
            allow_reduced_mask_resolution=True,
            mask_decode_mode="fast",
            response_mask_format=mask_format,
        )
    else:
        response, _ = _post_catch_all(
            legacy_client,
            fake_stat,
            _grid_prediction(),
            "&allow_reduced_mask_resolution=true&mask_decode_mode=fast"
            f"&response_mask_format={mask_format}",
        )
    registration_tests._settle()

    assert response.status_code == 200, response.text
    _assert_grid_response(response.json())
    registered = active_learning.calls[0].predictions[0]
    assert registered["image"] == {"width": 10, "height": 6}
    assert "original_image" not in registered
    assert "mask_metadata" not in registered
    prediction = registered["predictions"][0]
    assert _projected_box(prediction) == (5.0, 2.0, 5.0, 4.0)
    assert "rle" not in prediction
    assert prediction["points"] == PROJECTED_CORNERS
    assert prediction["mask_format"] == mask_format


def _expected_drawing(prediction_class, **mask):
    projected = prediction_class(
        x=5.0,
        y=2.0,
        width=5.0,
        height=4.0,
        confidence=0.9,
        class_id=0,
        **{"class": "cat"},
        **mask,
    )
    payload = ImagePayload(data=_jpeg(), width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
    drawing = draw_detection_predictions(
        image=payload_to_rgb(payload),
        predictions=[projected],
        colors={"cat": "#4892EA"},
        thickness=1,
        labels=False,
    )
    return drawing


def _expected_drawing_for(mask_format):
    if mask_format == "rle":
        rle = {"size": [3, 4], "counts": _grid_counts().decode("ascii")}
        return _expected_drawing(InstanceSegmentationRLEPrediction, rle=rle)
    points = [Point(**point) for point in PROJECTED_CORNERS]
    return _expected_drawing(InstanceSegmentationPrediction, points=points)


@pytest.mark.parametrize("mask_format", ["polygon", "rle"])
def test_typed_route_draws_image_space_predictions(
    legacy_client, fake_stat, mask_format
):
    response, _ = _post_json(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        allow_reduced_mask_resolution=True,
        mask_decode_mode="fast",
        response_mask_format=mask_format,
        visualize_predictions=True,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    drawn = base64.b64decode(body["visualization"])
    assert drawn == _expected_drawing_for(mask_format)


@pytest.mark.parametrize("mask_format", ["polygon", "rle"])
def test_catch_all_image_format_draws_image_space_predictions(
    legacy_client, fake_stat, mask_format
):
    response, _ = _post_catch_all(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        "&allow_reduced_mask_resolution=true&mask_decode_mode=fast"
        f"&response_mask_format={mask_format}&format=image",
    )

    assert response.status_code == 200, response.text
    assert response.content == _expected_drawing_for(mask_format)


@pytest.mark.parametrize("mask_format", ["polygon", "rle"])
def test_catch_all_image_and_json_draws_image_space_predictions(
    legacy_client, fake_stat, mask_format
):
    response, _ = _post_catch_all(
        legacy_client,
        fake_stat,
        _grid_prediction(),
        "&allow_reduced_mask_resolution=true&mask_decode_mode=fast"
        f"&response_mask_format={mask_format}&format=image_and_json",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    _assert_grid_response(body)
    assert base64.b64decode(body["visualization"]) == _expected_drawing_for(mask_format)


def _refuse_projection(*args, **kwargs):
    raise AssertionError("projection must not run")


def test_flag_off_skips_the_projection(
    legacy_client, fake_stat, active_learning, monkeypatch
):
    monkeypatch.setattr(
        registration_module, "project_mask_grid_to_original", _refuse_projection
    )
    monkeypatch.setattr(
        visualization_module, "project_mask_grid_to_original", _refuse_projection
    )

    response, _ = _post_json(
        legacy_client,
        fake_stat,
        _full_size_prediction(),
        mask_decode_mode="fast",
        visualize_predictions=True,
    )
    registration_tests._settle()

    assert response.status_code == 200, response.text
    body = response.json()
    registered = active_learning.calls[0].predictions[0]
    assert registered["image"] == body["image"] == {"width": 10, "height": 6}
    assert registered["original_image"] is None
    assert registered["mask_metadata"] is None
    assert _projected_box(registered["predictions"][0]) == _projected_box(
        body["predictions"][0]
    )
    assert registered["predictions"][0]["points"] == body["predictions"][0]["points"]
