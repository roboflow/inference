from base64 import b64decode
from copy import deepcopy
from io import BytesIO

import numpy as np
import pytest
from aioresponses import aioresponses
from PIL import Image
from requests_mock.mocker import Mocker

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.entities import ResizeScale
from inference_sdk.http.utils.post_processing import (
    adjust_prediction_to_client_scaling_factor,
)
from inference_sdk.http.utils.pre_processing import (
    resize_opencv_image,
    resize_pillow_image,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_infer_restores_each_image_size_after_rounding(
    requests_mock: Mocker, use_async: bool
) -> None:
    images = [np.zeros((h, 1280, 3), dtype=np.uint8) for h in (720, 722)]
    url = "http://resize.test"
    client = InferenceHTTPClient(api_url=url, api_key="test-key")
    client.configure(
        InferenceConfiguration(
            api_key_transport="header",
            client_downsizing_disabled=False,
            max_batch_size=2,
        )
    )
    registry = {
        "models": [
            {
                "model_id": "demo/1",
                "task_type": "object-detection",
                "input_width": 312,
                "input_height": 312,
                "batch_size": 2,
            }
        ]
    }
    responses = [
        {"image": {"width": 312, "height": 176}, "predictions": []} for _ in images
    ]

    if use_async:
        with aioresponses() as http:
            http.get(f"{url}/model/registry", payload=registry)
            http.post(f"{url}/infer/object_detection", payload=responses)
            results = await client.infer_async(images, model_id="demo/1")
            [post] = [
                call
                for (method, _), calls in http.requests.items()
                for call in calls
                if method == "POST"
            ]
            payload = post.kwargs["json"]
    else:
        requests_mock.get(f"{url}/model/registry", json=registry)
        requests_mock.post(f"{url}/infer/object_detection", json=responses)
        results = client.infer(images, model_id="demo/1")
        payload = requests_mock.last_request.json()

    assert len(payload["image"]) == 2
    for item in payload["image"]:
        with Image.open(BytesIO(b64decode(item["value"]))) as sent:
            assert sent.size == (312, 176)
    assert [row["image"] for row in results] == [
        {"width": 1280, "height": 720},
        {"width": 1280, "height": 722},
    ]


@pytest.mark.parametrize(
    "pillow, width, height, expected_box, expected_point",
    [
        (False, 1280, 720, (640, 361.025641, 320, 180.512821), (160, 90.256410)),
        (False, 720, 1280, (640, 361.025641, 320, 180.512821), (160, 90.256410)),
        (True, 1280, 720, (640, 360, 320, 180), (160, 90)),
        (
            True,
            720,
            1280,
            (638.181818, 361.025641, 319.090909, 180.512821),
            (159.545455, 90.256410),
        ),
    ],
)
@pytest.mark.parametrize("points_key", ["points", "keypoints"])
def test_downsizing_maps_boxes_and_points_using_the_resize_transform(
    pillow: bool,
    width: int,
    height: int,
    expected_box: tuple,
    expected_point: tuple,
    points_key: str,
) -> None:
    if pillow:
        resized, scale = resize_pillow_image(
            Image.new("RGB", (width, height)), 312, 312
        )
        w, h = resized.size
    else:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        resized, scale = resize_opencv_image(frame, 312, 312)
        h, w = resized.shape[:2]

    assert isinstance(scale, ResizeScale)
    assert scale == pytest.approx(312 / 1280)
    row = {
        "x": 156,
        "y": 88,
        "width": 78,
        "height": 44,
        points_key: [{"x": 39, "y": 22}],
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction={"image": {"width": w, "height": h}, "predictions": [row]},
        scaling_factor=scale,
    )

    box = result["predictions"][0]
    assert [box["x"], box["y"], box["width"], box["height"]] == pytest.approx(
        expected_box
    )
    assert box[points_key][0] == pytest.approx(
        {"x": expected_point[0], "y": expected_point[1]}
    )
    assert result["image"] == {"width": width, "height": height}


@pytest.mark.parametrize("pillow, expected_y", [(False, 16.410256), (True, 16.363636)])
def test_downsizing_preserves_mask_grid_and_restores_source_mapping(
    pillow: bool, expected_y: float
) -> None:
    if pillow:
        _, scale = resize_pillow_image(Image.new("RGB", (1280, 720)), 312, 312)
    else:
        _, scale = resize_opencv_image(
            np.zeros((720, 1280, 3), dtype=np.uint8), 312, 312
        )
    grid = {"width": 78, "height": 44}
    predictions = [{"points": [{"x": 10, "y": 20}]}]
    response = {
        "image": grid.copy(),
        "original_image": {"width": 312, "height": 176},
        "mask_metadata": {"coordinate_system": "mask_grid", **grid},
        "predictions": deepcopy(predictions),
    }

    result = adjust_prediction_to_client_scaling_factor(
        prediction=response, scaling_factor=deepcopy(scale)
    )

    assert result["image"] == grid
    assert result["predictions"] == predictions
    assert result["original_image"] == {"width": 1280, "height": 720}
    assert result["mask_metadata"]["scale_x"] == pytest.approx(1280 / 78)
    assert result["mask_metadata"]["scale_y"] == pytest.approx(expected_y)


@pytest.mark.parametrize(
    "width, height, cx, cy", [(1280, 720, 156, 88), (720, 1280, 88, 156)]
)
def test_pillow_obb_center_maps_to_source_center(
    width: int, height: int, cx: int, cy: int
) -> None:
    _, scale = resize_pillow_image(Image.new("RGB", (width, height)), 312, 312)
    result = adjust_prediction_to_client_scaling_factor(
        prediction={
            "task_type": "oriented-object-detection",
            "predictions": [{"obb": [cx, cy, 78, 39, 0.7]}],
        },
        scaling_factor=scale,
    )
    assert result["predictions"][0]["obb"] == pytest.approx(
        [width / 2, height / 2, 320, 160, 0.7]
    )
