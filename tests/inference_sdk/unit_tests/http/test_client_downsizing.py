from copy import deepcopy

import numpy as np
import pytest
from aioresponses import aioresponses
from PIL import Image
from requests_mock.mocker import Mocker

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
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
    # Both heights become 176 at the same nominal scale of 312 / 1280.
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
    else:
        requests_mock.get(f"{url}/model/registry", json=registry)
        requests_mock.post(f"{url}/infer/object_detection", json=responses)
        results = client.infer(images, model_id="demo/1")

    assert [row["image"] for row in results] == [
        {"width": 1280, "height": 720},
        {"width": 1280, "height": 722},
    ]


@pytest.mark.parametrize("pillow", [False, True])
@pytest.mark.parametrize("width, height", [(1280, 720), (720, 1280)])
@pytest.mark.parametrize("points_key", ["points", "keypoints"])
def test_downsizing_maps_boxes_and_points_using_the_resize_transform(
    pillow: bool, width: int, height: int, points_key: str
) -> None:
    if pillow:
        resized, scale = resize_pillow_image(
            Image.new("RGB", (width, height)), 312, 312
        )
        w, h = resized.size
        # Pillow samples the whole source into an explicit, rounded output size.
        sx, sy = w / width, h / height
    else:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        resized, scale = resize_opencv_image(frame, 312, 312)
        h, w = resized.shape[:2]
        # OpenCV uses the supplied fx and fy, not the rounded output extents.
        sx = sy = 312 / 1280

    assert scale == pytest.approx(312 / 1280)
    row = {
        "x": 100,
        "y": 80,
        "width": 40,
        "height": 30,
        points_key: [{"x": 95, "y": 75}],
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction={"image": {"width": w, "height": h}, "predictions": [row]},
        scaling_factor=scale,
    )

    box = result["predictions"][0]
    assert [box["x"], box["y"], box["width"], box["height"]] == pytest.approx(
        [100 / sx, 80 / sy, 40 / sx, 30 / sy]
    )
    assert box[points_key][0] == pytest.approx({"x": 95 / sx, "y": 75 / sy})
    assert result["image"] == {"width": width, "height": height}


def test_downsizing_preserves_mask_grid_and_restores_source_mapping() -> None:
    _, scale = resize_pillow_image(Image.new("RGB", (1280, 720)), 312, 312)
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
    assert result["mask_metadata"]["scale_y"] == pytest.approx(720 / 44)
