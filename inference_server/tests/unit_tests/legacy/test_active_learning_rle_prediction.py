import copy
from types import SimpleNamespace

import numpy as np
from pycocotools import mask as mask_utils

from inference_server.active_learning.post_processing import (
    adjust_prediction_to_client_scaling_factor,
)
from inference_server.legacy import active_learning_registration as registration


def _encode(mask):
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")

    return {"size": list(mask.shape), "counts": rle["counts"]}


def _holed_two_part_mask():
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[2:14, 2:20] = 1
    mask[6:10, 6:12] = 0
    mask[4:10, 30:38] = 1

    return mask


def _response(mask):
    dump = {
        "image": {"width": 40, "height": 20},
        "predictions": [
            {
                "x": 20.0,
                "y": 8.0,
                "width": 36.0,
                "height": 12.0,
                "confidence": 0.9,
                "class": "a",
                "class_id": 0,
                "rle": _encode(mask),
                "mask_format": "rle",
            }
        ],
    }

    return SimpleNamespace(model_dump=lambda **_: copy.deepcopy(dump)), dump


def test_rle_prediction_is_registered_unchanged_when_nothing_is_resized():
    response, dump = _response(_holed_two_part_mask())

    prediction = registration._registered_prediction(response)
    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="instance-segmentation",
        scale_x=1.0,
        scale_y=1.0,
        final_size_wh=(40, 20),
    )

    assert result["predictions"][0]["rle"] == dump["predictions"][0]["rle"]
    assert "points" not in result["predictions"][0]
    decoded = mask_utils.decode(result["predictions"][0]["rle"])
    assert decoded[8, 8] == 0
    assert decoded[6, 33] == 1 and decoded[3, 10] == 1


def test_downscaled_rle_prediction_keeps_holes_and_parts():
    response, _ = _response(_holed_two_part_mask())
    prediction = registration._registered_prediction(response)

    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="instance-segmentation",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(20, 10),
    )

    detection = result["predictions"][0]
    assert (detection["x"], detection["width"]) == (10.0, 18.0)
    assert detection["rle"]["size"] == [10, 20]
    decoded = mask_utils.decode(detection["rle"])
    assert decoded.shape == (10, 20)
    assert decoded[4, 4] == 0
    assert decoded[3, 16] == 1 and decoded[1, 5] == 1
    assert decoded[0, 12] == 0
