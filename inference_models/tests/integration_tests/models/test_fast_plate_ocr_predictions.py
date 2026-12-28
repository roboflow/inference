import json

import cv2
import numpy as np
import pytest
import torch

# The FastPlateOCR ONNX class requires onnxruntime (the onnx-* extra). Import it
# inside each test so this module still collects in torch-only jobs.

PLATE_TEXTS = ["AB123CD", "7XK4421", "MN55KLP", "ABC1234"]


def _render_plate(text: str) -> np.ndarray:
    image = np.full((70, 250, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (2, 2), (247, 67), (0, 0, 0), 2)
    cv2.putText(
        image,
        text,
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    return image


def _load(package_dir: str):
    from inference_models.models.fast_plate_ocr.fast_plate_ocr_onnx import (
        FastPlateOCROnnx,
    )

    model = FastPlateOCROnnx.from_pretrained(
        package_dir,
        onnx_execution_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return model


@pytest.mark.slow
@pytest.mark.onnx_extras
@pytest.mark.parametrize(
    "package_fixture",
    [
        "fast_plate_ocr_xs_v2_global_onnx_package",
        "fast_plate_ocr_s_v2_global_onnx_package",
    ],
)
def test_fast_plate_ocr_reads_rendered_plates(request, package_fixture) -> None:
    model = _load(request.getfixturevalue(package_fixture))
    plates = [_render_plate(text) for text in PLATE_TEXTS]

    texts = model.infer(plates)
    single = model(plates[0])
    torch_texts = model.infer(
        [
            torch.from_numpy(plate[:, :, ::-1].copy()).permute(2, 0, 1)
            for plate in plates
        ]
    )

    assert texts == PLATE_TEXTS
    assert single == PLATE_TEXTS[:1]
    assert torch_texts == PLATE_TEXTS


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_fast_plate_ocr_recognize_plates_returns_upstream_fields(
    fast_plate_ocr_xs_v2_global_onnx_package: str,
) -> None:
    model = _load(fast_plate_ocr_xs_v2_global_onnx_package)

    recognitions = model.recognize_plates(
        [_render_plate(PLATE_TEXTS[0])],
        return_region=True,
        return_confidence=True,
        remove_pad_char=False,
    )

    assert recognitions[0]["result"] == PLATE_TEXTS[0] + "___"
    assert len(recognitions[0]["char_probs"]) == 10
    assert min(recognitions[0]["char_probs"]) > 0.5
    assert recognitions[0]["region"] in model.plate_config.plate_regions
    assert 0.0 < recognitions[0]["region_prob"] <= 1.0
    json.dumps(recognitions)
