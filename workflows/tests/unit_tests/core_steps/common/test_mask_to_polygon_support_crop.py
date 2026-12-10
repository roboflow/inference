from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common import serializers
from roboflow_workflows.core_steps.common.serializers import (
    mask_to_polygon,
    serialise_sv_detections,
)

HEIGHT, WIDTH = 90, 130


def _original_mask_to_polygon(mask: np.ndarray) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return None
    contour = max(contours, key=cv2.contourArea)
    contour = np.squeeze(contour, axis=1)
    if contour.ndim == 1:
        contour = np.expand_dims(contour, axis=0)
    contour_padding = max(3 - contour.shape[0], 0)
    if contour_padding > 0:
        padding = np.repeat(
            np.expand_dims(contour[-1], axis=0), repeats=contour_padding, axis=0
        )
        return np.append(contour, padding, axis=0)
    return contour


def _blank() -> np.ndarray:
    return np.zeros((HEIGHT, WIDTH), dtype=bool)


def _empty() -> np.ndarray:
    return _blank()


def _full() -> np.ndarray:
    return np.ones((HEIGHT, WIDTH), dtype=bool)


def _single_pixel() -> np.ndarray:
    mask = _blank()
    mask[40, 70] = True
    return mask


def _single_corner_pixel() -> np.ndarray:
    mask = _blank()
    mask[HEIGHT - 1, WIDTH - 1] = True
    return mask


def _horizontal_line() -> np.ndarray:
    mask = _blank()
    mask[0, 10:120] = True
    return mask


def _vertical_line_on_border() -> np.ndarray:
    mask = _blank()
    mask[:, 0] = True
    return mask


def _rectangle_with_hole() -> np.ndarray:
    mask = _blank()
    mask[10:80, 20:110] = True
    mask[30:60, 40:90] = False
    mask[40:50, 55:75] = True
    return mask


def _shapes_with_equal_areas() -> np.ndarray:
    mask = _blank()
    mask[5:15, 5:15] = True
    mask[50:60, 100:110] = True
    mask[70:80, 30:40] = True
    return mask


def _touching_all_borders() -> np.ndarray:
    mask = _blank()
    mask[0:20, :] = True
    mask[:, WIDTH - 15 :] = True
    mask[HEIGHT - 5 :, 0:60] = True
    return mask


def _diagonal_pixels() -> np.ndarray:
    mask = _blank()
    for i in range(0, 60, 2):
        mask[i + 10, i + 30] = True
        mask[i + 11, i + 31] = True
    return mask


def _random_noise(seed: int) -> Callable[[], np.ndarray]:
    def _build() -> np.ndarray:
        rng = np.random.default_rng(seed)
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        cy, cx = rng.integers(0, HEIGHT), rng.integers(0, WIDTH)
        ry, rx = rng.integers(5, 60), rng.integers(5, 80)
        blob = ((ys - cy) / ry) ** 2 + ((xs - cx) / rx) ** 2 <= 1.0
        return blob & (rng.random((HEIGHT, WIDTH)) > 0.25)

    return _build


MASKS: Dict[str, Callable[[], np.ndarray]] = {
    "empty": _empty,
    "full": _full,
    "single_pixel": _single_pixel,
    "single_corner_pixel": _single_corner_pixel,
    "horizontal_line": _horizontal_line,
    "vertical_line_on_border": _vertical_line_on_border,
    "rectangle_with_hole": _rectangle_with_hole,
    "shapes_with_equal_areas": _shapes_with_equal_areas,
    "touching_all_borders": _touching_all_borders,
    "diagonal_pixels": _diagonal_pixels,
    **{f"random_noise_{seed}": _random_noise(seed) for seed in range(12)},
}


@pytest.mark.parametrize("name", list(MASKS))
def test_mask_to_polygon_matches_full_frame_contouring(name: str) -> None:
    # given
    mask = MASKS[name]()

    # when
    result = mask_to_polygon(mask=mask)

    # then
    expected = _original_mask_to_polygon(mask)
    if expected is None:
        assert result is None
    else:
        assert result.dtype == expected.dtype
        assert np.array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int64])
def test_mask_to_polygon_matches_full_frame_contouring_for_non_bool_masks(
    dtype: type,
) -> None:
    # given
    mask = _rectangle_with_hole().astype(dtype) * 3
    mask[0, 0] = 0.5 if dtype == np.float32 else 0

    # when
    result = mask_to_polygon(mask=mask)

    # then
    assert np.array_equal(result, _original_mask_to_polygon(mask))


def test_mask_to_polygon_contours_only_the_mask_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    mask = _rectangle_with_hole()
    shapes: List[tuple] = []
    find_contours = cv2.findContours

    def _recording_find_contours(image, *args, **kwargs):
        shapes.append(image.shape)
        return find_contours(image, *args, **kwargs)

    monkeypatch.setattr(serializers.cv2, "findContours", _recording_find_contours)

    # when
    mask_to_polygon(mask=mask)

    # then
    assert shapes == [(70, 90)]


def _detections_without_polygons() -> sv.Detections:
    masks = np.stack([MASKS[name]() for name in MASKS])
    n = len(masks)
    return sv.Detections(
        xyxy=np.tile(np.array([[1.0, 2.0, 30.0, 40.0]]), (n, 1)),
        mask=masks,
        confidence=np.linspace(0.1, 0.9, n),
        class_id=np.arange(n),
        data={
            "class_name": np.array([f"c{i}" for i in range(n)]),
            "detection_id": np.array([f"d{i}" for i in range(n)]),
        },
    )


def test_serialise_sv_detections_matches_full_frame_contouring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    detections = _detections_without_polygons()

    # when
    result = serialise_sv_detections(detections)
    monkeypatch.setattr(serializers, "mask_to_polygon", _original_mask_to_polygon)
    expected = serialise_sv_detections(detections)

    # then
    assert result == expected
    assert len(result["predictions"]) == len(detections) - 1
