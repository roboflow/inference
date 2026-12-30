from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.visualizations.mask import v1
from roboflow_workflows.core_steps.visualizations.mask.v1 import (
    MaskVisualizationBlockV1,
    annotate_masks,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

HEIGHT, WIDTH = 120, 160


def _scene(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(
        0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8
    )


def _detections(
    masks: np.ndarray,
    xyxy: np.ndarray,
    class_id: Optional[np.ndarray] = None,
    tracker_id: Optional[np.ndarray] = None,
) -> sv.Detections:
    n = len(masks)
    return sv.Detections(
        xyxy=np.asarray(xyxy, dtype=np.float64).reshape(-1, 4),
        mask=masks,
        confidence=np.full(n, 0.9),
        class_id=np.arange(n) if class_id is None else class_id,
        tracker_id=np.arange(n) if tracker_id is None else tracker_id,
    )


def _empty_masks(n: int) -> np.ndarray:
    return np.zeros((n, HEIGHT, WIDTH), dtype=bool)


def _overlapping_different_areas() -> sv.Detections:
    masks = _empty_masks(3)
    masks[0, 10:90, 20:120] = True
    masks[1, 30:70, 40:100] = True
    masks[2, 50:60, 60:80] = True
    xyxy = [[20, 10, 119, 89], [40, 30, 99, 69], [60, 50, 79, 59]]
    return _detections(masks, xyxy, class_id=np.array([0, 1, 2]))


def _overlapping_equal_areas() -> sv.Detections:
    masks = _empty_masks(4)
    masks[0, 20:40, 20:60] = True
    masks[1, 30:50, 40:80] = True
    masks[2, 25:45, 30:70] = True
    masks[3, 60:100, 10:30] = True
    xyxy = [[20, 20, 59, 39], [40, 30, 79, 49], [30, 25, 69, 44], [10, 60, 29, 99]]
    return _detections(masks, xyxy, class_id=np.array([0, 1, 2, 3]))


def _masks_beyond_boxes() -> sv.Detections:
    masks = _empty_masks(3)
    masks[0, 5:100, 5:140] = True
    masks[1, 40:60, 0:160] = True
    masks[2, 0:120, 70:90] = True
    xyxy = [[50, 50, 60, 60], [70, 45, 80, 55], [75, 55, 85, 65]]
    return _detections(masks, xyxy, class_id=np.array([3, 1, 2]))


def _masks_touching_borders() -> sv.Detections:
    masks = _empty_masks(4)
    masks[0, 0:30, 0:40] = True
    masks[1, HEIGHT - 25 :, WIDTH - 50 :] = True
    masks[2, :, WIDTH - 1 :] = True
    masks[3, HEIGHT - 1 :, :] = True
    xyxy = [
        [0, 0, 39, 29],
        [WIDTH - 50, HEIGHT - 25, WIDTH - 1, HEIGHT - 1],
        [WIDTH - 1, 0, WIDTH - 1, HEIGHT - 1],
        [0, HEIGHT - 1, WIDTH - 1, HEIGHT - 1],
    ]
    return _detections(masks, xyxy, class_id=np.array([0, 1, 2, 3]))


def _loose_boxes_containing_masks() -> sv.Detections:
    masks = _empty_masks(2)
    masks[0, 40:60, 50:70] = True
    masks[1, 45:80, 60:90] = True
    xyxy = [[10, 15, 100, 90], [30, 20, 110, 95]]
    return _detections(masks, xyxy, class_id=np.array([0, 1]))


def _with_empty_mask() -> sv.Detections:
    masks = _empty_masks(3)
    masks[0, 10:50, 10:50] = True
    masks[2, 30:70, 30:70] = True
    xyxy = [[10, 10, 49, 49], [80, 80, 100, 100], [30, 30, 69, 69]]
    return _detections(masks, xyxy, class_id=np.array([0, 1, 2]))


def _all_masks_empty() -> sv.Detections:
    xyxy = [[10, 10, 49, 49], [80, 80, 100, 100]]
    return _detections(_empty_masks(2), xyxy, class_id=np.array([0, 1]))


def _single_detection() -> sv.Detections:
    masks = _empty_masks(1)
    masks[0, 33:77, 12:99] = True
    masks[0, 50:52, 100:150] = True
    return _detections(masks, [[12, 33, 98, 76]], class_id=np.array([4]))


def _zero_detections() -> sv.Detections:
    return _detections(
        _empty_masks(0),
        np.empty((0, 4)),
        class_id=np.empty(0, dtype=int),
        tracker_id=np.empty(0, dtype=int),
    )


def _tiny_masks() -> sv.Detections:
    masks = _empty_masks(6)
    masks[0, 0, WIDTH - 1] = True
    masks[1, 10, 10] = True
    masks[2, 20, 30:32] = True
    masks[3, 40:42, 50] = True
    masks[4, 60, 70:73] = True
    masks[5, 80:84, 90] = True
    xyxy = [
        [WIDTH - 1, 0, WIDTH, 1],
        [10, 10, 11, 11],
        [30, 20, 32, 21],
        [50, 40, 51, 42],
        [70, 60, 73, 61],
        [90, 80, 91, 84],
    ]
    return _detections(masks, xyxy, class_id=np.arange(6))


def _random_blobs() -> sv.Detections:
    rng = np.random.default_rng(7)
    n = 12
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    masks = _empty_masks(n)
    for i in range(n):
        cy, cx = rng.integers(0, HEIGHT), rng.integers(0, WIDTH)
        ry, rx = rng.integers(3, 40), rng.integers(3, 60)
        masks[i] = ((ys - cy) / ry) ** 2 + ((xs - cx) / rx) ** 2 <= 1.0
        masks[i] &= rng.random((HEIGHT, WIDTH)) > 0.1
    xyxy = rng.integers(0, 100, size=(n, 4)).astype(np.float64)
    xyxy[:, 2:] += xyxy[:, :2]
    return _detections(
        masks,
        xyxy,
        class_id=rng.integers(0, 5, size=n),
        tracker_id=rng.integers(-1, 4, size=n),
    )


SCENARIOS: Dict[str, Callable[[], sv.Detections]] = {
    "overlapping_different_areas": _overlapping_different_areas,
    "overlapping_equal_areas": _overlapping_equal_areas,
    "masks_beyond_boxes": _masks_beyond_boxes,
    "masks_touching_borders": _masks_touching_borders,
    "loose_boxes_containing_masks": _loose_boxes_containing_masks,
    "with_empty_mask": _with_empty_mask,
    "all_masks_empty": _all_masks_empty,
    "single_detection": _single_detection,
    "zero_detections": _zero_detections,
    "tiny_masks": _tiny_masks,
    "random_blobs": _random_blobs,
}
COLOR_AXES = ["INDEX", "CLASS", "TRACK"]
OPACITIES = [0.0, 0.3, 0.5, 1.0]
BLOCK_CASES = [
    ("overlapping_different_areas", "CLASS", 0.5),
    ("masks_beyond_boxes", "INDEX", 0.3),
    ("random_blobs", "TRACK", 1.0),
    ("overlapping_equal_areas", "TRACK", 0.0),
    ("all_masks_empty", "CLASS", 0.0),
    ("zero_detections", "INDEX", 0.5),
]


def _annotator(color_axis: str, opacity: float) -> sv.MaskAnnotator:
    return sv.MaskAnnotator(
        color=sv.ColorPalette.DEFAULT,
        color_lookup=getattr(sv.ColorLookup, color_axis),
        opacity=opacity,
    )


def _reference(
    color_axis: str, opacity: float, detections: sv.Detections, seed: int = 0
) -> np.ndarray:
    return _annotator(color_axis, opacity).annotate(
        scene=_scene(seed), detections=detections
    )


def _outcome(function: Callable[[], Any]) -> Tuple[Any, Optional[Tuple[type, str]]]:
    try:
        return function(), None
    except Exception as error:
        return None, (type(error), str(error))


def _assert_matches_supervision(
    color_axis: str,
    opacity: float,
    detections: sv.Detections,
    make_scene: Callable[[], np.ndarray] = _scene,
) -> None:
    scene, expected_scene = make_scene(), make_scene()
    result = _outcome(
        lambda: annotate_masks(
            annotator=_annotator(color_axis, opacity),
            scene=scene,
            detections=detections,
        )
    )
    expected = _outcome(
        lambda: _annotator(color_axis, opacity).annotate(
            scene=expected_scene, detections=detections
        )
    )
    assert result[1] == expected[1]
    assert np.array_equal(scene, expected_scene)
    if expected[1] is None:
        assert (result[0] is scene) == (expected[0] is expected_scene)
        assert np.array_equal(result[0], expected[0])


@pytest.mark.parametrize("opacity", OPACITIES)
@pytest.mark.parametrize("color_axis", COLOR_AXES)
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_annotate_masks_matches_supervision_mask_annotator(
    scenario: str, color_axis: str, opacity: float
) -> None:
    _assert_matches_supervision(color_axis, opacity, SCENARIOS[scenario]())


def test_annotate_masks_paints_equal_areas_in_supervision_tie_order() -> None:
    # given
    detections = _overlapping_equal_areas()
    overlap = detections.mask[0] & detections.mask[1] & detections.mask[2]

    # then
    assert overlap.any()
    _assert_matches_supervision("INDEX", 1.0, detections)


def test_annotate_masks_paints_mask_pixels_outside_detection_boxes() -> None:
    # given
    detections = _masks_beyond_boxes()

    # then
    assert detections.mask[:, 0:5].any()
    assert detections.xyxy[:, 1].min() > 5
    _assert_matches_supervision("CLASS", 0.5, detections)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_annotate_masks_matches_supervision_on_non_contiguous_scene(
    scenario: str,
) -> None:
    # given
    detections = SCENARIOS[scenario]()
    wide = np.random.default_rng(3).integers(
        0, 256, size=(HEIGHT, WIDTH * 2, 3), dtype=np.uint8
    )
    expected_wide = wide.copy()

    # when
    result = _outcome(
        lambda: annotate_masks(
            annotator=_annotator("CLASS", 0.4),
            scene=wide[:, ::2],
            detections=detections,
        )
    )
    expected = _outcome(
        lambda: _annotator("CLASS", 0.4).annotate(
            scene=expected_wide[:, ::2], detections=detections
        )
    )

    # then
    assert result[1] == expected[1]
    assert np.array_equal(wide, expected_wide)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_annotate_masks_matches_supervision_on_column_major_masks(
    scenario: str,
) -> None:
    # given
    detections = SCENARIOS[scenario]()
    detections.mask = np.asfortranarray(detections.mask.transpose(1, 2, 0)).transpose(
        2, 0, 1
    )

    # then
    _assert_matches_supervision("CLASS", 0.5, detections)


def test_annotate_masks_matches_supervision_when_mask_is_missing() -> None:
    # given
    detections = sv.Detections(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float64),
        class_id=np.array([0]),
    )

    # then
    _assert_matches_supervision("CLASS", 0.5, detections)


def test_annotate_masks_matches_supervision_for_four_channel_scene() -> None:
    # given
    detections = _overlapping_different_areas()

    # then
    _assert_matches_supervision(
        "CLASS",
        0.5,
        detections,
        make_scene=lambda: np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
    )


def test_annotate_masks_matches_supervision_for_track_lookup_without_ids() -> None:
    # given
    detections = _overlapping_different_areas()
    detections.tracker_id = None

    # then
    _assert_matches_supervision("TRACK", 0.5, detections)


def _assert_block_matches_supervision(
    scenario: str, copy_image: bool, color_axis: str, opacity: float
) -> None:
    detections = SCENARIOS[scenario]()
    numpy_image = _scene(1)

    def _run() -> np.ndarray:
        output = MaskVisualizationBlockV1().run(
            image=WorkflowImageData(
                parent_metadata=ImageParentMetadata(parent_id="some"),
                numpy_image=numpy_image,
            ),
            predictions=detections,
            copy_image=copy_image,
            color_palette="DEFAULT",
            palette_size=10,
            custom_colors=[],
            color_axis=color_axis,
            opacity=opacity,
        )
        return output["image"].numpy_image

    result = _outcome(_run)
    expected_input = _scene(1)
    expected_scene = expected_input.copy() if copy_image else expected_input
    expected = _outcome(
        lambda: _annotator(color_axis, opacity).annotate(
            scene=expected_scene, detections=detections
        )
    )
    assert result[1] == expected[1]
    assert np.array_equal(numpy_image, expected_input)
    if expected[1] is None:
        assert np.array_equal(result[0], expected[0])
        assert (result[0] is numpy_image) == (expected[0] is expected_input)


@pytest.mark.parametrize("scenario, color_axis, opacity", BLOCK_CASES)
def test_mask_block_with_copy_matches_supervision_and_keeps_input(
    scenario: str, color_axis: str, opacity: float
) -> None:
    _assert_block_matches_supervision(
        scenario, copy_image=True, color_axis=color_axis, opacity=opacity
    )


@pytest.mark.parametrize("scenario, color_axis, opacity", BLOCK_CASES)
def test_mask_block_without_copy_matches_supervision_in_place(
    scenario: str, color_axis: str, opacity: float
) -> None:
    _assert_block_matches_supervision(
        scenario, copy_image=False, color_axis=color_axis, opacity=opacity
    )


@pytest.mark.skipif(
    sv.__version__ not in v1._VERIFIED_SUPERVISION_VERSIONS,
    reason="fast path is enabled only for verified supervision releases",
)
def test_mask_block_does_not_paint_dense_masks_through_full_frame_annotator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    detections = _overlapping_different_areas()
    expected = _reference("CLASS", 0.5, detections, seed=1)

    def _fail(*args, **kwargs):
        raise AssertionError("full-frame annotator used")

    monkeypatch.setattr(sv.MaskAnnotator, "annotate", _fail)

    # when
    output = MaskVisualizationBlockV1().run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=_scene(1),
        ),
        predictions=detections,
        copy_image=True,
        color_palette="DEFAULT",
        palette_size=10,
        custom_colors=[],
        color_axis="CLASS",
        opacity=0.5,
    )

    # then
    assert np.array_equal(output["image"].numpy_image, expected)


@pytest.mark.parametrize("version", ["0.30.6", "0.30.7", "0.30.8", "0.30.9"])
def test_annotate_masks_skips_supervision_annotator_for_verified_version(
    version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    def _fail(*args, **kwargs):
        raise AssertionError("full-frame annotator used")

    monkeypatch.setattr(v1, "_SUPERVISION_VERSION", version, raising=False)
    monkeypatch.setattr(sv.MaskAnnotator, "annotate", _fail)

    # when
    result = annotate_masks(
        annotator=_annotator("CLASS", 0.5),
        scene=_scene(),
        detections=_overlapping_different_areas(),
    )

    # then
    assert result.shape == (HEIGHT, WIDTH, 3)


@pytest.mark.parametrize("version", ["0.30.5", "0.31.0"])
def test_annotate_masks_delegates_to_supervision_for_unverified_version(
    version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    detections = _overlapping_different_areas()
    expected = _reference("CLASS", 0.5, detections)
    annotate = sv.MaskAnnotator.annotate
    calls = []

    def _recording_annotate(self, scene, detections, *args, **kwargs):
        calls.append(detections)
        return annotate(self, scene, detections, *args, **kwargs)

    monkeypatch.setattr(v1, "_SUPERVISION_VERSION", version, raising=False)
    monkeypatch.setattr(sv.MaskAnnotator, "annotate", _recording_annotate)

    # when
    result = annotate_masks(
        annotator=_annotator("CLASS", 0.5), scene=_scene(), detections=detections
    )

    # then
    assert len(calls) == 1 and calls[0] is detections
    assert np.array_equal(result, expected)
