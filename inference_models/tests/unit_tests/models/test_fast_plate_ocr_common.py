import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from inference_models.errors import CorruptedModelPackageError, ModelInputError
from inference_models.models.fast_plate_ocr.fast_plate_ocr_common import (
    FastPlateOCRConfig,
    build_plate_recognitions,
    decode_plates,
    load_plate_config,
    prepare_plate_batch,
    select_output_names,
    validate_io_shapes,
)

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
STOCK_CONFIG_YAML = """
max_plate_slots: 10
alphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
pad_char: '_'
img_height: 64
img_width: 128
keep_aspect_ratio: false
interpolation: linear
image_color_mode: rgb
plate_regions: ['Albania', 'Andorra', 'Unknown']
"""


def _config(**overrides) -> FastPlateOCRConfig:
    values = dict(
        max_plate_slots=4,
        alphabet="AB7_",
        pad_char="_",
        img_height=8,
        img_width=16,
        image_color_mode="rgb",
        plate_regions=("North", "South"),
    )
    values.update(overrides)
    return FastPlateOCRConfig(**values)


def _one_hot_plates(texts, config: FastPlateOCRConfig) -> np.ndarray:
    probs = np.full(
        (len(texts), config.max_plate_slots, len(config.alphabet)),
        0.01,
        dtype=np.float32,
    )
    for row, text in enumerate(texts):
        for slot, character in enumerate(text):
            probs[row, slot, config.alphabet.index(character)] = 0.9
    return probs


def test_load_plate_config_parses_stock_config(tmp_path: Path) -> None:
    config_path = tmp_path / "plate_config.yaml"
    config_path.write_text(STOCK_CONFIG_YAML)

    config = load_plate_config(config_path)

    assert config.max_plate_slots == 10
    assert config.alphabet == ALPHABET
    assert (config.img_height, config.img_width, config.num_channels) == (64, 128, 3)
    assert config.interpolation == "linear"
    assert config.plate_regions == ("Albania", "Andorra", "Unknown")
    assert config.padding_color == (114, 114, 114)


@pytest.mark.parametrize(
    "replacement",
    [
        ("pad_char: '_'", "pad_char: '#'"),
        ("interpolation: linear", "interpolation: bicubic-ish"),
        ("image_color_mode: rgb", "image_color_mode: bgr"),
        ("max_plate_slots: 10\n", ""),
    ],
)
def test_load_plate_config_rejects_invalid_config(tmp_path: Path, replacement) -> None:
    config_path = tmp_path / "plate_config.yaml"
    config_path.write_text(STOCK_CONFIG_YAML.replace(*replacement))

    with pytest.raises(CorruptedModelPackageError):
        load_plate_config(config_path)


def test_decode_plates_keeps_repeats_and_strips_only_trailing_padding() -> None:
    config = _config()
    probs = _one_hot_plates(["AA7_", "A_B_", "____"], config)

    plates, char_probs = decode_plates(probs, config=config)
    padded_plates, _ = decode_plates(probs, config=config, remove_pad_char=False)

    assert plates == ["AA7", "A_B", ""]
    assert padded_plates == ["AA7_", "A_B_", "____"]
    assert char_probs.shape == (3, 4)
    assert np.allclose(char_probs, 0.9)


def test_decode_plates_accepts_flat_plate_head() -> None:
    config = _config()
    probs = _one_hot_plates(["B7__"], config).reshape(1, -1)

    plates, _ = decode_plates(probs, config=config)

    assert plates == ["B7"]


def test_build_plate_recognitions_defaults_to_text_only_fields() -> None:
    config = _config()
    probs = _one_hot_plates(["AB__"], config)
    regions = np.array([[0.2, 0.8]], dtype=np.float32)

    recognitions = build_plate_recognitions(probs, regions, config=config)

    assert recognitions == [
        {"result": "AB", "char_probs": None, "region": None, "region_prob": None}
    ]


def test_build_plate_recognitions_returns_json_ready_confidences_and_region() -> None:
    config = _config()
    probs = _one_hot_plates(["AB__", "7___"], config)
    regions = np.array([[0.2, 0.8], [0.7, 0.3]], dtype=np.float32)

    recognitions = build_plate_recognitions(
        probs,
        regions,
        config=config,
        return_region=True,
        return_confidence=True,
    )
    region_only = build_plate_recognitions(
        probs, regions, config=config, return_region=True
    )

    assert [item["result"] for item in recognitions] == ["AB", "7"]
    assert [item["region"] for item in recognitions] == ["South", "North"]
    assert recognitions[0]["char_probs"] == pytest.approx([0.9] * 4)
    assert recognitions[1]["region_prob"] == pytest.approx(0.7)
    assert region_only[0]["region"] == "South"
    assert region_only[0]["region_prob"] is None
    json.dumps(recognitions)


def test_build_plate_recognitions_rejects_region_request_without_region_head() -> None:
    config = _config()

    with pytest.raises(ModelInputError):
        build_plate_recognitions(
            _one_hot_plates(["A___"], config),
            None,
            config=config,
            return_region=True,
        )


def test_prepare_plate_batch_matches_upstream_rgb_resize_for_all_input_types() -> None:
    config = _config()
    rng = np.random.default_rng(0)
    bgr_image = rng.integers(0, 256, size=(20, 50, 3), dtype=np.uint8)
    rgb_image = np.ascontiguousarray(bgr_image[:, :, ::-1])
    expected = cv2.resize(rgb_image, (16, 8), interpolation=cv2.INTER_LINEAR)

    from_numpy = prepare_plate_batch(bgr_image, config=config)
    from_numpy_rgb = prepare_plate_batch(
        [rgb_image], config=config, input_color_format="rgb"
    )
    from_torch = prepare_plate_batch(
        torch.from_numpy(rgb_image).permute(2, 0, 1), config=config
    )
    from_torch_batch = prepare_plate_batch(
        torch.from_numpy(rgb_image).permute(2, 0, 1).unsqueeze(0).repeat(2, 1, 1, 1),
        config=config,
    )
    from_float = prepare_plate_batch(bgr_image.astype(np.float32), config=config)

    assert from_numpy.dtype == np.uint8
    assert from_numpy.shape == (1, 8, 16, 3)
    assert np.array_equal(from_numpy[0], expected)
    assert np.array_equal(from_numpy_rgb[0], expected)
    assert np.array_equal(from_torch[0], expected)
    assert from_torch_batch.shape == (2, 8, 16, 3)
    assert np.array_equal(from_torch_batch[1], expected)
    assert np.array_equal(from_float[0], expected)


def test_prepare_plate_batch_keeps_order_of_mixed_lists_and_nhwc_batches() -> None:
    config = _config()
    crops = [np.full((10, 20, 3), value, dtype=np.uint8) for value in (10, 20, 30)]

    batch = prepare_plate_batch(
        [crops[0], np.stack(crops[1:], axis=0)],
        config=config,
    )

    assert batch.shape == (3, 8, 16, 3)
    assert batch[:, 0, 0, 0].tolist() == [10, 20, 30]


def test_prepare_plate_batch_handles_grayscale_inputs_and_models() -> None:
    gray = np.full((10, 20), 77, dtype=np.uint8)
    bgr = np.zeros((10, 20, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255

    rgb_from_gray = prepare_plate_batch(gray, config=_config())
    gray_model = prepare_plate_batch(bgr, config=_config(image_color_mode="grayscale"))

    assert rgb_from_gray.shape == (1, 8, 16, 3)
    assert np.all(rgb_from_gray == 77)
    assert gray_model.shape == (1, 8, 16, 1)
    assert np.all(gray_model == cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[0, 0])


def test_prepare_plate_batch_letterboxes_like_upstream() -> None:
    config = _config(keep_aspect_ratio=True, padding_color=(1, 2, 3))
    image = np.full((8, 8, 3), 200, dtype=np.uint8)

    batch = prepare_plate_batch(image, config=config, input_color_format="rgb")

    assert batch.shape == (1, 8, 16, 3)
    assert batch[0, 0, 0].tolist() == [1, 2, 3]
    assert batch[0, 0, 4:12].tolist() == [[200, 200, 200]] * 8


def test_prepare_plate_batch_returns_empty_batch_for_empty_list() -> None:
    batch = prepare_plate_batch([], config=_config())

    assert batch.shape == (0, 8, 16, 3)


@pytest.mark.parametrize(
    "images",
    [
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 20, 4), dtype=np.uint8),
        np.zeros((1, 1, 10, 20, 3), dtype=np.uint8),
        ["not-an-image"],
        "not-an-image",
    ],
)
def test_prepare_plate_batch_rejects_invalid_inputs(images) -> None:
    with pytest.raises(ModelInputError):
        prepare_plate_batch(images, config=_config())


def test_validate_io_shapes_accepts_stock_dynamic_graph() -> None:
    config = _config(
        max_plate_slots=10,
        alphabet=ALPHABET,
        img_height=64,
        img_width=128,
        plate_regions=tuple(f"r{i}" for i in range(66)),
    )

    validate_io_shapes(
        ["batch", 64, 128, 3], ["batch", 10, 37], ["batch", 66], config=config
    )
    validate_io_shapes((-1, 64, 128, 3), (-1, 370), (-1, 66), config=config)


@pytest.mark.parametrize(
    "input_shape, plate_shape, region_shape",
    [
        (("N", 3, 8, 16), ("N", 4, 4), ("N", 2)),
        (("N", 8, 16, 3), ("N", 4, 5), ("N", 2)),
        (("N", 8, 16, 3), ("N", 4, 4), ("N", 3)),
    ],
)
def test_validate_io_shapes_rejects_mismatched_graph(
    input_shape, plate_shape, region_shape
) -> None:
    with pytest.raises(CorruptedModelPackageError):
        validate_io_shapes(input_shape, plate_shape, region_shape, config=_config())


def test_select_output_names_by_name_and_region_availability() -> None:
    assert select_output_names(["region", "plate"], config=_config()) == (
        "plate",
        "region",
    )
    assert select_output_names(
        ["region", "plate"], config=_config(plate_regions=None)
    ) == ("plate", None)
    assert select_output_names(["logits"], config=_config()) == ("logits", None)
    with pytest.raises(CorruptedModelPackageError):
        select_output_names(["a", "b"], config=_config())
