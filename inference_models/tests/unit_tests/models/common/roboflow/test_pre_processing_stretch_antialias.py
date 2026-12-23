import json

import numpy as np
import pytest
import torch
from PIL import Image

from inference_models.errors import ModelInputError
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    ImagePreProcessing,
    NetworkInputDefinition,
    ResizeMode,
    TrainingInputSize,
    parse_inference_config,
)
from inference_models.models.common.roboflow.pre_processing import (
    pre_process_network_input,
)


def _network_input(target_hw, antialias, resize_mode=ResizeMode.STRETCH_TO):
    return NetworkInputDefinition(
        training_input_size=TrainingInputSize(height=target_hw[0], width=target_hw[1]),
        dynamic_spatial_size_supported=False,
        color_mode=ColorMode.RGB,
        resize_mode=resize_mode,
        padding_value=0,
        input_channels=3,
        antialias_stretch_shrink=antialias,
    )


def _run(images, network_input, image_pre_processing=ImagePreProcessing()):
    return pre_process_network_input(
        images=images,
        image_pre_processing=image_pre_processing,
        network_input=network_input,
        target_device=torch.device("cpu"),
        input_color_format="rgb",
    )[0].float()


def _image(height, width):
    return np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)


def _as_input(image, kind):
    tensor = torch.from_numpy(image).permute(2, 0, 1)
    return {
        "numpy": image,
        "numpy_list": [image],
        "tensor": tensor,
        "tensor_list": [tensor],
    }[kind]


KINDS = ["numpy", "numpy_list", "tensor", "tensor_list"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "source_hw", [(480, 640), (1080, 1920), (225, 224), (100, 640)]
)
def test_shrink_matches_pil_bilinear(kind, source_hw):
    image = _image(*source_hw)
    expected = np.asarray(
        Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR)
    )

    result = _run(_as_input(image, kind), _network_input((224, 224), antialias=True))

    difference = np.abs(result[0].permute(1, 2, 0).numpy() - expected)
    assert difference.max() <= 1


@pytest.mark.parametrize("kind", KINDS)
def test_thin_line_survives_only_with_antialiasing(kind):
    image = np.zeros((2240, 2240, 3), np.uint8)
    image[:, 1002] = 255  # between the pixels that a plain bilinear shrink reads

    plain = _run(_as_input(image, kind), _network_input((224, 224), antialias=False))
    antialiased = _run(
        _as_input(image, kind), _network_input((224, 224), antialias=True)
    )

    assert plain.max() == 0
    assert antialiased.max() > 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("source_hw", [(100, 100), (224, 224)])
def test_no_shrink_is_unchanged(kind, source_hw):
    images = _as_input(_image(*source_hw), kind)

    assert torch.equal(
        _run(images, _network_input((224, 224), antialias=True)),
        _run(images, _network_input((224, 224), antialias=False)),
    )


@pytest.mark.parametrize("kind", KINDS)
def test_letterbox_is_unchanged(kind):
    images = _as_input(_image(480, 640), kind)

    assert torch.equal(
        _run(images, _network_input((224, 224), True, ResizeMode.LETTERBOX)),
        _run(images, _network_input((224, 224), False, ResizeMode.LETTERBOX)),
    )


@pytest.mark.parametrize(
    "resize_mode, declared, requested, expected",
    [
        ("stretch", None, False, False),
        ("stretch", None, True, True),
        ("stretch", True, False, True),
        ("letterbox", None, True, False),
        ("fit-longer-edge", None, True, False),
    ],
)
def test_parse_inference_config(tmp_path, resize_mode, declared, requested, expected):
    network_input = {
        "training_input_size": {"height": 224, "width": 224},
        "dynamic_spatial_size_supported": False,
        "color_mode": "rgb",
        "resize_mode": resize_mode,
        "input_channels": 3,
    }
    if declared is not None:
        network_input["antialias_stretch_shrink"] = declared
    path = tmp_path / "inference_config.json"
    path.write_text(
        json.dumps({"image_pre_processing": {}, "network_input": network_input})
    )

    config = parse_inference_config(
        config_path=str(path),
        allowed_resize_modes={ResizeMode.STRETCH_TO, ResizeMode.LETTERBOX},
        implicit_resize_mode_substitutions={
            ResizeMode.FIT_LONGER_EDGE: (ResizeMode.STRETCH_TO, None, None)
        },
        antialias_stretch_shrink=requested,
    )

    assert config.network_input.antialias_stretch_shrink is expected


def test_dump_names_antialiasing_only_when_enabled():
    disabled = _network_input((224, 224), antialias=False).model_dump(mode="json")
    enabled = _network_input((224, 224), antialias=True).model_dump(mode="json")

    assert "antialias_stretch_shrink" not in disabled
    assert enabled == {**disabled, "antialias_stretch_shrink": True}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("source_hw", [(0, 640), (480, 0), (0, 0), (0, 10), (10, 0)])
@pytest.mark.parametrize(
    "image_pre_processing",
    [
        {},
        {"grayscale": {"enabled": True}},
        {"contrast": {"enabled": True, "type": "Contrast Stretching"}},
        {"contrast": {"enabled": True, "type": "Histogram Equalization"}},
        {"contrast": {"enabled": True, "type": "Adaptive Equalization"}},
        {
            "static-crop": {
                "enabled": True,
                "x_min": 10,
                "x_max": 90,
                "y_min": 10,
                "y_max": 90,
            }
        },
    ],
)
def test_empty_image_is_rejected(kind, source_hw, image_pre_processing):
    images = _as_input(np.zeros((*source_hw, 3), np.uint8), kind)

    with pytest.raises(ModelInputError):
        _run(
            images,
            _network_input((224, 224), antialias=True),
            ImagePreProcessing.model_validate(image_pre_processing),
        )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "extra_pre_processing",
    [
        {},
        {"grayscale": {"enabled": True}},
        {"contrast": {"enabled": True, "type": "Contrast Stretching"}},
        {"contrast": {"enabled": True, "type": "Histogram Equalization"}},
        {"contrast": {"enabled": True, "type": "Adaptive Equalization"}},
    ],
)
def test_image_emptied_by_static_crop_is_rejected(kind, extra_pre_processing):
    crop = {"enabled": True, "x_min": 10, "x_max": 90, "y_min": 0, "y_max": 100}

    with pytest.raises(ModelInputError):
        _run(
            _as_input(_image(480, 1), kind),
            _network_input((224, 224), antialias=True),
            ImagePreProcessing.model_validate(
                {"static-crop": crop, **extra_pre_processing}
            ),
        )


@pytest.mark.parametrize("kind", ["tensor", "tensor_list"])
def test_float_input_matches_uint8_input(kind):
    image = _image(480, 640)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float()
    network_input = _network_input((224, 224), antialias=True)

    result = _run([tensor] if kind == "tensor_list" else tensor, network_input)

    assert (result - _run(image, network_input)).abs().max() <= 0.51


def test_batches_match_single_images():
    network_input = _network_input((224, 224), antialias=True)
    first, second = _image(480, 640), _image(480, 640)[::-1]
    expected = torch.cat([_run(first, network_input), _run(second, network_input)])
    batch = torch.from_numpy(np.stack([first, second])).permute(0, 3, 1, 2)

    assert torch.equal(_run([first, second], network_input), expected)
    assert torch.equal(_run(batch, network_input), expected)
    assert torch.equal(_run(list(batch), network_input), expected)


@pytest.mark.parametrize("antialias", [True, False])
def test_list_with_malformed_tensor_keeps_its_error(antialias):
    images = [torch.zeros((3, 480, 640), dtype=torch.uint8), torch.zeros((480, 640))]

    with pytest.raises(ModelInputError, match="3 dimensions"):
        _run(images, _network_input((224, 224), antialias=antialias))
