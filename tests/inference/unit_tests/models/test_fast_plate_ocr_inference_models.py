from unittest.mock import MagicMock, patch

import numpy as np

from inference.models.fast_plate_ocr import fast_plate_ocr_inference_models
from inference.models.utils import ROBOFLOW_MODEL_TYPES


def _build_adapter() -> tuple:
    model = MagicMock(name="fast_plate_ocr_model")
    with patch.object(
        fast_plate_ocr_inference_models.AutoModel,
        "from_pretrained",
        return_value=model,
    ) as from_pretrained, patch.object(
        fast_plate_ocr_inference_models,
        "get_extra_weights_provider_headers",
        return_value=None,
    ):
        adapter = fast_plate_ocr_inference_models.InferenceModelsFastPlateOCRAdapter(
            model_id="fast-plate-ocr/xs-v2-global", api_key="test-key"
        )

    return adapter, model, from_pretrained


def test_adapter_loads_the_requested_model_id() -> None:
    # when
    _, _, from_pretrained = _build_adapter()

    # then
    assert (
        from_pretrained.call_args.kwargs["model_id_or_path"]
        == "fast-plate-ocr/xs-v2-global"
    )
    assert from_pretrained.call_args.kwargs["api_key"] == "test-key"


def test_native_inference_returns_structured_reads_with_options() -> None:
    # given
    adapter, model, _ = _build_adapter()
    reads = [{"result": "AB12", "char_probs": [0.9], "region": "X", "region_prob": 1.0}]
    model.recognize_plates.return_value = reads
    images = [np.zeros((40, 120, 3), dtype=np.uint8)]

    # when
    actual = adapter.run_tensor_native_inference(
        images=images,
        input_color_format="bgr",
        return_region=True,
        return_confidence=True,
        remove_pad_char=False,
    )

    # then
    assert actual is reads
    model.recognize_plates.assert_called_once_with(
        images,
        input_color_format="bgr",
        return_region=True,
        return_confidence=True,
        remove_pad_char=False,
    )


def test_request_path_returns_plate_text_from_bgr_image() -> None:
    # given
    adapter, model, _ = _build_adapter()
    model.infer.return_value = ["AB12"]
    image = np.zeros((40, 120, 3), dtype=np.uint8)

    # when
    (text,) = adapter.predict(image)

    # then
    assert text == "AB12"
    model.infer.assert_called_once_with(images=image, input_color_format="bgr")


def test_registry_maps_text_only_ocr_architecture_to_adapter() -> None:
    # when
    entry = ROBOFLOW_MODEL_TYPES._entries[("text-only-ocr", "fast-plate-ocr")]

    # then
    assert entry.path == (
        "inference.models.fast_plate_ocr.fast_plate_ocr_inference_models:"
        "InferenceModelsFastPlateOCRAdapter"
    )
