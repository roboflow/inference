from unittest import mock

import pytest

from inference.core.exceptions import InvalidEnvironmentVariableError
from inference.core.models import auto_model
from inference.core.models.auto_model import AutoModel, InferenceModelsAutoModel


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_model_has_no_overrides(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # given
    overrides = {"coco/3": {"backend": ["onnx"]}}

    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", overrides):
        result = AutoModel.from_pretrained(
            model_id_or_path="some/1", api_key="key", backend=["trt", "onnx"]
        )

    # then
    assert result is from_pretrained_mock.return_value
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="some/1", api_key="key", backend=["trt", "onnx"]
    )


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_overrides_win_over_server_default_backend(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # given
    overrides = {"coco/3": {"backend": ["onnx"], "quantization": "fp16"}}

    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", overrides):
        AutoModel.from_pretrained(
            model_id_or_path="coco/3", api_key="key", backend=["trt", "onnx"]
        )

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="coco/3",
        api_key="key",
        backend=["onnx"],
        quantization="fp16",
    )


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_explicit_arguments_win_over_overrides(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # given
    overrides = {"coco/3": {"quantization": "fp16", "model_package_id": "package-1"}}

    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", overrides):
        AutoModel.from_pretrained(
            model_id_or_path="coco/3", backend=["trt"], quantization="int8"
        )

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="coco/3",
        backend=["trt"],
        quantization="int8",
        model_package_id="package-1",
    )


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_neither_default_backend_nor_overrides_given(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", {}):
        AutoModel.from_pretrained(model_id_or_path="coco/3", api_key="key")

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="coco/3", api_key="key", backend=None
    )


def test_overrides_declared_for_alias_are_keyed_by_resolved_model_id() -> None:
    # given
    declared = {"yolov8n-640": {"backend": ["onnx"]}, "some/1": {"backend": "trt"}}

    # when
    result = auto_model._resolve_aliases_in_overrides(overrides=declared)

    # then
    assert result == {"coco/3": {"backend": ["onnx"]}, "some/1": {"backend": "trt"}}


@pytest.mark.parametrize(
    "override_key, requested_model_id",
    [
        ("yolov8n-640", "yolov8n-640"),
        ("coco/3", "yolov8n-640"),
        ("yolov8n-640", "coco/3"),
        ("coco/3", "coco/3"),
    ],
)
@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_override_key_and_request_name_the_same_model(
    from_pretrained_mock: mock.MagicMock,
    override_key: str,
    requested_model_id: str,
) -> None:
    # given
    overrides = auto_model._resolve_aliases_in_overrides(
        overrides={override_key: {"backend": ["onnx"]}}
    )

    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", overrides):
        AutoModel.from_pretrained(
            model_id_or_path=requested_model_id, backend=["trt", "onnx"]
        )

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path=requested_model_id, backend=["onnx"]
    )


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_override_key_and_request_are_different_aliases_of_one_model(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # given
    overrides = auto_model._resolve_aliases_in_overrides(
        overrides={"yolov26n-640": {"backend": ["onnx"]}}
    )

    # when
    with mock.patch.object(auto_model, "_OVERRIDES_BY_RESOLVED_MODEL_ID", overrides):
        AutoModel.from_pretrained(model_id_or_path="yolo26n-640", backend=["trt"])

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="yolo26n-640", backend=["onnx"]
    )


def test_overrides_declared_twice_for_one_model_with_the_same_parameters() -> None:
    # given
    declared = {"yolov8n-640": {"backend": ["onnx"]}, "coco/3": {"backend": ["onnx"]}}

    # when
    result = auto_model._resolve_aliases_in_overrides(overrides=declared)

    # then
    assert result == {"coco/3": {"backend": ["onnx"]}}


def test_overrides_declared_twice_for_one_model_with_different_parameters() -> None:
    # given
    declared = {"yolov8n-640": {"backend": ["onnx"]}, "coco/3": {"backend": ["trt"]}}

    # when
    with pytest.raises(InvalidEnvironmentVariableError):
        _ = auto_model._resolve_aliases_in_overrides(overrides=declared)


@pytest.mark.parametrize(
    "first, second",
    [
        ({"backend": "onnx"}, {"backend": ["onnx"]}),
        ({"backend": ["onnx", "trt"]}, {"backend": ["trt", "onnx"]}),
        (
            {"quantization": "fp16", "backend": "trt"},
            {"backend": ["trt"], "quantization": ["fp16"]},
        ),
    ],
)
def test_overrides_declared_twice_for_one_model_with_the_same_meaning(
    first: dict, second: dict
) -> None:
    # when
    result = auto_model._resolve_aliases_in_overrides(
        overrides={"yolov8n-640": first, "coco/3": second}
    )

    # then
    assert result == {"coco/3": first}


@pytest.mark.parametrize(
    "first, second",
    [
        ({"backend": ["onnx", "trt"]}, {"backend": ["onnx"]}),
        ({"backend": "onnx"}, {"backend": "onnx", "quantization": "fp16"}),
        ({"backend": "onnx"}, {"model_package_id": "onnx"}),
    ],
)
def test_overrides_declared_twice_for_one_model_with_different_meaning(
    first: dict, second: dict
) -> None:
    with pytest.raises(InvalidEnvironmentVariableError):
        _ = auto_model._resolve_aliases_in_overrides(
            overrides={"yolov8n-640": first, "coco/3": second}
        )
