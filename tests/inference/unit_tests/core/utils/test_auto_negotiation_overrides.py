import pytest

from inference.core.exceptions import InvalidEnvironmentVariableError
from inference.core.utils.auto_negotiation_overrides import (
    parse_models_auto_negotiation_overrides,
)


def test_parse_models_auto_negotiation_overrides_when_valid_value_given() -> None:
    # given
    value = (
        '{"yolov8n-640": {"backend": ["onnx", "trt"], "quantization": "fp16"}, '
        '"my-project/3": {"model_package_id": "abc"}, "other/1": {}}'
    )

    # when
    result = parse_models_auto_negotiation_overrides(value=value)

    # then
    assert result == {
        "yolov8n-640": {"backend": ["onnx", "trt"], "quantization": "fp16"},
        "my-project/3": {"model_package_id": "abc"},
        "other/1": {},
    }


@pytest.mark.parametrize(
    "value",
    [
        "not-a-json",
        '["yolov8n-640"]',
        '{"yolov8n-640": "onnx"}',
        '{"": {"backend": "onnx"}}',
        '{"yolov8n-640": {"device": "cpu"}}',
        '{"yolov8n-640": {"backend": "onxx"}}',
        '{"yolov8n-640": {"backend": ["onnx", "tensorrt"]}}',
        '{"yolov8n-640": {"backend": []}}',
        '{"yolov8n-640": {"backend": 1}}',
        '{"yolov8n-640": {"quantization": "fp8"}}',
        '{"yolov8n-640": {"quantization": ["fp16", 16]}}',
        '{"yolov8n-640": {"model_package_id": ""}}',
        '{"yolov8n-640": {"model_package_id": 7}}',
    ],
)
def test_parse_models_auto_negotiation_overrides_when_invalid_value_given(
    value: str,
) -> None:
    with pytest.raises(InvalidEnvironmentVariableError):
        _ = parse_models_auto_negotiation_overrides(value=value)
