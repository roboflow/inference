import json
import os
import subprocess
import sys
from pathlib import Path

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

    # then - keys hold resolved model IDs
    assert result == {
        "coco/3": {"backend": ["onnx", "trt"], "quantization": "fp16"},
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


@pytest.mark.parametrize(
    "first, second",
    [
        ({"backend": ["onnx"]}, {"backend": ["onnx"]}),
        ({"backend": "onnx"}, {"backend": ["onnx"]}),
        ({"backend": ["onnx", "trt"]}, {"backend": ["trt", "onnx"]}),
        ({"backend": "onnx", "quantization": None}, {"backend": "onnx"}),
    ],
)
@pytest.mark.parametrize(
    "keys", [("yolov8n-640", "coco/3"), ("yolov26n-640", "yolo26n-640")]
)
def test_parse_models_auto_negotiation_overrides_when_keys_name_one_model_with_the_same_meaning(
    keys: tuple, first: dict, second: dict
) -> None:
    # given
    value = json.dumps({keys[0]: first, keys[1]: second})

    # when
    result = parse_models_auto_negotiation_overrides(value=value)

    # then
    assert len(result) == 1


@pytest.mark.parametrize(
    "first, second",
    [
        ({"backend": ["onnx"]}, {"backend": ["trt"]}),
        ({"backend": ["onnx", "trt"]}, {"backend": ["onnx"]}),
        ({"backend": "onnx"}, {"backend": "onnx", "quantization": "fp16"}),
        ({"backend": "onnx"}, {"model_package_id": "onnx"}),
    ],
)
def test_parse_models_auto_negotiation_overrides_when_keys_name_one_model_with_different_meaning(
    first: dict, second: dict
) -> None:
    # given
    value = json.dumps({"yolov8n-640": first, "coco/3": second})

    # when
    with pytest.raises(InvalidEnvironmentVariableError):
        _ = parse_models_auto_negotiation_overrides(value=value)


ROOT = Path(__file__).resolve().parents[5]


def _import_env(value: str, use_inference_models: str) -> subprocess.CompletedProcess:
    code = (
        "import json, inference.core.env as env; "
        "print('OVERRIDES=' + json.dumps(env.MODELS_AUTO_NEGOTIATION_OVERRIDES))"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={
            **os.environ,
            "DISABLE_VERSION_CHECK": "True",
            "USE_INFERENCE_MODELS": use_inference_models,
            "MODELS_AUTO_NEGOTIATION_OVERRIDES": value,
        },
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize("use_inference_models", ["True", "False"])
@pytest.mark.parametrize(
    "value",
    [
        '{"yolov8n-640": {"backend": ["onnx"]}, "coco/3": {"backend": ["trt"]}}',
        '{"yolov8n-640": {"backend": "onxx"}}',
        "not-a-json",
    ],
)
def test_importing_env_fails_when_overrides_are_invalid_or_conflicting(
    value: str, use_inference_models: str
) -> None:
    # when
    result = _import_env(value=value, use_inference_models=use_inference_models)

    # then
    assert result.returncode != 0
    assert "MODELS_AUTO_NEGOTIATION_OVERRIDES" in result.stderr


@pytest.mark.parametrize("use_inference_models", ["True", "False"])
def test_importing_env_exposes_overrides_keyed_by_resolved_model_ids(
    use_inference_models: str,
) -> None:
    # when
    result = _import_env(
        value='{"yolov8n-640": {"backend": ["onnx"]}, "my-project/3": {"model_package_id": "abc"}}',
        use_inference_models=use_inference_models,
    )

    # then
    assert result.returncode == 0, result.stderr
    reported = [
        line for line in result.stdout.splitlines() if line.startswith("OVERRIDES=")
    ]
    assert json.loads(reported[-1].split("=", 1)[1]) == {
        "coco/3": {"backend": ["onnx"]},
        "my-project/3": {"model_package_id": "abc"},
    }
