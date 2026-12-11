import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from inference.core.models import auto_model
from inference.core.models.auto_model import AutoModel, InferenceModelsAutoModel

ROOT = Path(__file__).resolve().parents[5]


@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_model_has_no_overrides(
    from_pretrained_mock: mock.MagicMock,
) -> None:
    # given
    overrides = {"coco/3": {"backend": ["onnx"]}}

    # when
    with mock.patch.object(auto_model, "MODELS_AUTO_NEGOTIATION_OVERRIDES", overrides):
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
    with mock.patch.object(auto_model, "MODELS_AUTO_NEGOTIATION_OVERRIDES", overrides):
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
    with mock.patch.object(auto_model, "MODELS_AUTO_NEGOTIATION_OVERRIDES", overrides):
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
    with mock.patch.object(auto_model, "MODELS_AUTO_NEGOTIATION_OVERRIDES", {}):
        AutoModel.from_pretrained(model_id_or_path="coco/3", api_key="key")

    # then
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path="coco/3", api_key="key", backend=None
    )


@pytest.mark.parametrize("requested_model_id", ["yolov8n-640", "coco/3"])
@mock.patch.object(InferenceModelsAutoModel, "from_pretrained")
def test_from_pretrained_when_model_requested_by_alias_or_resolved_id(
    from_pretrained_mock: mock.MagicMock,
    requested_model_id: str,
) -> None:
    # given
    overrides = {"coco/3": {"backend": ["onnx"]}}

    # when
    with mock.patch.object(auto_model, "MODELS_AUTO_NEGOTIATION_OVERRIDES", overrides):
        AutoModel.from_pretrained(
            model_id_or_path=requested_model_id, backend=["trt", "onnx"]
        )

    # then - override applied, requested model ID forwarded unchanged
    from_pretrained_mock.assert_called_once_with(
        model_id_or_path=requested_model_id, backend=["onnx"]
    )


def _run_python(code: str, **environment: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "DISABLE_VERSION_CHECK": "True", **environment},
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize(
    "override_key, requested_model_id",
    [
        ("yolov8n-640", "yolov8n-640"),
        ("coco/3", "yolov8n-640"),
        ("yolov8n-640", "coco/3"),
        ("yolov26n-640", "yolo26n-640"),
    ],
)
def test_env_variable_reaches_inference_models_loader(
    override_key: str, requested_model_id: str
) -> None:
    # given
    code = (
        "import json\n"
        "from unittest import mock\n"
        "from inference.core.models.auto_model import AutoModel, InferenceModelsAutoModel\n"
        "with mock.patch.object(InferenceModelsAutoModel, 'from_pretrained') as loader:\n"
        f"    AutoModel.from_pretrained(model_id_or_path={requested_model_id!r}, backend=['trt', 'onnx'])\n"
        "print('LOADER_KWARGS=' + json.dumps(loader.call_args.kwargs))\n"
    )

    # when
    result = _run_python(
        code,
        MODELS_AUTO_NEGOTIATION_OVERRIDES=json.dumps(
            {override_key: {"backend": ["onnx"], "quantization": "fp16"}}
        ),
    )

    # then
    assert result.returncode == 0, result.stderr
    reported = [
        line for line in result.stdout.splitlines() if line.startswith("LOADER_KWARGS=")
    ]
    assert json.loads(reported[-1].split("=", 1)[1]) == {
        "model_id_or_path": requested_model_id,
        "backend": ["onnx"],
        "quantization": "fp16",
    }


def test_only_auto_model_module_imports_inference_models_auto_model() -> None:
    # given
    package_root = ROOT / "inference"
    allowed = package_root / "core" / "models" / "auto_model.py"

    # when
    offenders = []
    for path in package_root.rglob("*.py"):
        if path == allowed:
            continue
        source = path.read_text()
        if "AutoModel" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] == "inference_models"
                and any(alias.name == "AutoModel" for alias in node.names)
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")

    # then
    assert offenders == [], (
        "Import `AutoModel` from `inference.core.models.auto_model` - the one from "
        "`inference_models` ignores `MODELS_AUTO_NEGOTIATION_OVERRIDES`."
    )
