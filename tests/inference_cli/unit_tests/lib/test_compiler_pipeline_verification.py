"""The compilation pipeline of one variant, with the engine build and the models faked.

    execute_compilation (fake)  ->  verify_model_package (real)  ->  install / upload (fake)
                                         |
                                         +-- verify_compilation_results (real)
                                                 |
                                                 +-- _predict (fake: one number per package)

A pipeline that skips the verification installs a package these tests expect to
be refused.
"""

import json
import os
import sys
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import BaseModel

from inference_cli.lib.enterprise.inference_compiler.adapters.models_service import (
    ModelPackageRegistrationResponse,
)
from inference_cli.lib.enterprise.inference_compiler.core.compilation_handlers import (
    default,
    utils,
)
from inference_cli.lib.enterprise.inference_compiler.core.entities import (
    PlatformRegistrationPolicy,
    TRTConfig,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks import (
    registry,
    results_verification,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    KeyPointsTolerance,
    VerificationReport,
    at_most,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.registry import (
    PredictionsVerifier,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.results_verification import (
    ResultsVerification,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    CompilationResultsMismatchError,
)

REFERENCE_OUTPUT = 1.0


class DifferenceTolerance(BaseModel):
    max_difference: float


class Pipeline:
    """One variant pipeline with fakes around the real verification."""

    def __init__(self, tmp_path, monkeypatch, compiled_output: float, registered: bool):
        self.client = MagicMock()
        self.install = MagicMock(return_value=("localtrt-1", str(tmp_path / "local")))
        self.upload = MagicMock(return_value=True)
        self.tmp_path = tmp_path
        package_dir = tmp_path / "onnx-package"
        package_dir.mkdir()
        self.local_files = {
            "weights.onnx": str(package_dir / "weights.onnx"),
            "inference_config.json": str(package_dir / "inference_config.json"),
            "class_names.txt": str(package_dir / "class_names.txt"),
        }
        (package_dir / "weights.onnx").write_bytes(b"onnx")
        (package_dir / "class_names.txt").write_text("a\n")
        (package_dir / "inference_config.json").write_text(
            json.dumps({"network_input": {}})
        )
        engine_path = tmp_path / "engine.plan"
        engine_path.write_bytes(b"engine")
        registration = (
            ModelPackageRegistrationResponse(
                modelId="project/1", modelPackageId="package-1", filesUploadSpecs=[]
            )
            if registered
            else None
        )
        monkeypatch.setattr(
            default,
            "execute_compilation",
            lambda **kwargs: (
                str(engine_path),
                TRTConfig(static_batch_size=1),
                object(),
                registration,
            ),
        )
        monkeypatch.setattr(
            default, "local_package_id_for_manifest", lambda manifest: "localtrt-1"
        )
        monkeypatch.setattr(default, "install_compiled_trt_package", self.install)
        monkeypatch.setattr(
            default, "register_default_model_package_artefacts", self.upload
        )
        monkeypatch.setattr(
            results_verification,
            "_predict",
            lambda package_dir_, verification, tolerance: [
                (
                    REFERENCE_OUTPUT
                    if package_dir_ == str(package_dir)
                    else compiled_output
                )
            ],
        )

    def run(self, precision: str = "fp32"):
        return default.compile_and_register_default_model_trt_variant(
            models_service_client=self.client,
            model_metadata=SimpleNamespace(
                model_id="project/1",
                model_architecture="yolov8",
                task_type="object-detection",
                model_variant=None,
            ),
            compilation_directory=str(self.tmp_path / "compilation"),
            local_files=self.local_files,
            training_size=(64, 64),
            precision=precision,
            workspace_size_gb=1,
            platform_registration=PlatformRegistrationPolicy.REQUIRED,
            results_verification=ResultsVerification(
                images=[np.zeros((8, 8, 3), dtype=np.uint8)],
                verifier=PredictionsVerifier(
                    tolerance_schema=DifferenceTolerance,
                    predict=lambda *_: None,
                    compare=lambda reference, compiled, tolerance: VerificationReport(
                        metrics=[
                            at_most(
                                "difference",
                                abs(reference[0] - compiled[0]),
                                tolerance.max_difference,
                            )
                        ]
                    ),
                ),
                tolerances={
                    "fp32": DifferenceTolerance(max_difference=0.01),
                    "fp16": DifferenceTolerance(max_difference=0.1),
                },
            ),
        )


@pytest.mark.parametrize(
    "policy, registration_fails",
    [
        (PlatformRegistrationPolicy.DISABLED, False),
        (PlatformRegistrationPolicy.OPTIONAL, True),
        (PlatformRegistrationPolicy.OPTIONAL, False),
        (PlatformRegistrationPolicy.REQUIRED, False),
    ],
)
def test_local_compile_skips_remote_timing_cache(
    tmp_path, monkeypatch, policy, registration_fails
) -> None:
    gpu = SimpleNamespace(
        gpu_devices=["Orin"],
        gpu_devices_cc=["8.7"],
        cuda_version="12.6",
        trt_version="10.3",
        driver_version="540",
        l4t_version="36.4",
        jetson_type="Orin",
    )
    monkeypatch.setattr(utils, "x_ray_runtime_environment", lambda: gpu)
    builder = MagicMock()
    builder.get_static_batch_size_of_input.return_value = 1
    monkeypatch.setitem(
        sys.modules,
        f"{utils.__package__}.engine_builder",
        SimpleNamespace(EngineBuilder=lambda workspace: builder),
    )
    client = MagicMock()
    if registration_fails:
        client.register_model_package.side_effect = TimeoutError()

    _, _, _, registration = utils.execute_compilation(
        models_service_client=client,
        model_id="project/1",
        model_architecture="yolov8",
        task_type="object-detection",
        model_variant=None,
        file_handles_to_register=["engine.plan"],
        compilation_directory=str(tmp_path),
        onnx_path=str(tmp_path / "weights.onnx"),
        precision="fp32",
        model_input_size=(64, 64),
        workspace_size_gb=1,
        platform_registration=policy,
    )

    builder.create_engine.assert_called_once()
    if policy == PlatformRegistrationPolicy.DISABLED or registration_fails:
        assert registration is None
        builder.set_timing_cache_manager.assert_not_called()
        if registration_fails:
            client.register_model_package.assert_called_once()
        else:
            assert not client.mock_calls
    else:
        assert registration is client.register_model_package.return_value
        builder.set_timing_cache_manager.assert_called_once()


def test_pipeline_installs_and_uploads_a_package_that_matches(
    tmp_path, monkeypatch
) -> None:
    # given
    pipeline = Pipeline(tmp_path, monkeypatch, compiled_output=1.005, registered=True)

    # when
    result = pipeline.run()

    # then
    assert result.compiled and result.installed_local and result.uploaded_sealed
    pipeline.install.assert_called_once()
    pipeline.upload.assert_called_once()
    pipeline.client.delete_model_package.assert_not_called()


def test_pipeline_refuses_a_package_that_differs(tmp_path, monkeypatch) -> None:
    # given
    pipeline = Pipeline(tmp_path, monkeypatch, compiled_output=1.5, registered=True)

    # when
    with pytest.raises(CompilationResultsMismatchError, match="difference"):
        pipeline.run()

    # then
    pipeline.install.assert_not_called()
    pipeline.upload.assert_not_called()
    pipeline.client.delete_model_package.assert_called_once_with(
        model_id="project/1", model_package_id="package-1"
    )


def test_pipeline_applies_the_tolerance_of_the_compiled_precision(
    tmp_path, monkeypatch
) -> None:
    # given
    # A difference of 0.05 is inside the fp16 limit (0.1), outside the fp32 one (0.01).
    pipeline = Pipeline(tmp_path, monkeypatch, compiled_output=1.05, registered=True)

    # when
    fp16_result = pipeline.run(precision="fp16")
    with pytest.raises(CompilationResultsMismatchError):
        pipeline.run(precision="fp32")

    # then
    assert fp16_result.installed_local
    pipeline.install.assert_called_once()


def test_pipeline_without_registration_refuses_a_package_that_differs(
    tmp_path, monkeypatch
) -> None:
    # given
    pipeline = Pipeline(tmp_path, monkeypatch, compiled_output=1.5, registered=False)

    # when
    with pytest.raises(CompilationResultsMismatchError):
        pipeline.run()

    # then
    pipeline.install.assert_not_called()
    pipeline.client.delete_model_package.assert_not_called()


class FakeTensor:
    """The part of a torch tensor the verifiers use."""

    def __init__(self, values: Any):
        self.values = np.asarray(values)

    def cpu(self) -> "FakeTensor":
        return self

    def float(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.values


class FakeKeyPointsModel:
    def __init__(self) -> None:
        self.call_kwargs: Optional[dict] = None

    def __call__(self, image: np.ndarray, **kwargs) -> tuple:
        self.call_kwargs = kwargs
        key_points = SimpleNamespace(
            xy=FakeTensor([[[10, 10], [20, 20]]]),
            confidence=FakeTensor([[0.9, 0.2]]),
            class_id=FakeTensor([0]),
            detection_confidence=None,
        )
        detections = SimpleNamespace(
            xyxy=FakeTensor([[0, 0, 30, 30]]), confidence=FakeTensor([0.8])
        )
        return [key_points], [detections]


def test_key_points_prediction_switches_off_the_key_point_threshold_of_the_model() -> (
    None
):
    # given
    model = FakeKeyPointsModel()
    tolerance = KeyPointsTolerance(
        confidence_threshold=0.4,
        confidence_margin=0.1,
        min_box_iou=0.9,
        max_confidence_difference=0.05,
        min_matched_fraction=1.0,
        keypoint_confidence_threshold=0.5,
        max_keypoint_distance_px=2.0,
        max_keypoint_confidence_difference=0.05,
    )

    # when
    prediction = registry.predict_key_points(
        model, np.zeros((8, 8, 3), dtype=np.uint8), tolerance
    )

    # then
    assert model.call_kwargs == {"confidence": 0.4, "key_points_threshold": 0.0}
    assert prediction.keypoints_confidence.tolist() == [[0.9, 0.2]]


def test_semantic_segmentation_prediction_keeps_the_pixel_confidence() -> None:
    # given
    result = SimpleNamespace(
        segmentation_map=FakeTensor([[0, 1]]), confidence=FakeTensor([[0.7, np.nan]])
    )

    # when
    prediction = registry.predict_semantic_segmentation(
        lambda image: [result], np.zeros((1, 2, 3), dtype=np.uint8), None
    )

    # then
    assert prediction.class_id.tolist() == [[0, 1]]
    assert np.isnan(prediction.confidence[0, 1])
