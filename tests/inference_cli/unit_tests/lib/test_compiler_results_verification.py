import json

import cv2
import numpy as np
import pytest
from pydantic import BaseModel

from inference_cli.lib.enterprise.inference_compiler.cli import core as cli_core
from inference_cli.lib.enterprise.inference_compiler.cli.core import (
    build_container_command,
    build_verification_volumes,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks import (
    registry,
    results_verification,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    DetectionsTolerance,
    ResultsVerificationConfig,
    VerificationReport,
    at_most,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.registry import (
    PredictionsVerifier,
    register_predictions_verifier,
    resolve_predictions_verifier,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.results_verification import (
    ResultsVerification,
    load_results_verification_config,
    prepare_results_verification,
    verify_compilation_results,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    CompilationResultsMismatchError,
    VerificationConfigError,
)

DETECTION_TOLERANCE = {
    "confidence_threshold": 0.4,
    "confidence_margin": 0.1,
    "min_box_iou": 0.9,
    "max_confidence_difference": 0.05,
    "min_matched_fraction": 1.0,
}


def write_image(path) -> str:
    cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    return str(path)


def write_config(tmp_path, **content) -> str:
    path = tmp_path / "verification.json"
    path.write_text(json.dumps(content))
    return str(path)


def test_config_is_loaded_from_json(tmp_path) -> None:
    path = write_config(
        tmp_path,
        images=["https://example.com/a.jpg"],
        tolerances={"fp32": DETECTION_TOLERANCE, "fp16": DETECTION_TOLERANCE},
    )

    config = load_results_verification_config(path=path)

    assert config.images == ["https://example.com/a.jpg"]


@pytest.mark.parametrize(
    "content",
    [
        {"tolerances": {"fp32": {}, "fp16": {}}},  # no images
        {"images": [], "tolerances": {"fp32": {}, "fp16": {}}},  # empty images
        {"images": ["a.jpg"]},  # no tolerances
        {"images": ["a.jpg"], "tolerances": {"int8": {}}},  # unknown precision
        {"images": ["a.jpg"], "tolerances": {}, "unknown": 1},  # unknown field
    ],
)
def test_invalid_config_is_rejected(tmp_path, content) -> None:
    with pytest.raises(VerificationConfigError):
        load_results_verification_config(path=write_config(tmp_path, **content))


def test_missing_config_file_is_rejected(tmp_path) -> None:
    with pytest.raises(VerificationConfigError):
        load_results_verification_config(path=str(tmp_path / "missing.json"))


def test_prepare_validates_tolerances_with_the_task_schema(tmp_path) -> None:
    config = ResultsVerificationConfig(
        images=[write_image(tmp_path / "a.png")],
        tolerances={"fp32": DETECTION_TOLERANCE, "fp16": DETECTION_TOLERANCE},
    )

    verification = prepare_results_verification(
        config=config, model_architecture="yolov8", task_type="object-detection"
    )

    assert isinstance(verification.tolerances["fp16"], DetectionsTolerance)
    assert verification.images[0].shape == (8, 8, 3)


def test_prepare_requires_every_tolerance_field(tmp_path) -> None:
    incomplete = {k: v for k, v in DETECTION_TOLERANCE.items() if k != "min_box_iou"}
    config = ResultsVerificationConfig(
        images=[write_image(tmp_path / "a.png")],
        tolerances={"fp32": DETECTION_TOLERANCE, "fp16": incomplete},
    )

    with pytest.raises(VerificationConfigError, match="min_box_iou"):
        prepare_results_verification(
            config=config, model_architecture="yolov8", task_type="object-detection"
        )


def test_prepare_requires_tolerance_for_both_precisions(tmp_path) -> None:
    config = ResultsVerificationConfig(
        images=[write_image(tmp_path / "a.png")],
        tolerances={"fp32": DETECTION_TOLERANCE},
    )

    with pytest.raises(VerificationConfigError, match="fp16"):
        prepare_results_verification(
            config=config, model_architecture="yolov8", task_type="object-detection"
        )


def test_prepare_rejects_task_without_verifier(tmp_path) -> None:
    config = ResultsVerificationConfig(
        images=[write_image(tmp_path / "a.png")],
        tolerances={"fp32": {}, "fp16": {}},
    )

    with pytest.raises(VerificationConfigError, match="not supported"):
        prepare_results_verification(
            config=config, model_architecture="some", task_type="depth-estimation"
        )


def test_prepare_rejects_unreadable_image(tmp_path) -> None:
    config = ResultsVerificationConfig(
        images=[str(tmp_path / "missing.png")],
        tolerances={"fp32": DETECTION_TOLERANCE, "fp16": DETECTION_TOLERANCE},
    )

    with pytest.raises(VerificationConfigError, match="missing.png"):
        prepare_results_verification(
            config=config, model_architecture="yolov8", task_type="object-detection"
        )


def test_architecture_verifier_replaces_the_task_default(monkeypatch) -> None:
    monkeypatch.setattr(registry, "ARCHITECTURE_VERIFIERS", {})

    class OwnTolerance(BaseModel):
        max_difference: float

    own = PredictionsVerifier(
        tolerance_schema=OwnTolerance, predict=lambda *_: None, compare=lambda *_: None
    )
    register_predictions_verifier("my-arch", "object-detection", own)

    assert resolve_predictions_verifier("my-arch", "object-detection") is own
    assert (
        resolve_predictions_verifier("yolov8", "object-detection")
        is registry.DEFAULT_VERIFIERS["object-detection"]
    )


class DifferenceTolerance(BaseModel):
    max_difference: float


def fake_verification(monkeypatch, outputs: dict) -> ResultsVerification:
    """Verification whose "models" are the package directory names."""
    monkeypatch.setattr(
        results_verification,
        "_predict",
        lambda package_dir, verification, tolerance: [outputs[package_dir]],
    )
    return ResultsVerification(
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
    )


def test_verification_uses_the_tolerance_of_the_compiled_precision(monkeypatch) -> None:
    verification = fake_verification(monkeypatch, {"onnx": 1.0, "trt": 1.05})

    report = verify_compilation_results(
        reference_package_dir="onnx",
        compiled_package_dir="trt",
        precision="fp16",
        verification=verification,
    )

    assert report.passed
    with pytest.raises(CompilationResultsMismatchError, match="difference"):
        verify_compilation_results(
            reference_package_dir="onnx",
            compiled_package_dir="trt",
            precision="fp32",
            verification=verification,
        )


def test_container_gets_config_and_local_images_mounted_read_only(
    tmp_path, monkeypatch
) -> None:
    shared = tmp_path / "shared"
    monkeypatch.setattr(cli_core, "CONTAINER_SHARED_DIRECTORY", f"{shared}/")
    image = write_image(tmp_path / "a.png")
    config = write_config(
        tmp_path,
        images=[image, "https://example.com/b.jpg", str(shared / "c.png")],
        tolerances={},
    )

    volumes = build_verification_volumes(verification_config_path=config)

    assert volumes == {
        config: {"bind": config, "mode": "ro"},
        image: {"bind": image, "mode": "ro"},
    }
    assert build_verification_volumes(verification_config_path=None) == {}


def test_container_command_passes_the_config_path(tmp_path) -> None:
    config = write_config(tmp_path, images=["a"], tolerances={})

    command = build_container_command(
        model_id="project/1", verification_config_path=config
    )

    assert command.endswith(f" --verification-config {config}")
    assert "--verification-config" not in build_container_command(model_id="project/1")


@pytest.mark.parametrize("exit_code, fails", [(0, False), (1, True)])
def test_run_compilation_in_container_fails_when_container_fails(
    monkeypatch: pytest.MonkeyPatch, exit_code: int, fails: bool
) -> None:
    # given
    from unittest import mock

    import docker
    from inference_cli.lib.enterprise.inference_compiler.errors import (
        InferenceCompilerError,
    )

    container = mock.MagicMock()
    container.logs.return_value = [b"log line\n"]
    container.wait.return_value = {"StatusCode": exit_code}
    docker_client = mock.MagicMock()
    docker_client.containers.run.return_value = container
    monkeypatch.setattr(docker, "from_env", lambda: docker_client)
    monkeypatch.setattr(cli_core, "pull_image", lambda *args, **kwargs: None)

    def run() -> None:
        cli_core.run_compilation_in_container(
            model_id="project/1",
            api_key="key",
            console=mock.MagicMock(),
            image="roboflow/roboflow-inference-server-gpu:test",
        )

    # when / then
    if fails:
        with pytest.raises(InferenceCompilerError):
            run()
    else:
        run()


def test_build_container_command_passes_disabled_platform_registration() -> None:
    # when
    enabled = cli_core.build_container_command(model_id="project/1")
    disabled = cli_core.build_container_command(
        model_id="project/1", platform_registration=False
    )

    # then
    assert "--no-platform-registration" not in enabled
    assert disabled.endswith(" --no-platform-registration")


def test_timing_cache_manager_does_not_upload_when_read_only() -> None:
    # given
    from unittest import mock

    from inference_cli.lib.enterprise.inference_compiler.core.compilation_handlers.timing_cache_manager import (
        TimingCacheManager,
    )

    models_service_client = mock.MagicMock()
    manager = TimingCacheManager.init(
        models_service_client=models_service_client,
        compilation_features={"precision": "fp16"},
        read_only=True,
    )

    # when
    manager.save_cache_for_features(cache=b"cache")

    # then
    models_service_client.register_private_trt_timing_cache.assert_not_called()


def test_relative_image_path_is_relative_to_the_config_file(
    tmp_path, monkeypatch
) -> None:
    # given - the command runs from another directory than the config
    config_directory = tmp_path / "configs"
    (config_directory / "fixtures").mkdir(parents=True)
    image = write_image(config_directory / "fixtures" / "cat.png")
    config = write_config(
        config_directory,
        images=["fixtures/cat.png", "https://example.com/b.jpg"],
        tolerances={"fp32": DETECTION_TOLERANCE, "fp16": DETECTION_TOLERANCE},
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(cli_core, "CONTAINER_SHARED_DIRECTORY", "/no-such-dir/")

    # when
    volumes = build_verification_volumes(verification_config_path=config)
    loaded = load_results_verification_config(path=config)
    verification = prepare_results_verification(
        config=loaded.model_copy(update={"images": loaded.images[:1]}),
        model_architecture="yolov8",
        task_type="object-detection",
    )

    # then - the host mounts exactly the file the reader opens
    assert loaded.images == [image, "https://example.com/b.jpg"]
    assert set(volumes) == {config, image}
    assert verification.images[0].shape == (8, 8, 3)
