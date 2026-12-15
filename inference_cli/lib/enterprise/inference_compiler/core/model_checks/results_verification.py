"""Verification of a compiled TensorRT package against its ONNX source.

config file ──► ResultsVerification (images loaded, tolerances validated)
                      │
for each compiled variant (fp32, fp16):
    reference predictions = ONNX package on every image
    compiled predictions  = TensorRT package on every image
    report = verifier.compare(reference, compiled, tolerance of the variant)
    report failed ──► CompilationResultsMismatchError
"""

import gc
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np
import requests
from pydantic import BaseModel, ValidationError

from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    ResultsVerificationConfig,
    VerificationReport,
    is_image_url,
    resolve_image_location,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.registry import (
    PredictionsVerifier,
    resolve_predictions_verifier,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    CompilationResultsMismatchError,
    ModelVerificationError,
    VerificationConfigError,
)
from inference_cli.lib.enterprise.inference_compiler.utils.file_system import read_json

logger = logging.getLogger("inference_cli.inference_compiler")

IMAGE_DOWNLOAD_TIMEOUT_SECONDS = 30
REQUIRED_PRECISIONS = ("fp32", "fp16")


@dataclass(frozen=True)
class ResultsVerification:
    """A verification config resolved for one model."""

    images: List[np.ndarray]
    verifier: PredictionsVerifier
    tolerances: Dict[str, BaseModel]


def load_results_verification_config(path: str) -> ResultsVerificationConfig:
    """Read the config file. Local image paths come back absolute.

    Relative paths are resolved against the directory of the config file, see
    `resolve_image_location`.
    """
    try:
        config = ResultsVerificationConfig.model_validate(read_json(path=path))
    except (OSError, ValueError, ValidationError) as error:
        raise VerificationConfigError(
            f"Could not read verification config '{path}': {error}"
        ) from error
    return config.model_copy(
        update={
            "images": [
                resolve_image_location(location=image, config_path=path)
                for image in config.images
            ]
        }
    )


def prepare_results_verification(
    config: ResultsVerificationConfig,
    model_architecture: str,
    task_type: str,
) -> ResultsVerification:
    """Resolve the config for a model: pick the verifier, validate, load images.

    Raises:
        VerificationConfigError: When the model has no verifier, a tolerance is
            missing or invalid, or an image cannot be loaded.
    """
    verifier = resolve_predictions_verifier(
        model_architecture=model_architecture, task_type=task_type
    )
    tolerances = {}
    for precision in REQUIRED_PRECISIONS:
        if precision not in config.tolerances:
            raise VerificationConfigError(
                f"Verification config has no tolerance for precision '{precision}'."
            )
        try:
            tolerances[precision] = verifier.tolerance_schema.model_validate(
                config.tolerances[precision]
            )
        except ValidationError as error:
            raise VerificationConfigError(
                f"Invalid '{precision}' tolerance for task type '{task_type}': {error}"
            ) from error
    return ResultsVerification(
        images=[load_image(reference=reference) for reference in config.images],
        verifier=verifier,
        tolerances=tolerances,
    )


def load_image(reference: str) -> np.ndarray:
    """Load an image, in BGR, from a URL or a local path."""
    try:
        if is_image_url(reference):
            response = requests.get(reference, timeout=IMAGE_DOWNLOAD_TIMEOUT_SECONDS)
            response.raise_for_status()
            image = cv2.imdecode(
                np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        else:
            image = cv2.imread(reference, cv2.IMREAD_COLOR)
    except Exception as error:
        raise VerificationConfigError(
            f"Could not load verification image '{reference}': {error}"
        ) from error
    if image is None:
        raise VerificationConfigError(
            f"Could not decode verification image '{reference}'."
        )
    return image


def verify_compilation_results(
    reference_package_dir: str,
    compiled_package_dir: str,
    precision: str,
    verification: ResultsVerification,
) -> VerificationReport:
    """Compare predictions of the compiled package with its ONNX source.

    Args:
        reference_package_dir: Directory of the ONNX package the engine was built from.
        compiled_package_dir: Directory of the assembled TensorRT package.
        precision: Precision of the compiled variant; selects the tolerance.
        verification: The resolved verification config.

    Returns:
        The report with every measured metric.

    Raises:
        CompilationResultsMismatchError: When a metric is outside its tolerance.
        ModelVerificationError: When a model fails to load or run.
    """
    tolerance = verification.tolerances[precision]
    reference = _predict(reference_package_dir, verification, tolerance)
    compiled = _predict(compiled_package_dir, verification, tolerance)
    report = verification.verifier.compare(reference, compiled, tolerance)
    logger.info("Compilation results (%s):\n%s", precision, report.describe())
    if not report.passed:
        raise CompilationResultsMismatchError(
            f"Predictions of the compiled {precision} model differ from the ONNX "
            f"model beyond the configured tolerance:\n{report.describe()}"
        )
    return report


def _predict(
    package_dir: str, verification: ResultsVerification, tolerance: BaseModel
) -> List[Any]:
    from inference_models import AutoModel

    try:
        model = AutoModel.from_pretrained(model_id_or_path=package_dir)
    except Exception as error:
        raise ModelVerificationError(
            f"Could not load model package {os.path.basename(package_dir)} for verification"
        ) from error
    try:
        return [
            verification.verifier.predict(model, image, tolerance)
            for image in verification.images
        ]
    except Exception as error:
        raise ModelVerificationError(
            "Could not run a model on the verification images"
        ) from error
    finally:
        del model
        gc.collect()
