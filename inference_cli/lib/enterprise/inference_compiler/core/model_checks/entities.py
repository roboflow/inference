"""Schemas of the compilation results verification.

The verification runs the source ONNX package and the compiled TensorRT package
on the same images and compares the post-processed predictions. Tolerances are
expressed in the units of those predictions (IoU, confidence, pixels), and none
of them has a default: the config file must state every one.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field

Precision = Literal["fp32", "fp16"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DetectionsTolerance(StrictModel):
    """Tolerance for boxes of object detection models.

    A prediction is "confident" when its confidence is at least
    `confidence_threshold + confidence_margin`. Only confident predictions must
    have a counterpart: a prediction just above the threshold may legitimately
    fall below it in the other model.
    """

    confidence_threshold: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence threshold both models run with.",
    )
    confidence_margin: float = Field(
        ge=0.0,
        le=1.0,
        description="Predictions closer than this to the threshold are not required to match.",
    )
    min_box_iou: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest IoU of two boxes of the same class counted as the same object.",
    )
    max_confidence_difference: float = Field(
        ge=0.0,
        le=1.0,
        description="Highest allowed confidence difference of two matched predictions.",
    )
    min_matched_fraction: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest allowed fraction of confident predictions, of both models, that have a counterpart.",
    )


class InstanceSegmentationTolerance(DetectionsTolerance):
    min_mask_iou: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest allowed IoU of the masks of two matched predictions.",
    )


class KeyPointsTolerance(DetectionsTolerance):
    keypoint_confidence_threshold: float = Field(
        ge=0.0,
        le=1.0,
        description="Key points below this confidence in both predictions are not compared.",
    )
    max_keypoint_confidence_difference: float = Field(
        ge=0.0,
        le=1.0,
        description="Highest allowed confidence difference of two matched key points.",
    )
    max_keypoint_distance_px: float = Field(
        ge=0.0,
        description="Highest allowed distance, in pixels, of two matched key points.",
    )


class ClassificationTolerance(StrictModel):
    min_top_class_agreement: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest allowed fraction of images with the same top class.",
    )
    max_confidence_difference: float = Field(
        ge=0.0,
        le=1.0,
        description="Highest allowed difference of the confidence of any class.",
    )


class MultiLabelClassificationTolerance(StrictModel):
    max_confidence_difference: float = Field(
        ge=0.0,
        le=1.0,
        description="Highest allowed difference of the confidence of any class.",
    )


class SemanticSegmentationTolerance(StrictModel):
    min_pixel_agreement: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest allowed fraction of pixels of an image with the same class.",
    )
    min_class_iou: float = Field(
        ge=0.0,
        le=1.0,
        description="Lowest allowed IoU of the pixels of any class, counted over all images.",
    )


def is_image_url(location: str) -> bool:
    return location.startswith(("http://", "https://"))


def resolve_image_location(location: str, config_path: str) -> str:
    """Return the URL unchanged, or the absolute path of a local image.

    A relative path is relative to the directory of the config file, not to the
    working directory. The host (which mounts the files into the compilation
    container) and the container (which reads them) then agree on every path.
    """
    if is_image_url(location):
        return location
    config_directory = os.path.dirname(os.path.abspath(config_path))
    return os.path.normpath(
        os.path.join(config_directory, os.path.expanduser(location))
    )


class ResultsVerificationConfig(StrictModel):
    """Content of the JSON file passed with `--verification-config`.

    `tolerances` holds one object per compiled precision. Its fields depend on
    the verifier registered for the model (see `registry.py`), so they are
    validated once the model is known.
    """

    images: List[str] = Field(
        min_length=1,
        description="URLs or local paths of the images to run both models on. "
        "A relative path is relative to the directory of the config file.",
    )
    tolerances: Dict[Precision, Dict[str, Any]] = Field(
        description="Tolerance per compiled precision. Both `fp32` and `fp16` are required.",
    )


@dataclass(frozen=True)
class VerificationMetric:
    name: str
    value: float
    limit: float
    passed: bool

    def describe(self) -> str:
        status = "ok" if self.passed else "FAILED"
        return f"{self.name}: {self.value:.4f} (limit {self.limit:.4f}) - {status}"


@dataclass
class VerificationReport:
    metrics: List[VerificationMetric] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(metric.passed for metric in self.metrics)

    def describe(self) -> str:
        return "\n".join(metric.describe() for metric in self.metrics)


def at_least(name: str, value: float, limit: float) -> VerificationMetric:
    return VerificationMetric(
        name=name, value=value, limit=limit, passed=value >= limit
    )


def at_most(name: str, value: float, limit: float) -> VerificationMetric:
    return VerificationMetric(
        name=name, value=value, limit=limit, passed=value <= limit
    )
