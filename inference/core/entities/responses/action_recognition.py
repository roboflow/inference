from typing import Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from inference.core.entities.responses.inference import InferenceResponse
from inference.core.workflows.core_steps.models.roboflow.action_recognition.entities import (  # noqa: F401
    ActionRecognitionPrediction,
)


class ActionRecognitionSampleSpan(BaseModel):
    """One accepted model prediction in the submitted window's sample coordinates."""

    model_config = ConfigDict(from_attributes=True)

    start_frame_idx: Union[int, float] = Field(
        description="Start in zero-based sample coordinates.", examples=[0.5]
    )
    end_frame_idx: Union[int, float] = Field(
        description="End in zero-based sample coordinates.", examples=[1.5]
    )
    class_name: str = Field(description="Predicted action class.", examples=["walk"])
    confidence: Optional[float] = Field(
        default=None, description="Model score, if any."
    )
    end_exclusive: bool = Field(
        default=False,
        description="True for half-open spans. Otherwise the end index is inclusive.",
    )


class ActionRecognitionInferenceResponse(InferenceResponse):
    """Classified ranges covering one clip.

    Frame indices count from the first frame of the submitted clip, so a
    caller converts them to seconds with ``source_fps``.
    """

    timeline: List[ActionRecognitionPrediction] = Field(
        description="Classified frame ranges, which can overlap"
    )
    source_fps: float = Field(description="Frames per second of the clip")
    frame_count: int = Field(description="Frames the clip holds")
    windows_classified: int = Field(description="Model calls the clip was cut into")
    span_semantics: Literal["instances", "class_union"] = "instances"
    confidence_threshold: Optional[float] = Field(
        default=None,
        description="Uniform confidence threshold; null for per-class thresholds or unscored models",
    )
    per_class_confidence_thresholds: Optional[Dict[str, float]] = Field(
        default=None,
        description="Effective class-specific thresholds when model-eval recommendations apply",
    )
    candidates: Optional[List[ActionRecognitionPrediction]] = None
    sample_spans: Optional[List[ActionRecognitionSampleSpan]] = Field(
        default=None,
        description=(
            "Unmerged predictions after thresholding, in model sample coordinates. "
            "Only returned on request for a single window sampling each clip "
            "frame exactly once, in order. An empty list means no predictions."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_unrequested_sample_spans(self, handler: SerializerFunctionWrapHandler):
        # Keep the existing response keys, including any legacy nulls.
        result = handler(self)
        if self.sample_spans is None:
            result.pop("sample_spans", None)

        return result
