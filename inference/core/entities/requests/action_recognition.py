from typing import Annotated, Any, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from inference.core.entities.requests.inference import BaseRequest


class InferenceRequestVideo(BaseModel):
    """Video data for an inference request.

    Prefer a URL. Base64 grows the clip by a third, and the whole request is
    held in memory before the clip reaches disk, so gateways reject a large
    one. Base64 suits a short clip and a quick test.

    Attributes:
        type (str): The type of video data provided, one of 'url' or 'base64'.
        value (Optional[Any]): Video data corresponding to the video type.
    """

    type: str = Field(
        examples=["url"],
        description=(
            "The type of video data provided, one of 'url' or 'base64'. Prefer "
            "'url': base64 grows the clip by a third and holds the whole "
            "request in memory, which gateways reject above a few megabytes."
        ),
    )
    value: Optional[Any] = Field(
        None,
        examples=["https://example.com/clip.mp4"],
        description="Video data corresponding to the video type",
    )


class ActionRecognitionInferenceRequest(BaseRequest):
    """Request for action recognition over a video clip.

    Attributes:
        model_id (str): The model to classify with.
        video (InferenceRequestVideo): The clip to classify.
        include_sample_spans (bool): Return the accepted model spans before
            rounding and merging when the clip maps one to one to a window.
        class_filter (Optional[List[str]]): The subset of a fine-tuned
            model's classes to report. A zero-shot model answers in its own
            words and ignores this.
    """

    model_id: str = Field(
        examples=["workspace/action-recognition-1"],
        description="The model to classify with",
    )
    video: InferenceRequestVideo
    confidence: Optional[
        Union[Annotated[float, Field(ge=0, le=1)], Literal["best", "default"]]
    ] = Field(
        default=None,
        examples=[0.5, "best", "default"],
        description=(
            'Candidate threshold before merging. "best" uses model-eval thresholds, '
            '"default" or absent uses the model built-in, or pass a float.'
        ),
    )
    include_candidates: bool = Field(
        default=False,
        description="Return unmerged scored candidates for threshold evaluation",
    )
    include_sample_spans: bool = Field(
        default=False,
        description=(
            "Return thresholded model spans before rounding or merging when a "
            "single window samples every clip frame exactly once, in order."
        ),
    )
    class_filter: Optional[List[str]] = Field(
        None,
        examples=[["entering", "leaving"]],
        description=(
            "The subset of a fine-tuned model's classes to report. A "
            "zero-shot model answers in its own words and ignores this."
        ),
    )
