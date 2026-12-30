"""Rate limiting on the observation, media or capture timeline."""

from fractions import Fraction
from typing import Any, List, Literal, Optional, Tuple

from pydantic import Field

from roboflow_workflows.v2.blocks.control._shared.routing import (
    Lane,
    _lane_of,
    _video_time_of,
)
from roboflow_workflows.v2.blocks.control.rate_limiter.v1 import RateLimiterBlock
from roboflow_workflows.v2.data.batch import TimeSpan
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.engine.declaration import Ref, Select


class RateLimiterV2Block(RateLimiterBlock):
    """Gate steps on elapsed time using the selected input's timeline."""

    type = "roboflow_core/rate_limiter@v2"
    metadata = {"name": "Rate Limiter", "section": "flow_control"}

    class Params(RateLimiterBlock.Params):
        depends_on: Ref(allow_none=True) = Field(
            description="Predecessor providing source and time unless a reference frame is supplied.",
            examples=["$steps.model.predictions"],
        )
        video_reference_image: Optional[Ref(IMAGE_KIND)] = Field(
            default=None,
            description="Frame providing the source, timing context and recording metadata.",
            examples=["$inputs.image"],
        )
        clock: Literal["auto", "observation", "media", "capture"] = Field(
            default="auto",
            description=(
                "Auto uses media time or frame number / FPS for known recordings, "
                "otherwise observation time. Explicit media and capture require "
                "timestamps from the source."
            ),
            examples=["auto", "observation"],
        )

    def run(
        self,
        *,
        cooldown_seconds: float,
        depends_on: Any,
        next_steps: List[str],
        video_reference_image: Optional[ImageData],
        scope: str,
        max_sources: int,
        clock: str,
    ) -> Select:
        """Continue when the selected clock reaches the cooldown boundary."""
        field = (
            "depends_on" if video_reference_image is None else "video_reference_image"
        )
        image = video_reference_image
        if image is None and isinstance(depends_on, ImageData):
            image = depends_on

        lane: Lane = ("global",)
        if scope == "source":
            lane = _lane_of(image, block=self, field=field)

        with self._lock:
            clock_id, now = self._resolve_time(image, field=field, clock=clock)
            decision = self._admit(
                lane,
                clock_id=clock_id,
                now=now,
                cooldown_seconds=cooldown_seconds,
                max_sources=max_sources,
                next_steps=next_steps,
            )

        return decision

    def _resolve_time(
        self, image: Optional[ImageData], *, field: str, clock: str
    ) -> Tuple[str, Fraction]:
        context = self.execution_context
        temporal = context.temporal_at(context.indices[0], field=field)
        metadata = image.video_metadata if image is not None else None
        if clock == "auto":
            clock = "observation"
            if metadata is not None and metadata.comes_from_video_file:
                if temporal is not None and temporal.media_coverage is not None:
                    clock = "media"
                else:
                    estimate = _video_time_of(image)
                    if estimate is not None:
                        return estimate

        if clock == "observation" and temporal is None:
            stamp = self._moment_of_run(context.run_id)
        else:
            coverage = None
            if temporal is not None:
                coverage = {
                    "observation": temporal.observed_coverage,
                    "media": temporal.media_coverage,
                    "capture": temporal.capture_coverage,
                }[clock]
            if coverage is None:
                raise ValueError(f"{self.type}: {field} has no {clock} timestamp")

            stamp = coverage.end if isinstance(coverage, TimeSpan) else coverage

        return f"{clock}:{stamp.clock_id}", stamp.seconds
