from datetime import datetime
from typing import List, Literal, Optional, Type, Union

from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.workload_presets import (
    COOLDOWN_ACTUAL_RESTRICTION,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    IMAGE_KIND,
    Selector,
    StepSelector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.execution_engine.v1.entities import FlowControl
from roboflow_workflows.prototypes.block import (
    COOLDOWN_HTTP_SOFT_RESTRICTION,
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
)

_ELAPSED_TIME_DECIMALS = 6

LONG_DESCRIPTION = """
Enforce a minimum time interval between executions of downstream workflow steps, throttling execution frequency and preventing over-execution by ensuring connected steps run no more frequently than a specified cooldown period.

## How This Block Works

This block limits the execution rate of workflow branches by enforcing a cooldown period between consecutive executions. The block:

1. Takes a cooldown period (in seconds), a `depends_on` reference, and `next_steps` as input
2. Tracks the timestamp of the last execution using an internal state variable
3. Calculates the current time:
   - For video files: Uses video metadata (frame number and FPS) to compute a video-time-based timestamp when `video_reference_image` is provided
   - For streams, or video without a known FPS: Uses the frame timestamp from the video metadata of `video_reference_image`
   - For other contexts (no `video_reference_image`, or an image without video metadata, such as a still image): Uses system clock time (datetime.now())
4. Compares the time elapsed since the last execution against the `cooldown_seconds` threshold
5. If sufficient time has passed (elapsed time >= cooldown_seconds):
   - Updates the last execution timestamp
   - Continues execution to the specified `next_steps` blocks, allowing downstream processing
6. If insufficient time has passed (elapsed time < cooldown_seconds):
   - Terminates the current workflow branch, preventing downstream execution until the cooldown period expires
7. Returns flow control directives that either continue to next steps or terminate the branch

The block maintains execution state across workflow runs, tracking when downstream steps were last executed. The `depends_on` parameter establishes a dependency relationship, and the rate limiter monitors when the dependent step completes to determine if the cooldown period has elapsed. For video workflows, the block can use video-time-based timestamps (calculated from frame number and FPS) rather than wall-clock time, which is useful when processing video faster than real-time, ensuring throttling works correctly relative to video time rather than processing speed.

## Requirements

**Important Limitation**: The rate limiter currently only works in video processing contexts. When used in workflows running behind HTTP services (Roboflow Hosted API, Dedicated Deployment, or self-hosted inference server), the rate limiting will have no effect for processing HTTP requests, as each request is independent and execution state is not maintained between requests.

## Common Use Cases

- **Throttling Expensive Operations**: Limit the frequency of resource-intensive downstream operations (e.g., execute data uploads every 5 seconds maximum, skip if attempted more frequently), preventing system overload and reducing costs for operations with usage-based pricing
- **Preventing Notification Spam**: Throttle notification blocks to avoid overwhelming recipients (e.g., send email alerts at most once per minute when detections occur, skip redundant notifications), ensuring alerts remain meaningful and actionable
- **API Rate Limit Compliance**: Enforce rate limits for external API calls or service integrations (e.g., limit webhook calls to external systems to once per second, prevent exceeding API quotas), ensuring compliance with external service rate limits
- **Database Write Optimization**: Reduce write frequency to databases or data storage systems (e.g., log detection results every 10 seconds maximum, batch updates efficiently), minimizing database load and improving overall system performance
- **Video Processing Efficiency**: Control processing rate in video workflows where fast-forward processing may generate many frames quickly (e.g., throttle analysis steps to process every 2 seconds of video time, maintain proper timing when processing faster than real-time), using video-time-based throttling for accurate rate limiting
- **Resource Management**: Manage computational resources by limiting how frequently expensive model inference or processing steps execute (e.g., run expensive analysis at most once per 3 seconds, skip redundant processing), balancing processing speed with resource constraints

## Connecting to Other Blocks

This block controls workflow execution flow and can be connected:

- **Between workflow steps** where you want to throttle execution rate, placing the rate limiter between a source step (referenced in `depends_on`) and target steps (specified in `next_steps`) to enforce a minimum time interval between executions
- **Before notification blocks** (e.g., Email Notification, Slack Notification, Twilio SMS Notification) to prevent notification spam by ensuring alerts are sent no more frequently than the cooldown period, maintaining alert effectiveness and avoiding overwhelming recipients
- **Before data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload, Webhook Sink) to throttle write operations and reduce storage or network overhead, batching updates efficiently and preventing excessive write operations
- **Before external API integrations** (e.g., Webhook Sink) to comply with external service rate limits, ensuring API calls don't exceed allowed frequencies and preventing rate limit errors
- **In video processing workflows** where fast-forward processing generates frames rapidly, using `video_reference_image` to enable video-time-based throttling that works correctly even when processing video faster than real-time, maintaining proper execution timing relative to video playback time
- **After detection or analysis blocks** (e.g., Object Detection, Classification, Line Counter) to throttle downstream processing triggered by frequent detections or events, ensuring expensive operations don't execute too frequently even when detections occur on every frame
"""


class RateLimiterManifest(WorkflowBlockManifest):
    type: Literal["roboflow_core/rate_limiter@v2"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Rate Limiter",
            "version": "v2",
            "short_description": "Limits the rate at which a branch of the Workflow will run.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "flow_control",
            "ui_manifest": {
                "section": "flow_control",
                "icon": "far fa-clock",
                "blockPriority": 2,
                "popular": True,
            },
        }
    )
    cooldown_seconds: float = Field(
        description="Minimum number of seconds that must elapse between consecutive executions of the next_steps blocks. The rate limiter tracks the last execution timestamp and only allows execution to continue if at least this many seconds have passed since the previous execution. Must be greater than or equal to 0.0. For video files, this cooldown period is enforced based on video time (calculated from frame number and FPS) when video_reference_image is provided, rather than wall-clock time; for streams it is enforced based on frame timestamps.",
        examples=[1.0],
        default=1.0,
        ge=0.0,
        json_schema_extra={
            "always_visible": True,
        },
    )
    depends_on: Selector() = Field(
        description="Reference to the workflow step that immediately precedes this rate limiter block. This establishes the dependency relationship - the rate limiter monitors when this step completes to determine if the cooldown period has elapsed since the last execution. The depends_on step can be any workflow block whose output triggers the rate-limited downstream processing.",
        examples=["$steps.model"],
    )
    next_steps: List[StepSelector] = Field(
        description="List of workflow steps to execute if the rate limit allows (i.e., sufficient time has passed since the last execution). These steps receive control flow only when the cooldown period has elapsed, enabling throttled downstream processing. If the cooldown period hasn't elapsed, these steps will not execute as the branch terminates. Each step selector references a block in the workflow that should execute when rate limiting permits.",
        examples=[["$steps.upload"]],
    )
    video_reference_image: Optional[Selector(kind=[IMAGE_KIND])] = Field(
        description="Optional reference to a video frame image to use for video-time-based timestamp generation. When provided, the rate limiter calculates timestamps based on video metadata rather than system clock time: frame number and FPS for video files, and the frame timestamp for streams or when FPS is unknown. This is useful when processing video faster than real-time, ensuring rate limiting works correctly relative to video playback time rather than processing speed. If not provided (None), or if the image carries no video metadata (for example a still image), the block uses system clock time (datetime.now()). Only applicable for video processing workflows.",
        examples=["$inputs.image"],
        default=None,
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return []

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        # 1.18.0 introduced `WorkflowImageData.has_video_metadata()`.
        return ">=1.18.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        return [COOLDOWN_HTTP_SOFT_RESTRICTION]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.FLOW_CONTROL]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Declare the cooldown-timer state-loss caveat for the target deployment.

        Args:
            ignore_environment_restrictions: If True, return every declaration
                with its condition intact (the portable view). If False,
                evaluate configuration predicates against this host and drop
                entries that definitively do not apply here.

        Returns:
            The step's restrictions. In the host view the discovery is
            incomplete when a configuration predicate cannot be evaluated.
        """
        return actual_restrictions_of(
            declared=[COOLDOWN_ACTUAL_RESTRICTION],
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class RateLimiterBlockV2(WorkflowBlock):
    def __init__(self):
        super().__init__()
        self._last_executed_at: Optional[float] = None

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return RateLimiterManifest

    def run(
        self,
        cooldown_seconds: float,
        depends_on: any,
        next_steps: List[StepSelector],
        video_reference_image: Optional[WorkflowImageData] = None,
    ) -> BlockResult:
        current_time = _get_current_time_seconds(video_reference_image)
        should_throttle = False
        if self._last_executed_at is not None:
            # Microsecond precision, as `datetime` has, so float error never
            # throttles a frame that lands exactly on the cooldown boundary
            # (0.3 - 0.2 == 0.09999999999999998).
            elapsed_seconds = round(
                current_time - self._last_executed_at, _ELAPSED_TIME_DECIMALS
            )
            should_throttle = elapsed_seconds < cooldown_seconds
        if should_throttle:
            return FlowControl(mode="terminate_branch")
        self._last_executed_at = current_time
        return FlowControl(mode="select_step", context=next_steps)


def _get_current_time_seconds(
    video_reference_image: Optional[WorkflowImageData],
) -> float:
    # Wall-clock time unless the image carries real video metadata: the
    # placeholder `video_metadata` of a still image is always frame 0, which would
    # pin the time and throttle every frame after the first.
    if video_reference_image is None or not video_reference_image.has_video_metadata():
        return datetime.now().timestamp()

    metadata = video_reference_image.video_metadata
    if metadata.comes_from_video_file and metadata.fps:
        video_time = metadata.frame_number / metadata.fps
        return video_time
    frame_time = metadata.frame_timestamp.timestamp()
    return frame_time
