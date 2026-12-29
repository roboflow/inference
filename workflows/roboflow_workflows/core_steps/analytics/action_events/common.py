"""Frame-level consumers of Action Recognition Model v3."""

from typing import List, Optional

from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.execution_engine.entities.types import (
    ACTION_RECOGNITION_RESULT_KIND,
    IMAGE_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
    DependentResource,
    WorkflowBlockManifest,
    actual_restrictions_of,
)


def _schema(name, description):
    return ConfigDict(
        json_schema_extra=dict(
            name=name,
            version="v1",
            short_description=description,
            long_description=description
            + " Connect the original video and the same Action Recognition Model v3 step on every frame, including frames with no actions. Completed actions normally arrive about one model window after the action ends.",
            license="Apache-2.0",
            block_type="analytics",
            ui_manifest={"section": "video", "icon": "far fa-video"},
        )
    )


class _ActionConsumer(WorkflowBlockManifest):
    image: Selector(kind=[IMAGE_KIND]) = Field(
        description="Original video frames with stream identity and frame number.",
        examples=["$inputs.image"],
    )
    predictions: Selector(kind=[ACTION_RECOGNITION_RESULT_KIND]) = Field(
        description="Action Recognition Model v3 coverage, frame rate and stream generation.",
        examples=["$steps.ar.predictions"],
    )

    def _check_source(self, selector, *, outputs):
        source, _, output = selector.rpartition(".")
        if (
            not source.startswith("$steps.")
            or output not in outputs
            or self.predictions != source + ".predictions"
        ):
            raise ValueError(
                "Select actions and predictions from the same Action Recognition Model v3 step."
            )

    @classmethod
    def get_output_dimensionality_offset(cls) -> int:
        """Return the extra dimension for action or cycle rows."""
        return 1

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        """Return compatible workflow engine versions."""
        return ">=1.20.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return restrictions for stateful video workflows."""
        return [
            STATEFUL_VIDEO_HTTP_SOFT_RESTRICTION,
            STILL_IMAGE_INPUT_SOFT_RESTRICTION,
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        """Return the work performed across frames."""
        return [WorkOperation.DATA_AGGREGATION, WorkOperation.TEMPORAL_BUFFERING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Describe the restrictions at this workflow step.

        Args:
            ignore_environment_restrictions (bool): Ignore host-specific restrictions.

        Returns:
            Restrictions for this step.
        """
        restrictions = actual_restrictions_of(
            declared=list(STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS),
            node_id=f"$steps.{self.name}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )
        return restrictions

    def discover_dependent_resources(self) -> List[DependentResource]:
        """Return an empty list since the model runs upstream."""
        return []


def _remember(streams, video, state):
    # Both consumers need the same bounded retention policy as the producer.
    streams[video] = state
    streams.move_to_end(video)
    if len(streams) > 256:
        streams.popitem(last=False)
