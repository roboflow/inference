"""Action recognition with stable IDs for early, merged and completed ranges."""

from typing import List, Literal, Type

from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    LONG_DESCRIPTION as V3_LONG_DESCRIPTION,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    ActionRecognitionModelBlockV3,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    BlockManifest as V3Manifest,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import LIST_OF_VALUES_KIND
from roboflow_workflows.prototypes.block import WorkflowBlockManifest

LONG_DESCRIPTION = V3_LONG_DESCRIPTION + """
Use action_events to link early alerts to final ranges. Send this list directly
as JSON. Process every record in order. A started record gives a range an
event_id that survives changes in bounds or confidence. When ranges join,
a merged record redirects its event_id to merged_into, the oldest ID. Follow
redirects through later merges. A completed record gives the surviving ID and
the final frame bounds. Each record includes the class, class_id and inclusive
frame bounds, with confidence when available. Merge bounds describe the joined
range. IDs belong to the original stream generation, including on reset.
Extra frames past the reported file end can merge already completed IDs.
The list is empty on frames without changes. Delivery and completion have
the same limits as the other event outputs.
"""


class BlockManifest(V3Manifest):
    """Configure the v4 action recognition model and its per-frame outputs."""

    discover_work_operations = V3Manifest.discover_work_operations
    discover_dependent_resources = V3Manifest.discover_dependent_resources
    get_actual_restrictions = V3Manifest.get_actual_restrictions

    model_config = ConfigDict(
        json_schema_extra={
            **V3Manifest.model_config["json_schema_extra"],
            "version": "v4",
            "long_description": LONG_DESCRIPTION,
        }
    )
    type: Literal["roboflow_core/roboflow_action_recognition_model@v4"] = Field(
        description="Action Recognition Model version with stable action event IDs."
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        """Describe the timeline and action outputs.

        Returns:
            The v3 outputs and the ordered list of action event records.
        """
        outputs = [
            *V3Manifest.describe_outputs(),
            OutputDefinition(name="action_events", kind=[LIST_OF_VALUES_KIND]),
        ]

        return outputs


class ActionRecognitionModelBlockV4(ActionRecognitionModelBlockV3):
    """Link the first and final observations of each action across window merges."""

    _include_action_events = True

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the action recognition configuration.

        Returns:
            The v4 block manifest class.
        """
        return BlockManifest
