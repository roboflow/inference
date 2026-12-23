"""Shared forward phase for the image task blocks."""

from typing import Any, Optional

from roboflow_workflows.v2.blocks.models.common import ModelInput
from roboflow_workflows.v2.engine.phases import phase


@phase
def raw_output(self, network_input: Optional[ModelInput]) -> Any:
    """Run the network once for all images in a nonempty batch."""
    if network_input is None:
        return None

    raw = network_input.model.forward(network_input.batch)

    return raw
