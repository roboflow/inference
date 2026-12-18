"""Tensor-input sibling of the v4 Action Recognition Model."""

from roboflow_workflows.core_steps.models.roboflow.action_recognition.v1_tensor import (
    _TensorFrameInput,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v4 import (
    ActionRecognitionModelBlockV4 as _NumpyActionRecognitionModelBlockV4,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v4 import (  # noqa: F401
    BlockManifest,
)


class ActionRecognitionModelBlockV4(
    _TensorFrameInput, _NumpyActionRecognitionModelBlockV4
):
    """Accept tensor frames and report the same events as the NumPy block."""
