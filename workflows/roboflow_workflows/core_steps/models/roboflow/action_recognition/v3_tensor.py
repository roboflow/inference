"""Tensor-input sibling of the v3 Action Recognition Model."""

from roboflow_workflows.core_steps.models.roboflow.action_recognition.v1_tensor import (
    _TensorFrameInput,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    ActionRecognitionModelBlockV3 as _NumpyActionRecognitionModelBlockV3,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (  # noqa: F401
    BlockManifest,
)


class ActionRecognitionModelBlockV3(
    _TensorFrameInput, _NumpyActionRecognitionModelBlockV3
):
    pass
