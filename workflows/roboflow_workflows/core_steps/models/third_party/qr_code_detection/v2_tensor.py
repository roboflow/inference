"""Tensor-native sibling of `roboflow_core/qr_code_detector@v2`.

Classical CV (cv2.QRCodeDetector) on numpy_image — there is no inference_models path
— so the ONLY change is the OUTPUT representation: instead of sv.Detections this
builds `inference_models.Detections` (xyxy / class_id / confidence) with
`image_metadata` (class_names map + prediction_type + lineage, via
build_native_image_metadata) and per-detection `bboxes_metadata` carrying the
required detection_id plus the decoded value under DETECTED_CODE_KEY. The output kind
becomes the tensor-native QR kind. numpy_image is materialised transparently from the
CHW tensor_image; cv2 needs numpy, so the image path is unchanged. The codes are read
by the numpy block's `read_qr_codes`, so both variants find the same codes.
"""

from typing import Annotated, List, Literal, Optional, Type, Union
from uuid import uuid4

import torch
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.tensor_native import (
    build_native_image_metadata,
)
from roboflow_workflows.core_steps.models.third_party.qr_code_detection.v2 import (
    read_qr_codes,
)
from roboflow_workflows.environment import WORKFLOWS_IMAGE_TENSOR_DEVICE
from roboflow_workflows.execution_engine.constants import (
    DETECTED_CODE_KEY,
    DETECTION_ID_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_QR_CODE_DETECTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    IMAGE_KIND,
    ImageInputField,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
)

from inference_models.models.base.object_detection import Detections

PREDICTION_TYPE = "qrcode-detection"
CLASS_NAME = "qr_code"
MIN_SCALE_FACTOR = 1.0
MAX_SCALE_FACTOR = 4.0

LONG_DESCRIPTION = """
Detect and read the QR codes in an image.

This block is useful for manufacturing, logistics and consumer packaged goods projects
where you need to find QR codes in an image and read them. Each detection's box covers
all four corners of its code, and the decoded text is stored with the detection.

A code that is small or blurry in the image, roughly under 3 pixels per module (one
black or white square of the code), often can't be read at the image's own resolution.
Set `scale_factor` to also read an enlarged copy of the image: 2.0 to 3.0 for small or
blurry codes, and 3.0 to 4.0 for codes near 2 pixels per module. Under about 1.5 pixels
per module no factor helps, since enlarging can't add detail the camera didn't capture.
When the codes are already large, 1.0 is enough and costs the least.

Above 1.0 the block reads the image at its own size as well and keeps every code found
in either read, once, so it never reads fewer codes than at 1.0. Boxes are always
returned in the original image's coordinates.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "QR Code Detection",
            "version": "v2",
            "short_description": "Detect and read QR codes in an image.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "ui_manifest": {
                "section": "model",
                "icon": "fal fa-qrcode",
                "blockPriority": 13,
                "opencv": True,
            },
        }
    )
    type: Literal["roboflow_core/qr_code_detector@v2"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    scale_factor: Union[
        Annotated[float, Field(ge=MIN_SCALE_FACTOR, le=MAX_SCALE_FACTOR)],
        Selector(kind=[FLOAT_KIND]),
    ] = Field(  # type: ignore
        default=1.0,
        title="Scale Factor",
        description=(
            "Also read the image enlarged by this factor, from 1.0 to 4.0. 1.0 reads "
            "the image once, as it is. Above 1.0 the block reads it both as it is and "
            "enlarged, and keeps every code found in either read. Use 2.0 to 3.0 for "
            "codes under about 3 pixels per module, and 3.0 to 4.0 near 2 pixels per "
            "module. Boxes are always returned in the original image's coordinates. "
            "The enlarged read's time and memory grow with the square of the factor."
        ),
        examples=[2.0, "$inputs.qr_scale_factor"],
    )

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions", kind=[TENSOR_NATIVE_QR_CODE_DETECTION_KIND]
            ),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_dependent_resources(self) -> List[DependentResource]:
        # Pure local computer vision: no Roboflow model, no Roboflow project
        # and no third-party model is fetched or called. Declaring [] is a
        # complete answer, not the base "unknown".
        return []

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_ANALYSIS]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


class QRCodeDetectorBlockV2(WorkflowBlock):

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(self, images: Batch[WorkflowImageData], scale_factor: float) -> BlockResult:
        return [
            {"predictions": detect_qr_codes(image=image, scale_factor=scale_factor)}
            for image in images
        ]


def detect_qr_codes(image: WorkflowImageData, scale_factor: float = 1.0) -> Detections:
    """Detect and decode the QR codes in an image as tensor-native detections.

    Each box is the axis-aligned box around all four corners that OpenCV
    reports, so a rotated or tilted code still gets a box that covers it.

    Args:
        image (WorkflowImageData): Image to search for QR codes.
        scale_factor (float): How much to enlarge the image for a second read,
            from 1.0 to 4.0. At 1.0 the image is read once, as it is. Boxes are
            returned in the original image's coordinates either way.

    Returns:
        Detections: One detection per QR code, with the decoded text under
            ``DETECTED_CODE_KEY`` in ``bboxes_metadata``. Empty when the image
            has no QR code.

    Raises:
        ValueError: If ``scale_factor`` is outside 1.0 to 4.0.
    """
    boxes, codes = read_qr_codes(image.numpy_image, scale_factor=scale_factor)
    xyxy = [[float(value) for value in box] for box in boxes]

    detections = _build_code_detections(
        image=image, xyxy=xyxy, codes=codes, class_name=CLASS_NAME
    )

    return detections


def _build_code_detections(
    image: WorkflowImageData,
    xyxy: List[List[float]],
    codes: List[str],
    class_name: str,
) -> Detections:
    n = len(xyxy)
    detections = Detections(
        xyxy=(
            torch.tensor(
                xyxy, dtype=torch.float32, device=WORKFLOWS_IMAGE_TENSOR_DEVICE
            )
            if n
            else torch.zeros(
                (0, 4), dtype=torch.float32, device=WORKFLOWS_IMAGE_TENSOR_DEVICE
            )
        ),
        class_id=torch.zeros(
            (n,), dtype=torch.int64, device=WORKFLOWS_IMAGE_TENSOR_DEVICE
        ),
        confidence=torch.ones(
            (n,), dtype=torch.float32, device=WORKFLOWS_IMAGE_TENSOR_DEVICE
        ),
    )
    detections.image_metadata = build_native_image_metadata(
        image=image,
        class_names={0: class_name},
        prediction_type=PREDICTION_TYPE,
        inference_id=str(uuid4()),
    )
    detections.bboxes_metadata = [
        {DETECTION_ID_KEY: str(uuid4()), DETECTED_CODE_KEY: codes[index]}
        for index in range(n)
    ]
    return detections
