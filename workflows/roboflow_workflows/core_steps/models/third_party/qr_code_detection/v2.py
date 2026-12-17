from typing import Annotated, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.execution_engine.constants import (
    DETECTED_CODE_KEY,
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    PREDICTION_TYPE_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    IMAGE_KIND,
    QR_CODE_DETECTION_KIND,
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
from supervision.config import CLASS_NAME_DATA_FIELD

MIN_SCALE_FACTOR = 1.0
MAX_SCALE_FACTOR = 4.0
# A code from the enlarged read whose box overlaps a box from the read at the
# image's own size by at least this much is the same code, found twice.
SAME_CODE_MIN_IOU = 0.5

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
            OutputDefinition(name="predictions", kind=[QR_CODE_DETECTION_KIND]),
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

    def run(
        self,
        images: Batch[WorkflowImageData],
        scale_factor: float,
    ) -> BlockResult:
        results = []
        for image in images:
            qr_code_detections = detect_qr_codes(image=image, scale_factor=scale_factor)
            results.append({"predictions": qr_code_detections})
        return results


def detect_qr_codes(
    image: WorkflowImageData, scale_factor: float = 1.0
) -> sv.Detections:
    """Detect and decode the QR codes in an image.

    Each box is the axis-aligned box around all four corners that OpenCV
    reports, so a rotated or tilted code still gets a box that covers it.

    Args:
        image (WorkflowImageData): Image to search for QR codes.
        scale_factor (float): How much to enlarge the image for a second read,
            from 1.0 to 4.0. At 1.0 the image is read once, as it is. Boxes are
            returned in the original image's coordinates either way.

    Returns:
        sv.Detections: One detection per QR code, with the decoded text under
            ``DETECTED_CODE_KEY``. Empty when the image has no QR code.

    Raises:
        ValueError: If ``scale_factor`` is outside 1.0 to 4.0.
    """
    original = image.numpy_image
    boxes, codes = read_qr_codes(original, scale_factor=scale_factor)

    xyxy = []
    confidence = []
    class_id = []
    class_name = []
    extracted_data = []
    for box, data in zip(boxes, codes):
        xyxy.append(box)
        class_id.append(0)
        class_name.append("qr_code")
        confidence.append(1.0)
        extracted_data.append(data)
    xyxy = np.array(xyxy) if len(xyxy) > 0 else np.empty((0, 4))
    confidence = np.array(confidence) if len(confidence) > 0 else np.empty(0)
    class_id = np.array(class_id).astype(int) if len(class_id) > 0 else np.empty(0)
    class_name = np.array(class_name) if len(class_name) > 0 else np.empty(0)
    detections = sv.Detections(
        xyxy=np.array(xyxy),
        confidence=confidence,
        class_id=class_id,
        data={CLASS_NAME_DATA_FIELD: class_name},
    )
    detections[DETECTION_ID_KEY] = np.array([uuid4() for _ in range(len(detections))])
    detections[PREDICTION_TYPE_KEY] = np.array(["qrcode-detection"] * len(detections))
    detections[DETECTED_CODE_KEY] = np.array(extracted_data)
    img_height, img_width = original.shape[:2]
    detections[IMAGE_DIMENSIONS_KEY] = np.array(
        [[img_height, img_width]] * len(detections)
    )
    if len(detections) == 0:
        # Per-row data cannot carry image dimensions when there are no rows, so
        # the serializer reads them from ``metadata`` for empty results.
        detections.metadata[IMAGE_DIMENSIONS_KEY] = [img_height, img_width]
    return attach_parents_coordinates_to_sv_detections(
        detections=detections,
        image=image,
    )


def read_qr_codes(
    image: np.ndarray,
    *,
    scale_factor: float,
) -> Tuple[List[np.ndarray], List[str]]:
    """Find and decode the QR codes in an image.

    At 1.0 OpenCV reads the image once, as it is. Above 1.0 it also reads the
    image enlarged by ``scale_factor``, which recovers codes too small to read
    at the image's own size, and every code found in either read is kept.
    Enlarging can lose codes that are already large, so keeping both reads
    means the result never has fewer codes than at 1.0. A code found by both
    reads is kept once, from the read at the image's own size unless only the
    enlarged read decoded it.

    Args:
        image (np.ndarray): Image to search for QR codes.
        scale_factor (float): How much to enlarge the image for the second
            read, from 1.0 to 4.0. At 1.0 there is no second read.

    Returns:
        Tuple[List[np.ndarray], List[str]]: Each code's
            ``[x_min, y_min, x_max, y_max]`` box in the image's own coordinates,
            and its decoded text, which is empty when OpenCV found a code but
            couldn't decode it.

    Raises:
        ValueError: If ``scale_factor`` is outside 1.0 to 4.0.
    """
    enlarged = _enlarge(image=image, scale_factor=scale_factor)

    boxes = []
    codes = []
    for corners, code in _find_codes(image):
        boxes.append(_box_around(corners))
        codes.append(code)

    if scale_factor == 1.0:
        return boxes, codes

    for corners, code in _find_codes(enlarged):
        corners = _to_original_pixels(
            corners, original_shape=image.shape, enlarged_shape=enlarged.shape
        )
        box = _box_around(corners)
        match = _same_code_index(box, boxes=boxes)
        if match is None:
            boxes.append(box)
            codes.append(code)
        elif code and not codes[match]:
            # The read at the image's own size found this code but couldn't
            # decode it, so the enlarged read's box and text replace it.
            boxes[match] = box
            codes[match] = code

    return boxes, codes


def _find_codes(image: np.ndarray) -> List[Tuple[np.ndarray, str]]:
    """Return the corners and decoded text of each QR code OpenCV finds."""
    detector = cv2.QRCodeDetector()
    _, decoded, points_list, _ = detector.detectAndDecodeMulti(image)
    if points_list is None:
        # OpenCV returns no corner array at all when it finds no QR code.
        return []

    found = list(zip(points_list, decoded))

    return found


def _box_around(corners: np.ndarray) -> np.ndarray:
    """Return the axis-aligned [x_min, y_min, x_max, y_max] box around corners."""
    box = np.concatenate([corners.min(axis=0), corners.max(axis=0)])

    return box


def _same_code_index(box: np.ndarray, *, boxes: List[np.ndarray]) -> Optional[int]:
    """Return the index of the box in ``boxes`` around the same code, if any."""
    if not boxes:
        return None

    overlaps = sv.box_iou_batch(np.array([box]), np.array(boxes))[0]
    best = int(np.argmax(overlaps))
    if overlaps[best] < SAME_CODE_MIN_IOU:
        return None

    return best


def _enlarge(image: np.ndarray, scale_factor: float) -> np.ndarray:
    """Return the image enlarged by scale_factor, or the image itself at 1.0."""
    if not MIN_SCALE_FACTOR <= scale_factor <= MAX_SCALE_FACTOR:
        raise ValueError(
            f"scale_factor must be between {MIN_SCALE_FACTOR} and "
            f"{MAX_SCALE_FACTOR}, got {scale_factor}."
        )

    if scale_factor == 1.0:
        return image

    height, width = image.shape[:2]
    size = (round(width * scale_factor), round(height * scale_factor))
    enlarged = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)

    return enlarged


def _to_original_pixels(
    points: np.ndarray,
    *,
    original_shape: Tuple[int, ...],
    enlarged_shape: Tuple[int, ...],
) -> np.ndarray:
    """Map corners found in the enlarged image back onto the original image.

    cv2.resize lines up pixel centres, so the mapping goes through them.
    """
    scale = np.array(
        [
            enlarged_shape[1] / original_shape[1],
            enlarged_shape[0] / original_shape[0],
        ]
    )
    original_points = (points + 0.5) / scale - 0.5

    return original_points
