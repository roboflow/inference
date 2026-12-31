import inspect
from typing import List, Literal, Optional, Tuple, Type, Union

import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.keypoints import (
    COCO_KEYPOINT_NAMES,
    KEYPOINT_PADDING_CLASS_NAME,
    MAX_KEYPOINT_SLOTS,
    MAX_KEYPOINTS_PADDING_CELLS,
    is_coco_skeleton,
)
from roboflow_workflows.core_steps.visualizations.common.base import (
    OUTPUT_IMAGE_KEY,
    VisualizationBlock,
    VisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.utils import (
    ensure_color_image,
    pad_key_points_to_edges,
    str_to_color,
)
from roboflow_workflows.execution_engine.constants import (
    KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    INTEGER_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    LIST_OF_VALUES_KIND,
    STRING_KIND,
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
    WorkflowBlockManifest,
)

TYPE: str = "roboflow_core/keypoint_visualization@v1"
KEYPOINTS_ACCEPTS_CONFIDENCE = (
    "confidence" in inspect.signature(sv.KeyPoints).parameters
)
SHORT_DESCRIPTION = "Draw keypoints on detected objects in an image."
LONG_DESCRIPTION = """
Visualize keypoints (landmark points) detected on objects by drawing point markers, connecting edges, or labeled vertices, providing pose estimation visualization for anatomical points, structural landmarks, or object key features.

## How This Block Works

This block takes an image and keypoint detection predictions and visualizes the detected keypoints using one of three visualization modes. The block:

1. Takes an image and keypoint detection predictions as input (predictions must include keypoint coordinates, confidence scores, and class names)
2. Extracts keypoint data (coordinates, confidence values, and class names) from the predictions
3. Converts the detection data into a KeyPoints format suitable for visualization
4. Applies one of three visualization modes based on the annotator_type setting:
   - **Edge mode**: Draws connecting lines (edges) between keypoints using specified edge pairs to show keypoint relationships (e.g., skeleton connections in pose estimation)
   - **Vertex mode**: Draws circular markers at each keypoint location without connections, showing individual keypoint positions
   - **Vertex label mode**: Draws circular markers with text labels identifying each keypoint class name, providing labeled keypoint visualization
5. Applies color styling, sizing, and optional text labeling based on the selected parameters
6. Returns an annotated image with keypoints visualized according to the selected mode

The block supports three visualization styles to suit different use cases. Edge mode connects related keypoints with lines (useful for pose estimation skeletons or structural relationships), vertex mode shows individual keypoint locations as circular markers, and vertex label mode adds text labels to identify each keypoint type. This visualization is essential for pose estimation workflows, anatomical point detection, or any application where specific landmark points on objects need to be identified and visualized.

## Common Use Cases

- **Human Pose Estimation**: Visualize human body keypoints (joints, body parts) for pose estimation, activity recognition, or motion analysis applications where anatomical points need to be displayed with skeleton connections or labeled markers
- **Animal Pose Estimation**: Display animal keypoints for behavior analysis, veterinary applications, or wildlife monitoring where anatomical landmarks need to be visualized for pose analysis or movement tracking
- **Structural Landmark Detection**: Visualize keypoints on objects, structures, or machinery for structural analysis, quality control, or measurement workflows where specific landmark points need to be identified and displayed
- **Facial Landmark Detection**: Display facial keypoints (eye corners, nose tip, mouth corners, etc.) for facial recognition, expression analysis, or face alignment applications where facial features need to be visualized
- **Sports and Movement Analysis**: Visualize keypoints for sports analysis, biomechanics, or movement studies where body positions, joint angles, or movement patterns need to be analyzed and displayed
- **Quality Control and Inspection**: Display keypoints for manufacturing, quality assurance, or inspection workflows where specific points on products or components need to be identified, measured, or validated

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Keypoint Detection Model blocks** to receive keypoint predictions that are visualized with point markers, edges, or labeled vertices
- **Other visualization blocks** (e.g., Bounding Box Visualization, Label Visualization, Polygon Visualization) to combine keypoint visualization with additional annotations for comprehensive pose or structure visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save images with keypoint visualizations for documentation, reporting, or analysis
- **Webhook blocks** to send visualized results with keypoints to external systems, APIs, or web applications for display in dashboards, pose analysis tools, or monitoring interfaces
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images with keypoints as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with keypoint visualizations for live pose estimation, movement analysis, or post-processing workflows
"""


class KeypointManifest(VisualizationManifest):
    type: Literal[f"{TYPE}", "KeypointVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Keypoint Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-braille",
                "blockPriority": 20,
            },
        }
    )

    predictions: Selector(
        kind=[
            KEYPOINT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(  # type: ignore
        description="Keypoint detection predictions containing keypoint coordinates, confidence scores, and class names. Predictions must include keypoints_xy (keypoint coordinates), keypoints_confidence (confidence values), and keypoints_class_name (keypoint class/type names). Requires outputs from a keypoint detection model block.",
        examples=["$steps.keypoint_detection_model.predictions"],
    )

    annotator_type: Literal["edge", "vertex", "vertex_label"] = Field(
        description="Type of keypoint visualization mode. Options: 'edge' (draws connecting lines between keypoints using edge pairs, useful for skeleton/pose visualization), 'vertex' (draws circular markers at keypoint locations without connections), 'vertex_label' (draws circular markers with text labels identifying each keypoint class name).",
        default="edge",
        json_schema_extra={"always_visible": True},
    )

    color: Union[str, Selector(kind=[STRING_KIND])] = Field(  # type: ignore
        description="Color of the keypoint markers, edges, or labels. Can be specified as a color name (e.g., 'green', 'red', 'blue'), hex color code (e.g., '#A351FB', '#FF0000'), or RGB format. Used for keypoint circles (vertex/vertex_label modes) or edge lines (edge mode).",
        default="#A351FB",
        examples=["#A351FB", "green", "$inputs.color"],
    )

    text_color: Union[str, Selector(kind=[STRING_KIND])] = Field(  # type: ignore
        description="Color of the text labels displayed on keypoints (vertex_label mode only). Can be specified as a color name (e.g., 'black', 'white'), hex color code, or RGB format. Only applies when annotator_type is 'vertex_label'.",
        default="black",
        examples=["black", "$inputs.text_color"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["vertex_label"],
                },
            },
        },
    )
    text_scale: Union[float, Selector(kind=[FLOAT_KIND])] = Field(  # type: ignore
        description="Scale factor for keypoint label text size (vertex_label mode only). Controls the size of text labels displayed on keypoints. Values greater than 1.0 make text larger, values less than 1.0 make text smaller. Only applies when annotator_type is 'vertex_label'. Typical values range from 0.3 to 1.0.",
        default=0.5,
        examples=[0.5, "$inputs.text_scale"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["vertex_label"],
                },
            },
        },
    )

    text_thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the keypoint label text characters in pixels (vertex_label mode only). Controls how bold the text labels appear. Higher values create thicker, bolder text. Only applies when annotator_type is 'vertex_label'. Typical values range from 1 to 3.",
        default=1,
        examples=[1, "$inputs.text_thickness"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["vertex_label"],
                },
            },
        },
    )

    text_padding: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Padding around keypoint label text in pixels (vertex_label mode only). Controls the spacing between the text label and its background border. Higher values create more space around text. Only applies when annotator_type is 'vertex_label'. Typical values range from 5 to 20 pixels.",
        default=10,
        examples=[10, "$inputs.text_padding"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["vertex_label"],
                },
            },
        },
    )

    thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the edge lines connecting keypoints in pixels (edge mode only). Controls how thick the connecting lines between keypoints appear. Higher values create thicker, more visible edges. Only applies when annotator_type is 'edge'. Typical values range from 1 to 5 pixels.",
        default=2,
        examples=[2, "$inputs.thickness"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["edge"],
                },
            },
        },
    )

    radius: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Radius of the circular keypoint markers in pixels (vertex and vertex_label modes only). Controls the size of circular markers drawn at keypoint locations. Higher values create larger, more visible markers. Only applies when annotator_type is 'vertex' or 'vertex_label'. Typical values range from 5 to 20 pixels.",
        default=10,
        examples=[10, "$inputs.radius"],
        json_schema_extra={
            "relevant_for": {
                "annotator_type": {
                    "values": ["vertex", "vertex_label"],
                },
            },
        },
    )
    edges: Union[list, Selector(kind=[LIST_OF_VALUES_KIND])] = Field(  # type: ignore
        description="Edge connections between keypoints (edge mode only). List of pairs of keypoint numbers, counted from 1 in skeleton order (e.g., [(1, 2), (2, 3), ...]), defining which keypoints should be connected with lines. For pose estimation, this typically represents skeleton connections (e.g., connecting joints). Only applies when annotator_type is 'edge'. Required for edge visualization.",
        default=None,
        examples=["$inputs.edges"],
    )

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.2.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.VISUALIZATION]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


def _keypoints_in_skeleton_slots(
    detections: sv.Detections,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place each keypoint at the slot given by its keypoint class id.

    Model responses omit keypoints below the keypoint confidence threshold, and
    `add_inference_keypoints_to_sv_detections` right-pads the remaining ones, so
    a keypoint's position in `keypoints_xy` shifts whenever an earlier keypoint
    is missing. Supervision's annotators address keypoints by position (edges are
    index pairs, and the default skeleton is looked up by keypoint count), so
    partial skeletons were drawn between the wrong joints, or not at all.

    Scattering by `keypoints_class_id` restores the fixed skeleton order and
    leaves undetected slots at (0, 0), which supervision's annotators skip. When
    every keypoint sits at its COCO position (its class id is that name's index
    in `COCO_KEYPOINT_NAMES`, see `is_coco_skeleton`), the slots are widened to
    all 17 so the COCO skeleton is found even when trailing joints are missing
    everywhere.

    Keypoints are returned as stored when they carry no class ids, or when the
    ids cannot be trusted: a negative id, an id beyond the per-skeleton slot
    limit (`MAX_KEYPOINT_SLOTS`), or ids so large that the slotted arrays would
    exceed the keypoint padding limit. Class ids reach this block unchecked from
    runtime input, so the width must not follow them blindly: the annotators
    iterate every slot in Python, so width is CPU time, not only memory.
    """
    keypoints_xy = np.asarray(detections.data["keypoints_xy"], dtype=np.float32)
    keypoints_confidence = np.asarray(
        detections.data["keypoints_confidence"], dtype=np.float32
    )
    keypoints_class_name = np.asarray(
        detections.data["keypoints_class_name"], dtype=object
    )
    if KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS not in detections.data:
        return keypoints_xy, keypoints_confidence, keypoints_class_name
    keypoints_class_id = np.asarray(
        detections.data[KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS], dtype=int
    )
    is_real = keypoints_class_name.astype(str) != KEYPOINT_PADDING_CLASS_NAME
    if not is_real.any():
        return keypoints_xy, keypoints_confidence, keypoints_class_name
    real_class_id = keypoints_class_id[is_real]
    if real_class_id.min() < 0:
        return keypoints_xy, keypoints_confidence, keypoints_class_name
    slots = max(keypoints_xy.shape[1], int(real_class_id.max()) + 1)
    if is_coco_skeleton(real_class_id, keypoints_class_name[is_real]):
        slots = max(slots, len(COCO_KEYPOINT_NAMES))
    detections_count = keypoints_xy.shape[0]
    if (
        slots > MAX_KEYPOINT_SLOTS
        or detections_count * slots > MAX_KEYPOINTS_PADDING_CELLS
    ):
        return keypoints_xy, keypoints_confidence, keypoints_class_name

    slotted_xy = np.zeros((detections_count, slots, 2), dtype=np.float32)
    slotted_confidence = np.zeros((detections_count, slots), dtype=np.float32)
    slotted_class_name = np.full(
        (detections_count, slots), KEYPOINT_PADDING_CLASS_NAME, dtype=object
    )
    detection_index, keypoint_index = np.nonzero(is_real)
    slot_index = keypoints_class_id[detection_index, keypoint_index]
    slotted_xy[detection_index, slot_index] = keypoints_xy[
        detection_index, keypoint_index
    ]
    slotted_confidence[detection_index, slot_index] = keypoints_confidence[
        detection_index, keypoint_index
    ]
    slotted_class_name[detection_index, slot_index] = keypoints_class_name[
        detection_index, keypoint_index
    ]
    return slotted_xy, slotted_confidence, slotted_class_name


def _is_skeleton_known_not_to_be_coco(detections: sv.Detections) -> bool:
    if len(detections) == 0 or KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS not in (
        detections.data
    ):
        return False

    keypoints_class_id = np.asarray(
        detections.data[KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS], dtype=int
    )
    keypoints_class_name = np.asarray(
        detections.data["keypoints_class_name"], dtype=object
    )
    is_real = keypoints_class_name.astype(str) != KEYPOINT_PADDING_CLASS_NAME
    if not is_real.any():
        return False

    is_coco = is_coco_skeleton(
        keypoints_class_id[is_real], keypoints_class_name[is_real]
    )

    return not is_coco


class KeypointVisualizationBlockV1(VisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return KeypointManifest

    def getAnnotator(
        self,
        color: str,
        text_color: str,
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        thickness: int,
        radius: int,
        annotator_type: str,
        edges: List[Tuple[int, int]],
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(
                str,
                [
                    color,
                    text_color,
                    text_scale,
                    text_thickness,
                    text_padding,
                    thickness,
                    radius,
                    annotator_type,
                    edges,
                ],
            )
        )

        if key not in self.annotatorCache:
            color = str_to_color(color)
            text_color = str_to_color(text_color)

            if annotator_type == "edge":
                self.annotatorCache[key] = sv.EdgeAnnotator(
                    color=color,
                    thickness=thickness,
                    edges=edges,
                )
            elif annotator_type == "vertex":
                self.annotatorCache[key] = sv.VertexAnnotator(
                    color=color,
                    radius=radius,
                )
            elif annotator_type == "vertex_label":
                self.annotatorCache[key] = sv.VertexLabelAnnotator(
                    color=color,
                    text_color=text_color,
                    text_scale=text_scale,
                    text_thickness=text_thickness,
                    text_padding=text_padding,
                    border_radius=radius,
                )

        return self.annotatorCache[key]

    # Function to convert detections to keypoints
    def convert_detections_to_keypoints(self, detections):
        if len(detections) == 0:
            return sv.KeyPoints.empty()
        keypoints_xy, keypoints_confidence, keypoints_class_name = (
            _keypoints_in_skeleton_slots(detections)
        )
        class_id = detections.class_id

        keypoints_kwargs = {
            "xy": np.array(keypoints_xy, dtype=np.float32),
            "class_id": np.array(class_id, dtype=int),
            "data": {"class_name": np.array(keypoints_class_name, dtype=object)},
        }
        if KEYPOINTS_ACCEPTS_CONFIDENCE:
            keypoints_kwargs["confidence"] = np.array(
                keypoints_confidence, dtype=np.float32
            )
        else:
            keypoints_kwargs["keypoint_confidence"] = np.array(
                keypoints_confidence, dtype=np.float32
            )
        return sv.KeyPoints(**keypoints_kwargs)

    def run(
        self,
        image: WorkflowImageData,
        predictions: sv.Detections,
        copy_image: bool,
        annotator_type: Optional[str],
        color: Optional[str],
        text_color: Optional[str],
        text_scale: Optional[float],
        text_thickness: Optional[int],
        text_padding: Optional[int],
        thickness: Optional[int],
        radius: Optional[int],
        edges: Optional[List[Tuple[int, int]]] = None,
    ) -> BlockResult:
        image = ensure_color_image(image)

        if (
            annotator_type == "edge"
            and not edges
            and _is_skeleton_known_not_to_be_coco(predictions)
        ):
            annotator_type = "vertex"
        annotator: sv.EdgeAnnotator = self.getAnnotator(
            color,
            text_color,
            text_scale,
            text_thickness,
            text_padding,
            thickness,
            radius,
            annotator_type,
            edges,
        )

        keypoints = self.convert_detections_to_keypoints(predictions)
        if isinstance(annotator, sv.EdgeAnnotator):
            keypoints = pad_key_points_to_edges(keypoints, edges=annotator.edges)

        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            key_points=keypoints,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }
