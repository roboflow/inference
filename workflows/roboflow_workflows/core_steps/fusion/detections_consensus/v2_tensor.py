import statistics
from collections import Counter
from dataclasses import replace
from enum import Enum
from functools import lru_cache
from typing import (
    Any,
    Dict,
    Generator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)
from uuid import uuid4

import numpy as np
import supervision as sv
import torch
from pydantic import AliasChoices, ConfigDict, Field, PositiveInt
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.oriented import (
    _NATIVE_FRAME_KEYS,
    _OPTIONAL_ROW_KEYS,
    NATIVE_OBB_PREDICTION_TYPE,
    combined_native_header,
    empty_native_like,
    is_native_obb,
    merge_native_semantics,
    native_corners,
    sync_xyxy_from_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    oriented_iou,
    quad_area,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    HOST_MIRROR_KEYS,
    instance_mask_to_numpy,
    take_prediction_by_indices,
)
from roboflow_workflows.environment import WORKFLOWS_IMAGE_TENSOR_DEVICE
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAMES_KEY,
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    INFERENCE_ID_KEY,
    NEAREST_TARGET_DISTANCE_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    PERSPECTIVE_TRANSFORM_KEY,
    PREDICTION_TYPE_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    SCALING_RELATIVE_TO_PARENT_KEY,
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
    SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
    TRACKER_ID_KEY,
    VELOCITY_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import Batch, OutputDefinition
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    DICTIONARY_KIND,
    FLOAT_ZERO_TO_ONE_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    FloatZeroToOne,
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

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

logger = get_logger(__name__)

# Tensor-native detections handled by this block. The consensus pipeline only
# ever needs the bounding-box component, so keypoint predictions (which arrive
# as a `(KeyPoints, Detections)` tuple) are reduced to their `Detections` part
# up-front and the consensus output is always a plain `Detections` /
# `InstanceDetections` (the output kind never includes keypoints, matching the
# numpy block).
TensorNativeDetections = Union[Detections, InstanceDetections]


class AggregationMode(Enum):
    AVERAGE = "average"
    MAX = "max"
    MIN = "min"


class MaskAggregationMode(Enum):
    INTERSECTION = "intersection"
    UNION = "union"
    MAX = "max"
    MIN = "min"


LONG_DESCRIPTION = """
Combine detection predictions from multiple models using a majority vote consensus strategy, merging overlapping detections that receive sufficient votes from different models and aggregating their properties (confidence scores, bounding boxes, masks) into unified consensus detections with improved accuracy and reliability.

## How This Block Works

This block fuses predictions from multiple detection models by requiring agreement (consensus) among models before accepting detections. The block:

1. Takes detection predictions from multiple model sources (object detection, instance segmentation, or keypoint detection) as input
2. Matches detections from different models that overlap spatially by calculating Intersection over Union (IoU) between bounding boxes
3. Compares overlapping detections against an IoU threshold to determine if they represent the same object
4. Counts "votes" for each detection by finding matching detections from other models (subject to class-awareness if enabled)
5. Requires a minimum number of votes (`required_votes`) before accepting a detection as part of the consensus output
6. Aggregates properties of matching detections using configurable modes:
   - **Confidence aggregation**: Combines confidence scores using average, max, or min
   - **Coordinates aggregation**: Merges bounding boxes using average (mean coordinates), max (largest box), or min (smallest box)
   - **Mask aggregation** (for instance segmentation): Combines masks using union, intersection, max, or min
   - **Class selection**: Chooses class name based on majority vote (average), highest confidence (max), or lowest confidence (min)
7. Filters detections based on optional criteria (specific classes to consider, minimum confidence threshold)
8. Determines object presence by checking if the required number of objects (per class or total) are present in consensus results
9. Returns merged consensus detections, object presence indicators, and presence confidence scores

The block enables class-aware or class-agnostic matching: when `class_aware` is true, only detections with matching class names are considered for voting; when false, any overlapping detections (regardless of class) contribute votes. The consensus mechanism helps reduce false positives (detections seen by only one model) and improves reliability by requiring multiple models to agree on object presence. Aggregation modes allow flexibility in how overlapping detections are combined, balancing between conservative (intersection, min) and inclusive (union, max) strategies.

## Common Use Cases

- **Multi-Model Ensemble**: Combine predictions from multiple specialized models (e.g., one optimized for people, another for vehicles) to improve overall detection accuracy, leveraging strengths of different models while filtering out detections that only one model sees
- **Reducing False Positives**: Require consensus from multiple models before accepting detections (e.g., require 2 out of 3 models to detect an object), reducing false positives by filtering out detections seen by only one model
- **Improving Detection Reliability**: Use majority voting to increase confidence in detections (e.g., merge overlapping detections from 3 models, keeping only those with 2+ votes), ensuring only high-confidence, multi-model-agreed detections are retained
- **Object Presence Detection**: Determine if specific objects are present based on consensus (e.g., check if at least 2 "person" detections exist across models, use aggregated confidence to determine presence), enabling robust object presence checking with configurable thresholds
- **Class-Specific Consensus**: Apply different consensus requirements per class (e.g., require 3 votes for "car" but only 2 for "person"), allowing stricter criteria for critical objects while being more lenient for common detections
- **Specialized Model Fusion**: Combine general-purpose and specialized models (e.g., general object detector + specialized license plate detector), creating a unified detection system that benefits from both broad coverage and specific expertise

## Connecting to Other Blocks

The consensus predictions from this block can be connected to:

- **Multiple detection model blocks** (e.g., Object Detection Model, Instance Segmentation Model) to receive predictions from different models that are fused into consensus detections based on majority voting and spatial overlap matching
- **Visualization blocks** (e.g., Bounding Box Visualization, Polygon Visualization, Label Visualization) to display the merged consensus detections, showing unified results from multiple models with improved accuracy
- **Counting and analytics blocks** (e.g., Line Counter, Time in Zone, Velocity) to count or analyze consensus detections, providing more reliable metrics based on multi-model agreement
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload, Webhook Sink) to save or transmit consensus detection results, storing fused predictions that represent multi-model agreement
- **Flow control blocks** (e.g., Continue If) to conditionally trigger downstream processing based on `object_present` indicators or `presence_confidence` scores, enabling workflows that respond to multi-model consensus on object presence
- **Filtering blocks** (e.g., Detections Filter) to further refine consensus detections based on additional criteria, enabling multi-stage filtering after consensus fusion

## Oriented Detections

The block also accepts oriented (rotated) detections. An image whose sources are all ordinary detections is processed exactly as in version 1. When at least one source of an image holds oriented detections, the block works as follows:

- Overlap is the true polygon overlap of the footprints: the four corners of an oriented box, and the upright box of an ordinary detection. An ordinary and an oriented detection of one thin, rotated object can therefore overlap less than `iou_threshold`, even when the ordinary box is exactly the upright bounds of the oriented box. For example, an oriented box of 200 x 20 px turned by 45 degrees overlaps its own upright bounds by about 0.165, which is below the default threshold of 0.3. Lower `iou_threshold` when you combine ordinary and oriented sources on such objects.
- The output is always oriented detections. Each consensus detection is one of the matched oriented detections, unchanged: its corners, its front and its detection ID. The class is selected as in version 1; when no matched oriented detection has that class, the class of the selected oriented detection is used.
- `detections_merge_coordinates_aggregation` selects that detection: `max` and `min` take the oriented detection with the largest and the smallest polygon area, `average` takes the one with the highest confidence. Coordinates are never averaged.
- A group of matched detections without any oriented detection is dropped, also when it has `required_votes` votes from ordinary sources. So when no oriented source holds a detection of an object (for example, when an oriented source is empty), the result can hold no detections, with `object_present` false and an empty `presence_confidence`, although the ordinary sources agree. This is intended.
- The confidence is aggregated over all matched detections, as in version 1. Masks and keypoints of ordinary detections are not used.
- Oriented sources must use the same image coordinate system; otherwise the step fails with an input error.
- A source of ordinary detections is compared with the oriented sources by what it states about its image. The crop offset in the parent image is always compared. The size of the parent image, the size of the image, and the crop offset and size in the root image are compared only when no oriented source states a perspective transform. Blocks that move pixels (for example Perspective Correction) write such a transform, and these fields then describe different things in the two kinds of detections. A field that a source does not state is read as that of a top-level image where this is known, and is not compared otherwise. A difference in a compared field fails the step with an input error.
- Ordinary detections do not record a flip, resize or perspective warp. The block therefore cannot detect an ordinary source that was made on another version of the image than the oriented sources: run all sources of one step on the same image.
- Known limit: ordinary and oriented predictions of the same crop can fail this comparison after they were written to Workflow JSON and sent back as Workflow inputs. The two kinds of JSON state the crop offset in different ways, so the block reads two different offsets for a crop that does not start at (0, 0). The same predictions pass when they come straight from the model blocks.
- Each consensus detection keeps the `tracker_id` of the selected oriented detection. When every source has its own tracker, the selected source can change between frames, and the `tracker_id` of the object changes with it. Place the tracking block after this block when an object must keep one identity.
- When several sources hold oriented detections, class IDs follow the sorted class names of those sources, so the ID of a class can differ from its ID in the original model predictions. Compare results with the original predictions by class name, not by class ID.
- Two consensus detections that would share a detection ID get new IDs.
"""

SHORT_DESCRIPTION = (
    "Combine predictions from multiple detections models to make a "
    "decision about object presence."
)


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Detections Consensus",
            "version": "v2",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "fusion",
            "ui_manifest": {
                "section": "flow_control",
                "icon": "fak fa-circles-overlap",
                "blockPriority": 4,
            },
        }
    )
    type: Literal["roboflow_core/detections_consensus@v2"]
    predictions_batches: List[
        Selector(
            kind=[
                TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
            ]
        ),
    ] = Field(
        min_items=1,
        description="List of references to detection predictions from multiple models. Each model's predictions must be made against the same input image. Predictions can be from object detection, instance segmentation, keypoint detection, or oriented object detection models. The block matches overlapping detections across models and requires a minimum number of votes (required_votes) before accepting detections in the consensus output. Requires at least one prediction source. Supports batch processing. When at least one source holds oriented detections, every consensus detection is one of the oriented detections: a group matched among ordinary sources only is dropped. An oriented source without detections can therefore leave the output empty (object_present false, empty presence_confidence) although the ordinary sources agree. This is intended.",
        examples=[["$steps.a.predictions", "$steps.b.predictions"]],
        validation_alias=AliasChoices("predictions_batches", "predictions"),
    )
    required_votes: Union[PositiveInt, Selector(kind=[INTEGER_KIND])] = Field(
        description="Minimum number of votes (matching detections from different models) required to accept a detection in the consensus output. Detections that receive fewer votes than this threshold are filtered out. For example, if set to 2, at least 2 models must detect an overlapping object (above IoU threshold) for it to appear in the consensus results. Higher values create stricter consensus requirements, reducing false positives but potentially missing detections seen by fewer models. When at least one source holds oriented detections, reaching this number is not enough: the matched group must also hold at least one oriented detection. A group of ordinary detections only is dropped, however many votes it has. With an oriented source that holds no matching detection, the block can therefore return no detections, object_present false and an empty presence_confidence. This is intended.",
        examples=[2, "$inputs.required_votes"],
    )
    class_aware: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=True,
        description="If true, only detections with matching class names from different models are considered as votes for the same object. If false, any overlapping detections (regardless of class) contribute votes. Class-aware mode is more conservative and ensures class consistency in consensus, while class-agnostic mode allows voting across different classes but may merge detections of different object types.",
        examples=[True, "$inputs.class_aware"],
    )
    iou_threshold: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = (
        Field(
            default=0.3,
            description="Intersection over Union (IoU) threshold for considering detections from different models as matching the same object. Detections with IoU above this threshold are considered overlapping and contribute votes to each other. Lower values (e.g., 0.2) are more lenient and match detections with less overlap, while higher values (e.g., 0.5) require stronger spatial overlap for matching. Typical values range from 0.2 to 0.5. Between an ordinary and an oriented detection, the overlap is computed from the upright box of the ordinary detection and the polygon of the oriented detection. A thin, rotated object can stay below the default threshold even when the ordinary box is exactly the upright bounds of the oriented box: an oriented box of 200 x 20 px turned by 45 degrees overlaps its upright bounds by about 0.165. Consider a lower threshold when ordinary and oriented sources are combined.",
            examples=[0.3, "$inputs.iou_threshold"],
        )
    )
    confidence: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(
        default=0.0,
        description="Confidence threshold applied to merged consensus detections. Only detections with aggregated confidence scores above this threshold are included in the output. Set to 0.0 to disable confidence filtering. Higher values filter out low-confidence consensus detections, improving output quality at the cost of potentially removing valid but lower-confidence detections.",
        examples=[0.1, "$inputs.confidence"],
    )
    classes_to_consider: Optional[
        Union[List[str], Selector(kind=[LIST_OF_VALUES_KIND])]
    ] = Field(
        default=None,
        description="Optional list of class names to include in the consensus procedure. If provided, only detections of these classes are considered for voting and merging; all other classes are filtered out before consensus matching. Use this to focus consensus on specific object types while ignoring irrelevant detections. If None, all classes participate in consensus.",
        examples=[["a", "b"], "$inputs.classes_to_consider"],
    )
    required_objects: Optional[
        Union[
            PositiveInt,
            Dict[str, PositiveInt],
            Selector(kind=[INTEGER_KIND, DICTIONARY_KIND]),
        ]
    ] = Field(
        default=None,
        description="Optional minimum number of objects required to determine object presence. Can be an integer (total objects across all classes) or a dictionary mapping class names to per-class minimum counts. Used in conjunction with object_present output to determine if sufficient objects of each class are detected. For example, 3 means at least 3 total objects must be present, while {'person': 2, 'car': 1} requires at least 2 persons and 1 car. If None, object presence is determined solely by whether any consensus detections exist.",
        examples=[3, {"a": 7, "b": 2}, "$inputs.required_objects"],
    )
    presence_confidence_aggregation: AggregationMode = Field(
        default=AggregationMode.MAX,
        description="Aggregation mode for calculating presence confidence scores. Determines how confidence values are combined when computing object presence confidence: 'average' (mean confidence), 'max' (highest confidence), or 'min' (lowest confidence). This mode applies to the presence_confidence output which indicates confidence that required objects are present.",
        examples=["max", "min"],
    )
    detections_merge_confidence_aggregation: AggregationMode = Field(
        default=AggregationMode.AVERAGE,
        description="Aggregation mode for merging confidence scores of overlapping detections. 'average' computes mean confidence (majority vote approach), 'max' uses the highest confidence among matching detections, 'min' uses the lowest confidence. For class selection, 'average' represents majority vote (most common class), 'max' selects class from detection with highest confidence, 'min' selects class from detection with lowest confidence.",
        examples=["min", "max"],
    )
    detections_merge_coordinates_aggregation: AggregationMode = Field(
        default=AggregationMode.AVERAGE,
        description="Aggregation mode for merging bounding box coordinates of overlapping detections. 'average' computes mean coordinates from all matching boxes (balanced approach), 'max' takes the largest box (most inclusive), 'min' takes the smallest box (most conservative). This mode only applies to bounding boxes; mask aggregation uses detections_merge_mask_aggregation instead. When a source holds oriented detections, coordinates are not averaged: 'max' and 'min' take the matching oriented detection with the largest and the smallest polygon area, 'average' takes the one with the highest confidence.",
        examples=["min", "max"],
    )
    detections_merge_mask_aggregation: MaskAggregationMode = Field(
        default=MaskAggregationMode.UNION,
        description="Aggregation mode for merging segmentation masks of overlapping detections. 'union' combines all masks into the largest possible area (most inclusive), 'intersection' takes only the overlapping region (most conservative), 'max' selects the largest mask, 'min' selects the smallest mask. This mode applies only to instance segmentation detections with masks; bounding box detections use detections_merge_coordinates_aggregation instead.",
        examples=["union", "intersection"],
    )
    raise_on_class_name_conflict: bool = Field(
        default=False,
        description="Controls how a class_id that maps to DIFFERENT class names across the merged prediction sources is handled. Tensor-native predictions carry a single class_id->name map per image, so two sources that reuse the same class_id for different classes (e.g. model A uses id 0 for 'car', model B uses id 0 for 'person') collide when their maps are unioned. When False (default), the later source's name wins and a warning is logged, matching the historical permissive behaviour. When True, a real collision (same class_id, different names) raises an error instead of silently mislabeling detections. This option applies to an image whose sources are all ordinary detections. It is ignored for an image with at least one source of oriented detections: no error is raised and no warning is logged there.",
        examples=[False, True],
    )

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["predictions_batches"]

    @classmethod
    @lru_cache(maxsize=None)
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions",
                kind=[
                    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                ],
            ),
            OutputDefinition(
                name="object_present", kind=[BOOLEAN_KIND, DICTIONARY_KIND]
            ),
            OutputDefinition(
                name="presence_confidence",
                kind=[FLOAT_ZERO_TO_ONE_KIND, DICTIONARY_KIND],
            ),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class DetectionsConsensusBlockV2(WorkflowBlock):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        predictions_batches: List[Batch[TensorNativeDetections]],
        required_votes: int,
        class_aware: bool,
        iou_threshold: float,
        confidence: float,
        classes_to_consider: Optional[List[str]],
        required_objects: Optional[Union[int, Dict[str, int]]],
        presence_confidence_aggregation: AggregationMode,
        detections_merge_confidence_aggregation: AggregationMode,
        detections_merge_coordinates_aggregation: AggregationMode,
        detections_merge_mask_aggregation: MaskAggregationMode,
        raise_on_class_name_conflict: bool = False,
    ) -> BlockResult:
        if len(predictions_batches) < 1:
            raise ValueError(
                f"Consensus step requires at least one source of predictions."
            )
        results = []
        for detections_from_sources in zip(*predictions_batches):
            detections_from_sources = [
                _to_bbox_component(detections) for detections in detections_from_sources
            ]
            # An image with at least one source of oriented detections takes the
            # oriented path; every other image takes the unchanged v1 path.
            agree_on_consensus = agree_on_consensus_for_all_detections_sources
            if any(is_native_obb(detections) for detections in detections_from_sources):
                agree_on_consensus = (
                    agree_on_oriented_consensus_for_all_detections_sources
                )
            (
                parent_id,
                object_present,
                presence_confidence,
                consensus_detections,
            ) = agree_on_consensus(
                detections_from_sources=detections_from_sources,
                required_votes=required_votes,
                class_aware=class_aware,
                iou_threshold=iou_threshold,
                confidence=confidence,
                classes_to_consider=classes_to_consider,
                required_objects=required_objects,
                presence_confidence_aggregation=presence_confidence_aggregation,
                detections_merge_confidence_aggregation=detections_merge_confidence_aggregation,
                detections_merge_coordinates_aggregation=detections_merge_coordinates_aggregation,
                detections_merge_mask_aggregation=detections_merge_mask_aggregation,
                raise_on_class_name_conflict=raise_on_class_name_conflict,
            )
            results.append(
                {
                    "predictions": consensus_detections,
                    "object_present": object_present,
                    "presence_confidence": presence_confidence,
                }
            )
        return results


def _to_bbox_component(
    detections: Union[TensorNativeDetections, Tuple],
) -> TensorNativeDetections:
    # Keypoint predictions arrive as a (KeyPoints, Detections) tuple; consensus
    # only operates on bounding boxes so the bbox component is used directly.
    if isinstance(detections, tuple):
        _key_points, bbox_detections = detections
        if bbox_detections is None:
            raise ValueError(
                "Keypoint prediction is missing the bounding-box component "
                "required by the consensus step."
            )
        return bbox_detections
    return detections


def _resolve_class_name(detection: TensorNativeDetections, index: int = 0) -> str:
    # class_name of detection i = image_metadata["class_names"][int(class_id[i])]
    # (fallback f"class_{id}") - mirrors the per-detection class name that the
    # numpy block read from sv.Detections.data["class_name"].
    class_id = int(detection.class_id[index])
    class_names = (detection.image_metadata or {}).get(CLASS_NAMES_KEY) or {}
    return class_names.get(class_id, f"class_{class_id}")


def _resolve_detection_id(detection: TensorNativeDetections, index: int = 0) -> str:
    bboxes_metadata = detection.bboxes_metadata or [{}]
    return bboxes_metadata[index][DETECTION_ID_KEY]


def _xyxy_as_numpy(detection: TensorNativeDetections) -> np.ndarray:
    return detection.xyxy.detach().to("cpu").numpy().astype(float)


def _native_areas(detections: TensorNativeDetections) -> np.ndarray:
    xyxy = _xyxy_as_numpy(detections)
    return (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])


def _empty_native_detections(device: Optional[torch.device] = None) -> Detections:
    # Empties must live on the same device as the predictions they may later be
    # concatenated with (torch.cat rejects mixed devices even for 0-row inputs);
    # callers pass the surrounding predictions' device when one is in scope and
    # the documented native default is used otherwise.
    if device is None:
        device = WORKFLOWS_IMAGE_TENSOR_DEVICE
    return Detections(
        xyxy=torch.zeros((0, 4), dtype=torch.float32, device=device),
        class_id=torch.zeros((0,), dtype=torch.long, device=device),
        confidence=torch.zeros((0,), dtype=torch.float32, device=device),
        image_metadata=None,
        bboxes_metadata=None,
    )


def _handle_class_name_conflict(
    class_id: int,
    existing_name: str,
    new_name: str,
    raise_on_class_name_conflict: bool,
) -> None:
    # A class_id that resolves to DIFFERENT names across sources cannot be
    # represented by the single class_id->name map that tensor-native predictions
    # carry. The numpy block stored a per-row class_name string and stayed correct;
    # here the union has to pick one. Permissive (default): keep the later value
    # and warn — byte-identical output to the historical last-wins behaviour.
    # Strict: raise instead of silently mislabeling every row with this class_id.
    message = (
        f"Conflicting class names for class_id={class_id} while merging "
        f"tensor-native detections: existing '{existing_name}' vs incoming "
        f"'{new_name}'."
    )
    if raise_on_class_name_conflict:
        raise ValueError(
            f"{message} Disable 'raise_on_class_name_conflict' to fall back to the "
            f"permissive behaviour (keep the later value and continue)."
        )
    logger.warning(
        f"{message} Keeping the later value ('{new_name}'); enable "
        f"'raise_on_class_name_conflict' to raise on conflict instead."
    )


def _concat_metadata(
    detections_list: List[TensorNativeDetections],
    raise_on_class_name_conflict: bool = False,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict], Optional[List[dict]]
]:
    # Concatenate xyxy / class_id / confidence / bboxes_metadata of several
    # predictions (masks handled separately). image_metadata is shared within one
    # image so the first non-empty one is carried over as the base, BUT the
    # class_names map is unioned across all sources: each consensus row supplies
    # its own {class_id: class_name} pair, so taking only the first row's map
    # would lose names for every other class in a multi-class consensus output.
    image_metadata = None
    merged_class_names: dict = {}
    for d in detections_list:
        if d.image_metadata is None:
            continue
        if image_metadata is None:
            image_metadata = d.image_metadata
        source_class_names = d.image_metadata.get(CLASS_NAMES_KEY)
        if source_class_names:
            for class_id_key, class_name in source_class_names.items():
                class_id_int = int(class_id_key)
                existing_name = merged_class_names.get(class_id_int)
                if existing_name is not None and existing_name != class_name:
                    _handle_class_name_conflict(
                        class_id=class_id_int,
                        existing_name=existing_name,
                        new_name=class_name,
                        raise_on_class_name_conflict=raise_on_class_name_conflict,
                    )
                merged_class_names[class_id_int] = class_name
    if image_metadata is not None and merged_class_names:
        image_metadata = dict(image_metadata)
        image_metadata[CLASS_NAMES_KEY] = merged_class_names
    bboxes_metadata: Optional[List[dict]] = None
    if any(d.bboxes_metadata is not None for d in detections_list):
        bboxes_metadata = []
        for d in detections_list:
            if d.bboxes_metadata is not None:
                bboxes_metadata.extend(d.bboxes_metadata)
            else:
                bboxes_metadata.extend({} for _ in range(len(d)))
    xyxy = torch.cat([d.xyxy for d in detections_list], dim=0)
    class_id = torch.cat([d.class_id for d in detections_list], dim=0)
    confidence = torch.cat([d.confidence for d in detections_list], dim=0)
    return xyxy, class_id, confidence, image_metadata, bboxes_metadata


def _merge_native_detections(
    detections_list: List[TensorNativeDetections],
    raise_on_class_name_conflict: bool = False,
) -> TensorNativeDetections:
    # Native counterpart of sv.Detections.merge(list): concatenate several
    # predictions into one native object. When any source carries a mask the
    # result is an InstanceDetections whose dense masks are padded to a common
    # (H, W) (mask-less / object-detection rows become zero masks, mirroring the
    # numpy block's zero padding before sv.Detections.merge).
    # SHARED-HELPER CANDIDATE: this inline native merge mirrors the
    # _concatenate_detections helper in query_language and should be consolidated.
    if not detections_list:
        return _empty_native_detections()
    xyxy, class_id, confidence, image_metadata, bboxes_metadata = _concat_metadata(
        detections_list,
        raise_on_class_name_conflict=raise_on_class_name_conflict,
    )
    has_masks = any(
        isinstance(d, InstanceDetections) and d.mask is not None
        for d in detections_list
    )
    if not has_masks:
        return Detections(
            xyxy=xyxy,
            class_id=class_id,
            confidence=confidence,
            image_metadata=image_metadata,
            bboxes_metadata=bboxes_metadata,
        )
    mask_height, mask_width = 0, 0
    for d in detections_list:
        if isinstance(d, InstanceDetections) and d.mask is not None and len(d) > 0:
            sample = instance_mask_to_numpy(d, 0)
            mask_height, mask_width = sample.shape
            break
    mask_rows = []
    for d in detections_list:
        if isinstance(d, InstanceDetections) and d.mask is not None:
            for i in range(len(d)):
                mask_rows.append(instance_mask_to_numpy(d, i))
        else:
            for _ in range(len(d)):
                mask_rows.append(np.zeros((mask_height, mask_width), dtype=bool))
    # Keep the padded mask on the same device as the merged xyxy/class_id/
    # confidence (they come from the input predictions' device); a CPU mask here
    # would build a mixed-device InstanceDetections that later fails to
    # concatenate with CUDA/MPS model predictions.
    mask = torch.from_numpy(np.stack(mask_rows, axis=0)).to(torch.bool).to(xyxy.device)
    return InstanceDetections(
        xyxy=xyxy,
        class_id=class_id,
        confidence=confidence,
        mask=mask,
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )


def does_not_detect_objects_in_any_source(
    detections_from_sources: List[TensorNativeDetections],
) -> bool:
    return all(len(p) == 0 for p in detections_from_sources)


def get_parent_id_of_detections_from_sources(
    detections_from_sources: List[TensorNativeDetections],
) -> str:
    # Per-image parent_id lives in image_metadata (the numpy block read it from
    # the per-detection sv.Detections.data[PARENT_ID_KEY]); a source contributes
    # one parent_id per non-empty prediction.
    encountered_parent_ids = set()
    for detections in detections_from_sources:
        image_metadata = detections.image_metadata or {}
        if PARENT_ID_KEY in image_metadata and len(detections) > 0:
            encountered_parent_ids.add(image_metadata[PARENT_ID_KEY])
    if len(encountered_parent_ids) != 1:
        raise ValueError(
            "Missmatch in predictions - while executing consensus step, "
            "in equivalent batches, detections are assigned different parent "
            "identifiers, whereas consensus can only be applied for predictions "
            "made against the same input."
        )
    return next(iter(encountered_parent_ids))


def filter_predictions(
    predictions: List[TensorNativeDetections],
    classes_to_consider: Optional[List[str]],
) -> List[TensorNativeDetections]:
    if not classes_to_consider:
        return predictions
    filtered = []
    for detections in predictions:
        class_names = (detections.image_metadata or {}).get(CLASS_NAMES_KEY)
        if class_names is None:
            continue
        mask = [
            _resolve_class_name(detections, index) in classes_to_consider
            for index in range(len(detections))
        ]
        indices = [index for index, keep in enumerate(mask) if keep]
        filtered.append(take_prediction_by_indices(detections, indices))
    return filtered


def get_detections_from_different_sources_with_max_overlap(
    detection: TensorNativeDetections,
    source: int,
    detections_from_sources: List[TensorNativeDetections],
    iou_threshold: float,
    class_aware: bool,
    detections_already_considered: Set[str],
    detection_global_index: int,
    iou_matrix: np.ndarray,
    class_names: List[str],
    detection_ids: List[Any],
) -> Dict[int, Tuple[TensorNativeDetections, float]]:
    # IoU and class name are read from the once-computed host structures (see
    # `_precompute_pair_data`) keyed by the detections' global index, rather than
    # computing the IoU and calling `_resolve_class_name` per pair (each of which
    # used to trigger device syncs). The greedy per-source max-overlap bookkeeping,
    # iteration order, and tie behaviour are preserved exactly; single-row
    # predictions are materialised only for the surviving winners, not per pair.
    current_max_overlap: Dict[int, Tuple[int, float]] = {}
    detection_class_name = class_names[detection_global_index]
    for (
        other_source,
        other_global_index,
        other_local_index,
    ) in enumerate_detection_indices(
        detections_from_sources=detections_from_sources,
        excluded_source_id=source,
    ):
        if detection_ids[other_global_index] in detections_already_considered:
            continue
        if class_aware and detection_class_name != class_names[other_global_index]:
            continue
        iou_value = float(iou_matrix[detection_global_index, other_global_index])
        if iou_value <= iou_threshold:
            continue
        if current_max_overlap.get(other_source) is None:
            current_max_overlap[other_source] = (other_local_index, iou_value)
        if current_max_overlap[other_source][1] < iou_value:
            current_max_overlap[other_source] = (other_local_index, iou_value)
    return {
        other_source: (
            take_prediction_by_indices(
                detections_from_sources[other_source], [local_index]
            ),
            iou_value,
        )
        for other_source, (local_index, iou_value) in current_max_overlap.items()
    }


def enumerate_detection_indices(
    detections_from_sources: List[TensorNativeDetections],
    excluded_source_id: Optional[int] = None,
) -> Generator[Tuple[int, int, int], None, None]:
    # Yields (source_id, global_index, local_index) WITHOUT materialising a
    # single-row prediction per detection - the O(N^2) matching loop only needs
    # indices into the precomputed host structures. `global_index` is the
    # absolute position in the source-ordered concatenation (excluded sources
    # still advance the offset) so it indexes `iou_matrix` / `class_names` /
    # `detection_ids` consistently regardless of `excluded_source_id`.
    global_offset = 0
    for source_id, detections in enumerate(detections_from_sources):
        n = len(detections)
        if excluded_source_id == source_id:
            global_offset += n
            continue
        for i in range(n):
            yield source_id, global_offset + i, i
        global_offset += n


def enumerate_detections(
    detections_from_sources: List[TensorNativeDetections],
    excluded_source_id: Optional[int] = None,
) -> Generator[Tuple[int, int, TensorNativeDetections], None, None]:
    for source_id, global_index, local_index in enumerate_detection_indices(
        detections_from_sources=detections_from_sources,
        excluded_source_id=excluded_source_id,
    ):
        yield source_id, global_index, take_prediction_by_indices(
            detections_from_sources[source_id], [local_index]
        )


def _precompute_pair_data(
    detections_from_sources: List[TensorNativeDetections],
) -> Tuple[np.ndarray, List[str], List[Any]]:
    """One host download per tensor field per source, then a single vectorised
    IoU matrix over every detection. `global index` = position in the
    source-ordered concatenation of all detections.

    - `iou_matrix[a, b]` is bit-identical to the IoU of v1 for the two rows
      (`calculate_iou` there): the same `sv.box_iou_batch` arithmetic (float32
      internally), computed per cell independently, and the `nan_to_num`
      mirrors its `if math.isnan(iou): iou = 0` guard.
    - `class_names[g]` mirrors `_resolve_class_name` (each source's own
      `image_metadata` class-names map, `f"class_{id}"` fallback).
    - `detection_ids[g]` mirrors `_resolve_detection_id` (reads
      `bboxes_metadata`; KeyError-compatible when a reached row lacks metadata).
    """
    xyxy_arrays: List[np.ndarray] = []
    class_names: List[str] = []
    detection_ids: List[Any] = []
    for detections in detections_from_sources:
        n = len(detections)
        if n == 0:
            continue
        xyxy_arrays.append(_xyxy_as_numpy(detections))
        class_id = detections.class_id.detach().to("cpu").numpy()
        class_names_map = (detections.image_metadata or {}).get(CLASS_NAMES_KEY) or {}
        class_names.extend(
            class_names_map.get(int(c), f"class_{int(c)}") for c in class_id
        )
        bboxes_metadata = detections.bboxes_metadata
        for i in range(n):
            row_metadata = bboxes_metadata[i] if bboxes_metadata is not None else {}
            detection_ids.append(row_metadata[DETECTION_ID_KEY])
    if xyxy_arrays:
        all_xyxy = np.concatenate(xyxy_arrays, axis=0)
        iou_matrix = np.nan_to_num(sv.box_iou_batch(all_xyxy, all_xyxy))
    else:
        iou_matrix = np.zeros((0, 0), dtype=np.float32)
    return iou_matrix, class_names, detection_ids


def agree_on_consensus_for_all_detections_sources(
    detections_from_sources: List[TensorNativeDetections],
    required_votes: int,
    class_aware: bool,
    iou_threshold: float,
    confidence: float,
    classes_to_consider: Optional[List[str]],
    required_objects: Optional[Union[int, Dict[str, int]]],
    presence_confidence_aggregation: AggregationMode,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
    detections_merge_mask_aggregation: MaskAggregationMode,
    raise_on_class_name_conflict: bool = False,
) -> Tuple[str, bool, Dict[str, float], TensorNativeDetections]:
    if does_not_detect_objects_in_any_source(
        detections_from_sources=detections_from_sources
    ):
        return (
            "undefined",
            False,
            {},
            _empty_native_detections(
                device=(
                    detections_from_sources[0].xyxy.device
                    if detections_from_sources
                    else None
                )
            ),
        )
    parent_id = get_parent_id_of_detections_from_sources(
        detections_from_sources=detections_from_sources,
    )
    detections_from_sources = filter_predictions(
        predictions=detections_from_sources,
        classes_to_consider=classes_to_consider,
    )
    # One host download per tensor field per source + one vectorised IoU matrix,
    # replacing the per-pair IoU / `_resolve_class_name` device syncs.
    iou_matrix, class_names, detection_ids = _precompute_pair_data(
        detections_from_sources
    )
    detections_already_considered = set()
    consensus_detections = []
    for source_id, detection_global_index, detection in enumerate_detections(
        detections_from_sources=detections_from_sources
    ):
        (
            consensus_detections_update,
            detections_already_considered,
        ) = get_consensus_for_single_detection(
            detection=detection,
            source_id=source_id,
            detections_from_sources=detections_from_sources,
            iou_threshold=iou_threshold,
            class_aware=class_aware,
            required_votes=required_votes,
            confidence=confidence,
            detections_merge_confidence_aggregation=detections_merge_confidence_aggregation,
            detections_merge_coordinates_aggregation=detections_merge_coordinates_aggregation,
            detections_merge_mask_aggregation=detections_merge_mask_aggregation,
            detections_already_considered=detections_already_considered,
            detection_global_index=detection_global_index,
            iou_matrix=iou_matrix,
            class_names=class_names,
            detection_ids=detection_ids,
            raise_on_class_name_conflict=raise_on_class_name_conflict,
        )
        consensus_detections += consensus_detections_update
    consensus_detections = _merge_native_detections(
        consensus_detections,
        raise_on_class_name_conflict=raise_on_class_name_conflict,
    )
    (
        object_present,
        presence_confidence,
    ) = check_objects_presence_in_consensus_detections(
        consensus_detections=consensus_detections,
        aggregation_mode=presence_confidence_aggregation,
        class_aware=class_aware,
        required_objects=required_objects,
    )
    return (
        parent_id,
        object_present,
        presence_confidence,
        consensus_detections,
    )


def get_consensus_for_single_detection(
    detection: TensorNativeDetections,
    source_id: int,
    detections_from_sources: List[TensorNativeDetections],
    iou_threshold: float,
    class_aware: bool,
    required_votes: int,
    confidence: float,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
    detections_merge_mask_aggregation: MaskAggregationMode,
    detections_already_considered: Set[str],
    detection_global_index: int,
    iou_matrix: np.ndarray,
    class_names: List[str],
    detection_ids: List[Any],
    raise_on_class_name_conflict: bool = False,
) -> Tuple[List[TensorNativeDetections], Set[str]]:
    if (
        len(detection)
        and _resolve_detection_id(detection) in detections_already_considered
    ):
        return [], detections_already_considered
    consensus_detections = []
    detections_with_max_overlap = (
        get_detections_from_different_sources_with_max_overlap(
            detection=detection,
            source=source_id,
            detections_from_sources=detections_from_sources,
            iou_threshold=iou_threshold,
            class_aware=class_aware,
            detections_already_considered=detections_already_considered,
            detection_global_index=detection_global_index,
            iou_matrix=iou_matrix,
            class_names=class_names,
            detection_ids=detection_ids,
        )
    )

    if len(detections_with_max_overlap) < (required_votes - 1):
        # Returning empty list of detections
        return consensus_detections, detections_already_considered
    # Mask handling: object-detection rows have no mask while instance-
    # segmentation rows do. The numpy block padded any missing mask with zeros so
    # the group could stack; here the per-row masks are materialised to numpy and
    # padded to a common shape before aggregation, never round-tripping sv.
    detection_mask = _single_mask(detection)
    overlap_masks = {
        other_source: _single_mask(matched_value[0])
        for other_source, matched_value in detections_with_max_overlap.items()
    }
    if detection_mask is not None:
        for other_source, matched_mask in overlap_masks.items():
            if matched_mask is None:
                overlap_masks[other_source] = np.zeros(detection_mask.shape, dtype=bool)
    else:
        shape = None
        for matched_mask in overlap_masks.values():
            if matched_mask is not None:
                shape = matched_mask.shape
                break
        if shape:
            for other_source, matched_mask in overlap_masks.items():
                if matched_mask is None:
                    overlap_masks[other_source] = np.zeros(shape, dtype=bool)
            detection_mask = np.zeros(shape, dtype=bool)
    group_detections = [detection] + [
        matched_value[0] for matched_value in detections_with_max_overlap.values()
    ]
    group_masks = (
        [detection_mask]
        + [overlap_masks[other_source] for other_source in detections_with_max_overlap]
        if detection_mask is not None
        else None
    )
    merged_detection = merge_detections(
        detections=group_detections,
        masks=group_masks,
        confidence_aggregation_mode=detections_merge_confidence_aggregation,
        boxes_aggregation_mode=detections_merge_coordinates_aggregation,
        mask_aggregation_mode=detections_merge_mask_aggregation,
        raise_on_class_name_conflict=raise_on_class_name_conflict,
    )
    if float(merged_detection.confidence[0]) < confidence:
        # Returning empty list of detections
        return consensus_detections, detections_already_considered
    consensus_detections.append(merged_detection)
    detections_already_considered.add(_resolve_detection_id(detection))
    for matched_value in detections_with_max_overlap.values():
        detections_already_considered.add(_resolve_detection_id(matched_value[0]))
    return consensus_detections, detections_already_considered


def _single_mask(detection: TensorNativeDetections) -> Optional[np.ndarray]:
    # One detection's mask as a numpy (H, W) bool array, or None for object
    # detection. `detection` is always a single-row prediction here.
    if not isinstance(detection, InstanceDetections) or detection.mask is None:
        return None
    if len(detection) == 0:
        return None
    return instance_mask_to_numpy(detection, 0)


def check_objects_presence_in_consensus_detections(
    consensus_detections: TensorNativeDetections,
    class_aware: bool,
    aggregation_mode: AggregationMode,
    required_objects: Optional[Union[int, Dict[str, int]]],
) -> Tuple[bool, Dict[str, float]]:
    if len(consensus_detections) == 0:
        return False, {}
    if required_objects is None:
        required_objects = 0
    if isinstance(required_objects, dict) and not class_aware:
        required_objects = sum(required_objects.values())
    if (
        isinstance(required_objects, int)
        and len(consensus_detections) < required_objects
    ):
        return False, {}
    if not class_aware:
        aggregated_confidence = aggregate_field_values(
            detections=consensus_detections,
            field="confidence",
            aggregation_mode=aggregation_mode,
        )
        return True, {"any_object": aggregated_confidence}
    class_names = [
        _resolve_class_name(consensus_detections, index)
        for index in range(len(consensus_detections))
    ]
    class2detections = {}
    for class_name in set(class_names):
        indices = [
            index for index, name in enumerate(class_names) if name == class_name
        ]
        class2detections[class_name] = take_prediction_by_indices(
            consensus_detections, indices
        )
    if isinstance(required_objects, dict):
        for requested_class, required_objects_count in required_objects.items():
            if (
                requested_class not in class2detections
                or len(class2detections[requested_class]) < required_objects_count
            ):
                return False, {}
    class2confidence = {
        class_name: aggregate_field_values(
            detections=class_detections,
            field="confidence",
            aggregation_mode=aggregation_mode,
        )
        for class_name, class_detections in class2detections.items()
    }
    return True, class2confidence


def merge_detections(
    detections: List[TensorNativeDetections],
    masks: Optional[List[np.ndarray]],
    confidence_aggregation_mode: AggregationMode,
    boxes_aggregation_mode: AggregationMode,
    mask_aggregation_mode: MaskAggregationMode,
    raise_on_class_name_conflict: bool = False,
) -> TensorNativeDetections:
    # `detections` is the native group of overlapping detections (one single-row
    # prediction per voting source). `masks` is the parallel list of numpy masks
    # (already padded to a common shape) or None when no source carried a mask.
    # The aggregation group only needs xyxy / class_id / confidence / metadata
    # (masks come from the `masks` argument), so it is concatenated mask-free.
    group_xyxy, group_class_id, group_confidence, group_metadata, _ = _concat_metadata(
        detections,
        raise_on_class_name_conflict=raise_on_class_name_conflict,
    )
    group = Detections(
        xyxy=group_xyxy,
        class_id=group_class_id,
        confidence=group_confidence,
        image_metadata=group_metadata,
    )
    class_name, class_id = AGGREGATION_MODE2CLASS_SELECTOR[confidence_aggregation_mode](
        group
    )
    if masks is not None:
        mask_stack = np.stack(masks, axis=0)
        aggregated_mask = np.array(
            [AGGREGATION_MODE2MASKS_AGGREGATOR[mask_aggregation_mode](mask_stack)]
        )
        x1, y1, x2, y2 = sv.mask_to_xyxy(aggregated_mask)[0]
        # Keep the merged output on the native inputs' device (the documented
        # native-output contract); CPU allocations here would later fail to
        # concatenate with CUDA/MPS model predictions.
        output_mask = torch.from_numpy(aggregated_mask.astype(bool)).to(
            group.xyxy.device
        )
    else:
        output_mask = None
        x1, y1, x2, y2 = AGGREGATION_MODE2BOXES_AGGREGATOR[boxes_aggregation_mode](
            group
        )
    # Per-image state is carried in image_metadata; the merged consensus row is a
    # fresh detection so it gets a new detection_id in bboxes_metadata while the
    # class_names map carries the chosen class. The source image_metadata supplies
    # parent/root coordinates which are shared across the same input image.
    source_metadata = group.image_metadata or {}
    image_metadata = {
        CLASS_NAMES_KEY: {int(class_id): class_name},
        PARENT_ID_KEY: source_metadata.get(PARENT_ID_KEY),
        PREDICTION_TYPE_KEY: "object-detection",
        PARENT_COORDINATES_KEY: source_metadata.get(PARENT_COORDINATES_KEY),
        PARENT_DIMENSIONS_KEY: source_metadata.get(PARENT_DIMENSIONS_KEY),
        ROOT_PARENT_ID_KEY: source_metadata.get(ROOT_PARENT_ID_KEY),
        ROOT_PARENT_COORDINATES_KEY: source_metadata.get(ROOT_PARENT_COORDINATES_KEY),
        ROOT_PARENT_DIMENSIONS_KEY: source_metadata.get(ROOT_PARENT_DIMENSIONS_KEY),
        IMAGE_DIMENSIONS_KEY: source_metadata.get(IMAGE_DIMENSIONS_KEY),
    }
    if SCALING_RELATIVE_TO_PARENT_KEY in source_metadata:
        image_metadata[SCALING_RELATIVE_TO_PARENT_KEY] = source_metadata[
            SCALING_RELATIVE_TO_PARENT_KEY
        ]
    else:
        image_metadata[SCALING_RELATIVE_TO_PARENT_KEY] = 1.0
    if SCALING_RELATIVE_TO_ROOT_PARENT_KEY in source_metadata:
        image_metadata[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = source_metadata[
            SCALING_RELATIVE_TO_ROOT_PARENT_KEY
        ]
    else:
        image_metadata[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = 1.0
    device = group.xyxy.device
    xyxy = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32, device=device)
    class_id_tensor = torch.tensor([class_id], dtype=torch.long, device=device)
    confidence_tensor = torch.tensor(
        [
            aggregate_field_values(
                detections=group,
                field="confidence",
                aggregation_mode=confidence_aggregation_mode,
            )
        ],
        dtype=torch.float32,
        device=device,
    )
    bboxes_metadata = [{DETECTION_ID_KEY: str(uuid4())}]
    if output_mask is not None:
        return InstanceDetections(
            xyxy=xyxy,
            class_id=class_id_tensor,
            confidence=confidence_tensor,
            mask=output_mask,
            image_metadata=image_metadata,
            bboxes_metadata=bboxes_metadata,
        )
    return Detections(
        xyxy=xyxy,
        class_id=class_id_tensor,
        confidence=confidence_tensor,
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )


def get_majority_class(detections: TensorNativeDetections) -> Tuple[str, int]:
    class_counts = Counter(
        [
            (_resolve_class_name(detections, index), int(detections.class_id[index]))
            for index in range(len(detections))
        ]
    )
    return class_counts.most_common(1)[0][0]


def get_class_of_most_confident_detection(
    detections: TensorNativeDetections,
) -> Tuple[str, int]:
    confidences: List[float] = (
        detections.confidence.detach().to("cpu").numpy().astype(float).tolist()
    )
    max_confidence_index = confidences.index(max(confidences))
    return (
        _resolve_class_name(detections, max_confidence_index),
        int(detections.class_id[max_confidence_index]),
    )


def get_class_of_least_confident_detection(
    detections: TensorNativeDetections,
) -> Tuple[str, int]:
    confidences: List[float] = (
        detections.confidence.detach().to("cpu").numpy().astype(float).tolist()
    )
    min_confidence_index = confidences.index(min(confidences))
    return (
        _resolve_class_name(detections, min_confidence_index),
        int(detections.class_id[min_confidence_index]),
    )


AGGREGATION_MODE2CLASS_SELECTOR = {
    AggregationMode.MAX: get_class_of_most_confident_detection,
    AggregationMode.MIN: get_class_of_least_confident_detection,
    AggregationMode.AVERAGE: get_majority_class,
}


def get_average_bounding_box(
    detections: TensorNativeDetections,
) -> Tuple[int, int, int, int]:
    if len(detections) == 0:
        return (0.0, 0.0, 0.0, 0.0)

    avg_xyxy = np.mean(_xyxy_as_numpy(detections), axis=0)
    return tuple(avg_xyxy)


def get_smallest_bounding_box(
    detections: TensorNativeDetections,
) -> Tuple[int, int, int, int]:
    areas: List[float] = _native_areas(detections).astype(float).tolist()
    min_area = min(areas)
    min_area_index = areas.index(min_area)
    return tuple(_xyxy_as_numpy(detections)[min_area_index])


def get_largest_bounding_box(
    detections: TensorNativeDetections,
) -> Tuple[int, int, int, int]:
    areas: List[float] = _native_areas(detections).astype(float).tolist()
    max_area = max(areas)
    max_area_index = areas.index(max_area)
    return tuple(_xyxy_as_numpy(detections)[max_area_index])


AGGREGATION_MODE2BOXES_AGGREGATOR = {
    AggregationMode.MAX: get_largest_bounding_box,
    AggregationMode.MIN: get_smallest_bounding_box,
    AggregationMode.AVERAGE: get_average_bounding_box,
}


def get_intersection_mask(mask: np.ndarray) -> np.ndarray:
    return np.all(mask, axis=0)


def get_union_mask(mask: np.ndarray) -> np.ndarray:
    return np.any(mask, axis=0)


def get_smallest_mask(mask: np.ndarray) -> np.ndarray:
    areas: List[float] = [float(m.sum()) for m in mask]
    min_area = min(areas)
    min_area_index = areas.index(min_area)
    return mask[min_area_index]


def get_largest_mask(mask: np.ndarray) -> np.ndarray:
    areas: List[float] = [float(m.sum()) for m in mask]
    max_area = max(areas)
    max_area_index = areas.index(max_area)
    return mask[max_area_index]


AGGREGATION_MODE2MASKS_AGGREGATOR = {
    MaskAggregationMode.MAX: get_largest_mask,
    MaskAggregationMode.MIN: get_smallest_mask,
    MaskAggregationMode.UNION: get_union_mask,
    MaskAggregationMode.INTERSECTION: get_intersection_mask,
}


AGGREGATION_MODE2FIELD_AGGREGATOR = {
    AggregationMode.MAX: max,
    AggregationMode.MIN: min,
    AggregationMode.AVERAGE: statistics.mean,
}


def aggregate_field_values(
    detections: TensorNativeDetections,
    field: str,
    aggregation_mode: AggregationMode = AggregationMode.AVERAGE,
) -> float:
    values = []
    if hasattr(detections, field):
        values = getattr(detections, field)
        if isinstance(values, torch.Tensor):
            values = values.detach().to("cpu").numpy().astype(float).tolist()
        elif isinstance(values, np.ndarray):
            values = values.astype(float).tolist()
    return AGGREGATION_MODE2FIELD_AGGREGATOR[aggregation_mode](values)


# --------------------------------------------------------------------------
# Oriented path. Everything above is the v1 logic, unchanged: it serves every
# image without oriented detections. The functions below serve an image with
# at least one source of oriented detections (all sources oriented, or a mix
# of oriented and ordinary ones). An oriented source is a `Detections` whose
# rows keep their corners, heading and class name in `bboxes_metadata`.
# --------------------------------------------------------------------------


def agree_on_oriented_consensus_for_all_detections_sources(
    detections_from_sources: List[TensorNativeDetections],
    required_votes: int,
    class_aware: bool,
    iou_threshold: float,
    confidence: float,
    classes_to_consider: Optional[List[str]],
    required_objects: Optional[Union[int, Dict[str, int]]],
    presence_confidence_aggregation: AggregationMode,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
    detections_merge_mask_aggregation: MaskAggregationMode,
    raise_on_class_name_conflict: bool = False,
) -> Tuple[str, bool, Dict[str, float], TensorNativeDetections]:
    # `detections_merge_mask_aggregation` is not used: the result holds oriented
    # boxes and no masks. `raise_on_class_name_conflict` is not used either: the
    # class ids of the result never collide (see
    # `merge_oriented_consensus_detections`).
    detections_from_sources = [
        (
            fill_frame_of_oriented_header_from_rows(detections)
            if is_native_obb(detections)
            else detections
        )
        for detections in detections_from_sources
    ]
    oriented_sources = [
        detections
        for detections in detections_from_sources
        if is_native_obb(detections)
    ]
    header = get_header_of_oriented_consensus(oriented_sources=oriented_sources)
    empty_consensus = replace(
        empty_native_like(oriented_sources[0]),
        image_metadata=get_image_metadata_of_oriented_consensus(
            header=header, class_ids=[], bboxes_metadata=[]
        ),
    )
    if does_not_detect_objects_in_any_source(
        detections_from_sources=detections_from_sources
    ):
        return "undefined", False, {}, empty_consensus
    parent_id = get_parent_id_of_detections_from_sources(
        detections_from_sources=detections_from_sources,
    )
    verify_image_frame_of_ordinary_sources(
        detections_from_sources=detections_from_sources, header=header
    )
    detections_from_sources = filter_predictions_by_class_names_of_rows(
        predictions=detections_from_sources,
        classes_to_consider=classes_to_consider,
    )
    consensus_detections = get_oriented_consensus_detections(
        detections_from_sources=detections_from_sources,
        iou_threshold=iou_threshold,
        class_aware=class_aware,
        required_votes=required_votes,
        confidence=confidence,
        detections_merge_confidence_aggregation=detections_merge_confidence_aggregation,
        detections_merge_coordinates_aggregation=detections_merge_coordinates_aggregation,
    )
    consensus_detections = merge_oriented_consensus_detections(
        consensus_detections=consensus_detections,
        detections_from_sources=detections_from_sources,
        header=header,
        empty_consensus=empty_consensus,
        remap_class_ids=len(oriented_sources) > 1,
    )
    (
        object_present,
        presence_confidence,
    ) = check_objects_presence_in_oriented_consensus_detections(
        consensus_detections=consensus_detections,
        aggregation_mode=presence_confidence_aggregation,
        class_aware=class_aware,
        required_objects=required_objects,
    )
    return (
        parent_id,
        object_present,
        presence_confidence,
        consensus_detections,
    )


def fill_frame_of_oriented_header_from_rows(
    detections: TensorNativeDetections,
) -> TensorNativeDetections:
    # The header owns the image frame. A frame key it lacks (Detections
    # Combine keeps the header of an empty first input, and that header has no
    # parent id) is filled from row 0, as the NumPy block does when it reads
    # the source. The input carrier is not changed.
    entries = detections.bboxes_metadata or []
    image_metadata = dict(detections.image_metadata or {})
    missing_keys = [
        key
        for key in _NATIVE_FRAME_KEYS
        if key not in image_metadata and entries and key in (entries[0] or {})
    ]
    if not missing_keys:
        return detections
    for key in missing_keys:
        value = entries[0][key]
        image_metadata[key] = value.tolist() if isinstance(value, np.ndarray) else value
    return replace(detections, image_metadata=image_metadata)


def check_objects_presence_in_oriented_consensus_detections(
    consensus_detections: TensorNativeDetections,
    class_aware: bool,
    aggregation_mode: AggregationMode,
    required_objects: Optional[Union[int, Dict[str, int]]],
) -> Tuple[bool, Dict[str, float]]:
    # The presence check of v1, with one difference: the class names are those
    # of the rows. One class id can stand for two classes in an oriented result
    # (the class ids of a single source are kept), so the per-image map of
    # class names by class id cannot tell them apart.
    if len(consensus_detections) == 0:
        return False, {}
    if required_objects is None:
        required_objects = 0
    if isinstance(required_objects, dict) and not class_aware:
        required_objects = sum(required_objects.values())
    if (
        isinstance(required_objects, int)
        and len(consensus_detections) < required_objects
    ):
        return False, {}
    if not class_aware:
        aggregated_confidence = aggregate_field_values(
            detections=consensus_detections,
            field="confidence",
            aggregation_mode=aggregation_mode,
        )
        return True, {"any_object": aggregated_confidence}
    class_names = get_class_names_of_rows(consensus_detections)
    class2detections = {}
    for class_name in set(class_names):
        indices = [
            index for index, name in enumerate(class_names) if name == class_name
        ]
        class2detections[class_name] = take_prediction_by_indices(
            consensus_detections, indices
        )
    if isinstance(required_objects, dict):
        for requested_class, required_objects_count in required_objects.items():
            if (
                requested_class not in class2detections
                or len(class2detections[requested_class]) < required_objects_count
            ):
                return False, {}
    class2confidence = {
        class_name: aggregate_field_values(
            detections=class_detections,
            field="confidence",
            aggregation_mode=aggregation_mode,
        )
        for class_name, class_detections in class2detections.items()
    }
    return True, class2confidence


def get_header_of_oriented_consensus(
    oriented_sources: List[TensorNativeDetections],
) -> dict:
    # One header for the result: the image frame of the first oriented source
    # that has rows, and the class table of all oriented sources. Sources in
    # different image coordinate systems raise `RuntimeInputError`.
    primary = next(
        (detections for detections in oriented_sources if len(detections)),
        oriented_sources[0],
    )
    carrier = empty_native_like(primary)
    try:
        for detections in oriented_sources:
            if detections is primary:
                continue
            carrier = replace(
                carrier,
                image_metadata=combined_native_header(
                    carrier.image_metadata or {},
                    detections.image_metadata or {},
                    class_heading=merge_native_semantics(carrier, detections),
                ),
            )
    except ValueError as error:
        raise RuntimeInputError(
            public_message="Cannot agree on consensus for oriented detections: "
            f"{error}",
            context="workflow_execution | step_execution",
            inner_error=error,
        ) from error
    return carrier.image_metadata or {}


def verify_image_frame_of_ordinary_sources(
    detections_from_sources: List[TensorNativeDetections], header: dict
) -> None:
    # An ordinary detection states less about its image frame than an oriented
    # one: offsets and sizes per image, never a transform. These fields are
    # compared with the header of the oriented sources.
    # An oriented header without a parent or root offset is a top-level image:
    # the offset reads as (0, 0). The carrier of an ordinary prediction holds
    # (0, 0) and its image size for an origin that was not stated
    # (`deserializers_tensor._origin_coordinates_from_serialized`); the NumPy
    # block reads a missing field the same way. A size the oriented header
    # lacks is not compared, and neither is a field the ordinary carrier lacks.
    # A source without rows is not compared either: the NumPy block reads these
    # fields from the rows.
    # A block that moves pixels (Perspective Correction, Image Preprocessing)
    # writes a transform to the oriented header, and the image size and the
    # root fields of that header then describe the new canvas. Ordinary
    # detections keep the values of the source image there, so these fields
    # are not compared with such a header.
    # The parent size is not compared with such a header either. The output
    # image of these blocks keeps the parent of the source image, and the size
    # of that parent is filled in on first read: it is the size of the source
    # image when a step read the lineage of the source image before the output
    # image was made, and the size of the new canvas otherwise. Which of the
    # two happens depends on the order the steps run in, so one valid workflow
    # would pass in one run and fail in another.
    # The parent offset is stated explicitly and no block rewrites it, so it
    # is always compared.
    keys = [PARENT_COORDINATES_KEY]
    if PERSPECTIVE_TRANSFORM_KEY not in header:
        keys += [
            PARENT_DIMENSIONS_KEY,
            IMAGE_DIMENSIONS_KEY,
            ROOT_PARENT_COORDINATES_KEY,
            ROOT_PARENT_DIMENSIONS_KEY,
        ]
    for detections in detections_from_sources:
        if is_native_obb(detections) or len(detections) == 0:
            continue
        image_metadata = detections.image_metadata or {}
        for key in keys:
            is_offset = key in (PARENT_COORDINATES_KEY, ROOT_PARENT_COORDINATES_KEY)
            expected = header.get(key)
            if expected is None and is_offset:
                expected = [0, 0]
            if expected is None or image_metadata.get(key) is None:
                continue
            stated = np.asarray(image_metadata[key], dtype=np.float64).reshape(-1)
            expected = np.asarray(expected, dtype=np.float64).reshape(-1)
            if stated.shape != expected.shape or np.any(stated != expected):
                raise RuntimeInputError(
                    public_message="Cannot agree on consensus: ordinary detections "
                    "and oriented detections must use the same image coordinate "
                    f"system. They state different `{key}`.",
                    context="workflow_execution | step_execution",
                )


def get_image_metadata_of_oriented_consensus(
    header: dict, class_ids: List[int], bboxes_metadata: List[dict]
) -> dict:
    # The header of a tensor carrier also states, once per image, the class
    # names by class id, the prediction type and the inference id of row 0. A
    # result without rows has no row to take an inference id from.
    image_metadata = {
        key: value for key, value in header.items() if key != INFERENCE_ID_KEY
    }
    image_metadata[CLASS_NAMES_KEY] = {
        int(class_id): str(entry["class_name"])
        for class_id, entry in zip(class_ids, bboxes_metadata)
    }
    image_metadata[PREDICTION_TYPE_KEY] = NATIVE_OBB_PREDICTION_TYPE
    if bboxes_metadata:
        image_metadata[INFERENCE_ID_KEY] = str(bboxes_metadata[0][INFERENCE_ID_KEY])
    return image_metadata


def get_class_names_of_rows(detections: TensorNativeDetections) -> List[str]:
    # An ordinary row reads the per-image class names map, as v1 does. An
    # oriented row states its own class name.
    class_ids = detections.class_id.detach().to("cpu").numpy()
    class_names_map = (detections.image_metadata or {}).get(CLASS_NAMES_KEY) or {}
    class_names = [
        class_names_map.get(int(class_id), f"class_{int(class_id)}")
        for class_id in class_ids
    ]
    if not is_native_obb(detections):
        return class_names
    return [
        str((entry or {}).get("class_name", class_name))
        for entry, class_name in zip(detections.bboxes_metadata or [], class_names)
    ]


def filter_predictions_by_class_names_of_rows(
    predictions: List[TensorNativeDetections],
    classes_to_consider: Optional[List[str]],
) -> List[TensorNativeDetections]:
    if not classes_to_consider:
        return predictions
    filtered = []
    for detections in predictions:
        if (
            not is_native_obb(detections)
            and (detections.image_metadata or {}).get(CLASS_NAMES_KEY) is None
        ):
            # As v1: an ordinary source without class names is left out.
            continue
        indices = [
            index
            for index, class_name in enumerate(get_class_names_of_rows(detections))
            if class_name in classes_to_consider
        ]
        filtered.append(take_prediction_by_indices(detections, indices))
    return filtered


def get_footprints_of_detections(detections: TensorNativeDetections) -> np.ndarray:
    # (N, 4, 2) on the host: the corners of an oriented box, or the upright box
    # of an ordinary detection as a polygon of four corners.
    # A box warped by a perspective transform is a quadrilateral: its corners
    # are used as they are, nothing is refitted to a rectangle.
    if is_native_obb(detections):
        return native_corners(detections)
    x_min, y_min, x_max, y_max = _xyxy_as_numpy(detections).reshape(-1, 4).T
    return np.stack(
        (
            np.stack((x_min, y_min), axis=1),
            np.stack((x_max, y_min), axis=1),
            np.stack((x_max, y_max), axis=1),
            np.stack((x_min, y_max), axis=1),
        ),
        axis=1,
    )


# The confidence of an ordinary detection is stored in float32 by the tensor
# carrier and in float64 by the NumPy carrier: 0.9 is 0.89999998 in the first.
# An oriented detection holds float64 in both. A float32 confidence differs
# from the written number by at most 2**-25 (3e-8), and so does a mean, a
# maximum or a minimum of such confidences. A group with an ordinary member
# meets the confidence threshold when its merged confidence is not lower by
# more than this tolerance: both blocks then decide the same for the same
# written numbers, and a mean of 0.6 and 0.9 meets a threshold of 0.75, as it
# does in v1 for two ordinary detections.
MIXED_GROUP_CONFIDENCE_TOLERANCE = 1e-7


def get_oriented_consensus_detections(
    detections_from_sources: List[TensorNativeDetections],
    iou_threshold: float,
    class_aware: bool,
    required_votes: int,
    confidence: float,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
) -> List[Tuple[int, int, float]]:
    # The matching of v1 (source order, the best overlap per other source, a
    # detection is used once), with two differences: the overlap is the polygon
    # overlap of the footprints, and a used detection is tracked by its
    # position, not by its detection id. Everything is read to the host once
    # per source. Returns (source, row, merged confidence) per consensus
    # detection.
    oriented = [is_native_obb(detections) for detections in detections_from_sources]
    footprints = [
        get_footprints_of_detections(detections)
        for detections in detections_from_sources
    ]
    class_names = [
        get_class_names_of_rows(detections) for detections in detections_from_sources
    ]
    source_confidences = [
        detections.confidence.detach().to("cpu").numpy().astype(float).tolist()
        for detections in detections_from_sources
    ]
    offsets = np.cumsum(
        [0] + [len(detections) for detections in detections_from_sources]
    )
    all_footprints = np.concatenate(footprints + [np.empty((0, 4, 2))], axis=0)
    overlaps = oriented_iou(all_footprints, all_footprints)
    considered = [
        np.zeros(len(detections), dtype=bool) for detections in detections_from_sources
    ]
    consensus_detections = []
    for source_id, detections in enumerate(detections_from_sources):
        for index in range(len(detections)):
            if considered[source_id][index]:
                continue
            group = [(source_id, index)]
            for other_source, other_detections in enumerate(detections_from_sources):
                if other_source == source_id:
                    continue
                best_index, best_overlap = None, iou_threshold
                for other_index in range(len(other_detections)):
                    if considered[other_source][other_index]:
                        continue
                    if (
                        class_aware
                        and class_names[source_id][index]
                        != class_names[other_source][other_index]
                    ):
                        continue
                    overlap = overlaps[
                        offsets[source_id] + index, offsets[other_source] + other_index
                    ]
                    if overlap > best_overlap:
                        best_index, best_overlap = other_index, overlap
                if best_index is not None:
                    group.append((other_source, best_index))
            if len(group) < required_votes:
                continue
            confidences = [
                source_confidences[member_source][member_index]
                for member_source, member_index in group
            ]
            merged_confidence = AGGREGATION_MODE2FIELD_AGGREGATOR[
                detections_merge_confidence_aggregation
            ](confidences)
            threshold = confidence
            if not all(oriented[member_source] for member_source, _ in group):
                threshold -= MIXED_GROUP_CONFIDENCE_TOLERANCE
            if merged_confidence < threshold:
                continue
            selected_member = select_oriented_member_of_group(
                oriented=[oriented[member_source] for member_source, _ in group],
                class_names=[
                    class_names[member_source][member_index]
                    for member_source, member_index in group
                ],
                confidences=confidences,
                footprints=[
                    footprints[member_source][member_index]
                    for member_source, member_index in group
                ],
                confidence_aggregation_mode=detections_merge_confidence_aggregation,
                boxes_aggregation_mode=detections_merge_coordinates_aggregation,
            )
            if selected_member is None:
                # No oriented detection in the group: nothing to return for it.
                continue
            selected_source, selected_index = group[selected_member]
            consensus_detections.append(
                (selected_source, selected_index, merged_confidence)
            )
            for member_source, member_index in group:
                considered[member_source][member_index] = True
    return consensus_detections


def select_oriented_member_of_group(
    oriented: List[bool],
    class_names: List[str],
    confidences: List[float],
    footprints: List[np.ndarray],
    confidence_aggregation_mode: AggregationMode,
    boxes_aggregation_mode: AggregationMode,
) -> Optional[int]:
    # The position, in the group, of the oriented detection that becomes the
    # consensus detection. None when the group has no oriented detection.
    oriented_members = [
        position for position, is_oriented in enumerate(oriented) if is_oriented
    ]
    if not oriented_members:
        return None
    # The class name is selected as v1 selects it: the majority, or the class
    # of the most / the least confident member. The oriented detections of
    # that class are preferred. Without one, any oriented member can be
    # selected and the result takes its class: only an oriented class states
    # whether it has a front.
    if confidence_aggregation_mode is AggregationMode.AVERAGE:
        class_name = Counter(class_names).most_common(1)[0][0]
    elif confidence_aggregation_mode is AggregationMode.MAX:
        class_name = class_names[confidences.index(max(confidences))]
    else:
        class_name = class_names[confidences.index(min(confidences))]
    candidates = [
        position for position in oriented_members if class_names[position] == class_name
    ] or oriented_members
    if boxes_aggregation_mode is AggregationMode.AVERAGE:
        # Corners of rotated boxes are not averaged: the most confident one.
        scores = [confidences[position] for position in candidates]
        return candidates[scores.index(max(scores))]
    areas = quad_area(
        np.stack([footprints[position] for position in candidates], axis=0)
    ).tolist()
    if boxes_aggregation_mode is AggregationMode.MAX:
        return candidates[areas.index(max(areas))]
    return candidates[areas.index(min(areas))]


# Optional values that oriented JSON states in every row or in none.
EVERY_ROW_OR_NONE_KEYS = (
    NEAREST_TARGET_DISTANCE_KEY,
    VELOCITY_KEY_IN_SV_DETECTIONS,
    SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
)


def merge_oriented_consensus_detections(
    consensus_detections: List[Tuple[int, int, float]],
    detections_from_sources: List[TensorNativeDetections],
    header: dict,
    empty_consensus: TensorNativeDetections,
    remap_class_ids: bool,
) -> TensorNativeDetections:
    if not consensus_detections:
        return empty_consensus
    device = detections_from_sources[consensus_detections[0][0]].xyxy.device
    xyxy, class_id, source_confidence, bboxes_metadata = [], [], [], []
    for source_id, index, _ in consensus_detections:
        detections = detections_from_sources[source_id]
        xyxy.append(detections.xyxy[index : index + 1].to(device))
        class_id.append(detections.class_id[index : index + 1].to(device))
        source_confidence.append(detections.confidence[index : index + 1].to(device))
        # The confidence changes, so the per-box host mirror is left behind.
        entry = {
            key: value
            for key, value in detections.bboxes_metadata[index].items()
            if key not in HOST_MIRROR_KEYS
        }
        # A source built without the two columns states them here, as the
        # NumPy block does when it reads such a source.
        entry.setdefault(PREDICTION_TYPE_KEY, NATIVE_OBB_PREDICTION_TYPE)
        if INFERENCE_ID_KEY not in entry:
            entry[INFERENCE_ID_KEY] = str(
                (detections.image_metadata or {}).get(INFERENCE_ID_KEY) or uuid4()
            )
        entry.setdefault("class_name", get_class_names_of_rows(detections)[index])
        bboxes_metadata.append(entry)
    # Each selected detection keeps the optional values it states (a tracker id,
    # the values blocks add, its source detection), as in Detections Combine: a
    # row without a value has none. Exception: `nearest_target_distance`,
    # `velocity` and `smoothed_velocity` stay only when every selected detection
    # states them. Oriented JSON states these in every row or in none: a NumPy
    # row without one would read as "no target" or as having a value.
    optional_keys = (TRACKER_ID_KEY,) + _OPTIONAL_ROW_KEYS
    for key in EVERY_ROW_OR_NONE_KEYS:
        if not all(key in entry for entry in bboxes_metadata):
            for entry in bboxes_metadata:
                entry.pop(key, None)
    # Sources can hold different other values per row: keep the keys that all
    # the selected detections have and write the image frame of the header to
    # each, as Detections Combine does.
    shared_keys = [
        key
        for key in bboxes_metadata[0]
        if all(key in entry for entry in bboxes_metadata[1:])
    ]
    bboxes_metadata = [
        {
            key: value
            for key, value in entry.items()
            if key in shared_keys or key in optional_keys
        }
        for entry in bboxes_metadata
    ]
    for entry in bboxes_metadata:
        for key in _NATIVE_FRAME_KEYS:
            if key in header:
                entry[key] = header[key]
            elif key != PARENT_ID_KEY:
                entry.pop(key, None)
    # Detections that share an id (a prediction and a filtered copy of it) get
    # new ids: blocks such as Dynamic Crop use the id to tell detections apart.
    detection_ids = [str(entry[DETECTION_ID_KEY]) for entry in bboxes_metadata]
    occurrences = Counter(detection_ids)
    for entry, detection_id in zip(bboxes_metadata, detection_ids):
        if occurrences[detection_id] > 1:
            entry[DETECTION_ID_KEY] = str(uuid4())
    class_id = torch.cat(class_id, dim=0)
    if remap_class_ids:
        # Several oriented sources can use one class id for different classes.
        class_ids = {
            class_name: index
            for index, class_name in enumerate(sorted(header["class_heading"]))
        }
        class_id = torch.as_tensor(
            [class_ids[str(entry["class_name"])] for entry in bboxes_metadata],
            dtype=class_id.dtype,
            device=device,
        )
    merged = Detections(
        xyxy=torch.cat(xyxy, dim=0),
        class_id=class_id,
        confidence=torch.as_tensor(
            [merged_confidence for _, _, merged_confidence in consensus_detections],
            dtype=torch.cat(source_confidence, dim=0).dtype,
            device=device,
        ),
        image_metadata=get_image_metadata_of_oriented_consensus(
            header=header,
            class_ids=class_id.detach().to("cpu").tolist(),
            bboxes_metadata=bboxes_metadata,
        ),
        bboxes_metadata=bboxes_metadata,
    )
    # A source can hold upright bounds that differ from its corners (Detection
    # Offset v1 grows the bounds only). The result takes its corners from the
    # selected detections, so its bounds are those of the corners.
    return sync_xyxy_from_corners(merged)
