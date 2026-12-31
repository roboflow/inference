import math
import statistics
from collections import Counter
from dataclasses import replace
from enum import Enum
from functools import lru_cache
from typing import Dict, Generator, List, Literal, Optional, Set, Tuple, Type, Union
from uuid import uuid4

import numpy as np
import supervision as sv
from pydantic import AliasChoices, ConfigDict, Field, PositiveInt
from roboflow_workflows.core_steps.common.oriented import (
    _OPTIONAL_ROW_KEYS,
    _optional_column,
    _optional_row_values,
    combined_native_header,
    is_native_obb,
    merge_native_semantics,
    native_corners,
    native_obb_in_frame,
    native_obb_to_sv,
    sync_xyxy_from_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    oriented_iou,
    quad_area,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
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
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    DICTIONARY_KIND,
    FLOAT_ZERO_TO_ONE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    INTEGER_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    LIST_OF_VALUES_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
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
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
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
                    OBJECT_DETECTION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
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
        predictions_batches: List[Batch[sv.Detections]],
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
    ) -> BlockResult:
        if len(predictions_batches) < 1:
            raise ValueError(
                f"Consensus step requires at least one source of predictions."
            )
        results = []
        for detections_from_sources in zip(*predictions_batches):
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
                detections_from_sources=list(detections_from_sources),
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
            )
            results.append(
                {
                    "predictions": consensus_detections,
                    "object_present": object_present,
                    "presence_confidence": presence_confidence,
                }
            )
        return results


def does_not_detect_objects_in_any_source(
    detections_from_sources: List[sv.Detections],
) -> bool:
    return all(len(p) == 0 for p in detections_from_sources)


def get_parent_id_of_detections_from_sources(
    detections_from_sources: List[sv.Detections],
) -> str:
    encountered_parent_ids = set(
        np.concatenate(
            [
                detections[PARENT_ID_KEY]
                for detections in detections_from_sources
                if PARENT_ID_KEY in detections.data
            ]
        ).tolist()
    )
    if len(encountered_parent_ids) != 1:
        raise ValueError(
            "Missmatch in predictions - while executing consensus step, "
            "in equivalent batches, detections are assigned different parent "
            "identifiers, whereas consensus can only be applied for predictions "
            "made against the same input."
        )
    return next(iter(encountered_parent_ids))


def filter_predictions(
    predictions: List[sv.Detections],
    classes_to_consider: Optional[List[str]],
) -> List[sv.Detections]:
    if not classes_to_consider:
        return predictions
    return [
        detections[np.isin(detections["class_name"], classes_to_consider)]
        for detections in predictions
        if "class_name" in detections.data
    ]


def get_detections_from_different_sources_with_max_overlap(
    detection: sv.Detections,
    source: int,
    detections_from_sources: List[sv.Detections],
    iou_threshold: float,
    class_aware: bool,
    detections_already_considered: Set[str],
) -> Dict[int, Tuple[sv.Detections, float]]:
    current_max_overlap = {}
    for other_source, other_detection in enumerate_detections(
        detections_from_sources=detections_from_sources,
        excluded_source_id=source,
    ):
        if other_detection[DETECTION_ID_KEY][0] in detections_already_considered:
            continue
        if (
            class_aware
            and detection["class_name"][0] != other_detection["class_name"][0]
        ):
            continue
        iou_value = calculate_iou(
            detection_a=detection,
            detection_b=other_detection,
        )
        if iou_value <= iou_threshold:
            continue
        if current_max_overlap.get(other_source) is None:
            current_max_overlap[other_source] = (other_detection, iou_value)
        if current_max_overlap[other_source][1] < iou_value:
            current_max_overlap[other_source] = (other_detection, iou_value)
    return current_max_overlap


def enumerate_detections(
    detections_from_sources: List[sv.Detections],
    excluded_source_id: Optional[int] = None,
) -> Generator[Tuple[int, sv.Detections], None, None]:
    for source_id, detections in enumerate(detections_from_sources):
        if excluded_source_id == source_id:
            continue
        for i in range(len(detections)):
            yield source_id, detections[i]


def calculate_iou(detection_a: sv.Detections, detection_b: sv.Detections) -> float:
    iou = float(sv.box_iou_batch(detection_a.xyxy, detection_b.xyxy)[0][0])
    if math.isnan(iou):
        iou = 0
    return iou


def agree_on_consensus_for_all_detections_sources(
    detections_from_sources: List[sv.Detections],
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
) -> Tuple[str, bool, Dict[str, float], sv.Detections]:
    if does_not_detect_objects_in_any_source(
        detections_from_sources=detections_from_sources
    ):
        return "undefined", False, {}, sv.Detections.empty()
    parent_id = get_parent_id_of_detections_from_sources(
        detections_from_sources=detections_from_sources,
    )
    detections_from_sources = filter_predictions(
        predictions=detections_from_sources,
        classes_to_consider=classes_to_consider,
    )
    detections_already_considered = set()
    consensus_detections = []
    for source_id, detection in enumerate_detections(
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
        )
        consensus_detections += consensus_detections_update
    consensus_detections = sv.Detections.merge(consensus_detections)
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
    detection: sv.Detections,
    source_id: int,
    detections_from_sources: List[sv.Detections],
    iou_threshold: float,
    class_aware: bool,
    required_votes: int,
    confidence: float,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
    detections_merge_mask_aggregation: MaskAggregationMode,
    detections_already_considered: Set[str],
) -> Tuple[List[sv.Detections], Set[str]]:
    if detection and detection["detection_id"][0] in detections_already_considered:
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
        )
    )

    if len(detections_with_max_overlap) < (required_votes - 1):
        # Returning empty sv.Detections
        return consensus_detections, detections_already_considered
    if detection.mask is not None:
        for matched_value in detections_with_max_overlap.values():
            if matched_value[0].mask is None:
                matched_value[0].mask = np.zeros(detection.mask.shape, dtype=bool)
    else:
        shape = None
        for d in detections_with_max_overlap.values():
            if d[0].mask is not None:
                shape = d[0].mask.shape
                break
        if shape:
            for d in detections_with_max_overlap.values():
                if d[0].mask is None:
                    d[0].mask = np.zeros(shape, dtype=bool)
            detection.mask = np.zeros(shape, dtype=bool)
    detections_to_merge = sv.Detections.merge(
        [detection]
        + [matched_value[0] for matched_value in detections_with_max_overlap.values()]
    )
    merged_detection = merge_detections(
        detections=detections_to_merge,
        confidence_aggregation_mode=detections_merge_confidence_aggregation,
        boxes_aggregation_mode=detections_merge_coordinates_aggregation,
        mask_aggregation_mode=detections_merge_mask_aggregation,
    )
    if merged_detection.confidence[0] < confidence:
        # Returning empty sv.Detections
        return consensus_detections, detections_already_considered
    consensus_detections.append(merged_detection)
    detections_already_considered.add(detection[DETECTION_ID_KEY][0])
    for matched_value in detections_with_max_overlap.values():
        detections_already_considered.add(matched_value[0][DETECTION_ID_KEY][0])
    return consensus_detections, detections_already_considered


def check_objects_presence_in_consensus_detections(
    consensus_detections: sv.Detections,
    class_aware: bool,
    aggregation_mode: AggregationMode,
    required_objects: Optional[Union[int, Dict[str, int]]],
) -> Tuple[bool, Dict[str, float]]:
    if not consensus_detections:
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
    class2detections = {}
    for class_name in set(consensus_detections["class_name"]):
        class2detections[class_name] = consensus_detections[
            consensus_detections["class_name"] == class_name
        ]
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
    detections: sv.Detections,
    confidence_aggregation_mode: AggregationMode,
    boxes_aggregation_mode: AggregationMode,
    mask_aggregation_mode: MaskAggregationMode,
) -> sv.Detections:
    class_name, class_id = AGGREGATION_MODE2CLASS_SELECTOR[confidence_aggregation_mode](
        detections
    )
    if detections.mask is not None:
        mask = np.array(
            [AGGREGATION_MODE2MASKS_AGGREGATOR[mask_aggregation_mode](detections)]
        )
        x1, y1, x2, y2 = sv.mask_to_xyxy(mask)[0]
    else:
        mask = None
        x1, y1, x2, y2 = AGGREGATION_MODE2BOXES_AGGREGATOR[boxes_aggregation_mode](
            detections
        )
    data = {
        "class_name": np.array([class_name]),
        PARENT_ID_KEY: np.array([detections[PARENT_ID_KEY][0]]),
        DETECTION_ID_KEY: np.array([str(uuid4())]),
        PREDICTION_TYPE_KEY: np.array(["object-detection"]),
        PARENT_COORDINATES_KEY: np.array([detections[PARENT_COORDINATES_KEY][0]]),
        PARENT_DIMENSIONS_KEY: np.array([detections[PARENT_DIMENSIONS_KEY][0]]),
        ROOT_PARENT_ID_KEY: np.array([detections[ROOT_PARENT_ID_KEY][0]]),
        ROOT_PARENT_COORDINATES_KEY: np.array(
            [detections[ROOT_PARENT_COORDINATES_KEY][0]]
        ),
        ROOT_PARENT_DIMENSIONS_KEY: np.array(
            [detections[ROOT_PARENT_DIMENSIONS_KEY][0]]
        ),
        IMAGE_DIMENSIONS_KEY: np.array([detections[IMAGE_DIMENSIONS_KEY][0]]),
    }
    if SCALING_RELATIVE_TO_PARENT_KEY in detections.data:
        data[SCALING_RELATIVE_TO_PARENT_KEY] = np.array(
            [detections[SCALING_RELATIVE_TO_PARENT_KEY][0]]
        )
    else:
        data[SCALING_RELATIVE_TO_PARENT_KEY] = np.array([1.0])
    if SCALING_RELATIVE_TO_ROOT_PARENT_KEY in detections.data:
        data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = np.array(
            [detections[SCALING_RELATIVE_TO_ROOT_PARENT_KEY][0]]
        )
    else:
        data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = np.array([1.0])
    return sv.Detections(
        xyxy=np.array([[x1, y1, x2, y2]], dtype=np.float64),
        class_id=np.array([class_id]),
        confidence=np.array(
            [
                aggregate_field_values(
                    detections=detections,
                    field="confidence",
                    aggregation_mode=confidence_aggregation_mode,
                )
            ],
            dtype=np.float64,
        ),
        data=data,
        mask=mask,
    )


def get_majority_class(detections: sv.Detections) -> Tuple[str, int]:
    class_counts = Counter(
        [
            (str(class_name), int(class_id))
            for class_name, class_id in zip(
                detections["class_name"], detections.class_id
            )
        ]
    )
    return class_counts.most_common(1)[0][0]


def get_class_of_most_confident_detection(detections: sv.Detections) -> Tuple[str, int]:
    confidences: List[float] = detections.confidence.astype(float).tolist()
    max_confidence_index = confidences.index(max(confidences))
    max_confidence_detection = detections[max_confidence_index]
    return (
        max_confidence_detection["class_name"][0],
        max_confidence_detection.class_id[0],
    )


def get_class_of_least_confident_detection(
    detections: sv.Detections,
) -> Tuple[str, int]:
    confidences: List[float] = detections.confidence.astype(float).tolist()
    min_confidence_index = confidences.index(min(confidences))
    min_confidence_detection = detections[min_confidence_index]
    return (
        min_confidence_detection["class_name"][0],
        min_confidence_detection.class_id[0],
    )


AGGREGATION_MODE2CLASS_SELECTOR = {
    AggregationMode.MAX: get_class_of_most_confident_detection,
    AggregationMode.MIN: get_class_of_least_confident_detection,
    AggregationMode.AVERAGE: get_majority_class,
}


def get_average_bounding_box(detections: sv.Detections) -> Tuple[int, int, int, int]:
    if len(detections) == 0:
        return (0.0, 0.0, 0.0, 0.0)

    avg_xyxy = np.mean(detections.xyxy, axis=0)
    return tuple(avg_xyxy)


def get_smallest_bounding_box(detections: sv.Detections) -> Tuple[int, int, int, int]:
    areas: List[float] = detections.area.astype(float).tolist()
    min_area = min(areas)
    min_area_index = areas.index(min_area)
    return tuple(detections[min_area_index].xyxy[0])


def get_largest_bounding_box(detections: sv.Detections) -> Tuple[int, int, int, int]:
    areas: List[float] = detections.area.astype(float).tolist()
    max_area = max(areas)
    max_area_index = areas.index(max_area)
    return tuple(detections[max_area_index].xyxy[0])


AGGREGATION_MODE2BOXES_AGGREGATOR = {
    AggregationMode.MAX: get_largest_bounding_box,
    AggregationMode.MIN: get_smallest_bounding_box,
    AggregationMode.AVERAGE: get_average_bounding_box,
}


def get_intersection_mask(detections: sv.Detections) -> np.ndarray:
    return np.all(detections.mask, axis=0)


def get_union_mask(detections: sv.Detections) -> np.ndarray:
    return np.any(detections.mask, axis=0)


def get_smallest_mask(detections: sv.Detections) -> np.ndarray:
    areas: List[float] = detections.area.astype(float).tolist()
    min_area = min(areas)
    min_area_index = areas.index(min_area)
    return detections[min_area_index].mask[0]


def get_largest_mask(detections: sv.Detections) -> np.ndarray:
    areas: List[float] = detections.area.astype(float).tolist()
    max_area = max(areas)
    max_area_index = areas.index(max_area)
    return detections[max_area_index].mask[0]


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
    detections: sv.Detections,
    field: str,
    aggregation_mode: AggregationMode = AggregationMode.AVERAGE,
) -> float:
    values = []
    if hasattr(detections, field):
        values = getattr(detections, field)
        if isinstance(values, np.ndarray):
            values = values.astype(float).tolist()
    elif hasattr(detections, "data") and field in detections.data:
        values = detections[field]
        if isinstance(values, np.ndarray):
            values = values.astype(float).tolist()
    return AGGREGATION_MODE2FIELD_AGGREGATOR[aggregation_mode](values)


# --------------------------------------------------------------------------
# Oriented path. Everything above is the v1 logic, unchanged: it serves every
# image without oriented detections. The functions below serve an image with
# at least one source of oriented detections (all sources oriented, or a mix
# of oriented and ordinary ones).
# --------------------------------------------------------------------------


def agree_on_oriented_consensus_for_all_detections_sources(
    detections_from_sources: List[sv.Detections],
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
) -> Tuple[str, bool, Dict[str, float], sv.Detections]:
    # `detections_merge_mask_aggregation` is not used: the result holds oriented
    # boxes and no masks.
    # Copies of the oriented sources in one form: the header owns the image
    # frame and every row states its prediction type and its inference id, also
    # for a source that was built without these two columns.
    detections_from_sources = [
        native_obb_to_sv(detections) if is_native_obb(detections) else detections
        for detections in detections_from_sources
    ]
    oriented_sources = [
        detections
        for detections in detections_from_sources
        if is_native_obb(detections)
    ]
    header = get_header_of_oriented_consensus(oriented_sources=oriented_sources)
    empty_consensus = native_obb_in_frame(oriented_sources[0][:0], header)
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
    detections_from_sources = filter_predictions(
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
        header=header,
        empty_consensus=empty_consensus,
        remap_class_ids=len(oriented_sources) > 1,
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


def get_header_of_oriented_consensus(oriented_sources: List[sv.Detections]) -> dict:
    # One header for the result: the image frame of the first oriented source
    # that has rows, and the class table of all oriented sources. Sources in
    # different image coordinate systems raise `RuntimeInputError`.
    primary = next(
        (detections for detections in oriented_sources if len(detections)),
        oriented_sources[0],
    )
    carrier = primary[:0]
    try:
        for detections in oriented_sources:
            if detections is primary:
                continue
            carrier.metadata = combined_native_header(
                carrier.metadata,
                detections.metadata,
                class_heading=merge_native_semantics(carrier, detections),
            )
    except ValueError as error:
        raise RuntimeInputError(
            public_message="Cannot agree on consensus for oriented detections: "
            f"{error}",
            context="workflow_execution | step_execution",
            inner_error=error,
        ) from error
    return carrier.metadata


def verify_image_frame_of_ordinary_sources(
    detections_from_sources: List[sv.Detections], header: dict
) -> None:
    # An ordinary detection states less about its image frame than an oriented
    # one: offsets and sizes per row, never a transform. These fields are
    # compared with the header of the oriented sources.
    # An ordinary source without a parent id column comes from a block that
    # states no frame at all (Motion Detection v1 emits `class_name` only): its
    # frame is not known, so it is not compared, as a source without rows.
    # A source with a parent id (the NumPy deserializer always adds the column)
    # and without a parent or root offset is a top-level image: the offset
    # reads as (0, 0), for the oriented header and for an ordinary source. An
    # ordinary source without a parent or root size reads as its image size.
    # The tensor carrier of an ordinary prediction holds exactly these values
    # (`deserializers_tensor._origin_coordinates_from_serialized`), so both
    # blocks compare the same numbers. A size the oriented header lacks is not
    # compared, and neither is a size of an ordinary source without an image
    # size.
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
        if PARENT_ID_KEY not in detections.data:
            continue
        for key in keys:
            is_offset = key in (PARENT_COORDINATES_KEY, ROOT_PARENT_COORDINATES_KEY)
            expected = header.get(key)
            if expected is None and is_offset:
                expected = [0, 0]
            stated = detections.data.get(key)
            if stated is None and is_offset:
                stated = np.zeros((len(detections), 2))
            elif stated is None and key != IMAGE_DIMENSIONS_KEY:
                stated = detections.data.get(IMAGE_DIMENSIONS_KEY)
            if expected is None or stated is None:
                continue
            stated = np.asarray(stated, dtype=np.float64).reshape(len(detections), -1)
            expected = np.asarray(expected, dtype=np.float64).reshape(1, -1)
            if stated.shape[1] != expected.shape[1] or np.any(stated != expected):
                raise RuntimeInputError(
                    public_message="Cannot agree on consensus: ordinary detections "
                    "and oriented detections must use the same image coordinate "
                    f"system. They state different `{key}`.",
                    context="workflow_execution | step_execution",
                )


def get_footprints_of_detections(detections: sv.Detections) -> np.ndarray:
    # (N, 4, 2): the corners of an oriented box, or the upright box of an
    # ordinary detection as a polygon of four corners.
    # A box warped by a perspective transform is a quadrilateral: its corners
    # are used as they are, nothing is refitted to a rectangle.
    if is_native_obb(detections):
        return native_corners(detections)
    x_min, y_min, x_max, y_max = (
        np.asarray(detections.xyxy, dtype=np.float64).reshape(-1, 4).T
    )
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
# more than this tolerance: a mean of 0.6 and 0.9 meets a threshold of 0.75, as
# it does in v1 for two ordinary detections. This block compares the merged
# confidence of the float32 values of the ordinary members, the number the
# tensor block compares: both then decide the same at every threshold. The
# confidence of the result stays the one merged from the stored values.
MIXED_GROUP_CONFIDENCE_TOLERANCE = 1e-7


def get_oriented_consensus_detections(
    detections_from_sources: List[sv.Detections],
    iou_threshold: float,
    class_aware: bool,
    required_votes: int,
    confidence: float,
    detections_merge_confidence_aggregation: AggregationMode,
    detections_merge_coordinates_aggregation: AggregationMode,
) -> List[sv.Detections]:
    # The matching of v1 (source order, the best overlap per other source, a
    # detection is used once), with two differences: the overlap is the polygon
    # overlap of the footprints, and a used detection is tracked by its
    # position, not by its detection id.
    oriented = [is_native_obb(detections) for detections in detections_from_sources]
    footprints = [
        get_footprints_of_detections(detections)
        for detections in detections_from_sources
    ]
    class_names = [
        [str(name) for name in detections["class_name"]] if len(detections) else []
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
                float(detections_from_sources[member_source].confidence[member_index])
                for member_source, member_index in group
            ]
            merged_confidence = AGGREGATION_MODE2FIELD_AGGREGATOR[
                detections_merge_confidence_aggregation
            ](confidences)
            threshold, compared_confidence = confidence, merged_confidence
            if not all(oriented[member_source] for member_source, _ in group):
                threshold -= MIXED_GROUP_CONFIDENCE_TOLERANCE
                compared_confidence = AGGREGATION_MODE2FIELD_AGGREGATOR[
                    detections_merge_confidence_aggregation
                ](
                    [
                        value if oriented[member_source] else float(np.float32(value))
                        for value, (member_source, _) in zip(confidences, group)
                    ]
                )
            if compared_confidence < threshold:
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
            selected_detection = detections_from_sources[selected_source][
                selected_index
            ]
            selected_detection.confidence = np.array(
                [merged_confidence], dtype=np.float64
            )
            consensus_detections.append(selected_detection)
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
    consensus_detections: List[sv.Detections],
    header: dict,
    empty_consensus: sv.Detections,
    remap_class_ids: bool,
) -> sv.Detections:
    if not consensus_detections:
        return empty_consensus
    # Each selected detection keeps the optional values it states (a tracker id,
    # the values blocks add, its source detection), as in Detections Combine: a
    # row without a value has none. Exception: `nearest_target_distance`,
    # `velocity` and `smoothed_velocity` stay only when every selected detection
    # states them. Oriented JSON states these in every row or in none: a NumPy
    # row without one would read as "no target" or as having a value.
    optional_values = [
        _optional_row_values(detections)[0] for detections in consensus_detections
    ]
    for key in EVERY_ROW_OR_NONE_KEYS:
        if not all(key in values for values in optional_values):
            for values in optional_values:
                values.pop(key, None)
    # Sources can hold different other columns: keep the columns that all the
    # selected detections have and write the image frame of the header to each.
    shared_columns = [
        key
        for key in consensus_detections[0].data
        if key not in _OPTIONAL_ROW_KEYS
        and all(key in detections.data for detections in consensus_detections[1:])
    ]
    merged = sv.Detections.merge(
        [
            native_obb_in_frame(
                replace(
                    detections,
                    tracker_id=None,
                    data={key: detections.data[key] for key in shared_columns},
                ),
                header,
            )
            for detections in consensus_detections
        ]
    )
    tracker_ids = [values.get(TRACKER_ID_KEY) for values in optional_values]
    if any(tracker_id is not None for tracker_id in tracker_ids):
        merged.tracker_id = _optional_column(tracker_ids)
    for key in _OPTIONAL_ROW_KEYS:
        if any(key in values for values in optional_values):
            merged.data[key] = _optional_column(
                [values.get(key) for values in optional_values]
            )
    # A source can hold upright bounds that differ from its corners (Detection
    # Offset v1 grows the bounds only). The result takes its corners from the
    # selected detections, so its bounds are those of the corners.
    merged = sync_xyxy_from_corners(merged)
    merged.metadata = header
    # Detections that share an id (a prediction and a filtered copy of it) get
    # new ids: blocks such as Dynamic Crop use the id to tell detections apart.
    detection_ids = [str(value) for value in merged[DETECTION_ID_KEY]]
    occurrences = Counter(detection_ids)
    if len(occurrences) != len(detection_ids):
        merged.data[DETECTION_ID_KEY] = np.array(
            [
                str(uuid4()) if occurrences[value] > 1 else value
                for value in detection_ids
            ]
        )
    if remap_class_ids:
        # Several oriented sources can use one class id for different classes.
        class_ids = {
            class_name: class_id
            for class_id, class_name in enumerate(sorted(header["class_heading"]))
        }
        merged.class_id = np.array(
            [class_ids[str(class_name)] for class_name in merged["class_name"]],
            dtype=int,
        )
    return merged
