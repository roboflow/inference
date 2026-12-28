"""Consensus over the actual footprints of native oriented detections."""

import math
from collections import Counter
from dataclasses import replace
from typing import Dict, List, Literal, Optional, Tuple, Union
from uuid import uuid4

import numpy as np
import shapely
import supervision as sv
from pydantic import ConfigDict, Field, PositiveInt, TypeAdapter, field_validator
from roboflow_workflows.core_steps.common.oriented import (
    _NATIVE_FRAME_KEYS,
    CORNERS,
    INPUT_FRAME_DEFAULTS,
    _combined_native_header,
    _native_obb_in_frame,
    _native_obb_to_sv,
    is_native_obb,
    merge_native_semantics,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.fusion.detections_consensus.v1 import (
    AGGREGATION_MODE2FIELD_AGGREGATOR,
    AggregationMode,
    check_objects_presence_in_consensus_detections,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    PERSPECTIVE_TRANSFORM_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
)
from roboflow_workflows.execution_engine.entities.base import Batch, OutputDefinition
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

from inference_models.models.base.object_detection import Detections as TensorDetections

# Workflow parameters are checked against the manifest but arrive as their
# original values, e.g. "2" instead of the validated integer.
_VOTE_COUNT = TypeAdapter(PositiveInt)
_CLASS_AWARE = TypeAdapter(bool)
_THRESHOLD = TypeAdapter(FloatZeroToOne)
_OBJECT_COUNT = TypeAdapter(Optional[Union[PositiveInt, Dict[str, PositiveInt]]])


class BlockManifest(WorkflowBlockManifest):
    """Define how native oriented predictions vote in a shared image frame."""

    model_config = ConfigDict(
        json_schema_extra={
            "name": "Oriented Detections Consensus",
            "version": "v1",
            "short_description": "Keep native oriented detections that multiple sources agree on.",
            "long_description": (
                "Compare native oriented detections on the same image using their "
                "rotated overlap. Each selected output contributes at most one vote per "
                "object. Supply predictions from the same image. Missing IDs or an "
                "upstream Detections Combine can hide different image origins. "
                "Select independent outputs, since a model and a filtered copy "
                "of its predictions count as two sources. "
                "The output keeps the exact ordered corners, front direction and "
                "ID of the highest-confidence contributor of the selected class. "
                "Winners that share an ID receive new IDs to keep crops distinct. "
                "With multiple sources, class IDs follow the sorted combined class names."
            ),
            "license": "Apache-2.0",
            "block_type": "fusion",
            "ui_manifest": {
                "section": "flow_control",
                "icon": "fak fa-circles-overlap",
                "blockPriority": 4,
            },
        }
    )
    type: Literal["roboflow_core/oriented_detections_consensus@v1"]
    predictions_batches: List[
        Selector(kind=[ORIENTED_OBJECT_DETECTION_PREDICTION_KIND])
    ] = Field(
        min_length=1,
        description="Distinct native prediction sources in the same image frame.",
        examples=[["$steps.model_a.predictions", "$steps.model_b.predictions"]],
    )
    required_votes: Union[PositiveInt, Selector(kind=[INTEGER_KIND])] = Field(
        description="Minimum number of sources that must agree.", examples=[2]
    )
    class_aware: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(
        default=True, description="Require votes to agree on the class name."
    )
    iou_threshold: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = (
        Field(
            default=0.3,
            description="Votes match when their rotated overlap exceeds this threshold.",
        )
    )
    confidence: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(
        default=0.0, description="Minimum confidence after combining the votes."
    )
    classes_to_consider: Optional[
        Union[List[str], Selector(kind=[LIST_OF_VALUES_KIND])]
    ] = Field(default=None, description="Optional class names eligible to vote.")
    required_objects: Optional[
        Union[
            PositiveInt,
            Dict[str, PositiveInt],
            Selector(kind=[INTEGER_KIND, DICTIONARY_KIND]),
        ]
    ] = Field(
        default=None,
        description=(
            "Minimum total or per-class count for the object-present output. "
            "With class matching off, per-class counts are added together."
        ),
    )
    presence_confidence_aggregation: AggregationMode = Field(
        default=AggregationMode.MAX,
        description="How to combine confidence scores in the presence output.",
    )
    detections_merge_confidence_aggregation: AggregationMode = Field(
        default=AggregationMode.AVERAGE,
        description=(
            "How to combine confidence scores. When classes differ, average chooses "
            "the majority class and min or max chooses the lowest or highest "
            "confidence vote's class."
        ),
    )

    @field_validator("predictions_batches")
    @classmethod
    def _require_distinct_sources(cls, sources: List[str]) -> List[str]:
        if len(sources) != len(set(sources)):
            raise ValueError("Oriented consensus requires distinct prediction sources")

        return sources

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        """Describe the results emitted for each image.

        Returns:
            Native oriented predictions, object presence and aggregated confidence.
        """
        return [
            OutputDefinition(
                name="predictions", kind=[ORIENTED_OBJECT_DETECTION_PREDICTION_KIND]
            ),
            OutputDefinition(name="object_present", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="presence_confidence", kind=[DICTIONARY_KIND]),
        ]

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        """Identify inputs that accept batches.

        Returns:
            The input carrying one prediction batch per source.
        """
        return ["predictions_batches"]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        """Declare which execution engines can load this block.

        Returns:
            The supported engine version range.
        """
        return ">=1.20.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        """Describe the work performed during consensus.

        Returns:
            Detection processing without model inference.
        """
        return [WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Report runtime restrictions for this block.

        Args:
            ignore_environment_restrictions (bool): Has no effect for this block.

        Returns:
            A complete discovery result with no restrictions.
        """
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        """List resources required beyond the supplied detections.

        Returns:
            An empty list because voting runs locally.
        """
        return []


class OrientedDetectionsConsensusBlockV1(WorkflowBlock):
    """Combine votes by rotated overlap while retaining a contributor's geometry."""

    @classmethod
    def get_manifest(cls) -> type[WorkflowBlockManifest]:
        """Look up the schema for this block.

        Returns:
            The oriented consensus manifest class.
        """
        return BlockManifest

    def run(
        self,
        predictions_batches: List[Batch[Union[sv.Detections, TensorDetections]]],
        required_votes: int,
        class_aware: bool,
        iou_threshold: float,
        confidence: float,
        classes_to_consider: Optional[List[str]],
        required_objects: Optional[Union[int, Dict[str, int]]],
        presence_confidence_aggregation: AggregationMode,
        detections_merge_confidence_aggregation: AggregationMode,
    ) -> BlockResult:
        """Combine native detections using overlap in their common image frame.

        Args:
            predictions_batches: One batch of detections per source.
            required_votes: Minimum number of sources that must agree.
            class_aware: Whether matching detections need the same class name.
            iou_threshold: Minimum rotated overlap for a vote.
            confidence: Minimum merged confidence for a detection to survive.
            classes_to_consider: Optional class names to keep before matching.
            required_objects: Count or per-class counts used to report presence.
            presence_confidence_aggregation: How to aggregate presence confidence.
            detections_merge_confidence_aggregation: How to aggregate each object's votes.

        Returns:
            Consensus detections and object presence for each frame.

        Raises:
            RuntimeInputError: If source frames or class heading policies conflict.
        """
        required_votes = _VOTE_COUNT.validate_python(required_votes)
        class_aware = _CLASS_AWARE.validate_python(class_aware)
        confidence = _THRESHOLD.validate_python(confidence)
        iou_threshold = _THRESHOLD.validate_python(iou_threshold)
        required_objects = _OBJECT_COUNT.validate_python(required_objects)

        results = []
        for batch in zip(*predictions_batches, strict=True):
            try:
                sources, header = _prepare_sources(batch)
            except ValueError as error:
                raise RuntimeInputError(
                    public_message=str(error),
                    context="workflow_execution | oriented_detections_consensus",
                    inner_error=error,
                ) from error

            if classes_to_consider:
                sources = [
                    source[np.isin(source["class_name"], classes_to_consider)]
                    for source in sources
                ]
            predictions = _vote(
                sources,
                required_votes=required_votes,
                class_aware=class_aware,
                iou_threshold=iou_threshold,
                confidence=confidence,
                aggregation=detections_merge_confidence_aggregation,
            )
            if predictions:
                # Producers can carry different extra columns. Merge the shared
                # columns and write the agreed image frame onto every winner.
                shared_columns = set(predictions[0].data).intersection(
                    *(row.data for row in predictions[1:])
                )
                consensus = sv.Detections.merge(
                    [
                        _native_obb_in_frame(
                            replace(
                                row, data={key: row.data[key] for key in shared_columns}
                            ),
                            header,
                        )
                        for row in predictions
                    ]
                )
                # Dynamic Crop uses each detection ID as its crop's parent ID.
                ids = consensus["detection_id"]
                counts = Counter(ids)
                if len(counts) != len(ids):
                    consensus.data["detection_id"] = np.asarray(
                        [str(uuid4()) if counts[key] > 1 else key for key in ids]
                    )
                if len(sources) > 1:
                    class_ids = {
                        name: index
                        for index, name in enumerate(sorted(header["class_heading"]))
                    }
                    consensus.class_id = np.asarray(
                        [class_ids[name] for name in consensus["class_name"]],
                        dtype=int,
                    )
            else:
                consensus = _native_obb_in_frame(sources[0][:0], header)
            present, score = check_objects_presence_in_consensus_detections(
                consensus,
                class_aware=class_aware,
                aggregation_mode=presence_confidence_aggregation,
                required_objects=required_objects,
            )
            consensus.metadata = header
            results.append(
                {
                    "predictions": (
                        consensus
                        if isinstance(batch[0], sv.Detections)
                        else native_obb_to_tensor(consensus)
                    ),
                    "object_present": present,
                    "presence_confidence": score,
                }
            )
        return results


def _has_source_size(source: sv.Detections) -> bool:
    if PERSPECTIVE_TRANSFORM_KEY in source.metadata:
        return "original_image" in source.metadata

    return ROOT_PARENT_DIMENSIONS_KEY in source.metadata


def _prepare_sources(
    batch: Tuple[Union[sv.Detections, TensorDetections], ...],
) -> Tuple[List[sv.Detections], dict]:
    if not all(is_native_obb(source) for source in batch):
        raise ValueError(
            "Oriented Detections Consensus requires native OBB inputs. "
            "Declare JSON inputs as oriented_object_detection_prediction "
            "or connect native oriented outputs directly."
        )

    sources = [_native_obb_to_sv(source) for source in batch]
    primary = next((source for source in sources if len(source)), sources[0])
    carrier = primary[:0]
    frame = {}
    projected_root = {}
    implicit_ids = set()
    # Reconcile known source sizes before a legacy crop can supply its local
    # size as a fallback. Preserve the original order for voting.
    for source in sorted(sources, key=_has_source_size, reverse=True):
        if len(source):
            source.data["class_name"] = np.asarray(source["class_name"])
            if source.confidence is None or not np.all(
                (source.confidence >= 0) & (source.confidence <= 1)
            ):
                raise ValueError("Native OBB confidence must be finite and in [0,1]")
            if any(
                not isinstance(key, str) or not key for key in source["detection_id"]
            ):
                raise ValueError("Native OBB detection identity is required")
            if not set(source["class_name"]).issubset(
                source.metadata.get("class_heading") or {}
            ):
                raise ValueError("Native OBB heading must match frozen class semantics")
        serialise_native_obb(source)
        if source is not primary:
            carrier.metadata = _combined_native_header(
                carrier.metadata,
                source.metadata,
                class_heading=merge_native_semantics(carrier, source),
            )
        defaults = source.metadata.get(INPUT_FRAME_DEFAULTS, {})
        local_canvas = (
            PERSPECTIVE_TRANSFORM_KEY in source.metadata
            and np.array_equal(source.metadata.get(ROOT_PARENT_COORDINATES_KEY), [0, 0])
            and np.array_equal(
                source.metadata.get(ROOT_PARENT_DIMENSIONS_KEY),
                source.metadata["image_dimensions"],
            )
        )
        for key in _NATIVE_FRAME_KEYS:
            if key not in source.metadata:
                continue

            value = source.metadata[key]
            if key in defaults and defaults[key] == value:
                implicit_ids.add(key)
                continue

            # Perspective Correction resets the root columns to the local
            # canvas. merge_native_semantics already compared the mappings.
            # Prefer the crop origin for parent-coordinate exports in either order.
            target = frame
            if local_canvas and key in (
                ROOT_PARENT_COORDINATES_KEY,
                ROOT_PARENT_DIMENSIONS_KEY,
            ):
                target = projected_root
            if not np.array_equal(target.setdefault(key, value), value):
                raise ValueError(
                    "Oriented consensus inputs must share the same image frame"
                )
    header = {**carrier.metadata, **projected_root, **frame}
    # Root projection needs an ID column even when no source knows the ID.
    # An empty internal ID keeps the column without exporting an input name
    # as a real photo ID on JSON replay. Explicit IDs always win.
    missing = {key: "" for key in implicit_ids - frame.keys()}
    header.update(missing)
    header[INPUT_FRAME_DEFAULTS] = missing
    return sources, header


def _vote(
    sources: List[sv.Detections],
    *,
    required_votes: int,
    class_aware: bool,
    iou_threshold: float,
    confidence: float,
    aggregation: AggregationMode,
) -> List[sv.Detections]:
    used = [np.zeros(len(source), dtype=bool) for source in sources]
    # The OpenCV backend of Supervision 0.30 can return incorrect intersections
    # for nearly collinear edges. Use the package's existing GEOS dependency.
    footprints = [
        shapely.polygons(source[CORNERS]) if len(source) else np.empty(0, dtype=object)
        for source in sources
    ]
    areas = [shapely.area(polygons) for polygons in footprints]
    bounds = [shapely.bounds(polygons) for polygons in footprints]
    consensus = []
    for source_index, source in enumerate(sources):
        for row_index in range(len(source)):
            if used[source_index][row_index]:
                continue

            reference_bounds = bounds[source_index][row_index]
            matches = {source_index: row_index}
            for other_index, other in enumerate(sources):
                if other_index == source_index:
                    continue

                available = ~used[other_index]
                if class_aware:
                    available &= other["class_name"] == source["class_name"][row_index]
                other_bounds = bounds[other_index]
                available &= np.all(
                    (other_bounds[:, :2] < reference_bounds[2:])
                    & (other_bounds[:, 2:] > reference_bounds[:2]),
                    axis=1,
                )
                candidates = np.flatnonzero(available)
                if not len(candidates):
                    continue

                intersection = shapely.area(
                    shapely.intersection(
                        footprints[source_index][row_index],
                        footprints[other_index][candidates],
                    )
                )
                overlap = intersection / (
                    areas[source_index][row_index]
                    + areas[other_index][candidates]
                    - intersection
                )
                best = int(np.argmax(overlap))
                # Polygon intersections can round an exact boundary up by a few ulps.
                best_iou = min(overlap[best], 1.0)
                if best_iou > iou_threshold and not math.isclose(
                    best_iou, iou_threshold, rel_tol=1e-12
                ):
                    matches[other_index] = candidates[best]
            if len(matches) < required_votes:
                continue

            votes = [sources[i][matches[i]] for i in sorted(matches)]
            scores = [float(vote.confidence[0]) for vote in votes]
            score = AGGREGATION_MODE2FIELD_AGGREGATOR[aggregation](scores)
            if score < confidence:
                continue

            names = [vote["class_name"][0] for vote in votes]
            if aggregation == AggregationMode.AVERAGE:
                class_name = Counter(names).most_common(1)[0][0]
            else:
                class_name = names[scores.index(score)]
            winner = max(
                (vote for vote in votes if vote["class_name"][0] == class_name),
                key=lambda vote: vote.confidence[0],
            )
            winner.confidence = np.array([score])
            consensus.append(winner)
            for index, detection_index in matches.items():
                used[index][detection_index] = True
    return consensus
