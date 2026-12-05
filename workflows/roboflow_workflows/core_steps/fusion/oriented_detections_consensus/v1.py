"""Consensus over the actual footprints of native oriented detections."""

from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field, PositiveInt
from roboflow_workflows.core_steps.common.oriented import (
    _NATIVE_FRAME_KEYS,
    CORNERS,
    NATIVE_OBB,
    _native_obb_in_frame,
    _native_obb_to_sv,
    merge_native_semantics,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.fusion.detections_consensus.v1 import (
    AGGREGATION_MODE2FIELD_AGGREGATOR,
    AggregationMode,
    check_objects_presence_in_consensus_detections,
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


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Oriented Detections Consensus",
            "version": "v1",
            "short_description": "Keep native oriented detections that multiple sources agree on.",
            "long_description": (
                "Compare native oriented detections on the same image using their "
                "rotated overlap. Each source contributes at most one vote per object. "
                "The output keeps the exact ordered corners, front direction and "
                "identity of the highest-confidence contributor of the selected class."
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
        description="Native oriented predictions from each source, in the same image frame.",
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
        description="Minimum total or per-class count for the object-present output.",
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

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions", kind=[ORIENTED_OBJECT_DETECTION_PREDICTION_KIND]
            ),
            OutputDefinition(name="object_present", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="presence_confidence", kind=[DICTIONARY_KIND]),
        ]

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["predictions_batches"]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.20.0,<2.0.0"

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


class OrientedDetectionsConsensusBlockV1(WorkflowBlock):
    @classmethod
    def get_manifest(cls) -> type[WorkflowBlockManifest]:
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
        results = []
        for batch in zip(*predictions_batches, strict=True):
            sources, header = _prepare_sources(batch)
            if classes_to_consider:
                sources = [
                    source[np.isin(source["class_name"], classes_to_consider)]
                    for source in sources
                ]
            predictions = _vote(
                sources,
                required_votes,
                class_aware,
                iou_threshold,
                confidence,
                detections_merge_confidence_aggregation,
            )
            if predictions:
                consensus = sv.Detections.merge(
                    [_native_obb_in_frame(row, header) for row in predictions]
                )
            else:
                consensus = _native_obb_in_frame(sources[0][:0], header)
            present, score = check_objects_presence_in_consensus_detections(
                consensus,
                class_aware,
                presence_confidence_aggregation,
                required_objects,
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


def _prepare_sources(
    batch: Tuple[Union[sv.Detections, TensorDetections], ...],
) -> Tuple[List[sv.Detections], dict]:
    sources = [_native_obb_to_sv(source) for source in batch]
    header = dict(
        next((source for source in sources if len(source)), sources[0]).metadata
    )
    carrier = sources[0][:0]
    for source in sources:
        if not source.metadata.get(NATIVE_OBB):
            raise ValueError("Oriented Detections Consensus requires native OBB inputs")
        serialise_native_obb(source)
        carrier.metadata = {
            **carrier.metadata,
            "class_heading": merge_native_semantics(carrier, source),
        }
        for key in _NATIVE_FRAME_KEYS:
            if key not in source.metadata:
                continue
            value = source.metadata[key]
            if not np.array_equal(header.setdefault(key, value), value):
                raise ValueError(
                    "Oriented consensus inputs must share the same image frame"
                )
    header["class_heading"] = carrier.metadata["class_heading"]
    return sources, header


def _vote(
    sources: List[sv.Detections],
    required_votes: int,
    class_aware: bool,
    iou_threshold: float,
    confidence: float,
    aggregation: AggregationMode,
) -> List[sv.Detections]:
    used = [np.zeros(len(source), dtype=bool) for source in sources]
    consensus = []
    for source_index, source in enumerate(sources):
        for row_index in range(len(source)):
            if used[source_index][row_index]:
                continue
            reference = source[row_index]
            matches = {source_index: row_index}
            for other_index, other in enumerate(sources):
                if other_index == source_index:
                    continue
                available = ~used[other_index]
                if class_aware:
                    available &= other["class_name"] == reference["class_name"][0]
                candidates = np.flatnonzero(available)
                if not len(candidates):
                    continue
                overlap = sv.oriented_box_iou_batch(
                    reference[CORNERS], other[CORNERS][candidates]
                )[0]
                best = int(np.argmax(overlap))
                if overlap[best] > iou_threshold:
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
