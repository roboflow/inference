import logging
from copy import copy
from typing import Dict, Iterator, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import numpy as np
import supervision as sv
import torch
import torchvision
from pydantic import ConfigDict, Field
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS as ORIENTED_BOX_COORDINATES,
)
from roboflow_workflows.core_steps.common.oriented import (
    SOURCE_DETECTION_ID_KEY,
    align_native_obb_optional_values,
    is_native_obb,
    native_corners,
    native_obb_in_frame,
    native_obb_to_sv,
    native_obb_to_tensor,
    replace_native_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    oriented_iou,
    translate_obb,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    embed_rle_masks_in_larger_canvas,
    strip_host_mirror_metadata,
    take_prediction_by_indices,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAMES_KEY,
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    SCALING_RELATIVE_TO_PARENT_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    STRING_KIND,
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
from supervision import OverlapFilter

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import (
    coco_rle_masks_to_numpy_mask,
    torch_mask_to_coco_rle,
)

logger = get_logger(__name__)

TensorNativeDetections = Union[Detections, InstanceDetections]

LONG_DESCRIPTION = """
Merge detections from multiple image slices or crops back into a single unified detection result by converting coordinates from slice/crop space to original image coordinates, combining all detections, and optionally filtering overlapping detections to enable SAHI workflows, multi-stage detection pipelines, and coordinate-space merging workflows where detections from sub-images need to be reconstructed as if they were detected on the original image.

## How This Block Works

This block merges detections that were made on multiple sub-parts (slices or crops) of the same input image, reconstructing them as a single detection result in the original image coordinate space. The block:

1. Receives reference image and slice/crop predictions:
   - Takes the original reference image that was sliced or cropped
   - Receives predictions from detection models that processed each slice/crop
   - Predictions must contain parent coordinate metadata indicating slice/crop position
2. Retrieves crop offsets for each detection:
   - Extracts parent coordinates from each detection's metadata
   - Gets the offset (x, y position) indicating where each slice/crop was located in the original image
   - Uses this offset to transform coordinates from slice space to original image space
3. Manages crop metadata:
   - Updates image dimensions in detection metadata to match reference image dimensions
   - Validates that detections were not scaled (scaled detections are not supported)
   - Attaches parent coordinate information to detections for proper coordinate transformation
4. Transforms coordinates to original image space:
   - Moves bounding box coordinates (xyxy) from slice/crop coordinates to original image coordinates
   - Transforms segmentation masks from slice/crop space to original image space (if present)
   - Applies offset to align detections with their position in the original image
5. Merges all transformed detections:
   - Combines all re-aligned detections from all slices/crops into a single detection result
   - Creates unified detection output containing all detections from all sub-images
6. Applies overlap filtering (optional):
   - **None strategy**: Returns all merged detections without filtering (may contain duplicates from overlapping slices)
   - **NMS (Non-Maximum Suppression)**: Removes lower-confidence detections when IoU exceeds threshold, keeping only the highest confidence detection for each overlapping region
   - **NMM (Non-Maximum Merge)**: Combines overlapping detections instead of discarding them, merging detections that exceed IoU threshold
7. Returns merged detections:
   - Outputs unified detection result in original image coordinate space
   - Reduces dimensionality by 1 (multiple slice detections → single image detections)
   - All detections are now referenced to the original image dimensions and coordinates

This block is essential for SAHI (Slicing Adaptive Inference) workflows where an image is sliced, each slice is processed separately, and results need to be merged back. Overlapping slices can produce duplicate detections for the same object, so overlap filtering (NMS/NMM) helps clean up these duplicates. The coordinate transformation ensures that detection coordinates are correctly positioned relative to the original image, not the slices.

## Common Use Cases

- **SAHI Workflows**: Complete SAHI technique by merging detections from image slices back to original image coordinates (e.g., merge slice detections from SAHI processing, reconstruct full-image detections from slices, combine small object detection results), enabling SAHI detection workflows
- **Multi-Stage Detection**: Merge detections from secondary high-resolution models applied to dynamically cropped regions (e.g., coarse detection → crop → precise detection → merge, two-stage detection pipelines, hierarchical detection workflows), enabling multi-stage detection workflows
- **Small Object Detection**: Combine detection results from sliced images processed separately for small object detection (e.g., merge detections from aerial image slices, combine slice detection results, reconstruct detections from tiled images), enabling small object detection workflows
- **High-Resolution Processing**: Merge detections from high-resolution images processed in smaller chunks (e.g., merge detections from satellite image tiles, combine results from medical image regions, reconstruct detections from large image segments), enabling high-resolution detection workflows
- **Coordinate Space Unification**: Convert detections from multiple coordinate spaces (slice/crop space) to a single unified coordinate space (original image space) for consistent processing (e.g., unify detection coordinates, merge coordinate spaces, standardize detection positions), enabling coordinate unification workflows
- **Overlapping Region Handling**: Handle duplicate detections from overlapping slices or crops by applying overlap filtering (e.g., remove duplicate detections from overlapping slices, merge overlapping detections, clean up overlapping results), enabling overlap resolution workflows

## Connecting to Other Blocks

This block receives slice/crop predictions and reference images, and produces merged detections:

- **After detection models in SAHI workflows** following Image Slicer → Detection Model → Detections Stitch pattern to merge slice detections (e.g., merge SAHI slice detections, reconstruct full-image detections, combine slice results), enabling SAHI completion workflows
- **After secondary detection models** in multi-stage pipelines following Dynamic Crop → Detection Model → Detections Stitch pattern to merge cropped detections (e.g., merge cropped region detections, combine two-stage detection results, unify multi-stage outputs), enabling multi-stage detection workflows
- **Before visualization blocks** to visualize merged detection results on the original image (e.g., visualize merged detections, display stitched results, show unified detection output), enabling visualization workflows
- **Before filtering or analytics blocks** to process merged detection results (e.g., filter merged detections, analyze stitched results, process unified outputs), enabling analysis workflows
- **Before sink or storage blocks** to store or export merged detection results (e.g., save merged detections, export stitched results, store unified outputs), enabling storage workflows
- **In workflow outputs** to provide merged detections as final workflow output (e.g., return merged detections, output stitched results, provide unified detection output), enabling output workflows

## Oriented Detections

Oriented detections (rotated boxes) are accepted as well and come out as one oriented prediction. Their corners are moved into the reference image and the output describes the reference image: its size, its parents and its source mapping. Overlap is the exact overlap of the rotated boxes, not of their upright bounds, so with `nms` two thin boxes that cross each other are both kept while a box found twice in neighbouring slices is reduced to its highest-confidence copy (per class). The `nmm` strategy is **not** supported for oriented detections: merging would have to invent a new rotated box and a new front, so the block fails with a clear error; use `nms` or `none`.

## Requirements

This block requires a reference image (the original image that was sliced/cropped) and predictions from detection models that processed slices/crops. The predictions must contain parent coordinate metadata (PARENT_COORDINATES_KEY) indicating the position of each slice/crop in the original image. The block does not support scaled detections (detections that were resized relative to the parent image). Predictions should be from object detection or instance segmentation models. The block supports three overlap filtering strategies: "none" (no filtering, may include duplicates), "nms" (Non-Maximum Suppression, removes lower-confidence overlapping detections, default), and "nmm" (Non-Maximum Merge, combines overlapping detections). The IoU threshold (default 0.3) determines when detections are considered overlapping for filtering purposes. For more information on SAHI technique, see: https://ieeexplore.ieee.org/document/9897990.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Detections Stitch",
            "version": "v2",
            "short_description": "Merges detections made against multiple pieces of input image into single detection.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "fusion",
            "ui_manifest": {
                "section": "advanced",
                "icon": "fal fa-reel",
                "blockPriority": 10,
                "supervision": True,
            },
        }
    )
    type: Literal["roboflow_core/detections_stitch@v2"]
    reference_image: Selector(kind=[IMAGE_KIND]) = Field(
        description="Original reference image that was sliced or cropped to produce the input predictions. This image is used to determine the target coordinate space and image dimensions for the merged detections. All detection coordinates will be transformed to match this reference image's coordinate system. The same image that was provided to Image Slicer or Dynamic Crop blocks should be used here to ensure proper coordinate alignment.",
        examples=["$inputs.image", "$steps.input_image.output"],
    )
    predictions: Selector(
        kind=[
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Model predictions (object detection, oriented object detection or instance segmentation) from detection models that processed image slices or crops. These predictions must contain parent coordinate metadata indicating the position of each slice/crop in the original image. Predictions are collected from multiple slices/crops and merged into a single unified detection result. The block converts coordinates from slice/crop space to original image space and combines all detections.",
        examples=[
            "$steps.object_detection.predictions",
            "$steps.instance_segmentation.predictions",
            "$steps.slice_model.predictions",
        ],
    )
    overlap_filtering_strategy: Union[
        Literal["none", "nms", "nmm"],
        Selector(kind=[STRING_KIND]),
    ] = Field(
        default="nms",
        description="Strategy for handling overlapping detections when merging results from overlapping slices/crops. 'none': No filtering applied, all detections are kept (may include duplicates from overlapping regions). 'nms' (Non-Maximum Suppression, default): Removes lower-confidence detections when IoU exceeds threshold, keeping only the highest confidence detection for each overlapping region. 'nmm' (Non-Maximum Merge): Combines overlapping detections instead of discarding them, merging detections that exceed IoU threshold. Use 'none' when you want to preserve all detections, 'nms' to remove duplicates (recommended for most cases), or 'nmm' to combine overlapping detections. Oriented detections support 'none' and 'nms' (on the exact overlap of the rotated boxes); 'nmm' fails for them.",
        examples=["none", "nms", "nmm", "$inputs.filtering_strategy"],
    )
    iou_threshold: Union[
        FloatZeroToOne,
        Selector(kind=[FLOAT_ZERO_TO_ONE_KIND]),
    ] = Field(
        default=0.3,
        description="Intersection over Union (IoU) threshold for overlap filtering. Range: 0.0 to 1.0. When overlap filtering strategy is 'nms' or 'nmm', detections with IoU above this threshold are considered overlapping. For NMS: overlapping detections with IoU above threshold result in lower-confidence detection being removed. For NMM: overlapping detections with IoU above threshold are merged. Lower values (e.g., 0.2-0.3) are more aggressive, removing/merging more detections. Higher values (e.g., 0.5-0.7) are more permissive, only handling highly overlapping detections. Default 0.3 works well for most use cases with overlapping slices.",
        examples=[0.2, 0.3, 0.4, 0.5, "$inputs.iou_threshold"],
    )

    use_compact_masks: bool = Field(
        default=False,
        title="Use Compact Masks",
        description=(
            "Preserve CompactMask output when all non-empty inputs have compact "
            "masks. Enable only with compact-compatible downstream consumers. "
            "Defaults to dense NumPy output; dense or mixed inputs and "
            "tensor-native execution are unchanged."
        ),
        examples=[False, True],
    )

    @classmethod
    def get_dimensionality_reference_property(cls) -> Optional[str]:
        return "reference_image"

    @classmethod
    def get_input_dimensionality_offsets(cls) -> Dict[str, int]:
        return {"predictions": 1}

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions",
                kind=[
                    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                ],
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


class DetectionsStitchBlockV2(WorkflowBlock):

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        reference_image: WorkflowImageData,
        predictions: Batch[TensorNativeDetections],
        overlap_filtering_strategy: Optional[Literal["none", "nms", "nmm"]],
        iou_threshold: Optional[float],
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Stitch crop detections while retaining the default output representation.

        Args:
            reference_image: Original image defining the destination canvas.
            predictions: Detections in crop coordinates with parent metadata.
            overlap_filtering_strategy: No filtering, NMS, or NMM.
            iou_threshold: Overlap threshold used for filtering.
            use_compact_masks: Opt in to compact NumPy-path output for compact
                inputs. Accepted but unused by the tensor-native sibling.

        Returns:
            Predictions positioned in the reference image.
        """
        if any(is_native_obb(detections) for detections in predictions):
            return {
                "predictions": stitch_oriented_detections(
                    reference_image=reference_image,
                    predictions=predictions,
                    overlap_filter=choose_overlap_filter_strategy(
                        overlap_filtering_strategy=overlap_filtering_strategy,
                    ),
                    iou_threshold=iou_threshold,
                )
            }
        # Use reference image to ensure all masks have the same dimensions
        reference_height, reference_width = read_image_shape(reference_image)
        resolution_wh = (reference_width, reference_height)

        re_aligned_predictions = []
        # (dx, dy, row_count) per NON-EMPTY crop, in the order merge_detections
        # concatenates them - see apply_deferred_box_shifts.
        deferred_shifts: List[Tuple[float, float, int]] = []
        for detections in predictions:
            detections_copy = shallow_copy_detections(detections)
            offset = retrieve_crop_offset(detections=detections_copy)
            detections_copy = manage_crops_metadata(
                detections=detections_copy, image=reference_image
            )
            re_aligned_detections = move_detections(
                detections=detections_copy,
                offset=offset,
                resolution_wh=resolution_wh,
                defer_box_shift=True,
            )
            re_aligned_predictions.append(re_aligned_detections)
            row_count = len(re_aligned_detections)
            if row_count > 0:
                # move_detections has already rejected a missing offset for a
                # non-empty prediction, so offset is guaranteed here.
                deferred_shifts.append((float(offset[0]), float(offset[1]), row_count))
        overlap_filter = choose_overlap_filter_strategy(
            overlap_filtering_strategy=overlap_filtering_strategy,
        )
        merged = merge_detections(detections_list=re_aligned_predictions)
        # Boxes reach reference coordinates HERE, in one op. Masks were already
        # embedded onto the reference canvas per crop (they need the offset to
        # place RLE runs), so between the loop and this line the two geometries
        # are transiently in different spaces - nothing reads them in between.
        merged = apply_deferred_box_shifts(detections=merged, shifts=deferred_shifts)
        if overlap_filter is OverlapFilter.NONE:
            return {"predictions": merged}
        if overlap_filter is OverlapFilter.NON_MAX_SUPPRESSION:
            return {"predictions": with_nms(detections=merged, threshold=iou_threshold)}
        return {"predictions": with_nmm(detections=merged, threshold=iou_threshold)}


def shallow_copy_detections(
    detections: TensorNativeDetections,
) -> TensorNativeDetections:
    """Per-crop working copy that SHARES the caller's tensors and metadata.

    This used to be ``deepcopy``, which cloned every device tensor (an
    allocation plus a device copy each) and every per-box dict in
    ``bboxes_metadata`` - O(rows) python object work on the hot path. None of
    it was needed: the block never writes THROUGH a shared object, it rebinds
    fields with freshly built ones (``xyxy`` via an add,
    ``image_metadata`` via ``dict(...)`` in manage_crops_metadata,
    ``bboxes_metadata`` via strip_host_mirror_metadata / the OBB rebuild,
    ``mask`` via _move_native_masks). A shallow copy gives the same isolation
    from the upstream step output - which other steps may still be reading -
    at a fraction of the cost.

    The invariant this relies on: NOTHING below may mutate a shared field in
    place. The OBB branch of move_detections is written as a rebuild for
    exactly that reason.
    """
    return copy(detections)


def apply_deferred_box_shifts(
    detections: TensorNativeDetections,
    shifts: List[Tuple[float, float, int]],
) -> TensorNativeDetections:
    """Move every crop's boxes into reference coordinates in a single op.

    Shifting per crop cost one pageable host->device transfer (a 4-element
    offset tensor) plus one add kernel PER CROP. On Jetson that launch and
    transfer overhead dwarfs the arithmetic itself - a few hundred boxes moved
    by two floats - and it scales with the slice count, which is exactly what
    SAHI maximises. Expanding the offsets on host with ``np.repeat`` collapses
    the whole thing to one (N, 4) transfer and one add regardless of how many
    crops were stitched.

    ``shifts`` must list ``(dx, dy, row_count)`` for the non-empty predictions
    in the same order ``merge_detections`` concatenated them.
    """
    if not shifts or len(detections) == 0:
        return detections
    per_crop = np.asarray([[dx, dy, dx, dy] for dx, dy, _ in shifts], dtype=np.float64)
    row_counts = [row_count for _, _, row_count in shifts]
    expanded = np.repeat(per_crop, row_counts, axis=0)
    total_rows = int(detections.xyxy.shape[0])
    if expanded.shape[0] != total_rows:
        # A silent mismatch would shift boxes by the WRONG crop's offset and
        # emit plausible-looking garbage, so fail loudly instead.
        raise RuntimeError(
            f"Deferred crop offsets cover {expanded.shape[0]} boxes but the merged "
            f"prediction has {total_rows}. The offsets collected while re-aligning "
            f"crops must stay in lockstep with the rows merge_detections "
            f"concatenates."
        )
    shift = torch.as_tensor(
        expanded, dtype=detections.xyxy.dtype, device=detections.xyxy.device
    )
    detections.xyxy = detections.xyxy + shift
    return detections


def read_image_shape(image: WorkflowImageData) -> Tuple[int, int]:
    """(height, width) of the reference image without forcing a representation
    conversion.

    Reading ``.numpy_image`` here would materialise the ENTIRE frame - a
    device->host transfer plus the host-side RGB->BGR pass - to obtain two
    integers. In a tensor-mode SAHI workflow the slicer and the model both stay
    on device, so this block is the first consumer to touch numpy and pays that
    full cost once per reference image, on every frame. Mirrors the guard used
    by ``transformations/dynamic_crop/v1_tensor``.
    """
    if image.is_tensor_materialised():
        # tensor_image is CHW -> H=shape[1], W=shape[2]
        tensor_image = image.tensor_image
        return int(tensor_image.shape[1]), int(tensor_image.shape[2])
    numpy_image = image.numpy_image
    return int(numpy_image.shape[0]), int(numpy_image.shape[1])


def retrieve_crop_offset(detections: TensorNativeDetections) -> Optional[np.ndarray]:
    if len(detections) == 0:
        return None
    image_metadata = detections.image_metadata or {}
    if PARENT_COORDINATES_KEY not in image_metadata:
        raise RuntimeError(
            f"Offset for crops is expected to be saved in image_metadata key {PARENT_COORDINATES_KEY} "
            f"of the tensor-native detections, but could not be found. Probably block producing the "
            f"detections lack this part of implementation or has a bug."
        )
    return np.asarray(image_metadata[PARENT_COORDINATES_KEY][:2]).copy()


def manage_crops_metadata(
    detections: TensorNativeDetections,
    image: WorkflowImageData,
) -> TensorNativeDetections:
    if len(detections) == 0:
        return detections

    image_metadata = detections.image_metadata or {}
    if SCALING_RELATIVE_TO_PARENT_KEY in image_metadata:
        scale = image_metadata[SCALING_RELATIVE_TO_PARENT_KEY]
        if abs(scale - 1.0) > 1e-4:
            raise ValueError(
                f"Scaled bounding boxes were passed to Detections Stitch block "
                f"which is not supported. Block is supposed to merge predictions "
                f"from multiple crops of the same image into single prediction, but "
                f"scaling cannot be used in the meantime. This error probably indicate "
                f"wrong step output plugged as input of this step."
            )

    height, width = read_image_shape(image)
    image_metadata = dict(image_metadata)
    image_metadata[IMAGE_DIMENSIONS_KEY] = [height, width]
    image_metadata = attach_parents_coordinates_to_image_metadata(
        image_metadata=image_metadata,
        image=image,
    )
    detections.image_metadata = image_metadata

    # A row may state its own parent: Detection Offset writes the detection a
    # box grew from there. The NumPy sibling overwrites the whole ``parent_id``
    # column with the reference image, so such a row gets the same value here.
    # Rows without the key stay without it. The rows are rebuilt, not written
    # in place: the copy is shallow and the dicts belong to the upstream step.
    bboxes_metadata = detections.bboxes_metadata
    if bboxes_metadata is not None and any(
        box_metadata and PARENT_ID_KEY in box_metadata
        for box_metadata in bboxes_metadata
    ):
        parent_id = image_metadata[PARENT_ID_KEY]
        detections.bboxes_metadata = [
            (
                {**box_metadata, PARENT_ID_KEY: parent_id}
                if box_metadata and PARENT_ID_KEY in box_metadata
                else box_metadata
            )
            for box_metadata in bboxes_metadata
        ]

    return detections


def attach_parents_coordinates_to_image_metadata(
    image_metadata: dict,
    image: WorkflowImageData,
) -> dict:
    root = image.workflow_root_ancestor_metadata
    parent = image.parent_metadata
    root_coordinates = root.origin_coordinates
    parent_coordinates = parent.origin_coordinates
    image_metadata[ROOT_PARENT_ID_KEY] = root.parent_id
    image_metadata[ROOT_PARENT_COORDINATES_KEY] = [
        root_coordinates.left_top_x,
        root_coordinates.left_top_y,
    ]
    image_metadata[ROOT_PARENT_DIMENSIONS_KEY] = [
        root_coordinates.origin_height,
        root_coordinates.origin_width,
    ]
    image_metadata[PARENT_ID_KEY] = parent.parent_id
    image_metadata[PARENT_COORDINATES_KEY] = [
        parent_coordinates.left_top_x,
        parent_coordinates.left_top_y,
    ]
    image_metadata[PARENT_DIMENSIONS_KEY] = [
        parent_coordinates.origin_height,
        parent_coordinates.origin_width,
    ]
    return image_metadata


def move_detections(
    detections: TensorNativeDetections,
    offset: Optional[np.ndarray],
    resolution_wh: Optional[Tuple[int, int]],
    defer_box_shift: bool = False,
) -> TensorNativeDetections:
    """
    Shift detections by ``offset``, keeping every geometry field consistent:
    axis-aligned boxes, segmentation masks, and oriented-box corners.

    Mirrors ``supervision.detection.tools.inference_slicer.move_detections``;
    kept local since that helper is not part of supervision's public API.

    With ``defer_box_shift=True`` the ``xyxy`` translation is SKIPPED and left
    to ``apply_deferred_box_shifts``, which does it for every crop at once
    after the merge - one transfer and one kernel instead of two per crop.
    Masks and OBB corners are still moved here: both need this crop's offset
    at this point (masks are embedded onto the reference canvas, OBB corners
    live in host metadata), and neither is worth batching.
    """
    if len(detections) == 0:
        return detections
    if offset is None:
        raise ValueError("To move non-empty detections offset is needed, but not given")
    if not defer_box_shift:
        # Translate xyxy on-device: add [dx, dy, dx, dy] broadcast over the box
        # rows, staying on detections.xyxy.device/dtype (no D2H->H2D round-trip).
        dx, dy = float(offset[0]), float(offset[1])
        xyxy_shift = torch.as_tensor(
            [dx, dy, dx, dy],
            dtype=detections.xyxy.dtype,
            device=detections.xyxy.device,
        )
        detections.xyxy = detections.xyxy + xyxy_shift
    # Drop the per-box host mirror: xyxy moves from slice-local to image
    # coordinates (here or in apply_deferred_box_shifts), so a carried mirror
    # would be stale — consumers fall back to tensor reads.
    detections.bboxes_metadata = strip_host_mirror_metadata(detections.bboxes_metadata)
    bboxes_metadata = detections.bboxes_metadata
    if bboxes_metadata is not None and any(
        ORIENTED_BOX_COORDINATES in (box_metadata or {})
        for box_metadata in bboxes_metadata
    ):
        # OBB corners live per-detection in `bboxes_metadata[i]["xyxyxyxy"]` with
        # shape (4, 2); broadcast `offset` (shape (2,)) over the trailing axis to
        # translate each (x, y). Without this, downstream OBB-aware NMS/NMM compares
        # corners in tile-local coords against `xyxy` already moved to image coords.
        # Rebuilt rather than mutated in place: the caller's copy is shallow
        # (shallow_copy_detections), and strip_host_mirror_metadata passes
        # mirror-free entries through by reference, so writing into one of these
        # dicts would corrupt the upstream step's prediction.
        detections.bboxes_metadata = [
            (
                {
                    **box_metadata,
                    ORIENTED_BOX_COORDINATES: np.asarray(
                        box_metadata[ORIENTED_BOX_COORDINATES]
                    )
                    + offset,
                }
                if box_metadata and ORIENTED_BOX_COORDINATES in box_metadata
                else box_metadata
            )
            for box_metadata in bboxes_metadata
        ]
    if isinstance(detections, InstanceDetections) and detections.mask is not None:
        if resolution_wh is None:
            raise ValueError(
                "To move non-empty detections with segmentation mask, resolution_wh is needed, but not given."
            )
        detections.mask = _move_native_masks(
            mask=detections.mask, offset=offset, resolution_wh=resolution_wh
        )
    return detections


def _move_native_masks(
    mask: Union[torch.Tensor, InstancesRLEMasks],
    offset: np.ndarray,
    resolution_wh: Tuple[int, int],
) -> InstancesRLEMasks:
    # Move masks in RLE form via embed_rle_masks_in_larger_canvas: the slice-resolution
    # masks are placed onto the (H, W) reference canvas at the slice's top-left offset,
    # entirely in RLE (the big canvas is never densified, no full-frame D2H). The output
    # is always RLE — dense input is first converted slice-by-slice to RLE.
    target_width, target_height = resolution_wh
    target_size_hw = (target_height, target_width)
    x0, y0 = int(offset[0]), int(offset[1])
    if isinstance(mask, InstancesRLEMasks):
        rle_masks = mask
    else:
        # DENSE input: convert each slice mask to RLE, wrap as InstancesRLEMasks.
        dense_masks = mask.detach().to(dtype=torch.bool)
        if dense_masks.shape[0] == 0:
            slice_height, slice_width = int(dense_masks.shape[1]), int(
                dense_masks.shape[2]
            )
            rle_masks = InstancesRLEMasks(
                image_size=(slice_height, slice_width), masks=[]
            )
        else:
            slice_height, slice_width = int(dense_masks.shape[1]), int(
                dense_masks.shape[2]
            )
            counts = [
                torch_mask_to_coco_rle(single_mask)["counts"]
                for single_mask in dense_masks
            ]
            rle_masks = InstancesRLEMasks(
                image_size=(slice_height, slice_width), masks=counts
            )
    return embed_rle_masks_in_larger_canvas(
        masks=rle_masks,
        offset_xy=(x0, y0),
        target_size_hw=target_size_hw,
    )


def merge_detections(
    detections_list: List[TensorNativeDetections],
) -> TensorNativeDetections:
    """Concatenate native detections from every crop into a single prediction.

    Mirrors ``sv.Detections.merge`` but operates directly on the
    ``inference_models`` dataclasses: ``xyxy`` / ``class_id`` / ``confidence``
    tensors are concatenated, ``bboxes_metadata`` lists are joined, masks (dense
    or RLE) are stacked, and per-image ``image_metadata`` (parent coordinates,
    dimensions, class-name maps) is taken from the re-aligned crops with their
    ``class_names`` maps unioned. NOTE (shared-helper candidate): a native
    merge/concat of detections is needed across several blocks and should be
    consolidated by the maintainer.
    """
    non_empty = [detections for detections in detections_list if len(detections) > 0]
    is_instance_segmentation = any(
        isinstance(detections, InstanceDetections) for detections in detections_list
    )
    image_metadata = _merge_image_metadata(detections_list)
    if len(non_empty) == 0:
        if is_instance_segmentation:
            return InstanceDetections(
                xyxy=torch.zeros((0, 4), dtype=torch.float32),
                class_id=torch.zeros((0,), dtype=torch.long),
                confidence=torch.zeros((0,), dtype=torch.float32),
                mask=torch.zeros((0, 0, 0), dtype=torch.bool),
                image_metadata=image_metadata,
                bboxes_metadata=None,
            )
        return Detections(
            xyxy=torch.zeros((0, 4), dtype=torch.float32),
            class_id=torch.zeros((0,), dtype=torch.long),
            confidence=torch.zeros((0,), dtype=torch.float32),
            image_metadata=image_metadata,
            bboxes_metadata=None,
        )
    xyxy = torch.cat([detections.xyxy for detections in non_empty], dim=0)
    class_id = torch.cat([detections.class_id for detections in non_empty], dim=0)
    confidence = torch.cat([detections.confidence for detections in non_empty], dim=0)
    bboxes_metadata: List[dict] = []
    for detections in non_empty:
        per_detection = detections.bboxes_metadata
        if per_detection is None:
            bboxes_metadata.extend({} for _ in range(len(detections)))
            continue
        bboxes_metadata.extend(
            dict(entry) if isinstance(entry, dict) else entry for entry in per_detection
        )
    if is_instance_segmentation:
        mask = _merge_masks(non_empty)
        return InstanceDetections(
            xyxy=xyxy,
            class_id=class_id,
            confidence=confidence,
            mask=mask,
            image_metadata=image_metadata,
            bboxes_metadata=bboxes_metadata,
        )
    return Detections(
        xyxy=xyxy,
        class_id=class_id,
        confidence=confidence,
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )


def _merge_image_metadata(
    detections_list: List[TensorNativeDetections],
) -> Optional[dict]:
    merged: Optional[dict] = None
    class_names: Dict[int, str] = {}
    for detections in detections_list:
        image_metadata = detections.image_metadata
        if not image_metadata:
            continue
        if merged is None:
            merged = dict(image_metadata)
        per_image_class_names = image_metadata.get(CLASS_NAMES_KEY)
        if per_image_class_names:
            class_names.update(per_image_class_names)
    if merged is None:
        return None
    if class_names:
        merged[CLASS_NAMES_KEY] = class_names
    return merged


def _ensure_class_names_map(image_metadata: dict, class_id: torch.Tensor) -> dict:
    """Guarantee image_metadata carries a class_names map covering every output
    class_id so the serializer's per-row class_id lookup never fails when the
    merged metadata was None/map-less. Existing names are preserved; any
    surviving class_id without an entry falls back to f"class_{id}"."""
    image_metadata = dict(image_metadata)
    class_names = dict(image_metadata.get(CLASS_NAMES_KEY) or {})
    class_names = {int(key): value for key, value in class_names.items()}
    for class_id_value in class_id.detach().to("cpu").tolist():
        class_id_int = int(class_id_value)
        if class_id_int not in class_names:
            class_names[class_id_int] = f"class_{class_id_int}"
    image_metadata[CLASS_NAMES_KEY] = class_names
    return image_metadata


def _merge_masks(
    detections_list: List[InstanceDetections],
) -> Union[torch.Tensor, InstancesRLEMasks]:
    any_rle = any(
        isinstance(detections.mask, InstancesRLEMasks) for detections in detections_list
    )
    if any_rle:
        image_size = None
        rle_masks: List[bytes] = []
        for detections in detections_list:
            mask = detections.mask
            if isinstance(mask, InstancesRLEMasks):
                image_size = mask.image_size
                rle_masks.extend(mask.masks)
            else:
                numpy_masks = mask.detach().to("cpu").numpy().astype(bool)
                for single_mask in numpy_masks:
                    rle = torch_mask_to_coco_rle(
                        torch.as_tensor(single_mask, dtype=torch.bool)
                    )
                    image_size = tuple(rle["size"])
                    rle_masks.append(rle["counts"])
        return InstancesRLEMasks(image_size=image_size, masks=rle_masks)
    return torch.cat([detections.mask for detections in detections_list], dim=0)


def with_nms(
    detections: TensorNativeDetections,
    threshold: float,
) -> TensorNativeDetections:
    if len(detections) == 0:
        return detections
    # NMS runs on-device via torchvision.ops.batched_nms over the merged native
    # xyxy/confidence/class_id tensors (box IoU, class-aware — matching the prior
    # sv box NMS, which this block fed without masks). The kept indices index the
    # native detections directly; no sv.Detections is materialised. batched_nms
    # returns kept indices sorted by descending score; sort ascending so the
    # surviving rows keep their original relative order.
    boxes = detections.xyxy.to(dtype=torch.float32)
    scores = detections.confidence.to(dtype=torch.float32)
    # torchvision's NMS kernel requires float boxes/scores and an int64 idxs
    # (the kernel is not implemented for int32 class ids).
    class_ids = detections.class_id.to(dtype=torch.long)
    keep = torchvision.ops.batched_nms(
        boxes=boxes,
        scores=scores,
        idxs=class_ids,
        iou_threshold=threshold,
    )
    surviving_indices = torch.sort(keep).values.detach().to("cpu").tolist()
    survivors = take_prediction_by_indices(
        prediction=detections, indices=surviving_indices
    )
    # Guarantee a class_names map covering the surviving class_ids so a non-empty
    # NMS result never trips the serializer when the merged metadata is map-less.
    survivors.image_metadata = _ensure_class_names_map(
        survivors.image_metadata or {}, survivors.class_id
    )
    return survivors


def with_nmm(
    detections: TensorNativeDetections,
    threshold: float,
) -> TensorNativeDetections:
    if len(detections) == 0:
        return detections
    if isinstance(detections, InstanceDetections) and isinstance(
        detections.mask, torch.Tensor
    ):
        # Dense device masks: run the torch NMM port, which keeps the (N, H, W)
        # masks on device end-to-end (only the tiny xyxy/confidence/class_id, the
        # masks' tight boxes and integer pixel counts cross the PCIe bus).
        # Decision- and value-identical to the sv path below; the sv path stays
        # as insurance and for RLE / mask-less inputs.
        try:
            return _with_nmm_dense_masks_torch(
                detections=detections, threshold=threshold
            )
        except Exception as error:
            logger.warning(
                f"Torch NMM path of detections_stitch failed ({error}); "
                f"falling back to supervision-based NMM."
            )
    return _with_nmm_sv(detections=detections, threshold=threshold)


def _with_nmm_sv(
    detections: TensorNativeDetections,
    threshold: float,
) -> TensorNativeDetections:
    # sv.Detections is used here purely as the NMM algorithm (mirroring the numpy
    # block's `merged.with_nmm`). NMM rewrites box geometry (and union-merges
    # masks), so the merged sv output cannot be mapped 1:1 back to native rows;
    # the native result is built fresh from the sv output's xyxy/class_id/
    # confidence/mask, with class names preserved from the input image_metadata
    # and fresh per-detection ids. No sv.Detections is returned.
    image_metadata = detections.image_metadata or {}
    is_instance_segmentation = isinstance(detections, InstanceDetections)
    masks = None
    if is_instance_segmentation and detections.mask is not None:
        if isinstance(detections.mask, InstancesRLEMasks):
            masks = coco_rle_masks_to_numpy_mask(detections.mask)
        else:
            masks = detections.mask.detach().to("cpu").numpy().astype(bool)
    nmm_output = sv.Detections(
        xyxy=detections.xyxy.detach().to("cpu").numpy().astype(float),
        confidence=detections.confidence.detach().to("cpu").numpy().astype(float),
        class_id=detections.class_id.detach().to("cpu").numpy().astype(int),
        mask=masks,
    ).with_nmm(threshold=threshold)
    number_of_detections = len(nmm_output)
    bboxes_metadata = [
        {DETECTION_ID_KEY: str(uuid4())} for _ in range(number_of_detections)
    ]
    device = detections.xyxy.device
    xyxy = torch.as_tensor(
        np.asarray(nmm_output.xyxy), dtype=torch.float32, device=device
    ).reshape(-1, 4)
    class_id = torch.as_tensor(
        np.asarray(nmm_output.class_id), dtype=torch.long, device=device
    )
    confidence = torch.as_tensor(
        np.asarray(nmm_output.confidence), dtype=torch.float32, device=device
    )
    # Guarantee a class_names map covering the output class_ids so a non-empty
    # NMM result never trips the serializer when the input metadata is None/map-less.
    image_metadata = _ensure_class_names_map(image_metadata, class_id)
    if is_instance_segmentation:
        if nmm_output.mask is not None:
            mask = torch.as_tensor(
                np.asarray(nmm_output.mask), dtype=torch.bool, device=device
            )
        else:
            mask = torch.zeros((number_of_detections, 0, 0), dtype=torch.bool)
        return InstanceDetections(
            xyxy=xyxy,
            class_id=class_id,
            confidence=confidence,
            mask=mask,
            image_metadata=image_metadata,
            bboxes_metadata=bboxes_metadata,
        )
    return Detections(
        xyxy=xyxy,
        class_id=class_id,
        confidence=confidence,
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )


# Constant of the torch NMM port: the budget caps the transient memory of one
# counting step, that is the bool copy of the gathered mask crops plus the int64
# copy the sum makes of it on CPU; a larger gather is split (results are
# identical either way — the counts are exact integers).
_NMM_COUNTING_BUDGET_BYTES = 128 * 1024 * 1024


def _with_nmm_dense_masks_torch(
    detections: InstanceDetections,
    threshold: float,
) -> InstanceDetections:
    """Mask-based NMM equivalent to `sv.Detections.with_nmm` (class-aware, IoU
    metric) that never ships the dense (N, H, W) masks through host memory.

    supervision semantics replicated exactly (from supervision 0.30.6 sources):

    * grouping decisions run on the masks at their native resolution (0.30
      ignores `mask_dimension`; nothing is resized);
    * per class id (ascending `np.unique` order), detections are seeded by
      descending confidence (`scores.argsort()` pop-from-the-back) and the
      merge candidate is the *union* of already-absorbed masks; absorption is
      retried against the growing union until a fixed point
      (`sv..._group_overlapping_masks`);
    * IoU arithmetic mirrors `sv..._mask_iou_batch_split`: intersection counts
      and areas in float32 (float64 when a mask has more than 2**24 pixels, as
      in supervision), `union = area_a + area_b - inter` in that dtype,
      division into a float64 zeros buffer where union != 0. The counts are
      taken on device as integers and converted on host: supervision's counts
      are integers that its counting dtype holds exactly, so the conversion
      yields the same bits;
    * each group merges into one output detection (`sv._merge_detection_group`):
      union box via min/max of the float64 member boxes cast to float32,
      confidence = box-area-weighted mean of member confidences
      (`np.dot(f64 areas, f64 confs) / total_area`, cast to float32; the
      winner's confidence when total area <= 0), the winning
      (highest-confidence) member's class id, mask = logical OR of the member
      masks; singleton groups pass through unchanged.

    Device traffic: one D2H of xyxy/confidence/class_id, one D2H of the (N, 4)
    tight mask boxes, one H2D of the mask indices of the pairs to count and one
    D2H of their counts (one integer per same-class pair with overlapping mask
    boxes), one small H2D + D2H per union-growth round whose candidate box
    overlaps the box of a remaining mask, and one small H2D of the merged
    xyxy/confidence/class_id. Full-resolution masks never leave the device.
    """
    device = detections.xyxy.device
    masks = detections.mask.detach()
    if masks.dtype is not torch.bool:
        masks = masks.to(dtype=torch.bool)
    # Host copies of the small per-detection fields with the same dtypes the
    # sv-based path feeds into sv.Detections (float64 boxes / confidences,
    # int class ids) so every downstream decision is bit-identical.
    xyxy_host = detections.xyxy.detach().to("cpu").numpy().astype(float)
    confidence_host = detections.confidence.detach().to("cpu").numpy().astype(float)
    class_id_host = detections.class_id.detach().to("cpu").numpy().astype(int)
    mask_boxes = _mask_tight_boxes_on_device(masks=masks)
    intersection, areas = _pairwise_mask_intersection_on_device(
        masks=masks, mask_boxes=mask_boxes, class_id=class_id_host
    )
    merge_groups = _mask_non_max_merge_groups(
        confidence=confidence_host,
        class_id=class_id_host,
        intersection=intersection,
        areas=areas,
        masks=masks,
        mask_boxes=mask_boxes,
        iou_threshold=threshold,
    )
    xyxy_out, confidence_out, class_id_out = _merge_detection_groups_bookkeeping(
        merge_groups=merge_groups,
        xyxy=xyxy_host,
        confidence=confidence_host,
        class_id=class_id_host,
    )
    mask = _union_masks_on_device(masks=masks, merge_groups=merge_groups)
    number_of_detections = len(merge_groups)
    bboxes_metadata = [
        {DETECTION_ID_KEY: str(uuid4())} for _ in range(number_of_detections)
    ]
    xyxy = torch.as_tensor(xyxy_out, dtype=torch.float32, device=device).reshape(-1, 4)
    class_id = torch.as_tensor(class_id_out, dtype=torch.long, device=device)
    confidence = torch.as_tensor(confidence_out, dtype=torch.float32, device=device)
    image_metadata = _ensure_class_names_map(detections.image_metadata or {}, class_id)
    return InstanceDetections(
        xyxy=xyxy,
        class_id=class_id,
        confidence=confidence,
        mask=mask.to(device),
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )


def _mask_tight_boxes_on_device(masks: torch.Tensor) -> np.ndarray:
    """Host (N, 4) integer `[x_min, y_min, x_max, y_max)` boxes (max exclusive)
    tightly enclosing the True pixels of each mask, reduced on the masks'
    device and shipped as one small D2H. They are read from the mask content
    because `detections.xyxy` need not enclose the mask. An empty mask gets
    `[W, H, 0, 0)`, which overlaps no box, itself included."""
    height, width = int(masks.shape[1]), int(masks.shape[2])
    occupied_rows = masks.any(dim=2)
    occupied_columns = masks.any(dim=1)
    ys = torch.arange(height, device=masks.device)
    xs = torch.arange(width, device=masks.device)

    boxes = torch.stack(
        [
            torch.where(occupied_columns, xs, width).amin(dim=1),
            torch.where(occupied_rows, ys, height).amin(dim=1),
            torch.where(occupied_columns, xs, -1).amax(dim=1) + 1,
            torch.where(occupied_rows, ys, -1).amax(dim=1) + 1,
        ],
        dim=1,
    )
    boxes_host = boxes.to("cpu").numpy()

    return boxes_host


def _boxes_overlap(boxes: np.ndarray, other_boxes: np.ndarray) -> np.ndarray:
    """Whether `[x_min, y_min, x_max, y_max)` integer boxes share at least one
    pixel (broadcast over the leading axes; boxes touching at an edge do not)."""
    overlap = (
        np.maximum(boxes[..., 0], other_boxes[..., 0])
        < np.minimum(boxes[..., 2], other_boxes[..., 2])
    ) & (
        np.maximum(boxes[..., 1], other_boxes[..., 1])
        < np.minimum(boxes[..., 3], other_boxes[..., 3])
    )

    return overlap


def _gather_mask_crops(
    crops: torch.Tensor, mask_ids: torch.Tensor
) -> Iterator[torch.Tensor]:
    """Copies of `crops[mask_ids]`, where `crops` is a box-shaped view of the
    device masks, split so that counting a single copy stays within
    _NMM_COUNTING_BUDGET_BYTES (at least one crop per copy)."""
    # 9 bytes per pixel: the bool copy and its int64 widening.
    crop_bytes = 9 * int(crops.shape[1]) * int(crops.shape[2])
    step = max(1, _NMM_COUNTING_BUDGET_BYTES // crop_bytes)
    for start in range(0, int(mask_ids.shape[0]), step):
        yield crops.index_select(0, mask_ids[start : start + step])


def _count_shared_pixels(
    gathered: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Per-crop int64 counts of the pixels the `gathered` crops share with the
    `reference` crop; `gathered` is overwritten with the AND."""
    # Summed over one flattened dim: MPS is several times slower at reducing
    # over two.
    counts = gathered.logical_and_(reference).flatten(1).sum(dim=1)

    return counts


def _pairwise_mask_intersection_on_device(
    masks: torch.Tensor,
    mask_boxes: np.ndarray,
    class_id: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Host (N, N) intersection pixel counts and (N,) areas of the bool masks
    in supervision's counting dtype: float32, which holds every count exactly
    while a mask has at most 2**24 pixels, float64 above.

    Two masks share pixels only inside the intersection of their tight boxes,
    so only pairs with overlapping boxes are counted on device; every other
    entry is 0. Pairs of different classes are left at 0 as well: the
    class-aware grouping never reads them. Every non-empty mask is paired with
    itself, which puts its area on the diagonal.

    A pair is counted inside the smaller of its two boxes, together with all
    other pairs sharing that box: two gathers, one AND and one sum per box
    (more only when counting a gather exceeds _NMM_COUNTING_BUDGET_BYTES). The
    counts are int64 on device and stay there until a single D2H of all of
    them, so no floating-point dtype is needed on the device.
    """
    number_of_masks = int(masks.shape[0])
    pixels = int(masks.shape[1]) * int(masks.shape[2])
    count_dtype = np.float32 if pixels <= 2**24 else np.float64
    intersection = np.zeros((number_of_masks, number_of_masks), dtype=count_dtype)

    counted = _boxes_overlap(boxes=mask_boxes[:, None], other_boxes=mask_boxes) & (
        class_id[:, None] == class_id
    )
    box_pixels = (mask_boxes[:, 2] - mask_boxes[:, 0]) * (
        mask_boxes[:, 3] - mask_boxes[:, 1]
    )
    box_rank = np.argsort(np.argsort(box_pixels, kind="stable"), kind="stable")
    counted &= box_rank[:, None] <= box_rank
    box_owners, partners = np.nonzero(counted)

    if len(box_owners) > 0:
        pairs_on_device = torch.as_tensor(
            np.stack([box_owners, partners]), dtype=torch.long, device=masks.device
        )
        # np.nonzero lists the pairs sorted by owner: one run per box.
        starts = np.flatnonzero(np.diff(box_owners, prepend=-1)).tolist()
        counts: List[torch.Tensor] = []
        for start, end in zip(starts, starts[1:] + [len(box_owners)]):
            x_min, y_min, x_max, y_max = mask_boxes[box_owners[start]].tolist()
            crops = masks[:, y_min:y_max, x_min:x_max]
            # The owner's crop is gathered too, not used as a view of the
            # masks: MPS rejects some views of a tensor with more than
            # INT_MAX elements as operands.
            owner_crop = crops.index_select(0, pairs_on_device[0, start : start + 1])
            for gathered in _gather_mask_crops(
                crops=crops, mask_ids=pairs_on_device[1, start:end]
            ):
                counts.append(
                    _count_shared_pixels(gathered=gathered, reference=owner_crop)
                )
        counts_host = torch.cat(counts).to("cpu").numpy()
        intersection[box_owners, partners] = counts_host
        intersection[partners, box_owners] = counts_host
    areas = intersection.diagonal().copy()

    return intersection, areas


def _mask_non_max_merge_groups(
    confidence: np.ndarray,
    class_id: np.ndarray,
    intersection: np.ndarray,
    areas: np.ndarray,
    masks: torch.Tensor,
    mask_boxes: np.ndarray,
    iou_threshold: float,
) -> List[List[int]]:
    """Port of `sv...mask_non_max_merge` (class-aware, IoU metric): per class id
    in ascending order, run the greedy growing-union grouping and translate the
    class-local groups back to global row indices."""
    merge_groups: List[List[int]] = []
    for category_id in np.unique(class_id):
        current_indices = np.where(class_id == category_id)[0]
        local_groups = _group_overlapping_masks_greedy(
            scores=confidence[current_indices],
            global_indices=current_indices,
            intersection=intersection,
            areas=areas,
            masks=masks,
            mask_boxes=mask_boxes,
            iou_threshold=iou_threshold,
        )
        for local_group in local_groups:
            merge_groups.append(current_indices[local_group].tolist())
    return merge_groups


def _group_overlapping_masks_greedy(
    scores: np.ndarray,
    global_indices: np.ndarray,
    intersection: np.ndarray,
    areas: np.ndarray,
    masks: torch.Tensor,
    mask_boxes: np.ndarray,
    iou_threshold: float,
) -> List[List[int]]:
    """Port of `sv..._group_overlapping_masks` returning groups of positions
    into `global_indices` (sv's class-local indices). The first absorption round
    of every group is answered from the precomputed pairwise intersection
    matrix (the candidate is still a single mask); only rounds against a grown
    union candidate query the device — at most one small D2H each."""
    merge_groups: List[List[int]] = []
    order = scores.argsort()
    while len(order) > 0:
        idx = int(order[-1])
        order = order[:-1]
        if len(order) == 0:
            merge_groups.append([idx])
            break
        candidate_group = [idx]
        first_round = True
        while len(order) > 0:
            remaining_global = global_indices[order]
            if first_round:
                seed_global = int(global_indices[idx])
                ious = _mask_ious_like_supervision(
                    intersection_vector=intersection[remaining_global, seed_global],
                    areas=areas[remaining_global],
                    candidate_area=areas[seed_global],
                )
            else:
                ious = _union_candidate_ious(
                    masks=masks,
                    mask_boxes=mask_boxes,
                    areas=areas,
                    member_global_ids=global_indices[candidate_group],
                    remaining_global_ids=remaining_global,
                )
            above_threshold = ious >= iou_threshold
            if not above_threshold.any():
                break
            above_idx = order[above_threshold]
            candidate_group.extend(np.flip(above_idx).tolist())
            order = order[~above_threshold]
            first_round = False
        merge_groups.append(candidate_group)
    return merge_groups


def _mask_ious_like_supervision(
    intersection_vector: np.ndarray,
    areas: np.ndarray,
    candidate_area: np.generic,
) -> np.ndarray:
    """IoU of masks against one merge candidate from their pixel counts, all in
    supervision's counting dtype."""
    # Same arithmetic as sv._mask_iou_batch_split: union in the counting
    # dtype, division into a float64 zeros buffer where union != 0.
    union_area = areas + candidate_area - intersection_vector
    ious = np.divide(
        intersection_vector,
        union_area,
        out=np.zeros_like(intersection_vector, dtype=float),
        where=union_area != 0,
    )
    ious = np.nan_to_num(ious)

    return ious


def _union_candidate_ious(
    masks: torch.Tensor,
    mask_boxes: np.ndarray,
    areas: np.ndarray,
    member_global_ids: np.ndarray,
    remaining_global_ids: np.ndarray,
) -> np.ndarray:
    """IoU of the remaining masks against the union of the current group
    members.

    The union lies inside the union of the members' tight boxes, so it is
    built and counted there, and only against the remaining masks whose box
    overlaps that box; every other intersection is 0. When no box overlaps,
    every IoU is 0 and the device is not queried. Otherwise the integer
    intersection counts and the union's area are shipped as one packed vector
    (single small D2H sync) and converted to supervision's counting dtype.
    """
    member_boxes = mask_boxes[member_global_ids]
    x_min, y_min = member_boxes[:, :2].min(axis=0).tolist()
    x_max, y_max = member_boxes[:, 2:].max(axis=0).tolist()
    overlapping = _boxes_overlap(
        boxes=mask_boxes[remaining_global_ids],
        other_boxes=np.array([x_min, y_min, x_max, y_max]),
    )
    if not overlapping.any():
        ious = np.zeros(len(remaining_global_ids), dtype=float)
        return ious

    device = masks.device
    number_of_members = len(member_global_ids)
    mask_ids = torch.as_tensor(
        np.concatenate([member_global_ids, remaining_global_ids[overlapping]]),
        dtype=torch.long,
        device=device,
    )
    crops = masks[:, y_min:y_max, x_min:x_max]
    candidate = torch.zeros(
        (1, y_max - y_min, x_max - x_min), dtype=torch.bool, device=device
    )
    for gathered in _gather_mask_crops(
        crops=crops, mask_ids=mask_ids[:number_of_members]
    ):
        candidate |= gathered.any(dim=0)
    counts = [
        _count_shared_pixels(gathered=gathered, reference=candidate)
        for gathered in _gather_mask_crops(
            crops=crops, mask_ids=mask_ids[number_of_members:]
        )
    ]
    # The candidate shares all of its pixels with itself: its area.
    counts.append(_count_shared_pixels(gathered=candidate, reference=candidate))
    counts_host = torch.cat(counts).to("cpu").numpy().astype(areas.dtype)

    intersection_vector = np.zeros(len(remaining_global_ids), dtype=areas.dtype)
    intersection_vector[overlapping] = counts_host[:-1]
    ious = _mask_ious_like_supervision(
        intersection_vector=intersection_vector,
        areas=areas[remaining_global_ids],
        candidate_area=counts_host[-1],
    )

    return ious


def _merge_detection_groups_bookkeeping(
    merge_groups: List[List[int]],
    xyxy: np.ndarray,
    confidence: np.ndarray,
    class_id: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Port of the AABB branch of `sv._merge_detection_group` (+ the trivial
    concatenation of `sv.Detections.merge`), on host numpy with the exact
    dtypes sv uses (float64 member boxes and areas) so merged boxes and
    confidences are bit-identical."""
    number_of_groups = len(merge_groups)
    xyxy_out = np.empty((number_of_groups, 4), dtype=np.float64)
    confidence_out = np.empty((number_of_groups,), dtype=np.float64)
    class_id_out = np.empty((number_of_groups,), dtype=np.int64)
    for position, group in enumerate(merge_groups):
        if len(group) == 1:
            index = group[0]
            xyxy_out[position] = xyxy[index]
            confidence_out[position] = confidence[index]
            class_id_out[position] = class_id[index]
            continue
        group_confidences = confidence[group]
        winner_index = int(np.argmax(group_confidences))
        all_xyxy = xyxy[group]
        box_areas = (all_xyxy[:, 2] - all_xyxy[:, 0]) * (
            all_xyxy[:, 3] - all_xyxy[:, 1]
        )
        total_area = float(box_areas.sum())
        if total_area > 0:
            merged_confidence = np.float32(
                float(np.dot(box_areas, group_confidences) / total_area)
            )
        else:
            merged_confidence = group_confidences[winner_index]
        xyxy_out[position] = np.array(
            [
                all_xyxy[:, 0].min(),
                all_xyxy[:, 1].min(),
                all_xyxy[:, 2].max(),
                all_xyxy[:, 3].max(),
            ],
            dtype=np.float32,
        )
        confidence_out[position] = merged_confidence
        class_id_out[position] = class_id[group[winner_index]]
    return xyxy_out, confidence_out, class_id_out


def _union_masks_on_device(
    masks: torch.Tensor, merge_groups: List[List[int]]
) -> torch.Tensor:
    """Merged output masks built from the ORIGINAL full-resolution device masks:
    singleton groups are gathered with one index_select, multi-member groups are
    unioned with one batched index_add_ (member count per pixel > 0 == logical
    OR — exact bool result, matching sv's np.logical_or.reduce). Fixed kernel
    count regardless of the number of groups."""
    device = masks.device
    number_of_groups = len(merge_groups)
    height, width = int(masks.shape[1]), int(masks.shape[2])
    mask_out = torch.empty(
        (number_of_groups, height, width), dtype=torch.bool, device=device
    )
    single_positions = [
        position for position, group in enumerate(merge_groups) if len(group) == 1
    ]
    multi_positions = [
        position for position, group in enumerate(merge_groups) if len(group) > 1
    ]
    if single_positions:
        single_ids = torch.as_tensor(
            [merge_groups[position][0] for position in single_positions],
            dtype=torch.long,
            device=device,
        )
        positions = torch.as_tensor(single_positions, dtype=torch.long, device=device)
        mask_out[positions] = masks.index_select(0, single_ids)
    if multi_positions:
        member_ids: List[int] = []
        member_slots: List[int] = []
        for slot, position in enumerate(multi_positions):
            for member in merge_groups[position]:
                member_ids.append(member)
                member_slots.append(slot)
        largest_group = max(len(merge_groups[position]) for position in multi_positions)
        # uint8 accumulation wraps at 256 members per group; escape to int32
        # for (degenerate) larger groups.
        accumulator_dtype = torch.uint8 if largest_group < 256 else torch.int32
        accumulator = torch.zeros(
            (len(multi_positions), height, width),
            dtype=accumulator_dtype,
            device=device,
        )
        member_ids_t = torch.as_tensor(member_ids, dtype=torch.long, device=device)
        member_slots_t = torch.as_tensor(member_slots, dtype=torch.long, device=device)
        accumulator.index_add_(
            0, member_slots_t, masks.index_select(0, member_ids_t).to(accumulator_dtype)
        )
        positions = torch.as_tensor(multi_positions, dtype=torch.long, device=device)
        mask_out[positions] = accumulator != 0
    return mask_out


def choose_overlap_filter_strategy(
    overlap_filtering_strategy: Literal["none", "nms", "nmm"],
) -> sv.OverlapFilter:
    if overlap_filtering_strategy == "none":
        return sv.OverlapFilter.NONE
    if overlap_filtering_strategy == "nms":
        return sv.OverlapFilter.NON_MAX_SUPPRESSION
    elif overlap_filtering_strategy == "nmm":
        return sv.OverlapFilter.NON_MAX_MERGE
    raise ValueError(
        f"Invalid overlap filtering strategy: {overlap_filtering_strategy}"
    )


def stitch_oriented_detections(
    reference_image: WorkflowImageData,
    predictions: Batch[Detections],
    overlap_filter: OverlapFilter,
    iou_threshold: Optional[float],
) -> Detections:
    """Stitch oriented detections of crops into one prediction of the reference image.

    Every box is moved by the offset of its crop; corners, heading and class are
    kept, also for a quadrilateral left by a perspective warp. The header of the
    result describes the reference image (size, parents, source mapping), and
    its class table is the union of the tables of the crops. Rows that state no
    ``prediction_type`` or ``inference_id`` get them filled in, so predictions
    with and without these columns can be stitched together.

    Crops can differ in the tracker id and the optional values of their rows
    (``align_native_obb_optional_values``). A value that a row may lack stays
    with the rows that have it. ``tracker_id``, ``velocity``,
    ``smoothed_velocity`` and ``nearest_target_distance`` are stated for every
    row or for none: each is left out of the result when a crop with rows
    lacks it. So tracked and untracked crops give an untracked result.

    Args:
        reference_image: Image that was cut into the crops.
        predictions: Native oriented detections, one prediction per crop, on the tensor
            carrier. Corners live host-side, so the rows are stitched on a host copy.
        overlap_filter: ``NONE`` keeps every row; ``NON_MAX_SUPPRESSION`` drops
            a row that overlaps a more confident row of the same class.
        iou_threshold: Overlap of the rotated boxes above which a row is dropped.

    Returns:
        One oriented prediction; zero rows with the header kept when no crop
        holds a detection.

    Raises:
        RuntimeInputError: For ``NON_MAX_MERGE``, when the crops disagree on
            whether a class has a front, or when a crop holds detections that
            are not oriented (an empty prediction without a header is skipped).
        RuntimeError: If a non-empty prediction states no crop offset.
        ValueError: If a non-empty prediction was scaled.
    """
    if overlap_filter is OverlapFilter.NON_MAX_MERGE:
        raise RuntimeInputError(
            public_message="Detections Stitch does not support the 'nmm' overlap "
            "filtering strategy for oriented detections. Use 'nms' or 'none'.",
            context="workflow_execution | step_execution",
        )
    reference_height, reference_width = read_image_shape(reference_image)
    re_aligned_predictions = []
    class_heading = {}
    for detections in predictions:
        if not is_native_obb(detections):
            # A block that does not know oriented detections can answer an
            # empty crop with a bare empty prediction: it holds nothing.
            if len(detections) == 0:
                continue
            raise RuntimeInputError(
                public_message="Detections Stitch received oriented detections "
                "together with detections of another kind.",
                context="workflow_execution | step_execution",
            )
        # A normalised copy: the header owns the frame, and every row states
        # its prediction type and inference id.
        detections_copy = native_obb_to_sv(detections)
        if len(detections_copy) > 0:
            offset = _retrieve_oriented_crop_offset(detections=detections_copy)
            detections_copy = replace_native_corners(
                detections_copy,
                translate_obb(native_corners(detections_copy), offset[0], offset[1]),
            )
        detections_copy.metadata[IMAGE_DIMENSIONS_KEY] = [
            reference_height,
            reference_width,
        ]
        detections_copy = attach_parents_coordinates_to_sv_detections(
            detections=detections_copy,
            image=reference_image,
        )
        for name, heading in detections_copy.metadata["class_heading"].items():
            if class_heading.setdefault(name, heading) != heading:
                raise RuntimeInputError(
                    public_message=f"Detections Stitch received oriented detections "
                    f"that disagree on whether class '{name}' has a front.",
                    context="workflow_execution | step_execution",
                )
        re_aligned_predictions.append(detections_copy)
    # One header for every crop: the reference frame and the combined class table.
    header = {**re_aligned_predictions[0].metadata, "class_heading": class_heading}
    re_aligned_predictions = [
        native_obb_in_frame(detections, header) for detections in re_aligned_predictions
    ]
    if any(
        SOURCE_DETECTION_ID_KEY in detections.data
        for detections in re_aligned_predictions
    ):
        # The header comes from crop 0 only. Give every crop the column, so
        # that `sv.Detections.merge` can join crops that lack it.
        for detections in re_aligned_predictions:
            if SOURCE_DETECTION_ID_KEY not in detections.data:
                detections.data[SOURCE_DETECTION_ID_KEY] = np.full(
                    len(detections), None, dtype=object
                )
    merged = re_aligned_predictions[0]
    if any(len(detections) > 0 for detections in re_aligned_predictions):
        # Oriented detections read from Workflow JSON can differ in the tracker
        # id and the optional values of their rows. Tracker ids are kept only
        # when every crop with rows has them.
        merged = sv.Detections.merge(
            detections_list=align_native_obb_optional_values(re_aligned_predictions)
        )
        merged.metadata = header
    if overlap_filter is OverlapFilter.NON_MAX_SUPPRESSION and len(merged) > 0:
        merged = merged[
            oriented_non_max_suppression(
                corners=native_corners(merged),
                confidence=merged.confidence,
                class_id=merged.class_id,
                iou_threshold=iou_threshold,
            )
        ]
    return native_obb_to_tensor(merged)


def _retrieve_oriented_crop_offset(detections: sv.Detections) -> np.ndarray:
    """Read the ``(x, y)`` position of the crop from the header of its prediction."""
    scale = detections.metadata.get(SCALING_RELATIVE_TO_PARENT_KEY, 1.0)
    if abs(scale - 1.0) > 1e-4:
        raise ValueError(
            f"Scaled bounding boxes were passed to Detections Stitch block "
            f"which is not supported. Block is supposed to merge predictions "
            f"from multiple crops of the same image into single prediction, but "
            f"scaling cannot be used in the meantime. This error probably indicate "
            f"wrong step output plugged as input of this step."
        )
    if detections.metadata.get(PARENT_COORDINATES_KEY) is None:
        raise RuntimeError(
            f"Offset for crops is expected to be saved under {PARENT_COORDINATES_KEY} "
            f"of oriented detections, but could not be found. Probably block "
            f"producing the detections lack this part of implementation or has a bug."
        )
    return np.asarray(detections.metadata[PARENT_COORDINATES_KEY][:2], dtype=float)


def oriented_non_max_suppression(
    corners: np.ndarray,
    confidence: np.ndarray,
    class_id: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Run greedy, class-aware non-max suppression on rotated boxes.

    Rows are visited from the highest confidence down (ties: the earlier row
    first). A kept row drops every later row of the same class whose
    ``oriented_iou`` with it is above ``iou_threshold``; a dropped row drops
    nothing. This is the rule of ``sv.Detections.with_nms`` with the exact
    overlap of the rotated boxes.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.
        confidence: Confidence per box.
        class_id: Class id per box.
        iou_threshold: Overlap above which the less confident box is dropped.

    Returns:
        Boolean array ``(N,)`` in input order: True for the rows to keep.
    """
    overlaps = oriented_iou(corners, corners)
    class_id = np.asarray(class_id)
    order = np.argsort(-np.asarray(confidence, dtype=float), kind="stable")
    keep = np.ones(len(order), dtype=bool)
    for position, index in enumerate(order):
        if not keep[index]:
            continue
        later = order[position + 1 :]
        overlapping = overlaps[index, later] > iou_threshold
        keep[later[overlapping & (class_id[later] == class_id[index])]] = False
    return keep
