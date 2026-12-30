"""Explicit universal CUDA preprocessing for RF-DETR TensorRT adapters.

The uint8 path uses the PIL-exact RF-DETR Triton kernels. NumPy and CPU tensor
inputs are staged through a two-slot pinned HWC ring; CUDA tensors are
consumed directly. Floating-point tensors retain RF-DETR's tensor-input
semantics and use torchvision's antialiased CUDA resize.

Images in one batch may have different source dimensions. Each image is
resized on its own, so the runtime keeps one set of staging buffers per source
shape and reuses it across calls. The number of shapes and their total pixel
count are bounded, so the buffers never grow past the single-shape budget.

This runtime remains strict when called directly. The RF-DETR implementation
selector checks its declared compatibility before execution and may choose the
base preprocessor for unsupported contracts.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchvision.transforms.functional as TF
from inference_models import PreProcessingOverrides
from inference_models.configuration import (
    INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION,
    INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS,
    INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES,
)
from inference_models.entities import ColorFormat, ImageDimensions
from inference_models.errors import ModelRuntimeError
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    ImagePreProcessing,
    NetworkInputDefinition,
    PreProcessingMetadata,
    ResizeMode,
    StaticCropOffset,
)
from inference_models.models.optimization.contracts import CompatibilityResult
from inference_models.models.optimization.errors import RecoverableStageExecutionError
from inference_models.models.optimization.triton_jit import classify_triton_jit_failure
from inference_models.models.rfdetr.triton_preprocess import (
    TRITON_AVAILABLE,
    ResampleTables,
    build_resample_tables,
    resolve_two_pass_launch_config,
    triton_preprocess_rfdetr_stretch_two_pass_preallocated,
)

ImageInput = Union[np.ndarray, torch.Tensor]
SourceShape = Tuple[int, int]
_Uint8StateKey = Tuple[int, int, int, int]
_STAGING_RING_SIZE = 2


def _source_shape_exceeds_triton_budget(height: int, width: int) -> bool:
    return (
        height > INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION
        or width > INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION
        or height * width > INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS
    )


def _distinct_shapes(shapes: Sequence[SourceShape]) -> Tuple[SourceShape, ...]:
    """Return the distinct shapes in first-seen order."""
    distinct = tuple(dict.fromkeys(shapes))

    return distinct


def _max_source_shapes() -> int:
    """Return the distinct-shape limit; a batch always may hold one shape."""
    limit = max(1, INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES)

    return limit


def _mixed_shape_budget_violation(shapes: Sequence[SourceShape]) -> Optional[str]:
    """Describe why the uint8 staging buffers cannot hold a mixed-size batch.

    One set of buffers is kept per distinct source shape, so a batch is bounded
    by how many distinct shapes it has and by their combined pixel count. A batch
    of one shape is only subject to the per-image budget.

    Args:
        shapes: Source ``(height, width)`` of every uint8 image in the batch.

    Returns:
        The exceeded limit, or ``None`` when the batch fits.
    """
    distinct = _distinct_shapes(shapes)
    if len(distinct) > _max_source_shapes():
        return (
            f"heterogeneous source dimensions: {len(distinct)} distinct uint8 "
            f"shapes {list(distinct)} exceed the limit of {_max_source_shapes()} "
            "per batch"
        )
    total_pixels = sum(height * width for height, width in distinct)
    if (
        len(distinct) > 1
        and total_pixels > INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS
    ):
        return (
            f"heterogeneous source dimensions: distinct uint8 shapes "
            f"{list(distinct)} hold {total_pixels} pixels together; maximum "
            "combined pixel count is "
            f"{INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS}"
        )

    return None


@dataclass(frozen=True)
class UniversalFastPreprocessResult:
    tensor: torch.Tensor
    metadata: List[PreProcessingMetadata]
    ready_event: torch.cuda.Event
    input_kind: str


@dataclass(frozen=True)
class _CanonicalBatch:
    items: Tuple[ImageInput, ...]
    kind: Literal["uint8", "float"]
    # Source (height, width) of every item, in batch order.
    shapes: Tuple[SourceShape, ...]


class _Uint8State:
    """Reusable double-buffered staging and scratch state for one shape pair."""

    __slots__ = (
        "src_h",
        "src_w",
        "target_h",
        "target_w",
        "pinned_host_ring",
        "src_gpu_ring",
        "slot_events",
        "tmp",
        "tables",
        "launch_config",
        "reuse_event",
    )

    def __init__(
        self,
        src_h: int,
        src_w: int,
        target_h: int,
        target_w: int,
        pinned_host_ring: Tuple[torch.Tensor, ...],
        src_gpu_ring: Tuple[torch.Tensor, ...],
        tmp: torch.Tensor,
        tables: ResampleTables,
        launch_config: Tuple[int, int, int, int],
    ) -> None:
        self.src_h = src_h
        self.src_w = src_w
        self.target_h = target_h
        self.target_w = target_w
        self.pinned_host_ring = pinned_host_ring
        self.src_gpu_ring = src_gpu_ring
        self.slot_events: List[Optional[torch.cuda.Event]] = [
            None for _ in range(_STAGING_RING_SIZE)
        ]
        self.tmp = tmp
        self.tables = tables
        self.launch_config = launch_config
        self.reuse_event: Optional[torch.cuda.Event] = None

    @classmethod
    def build(
        cls,
        src_h: int,
        src_w: int,
        target_h: int,
        target_w: int,
        device: torch.device,
    ) -> "_Uint8State":
        return cls(
            src_h=src_h,
            src_w=src_w,
            target_h=target_h,
            target_w=target_w,
            pinned_host_ring=tuple(
                torch.empty((src_h, src_w, 3), dtype=torch.uint8, pin_memory=True)
                for _ in range(_STAGING_RING_SIZE)
            ),
            src_gpu_ring=tuple(
                torch.empty((src_h, src_w, 3), dtype=torch.uint8, device=device)
                for _ in range(_STAGING_RING_SIZE)
            ),
            tmp=torch.empty((3, src_h, target_w), dtype=torch.uint8, device=device),
            tables=build_resample_tables(
                src_h=src_h,
                src_w=src_w,
                target_h=target_h,
                target_w=target_w,
                device=device,
            ),
            launch_config=resolve_two_pass_launch_config(),
        )

    @property
    def key(self) -> _Uint8StateKey:
        return (self.src_h, self.src_w, self.target_h, self.target_w)

    @property
    def source_pixels(self) -> int:
        return self.src_h * self.src_w


class UniversalFastPreprocessRuntime:
    """Run one explicit CUDA preprocessing plan for supported RF-DETR inputs.

    The runtime serializes access to its reusable staging/scratch buffers,
    which it keeps per source shape in a small least-recently-used cache.
    ``exact_uint8_normalization=True`` uses a cached table of CPU torchvision
    normalized byte values; the default retains the existing fused arithmetic.
    Output tensors are allocated per call from PyTorch's CUDA allocator, so
    concurrent callers never alias outputs. CUDA inputs are read on the
    supplied preprocessing stream and have their allocator lifetime recorded.

    Args:
        device: CUDA target device.
        exact_uint8_normalization: Use CPU torchvision normalized-byte lookup
            values for the segmentation opt-in path. False preserves existing
            callers' fused normalization arithmetic.
    """

    def __init__(
        self, device: torch.device, *, exact_uint8_normalization: bool = False
    ) -> None:
        if device.type != "cuda":
            raise ModelRuntimeError(
                message="triton-universal-v1 requires a CUDA target device.",
                help_url=(
                    "https://inference-models.roboflow.com/errors/models-runtime/"
                    "#modelruntimeerror"
                ),
            )
        self._device = device
        self._exact_uint8_normalization = exact_uint8_normalization
        self._normalization_luts = {}
        self._uint8_states: "OrderedDict[_Uint8StateKey, _Uint8State]" = OrderedDict()
        self._state_lock = threading.Lock()
        self._uint8_jit_failure_reason: Optional[str] = None
        self._uint8_jit_failure_lock = threading.Lock()

    def preprocess(
        self,
        images,
        input_color_format: Optional[ColorFormat],
        image_pre_processing: ImagePreProcessing,
        network_input: NetworkInputDefinition,
        pre_processing_overrides: Optional[PreProcessingOverrides],
        stream: torch.cuda.Stream,
    ) -> UniversalFastPreprocessResult:
        """Validate and preprocess a standalone request.

        Args:
            images: Source image or batch.
            input_color_format (ColorFormat, optional): Source channel order.
            image_pre_processing (ImagePreProcessing): Model transformations.
            network_input (NetworkInputDefinition): Model input contract.
            pre_processing_overrides (PreProcessingOverrides, optional): Request overrides.
            stream (torch.cuda.Stream): Stream for GPU preprocessing.

        Returns:
            UniversalFastPreprocessResult: Tensor, metadata and readiness event.

        Raises:
            ModelRuntimeError: If model or request compatibility fails.
            RecoverableStageExecutionError: If a recognized Triton failure occurs.
        """
        model_compatibility = self.check_model_compatibility(
            image_pre_processing=image_pre_processing,
            network_input=network_input,
        )
        self._raise_for_incompatibility(model_compatibility)
        request_compatibility = self.check_request_compatibility(
            images=images,
            pre_processing_overrides=pre_processing_overrides,
        )
        self._raise_for_incompatibility(request_compatibility)
        result = self._preprocess_validated(
            images=images,
            input_color_format=input_color_format,
            network_input=network_input,
            stream=stream,
        )

        return result

    def _preprocess_validated(
        self,
        *,
        images,
        input_color_format: Optional[ColorFormat],
        network_input: NetworkInputDefinition,
        stream: torch.cuda.Stream,
    ) -> UniversalFastPreprocessResult:
        """Execute after the execution-plan selector validates model and request.

        Standalone callers must use ``preprocess`` to retain validation. The
        model-owned stage uses this entry point to avoid repeating those checks.
        """
        batch = _canonicalize_batch(images)
        caller_mode = (
            ColorMode(input_color_format)
            if input_color_format is not None
            else ColorMode.BGR
        )
        swap_rb = caller_mode != network_input.color_mode

        means, stds = network_input.normalization
        means_t = tuple(float(value) for value in means)
        stds_t = tuple(float(value) for value in stds)
        target_h = network_input.training_input_size.height
        target_w = network_input.training_input_size.width

        if batch.kind == "uint8":
            return self._preprocess_uint8(
                batch=batch,
                target_h=target_h,
                target_w=target_w,
                means=means_t,
                stds=stds_t,
                swap_rb=swap_rb,
                stream=stream,
            )
        return self._preprocess_float(
            batch=batch,
            target_h=target_h,
            target_w=target_w,
            means=means_t,
            stds=stds_t,
            swap_rb=swap_rb,
            stream=stream,
        )

    def _preprocess_uint8(
        self,
        batch: _CanonicalBatch,
        target_h: int,
        target_w: int,
        means: Tuple[float, float, float],
        stds: Tuple[float, float, float],
        swap_rb: bool,
        stream: torch.cuda.Stream,
    ) -> UniversalFastPreprocessResult:
        if not TRITON_AVAILABLE:
            raise ModelRuntimeError(
                message=(
                    "triton-universal-v1 requires the existing Triton runtime "
                    "dependency, but Triton is not installed."
                ),
                help_url=(
                    "https://inference-models.roboflow.com/errors/"
                    "runtime-environment/#missingdependencyerror"
                ),
            )

        with self._state_lock:
            states = self._acquire_uint8_states(
                source_shapes=_distinct_shapes(batch.shapes),
                target_h=target_h,
                target_w=target_w,
                stream=stream,
            )
            staged_items = {key: 0 for key in states}

            normalization_options = {}
            if self._exact_uint8_normalization:
                key = (means, stds)
                lut = self._normalization_luts.get(key)
                if lut is None:
                    # CPU normalization mirrors the PIL reference; only this
                    # small immutable table is copied, never the source image.
                    with torch.cuda.stream(stream):
                        lut = _exact_uint8_normalization_lut(means=means, stds=stds).to(
                            self._device
                        )
                    self._normalization_luts[key] = lut
                normalization_options["normalization_lut"] = lut

            # Memory freed on the caller's stream may still be in use there.
            with torch.cuda.stream(stream):
                output = torch.empty(
                    (len(batch.items), 3, target_h, target_w),
                    dtype=torch.float32,
                    device=self._device,
                )
            try:
                for index, (item, shape) in enumerate(zip(batch.items, batch.shapes)):
                    state = states[shape]
                    staging_slot = staged_items[shape] % _STAGING_RING_SIZE
                    staged_items[shape] += 1
                    source = self._prepare_uint8_source(
                        item=item,
                        state=state,
                        stream=stream,
                        staging_slot=staging_slot,
                    )
                    with torch.cuda.stream(stream):
                        triton_preprocess_rfdetr_stretch_two_pass_preallocated(
                            src=source,
                            out=output[index : index + 1],
                            tmp=state.tmp,
                            tables=state.tables,
                            target_h=target_h,
                            target_w=target_w,
                            means=means,
                            stds=stds,
                            swap_rb=swap_rb,
                            launch_config=state.launch_config,
                            **normalization_options,
                        )
                        if not (isinstance(item, torch.Tensor) and item.is_cuda):
                            slot_event = torch.cuda.Event()
                            slot_event.record(stream)
                            state.slot_events[staging_slot] = slot_event
            except Exception as error:
                diagnostic = classify_triton_jit_failure(error)
                if diagnostic is None:
                    raise
                reason = (
                    f"{type(error).__name__}: {error}. "
                    f"Category: {diagnostic.category}. "
                    f"Suggested action: {diagnostic.guidance}"
                )
                with self._uint8_jit_failure_lock:
                    if self._uint8_jit_failure_reason is None:
                        self._uint8_jit_failure_reason = reason
                raise RecoverableStageExecutionError(
                    message=(
                        "triton-universal-v1 failed to compile or launch its "
                        f"preprocessing kernel: {reason}"
                    ),
                ) from error

            with torch.cuda.stream(stream):
                ready_event = torch.cuda.Event()
                ready_event.record(stream)
                output.record_stream(stream)
            for state in states.values():
                state.reuse_event = ready_event

        return UniversalFastPreprocessResult(
            tensor=output,
            metadata=_build_metadata_batch(
                source_shapes=batch.shapes,
                target_h=target_h,
                target_w=target_w,
            ),
            ready_event=ready_event,
            input_kind="uint8-triton",
        )

    def _acquire_uint8_states(
        self,
        *,
        source_shapes: Tuple[SourceShape, ...],
        target_h: int,
        target_w: int,
        stream: torch.cuda.Stream,
    ) -> Dict[SourceShape, _Uint8State]:
        """Return the staging state of every source shape, ready for reuse.

        Must be called with ``_state_lock`` held. States left over from earlier
        calls are evicted, least recently used first, until the cache again fits
        the shape-count and combined-pixel budgets. Every state is synchronized
        with the call that last used it before it is reused or dropped, because
        that call may still be reading its buffers on another stream.
        """
        keys = {
            shape: (shape[0], shape[1], target_h, target_w) for shape in source_shapes
        }
        missing = [
            shape for shape, key in keys.items() if key not in self._uint8_states
        ]
        missing_pixels = sum(height * width for height, width in missing)
        unused_keys = [key for key in self._uint8_states if key not in keys.values()]
        for key in unused_keys:
            cached_pixels = sum(
                state.source_pixels for state in self._uint8_states.values()
            )
            if (
                len(self._uint8_states) + len(missing) <= _max_source_shapes()
                and cached_pixels + missing_pixels
                <= INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS
            ):
                break
            evicted = self._uint8_states.pop(key)
            if evicted.reuse_event is not None:
                evicted.reuse_event.synchronize()

        states = {}
        for shape, key in keys.items():
            state = self._uint8_states.get(key)
            if state is None:
                with torch.cuda.stream(stream):
                    state = _Uint8State.build(
                        src_h=shape[0],
                        src_w=shape[1],
                        target_h=target_h,
                        target_w=target_w,
                        device=self._device,
                    )
                self._uint8_states[key] = state
            elif state.reuse_event is not None:
                state.reuse_event.synchronize()
            self._uint8_states.move_to_end(key)
            states[shape] = state

        return states

    def _prepare_uint8_source(
        self,
        item: ImageInput,
        state: _Uint8State,
        stream: torch.cuda.Stream,
        staging_slot: int,
    ) -> torch.Tensor:
        if isinstance(item, torch.Tensor) and item.is_cuda:
            item.record_stream(stream)
            return item

        slot_event = state.slot_events[staging_slot]
        if slot_event is not None:
            slot_event.synchronize()
        pinned_host = state.pinned_host_ring[staging_slot]
        src_gpu = state.src_gpu_ring[staging_slot]

        if isinstance(item, np.ndarray):
            np.copyto(pinned_host.numpy(), item, casting="no")
        else:
            pinned_host.copy_(item)

        with torch.cuda.stream(stream):
            src_gpu.copy_(pinned_host, non_blocking=True)
        # The per-slot event is recorded after the corresponding Triton launch.
        # A two-slot ring lets the host fill the next frame while the GPU copies
        # and processes the current frame, without overwriting live storage.
        return src_gpu

    def _preprocess_float(
        self,
        batch: _CanonicalBatch,
        target_h: int,
        target_w: int,
        means: Tuple[float, float, float],
        stds: Tuple[float, float, float],
        swap_rb: bool,
        stream: torch.cuda.Stream,
    ) -> UniversalFastPreprocessResult:
        with torch.cuda.stream(stream):
            cuda_items = []
            for item in batch.items:
                assert isinstance(item, torch.Tensor)
                tensor = item.to(
                    device=self._device,
                    dtype=torch.float32,
                    non_blocking=item.device.type == "cpu" and item.is_pinned(),
                )
                if item.is_cuda:
                    item.record_stream(stream)
                cuda_items.append(tensor)
            if len(set(batch.shapes)) == 1:
                tensor_batch = torch.stack(cuda_items, dim=0)
                if swap_rb:
                    tensor_batch = tensor_batch[:, [2, 1, 0], :, :]
                resized = TF.resize(
                    tensor_batch,
                    (target_h, target_w),
                    antialias=True,
                )
            else:
                # Images of different sizes cannot be stacked before the resize,
                # so each one is resized on its own and stacked afterwards.
                resized = torch.cat(
                    [
                        TF.resize(
                            (tensor[[2, 1, 0], :, :] if swap_rb else tensor).unsqueeze(
                                0
                            ),
                            (target_h, target_w),
                            antialias=True,
                        )
                        for tensor in cuda_items
                    ],
                    dim=0,
                )
            output = TF.normalize(
                resized,
                mean=list(means),
                std=list(stds),
            ).contiguous()
            ready_event = torch.cuda.Event()
            ready_event.record(stream)
            output.record_stream(stream)

        return UniversalFastPreprocessResult(
            tensor=output,
            metadata=_build_metadata_batch(
                source_shapes=batch.shapes,
                target_h=target_h,
                target_w=target_w,
            ),
            ready_event=ready_event,
            input_kind="float-torch-cuda",
        )

    @staticmethod
    def check_model_compatibility(
        *,
        image_pre_processing: ImagePreProcessing,
        network_input: NetworkInputDefinition,
    ) -> CompatibilityResult:
        """Check static model configuration supported by the Triton runtime.

        Args:
            image_pre_processing: Model-package image transformations.
            network_input: Model-package network input definition.

        Returns:
            Compatibility result with every unsupported configuration element.
        """
        unsupported = []
        if network_input.resize_mode is not ResizeMode.STRETCH_TO:
            unsupported.append(f"resize_mode={network_input.resize_mode!r}")
        # STRETCH_TO uses one resize to the network size in the reference path,
        # regardless of the dataset-version dimensions.
        if network_input.input_channels != 3:
            unsupported.append(f"input_channels={network_input.input_channels}")
        if network_input.scaling_factor not in (None, 255):
            unsupported.append(f"scaling_factor={network_input.scaling_factor}")
        if network_input.normalization is None:
            unsupported.append("missing normalization")
        elif any(len(values) != 3 for values in network_input.normalization):
            unsupported.append("normalization must contain three channels")
        if (
            image_pre_processing.static_crop is not None
            and image_pre_processing.static_crop.enabled
        ):
            unsupported.append("static crop")
        if (
            image_pre_processing.contrast is not None
            and image_pre_processing.contrast.enabled
        ):
            unsupported.append("contrast")
        if (
            image_pre_processing.grayscale is not None
            and image_pre_processing.grayscale.enabled
        ):
            unsupported.append("grayscale")
        # EXIF orientation is handled when decoding, before these arrays/tensors
        # reach either the reference or Triton pixel preprocessor.
        if unsupported:
            result = CompatibilityResult.incompatible(*unsupported)
        else:
            result = CompatibilityResult.compatible()

        return result

    @staticmethod
    def check_request_compatibility(
        *,
        images,
        pre_processing_overrides: Optional[PreProcessingOverrides],
    ) -> CompatibilityResult:
        """Check request-specific constraints without performing GPU work.

        Args:
            images: Single image or batch supplied to preprocessing.
            pre_processing_overrides: Optional request transformation overrides.

        Returns:
            Compatibility result with every unsupported request characteristic.
        """
        # Model compatibility already requires these transforms to be inactive;
        # request flags that only disable them cannot change the pixel operations.
        del pre_processing_overrides
        unsupported = []

        raw_items = _raw_batch_items(images)
        if not raw_items:
            unsupported.append("empty image batch")
        kinds = []
        shapes = []
        for item in raw_items:
            item_contract = _inspect_item_contract(item)
            if isinstance(item_contract, str):
                unsupported.append(item_contract)
                continue
            kind, shape = item_contract
            kinds.append(kind)
            shapes.append(shape)
        if len(set(kinds)) > 1:
            unsupported.append("mixed uint8 and floating tensor semantics")
        uint8_shapes = [shape for kind, shape in zip(kinds, shapes) if kind == "uint8"]
        oversized_shapes = [
            shape
            for shape in uint8_shapes
            if _source_shape_exceeds_triton_budget(*shape)
        ]
        if oversized_shapes:
            unsupported.append(
                "uint8 source dimensions exceed the Triton preprocessing budget: "
                f"{oversized_shapes}; maximum dimension is "
                f"{INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION} "
                "and maximum pixel count is "
                f"{INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS}"
            )
        # Images are resized one by one, so mixed source dimensions are supported
        # as long as the per-shape uint8 staging buffers stay within their budget.
        mixed_shape_violation = _mixed_shape_budget_violation(uint8_shapes)
        if mixed_shape_violation is not None:
            unsupported.append(mixed_shape_violation)
        if not TRITON_AVAILABLE:
            unsupported.append("Triton is not installed")
        if unsupported:
            result = CompatibilityResult.incompatible(*unsupported)
        else:
            result = CompatibilityResult.compatible()

        return result

    def check_runtime_compatibility(self, *, images) -> CompatibilityResult:
        """Check whether a previous uint8 JIT failure affects this request.

        Args:
            images: Single image or batch supplied to preprocessing.

        Returns:
            Floating requests remain compatible because they use torchvision.
            Uint8 requests become incompatible after a recoverable JIT failure.
        """
        if not _request_uses_uint8_path(images):
            return CompatibilityResult.compatible()

        with self._uint8_jit_failure_lock:
            reason = self._uint8_jit_failure_reason

        if reason is None:
            result = CompatibilityResult.compatible()
        else:
            result = CompatibilityResult.incompatible(
                f"Triton JIT failed during an earlier request: {reason}"
            )

        return result

    @staticmethod
    def _raise_for_incompatibility(compatibility: CompatibilityResult) -> None:
        if compatibility.supported:
            return

        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 cannot preserve this preprocessing contract: "
                f"{compatibility.reason}. Select 'base' for this configuration."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/models-runtime/"
                "#modelruntimeerror"
            ),
        )


def _exact_uint8_normalization_lut(*, means, stds):
    # Use the reference operations in their original order and dtype, not an
    # algebraic rearrangement. All 256 byte values are represented per channel.
    values = np.broadcast_to(
        np.arange(256, dtype=np.uint8)[None, :, None], (1, 256, 3)
    ).copy()
    tensor = TF.to_tensor(values)
    lut = (
        TF.normalize(tensor, mean=list(means), std=list(stds))
        .reshape(3, 256)
        .contiguous()
    )

    return lut


def _request_uses_uint8_path(images) -> bool:
    # Request compatibility has already established homogeneous input semantics,
    # so inspecting the first item is sufficient and avoids another O(batch) walk.
    if isinstance(images, list):
        if not images:
            return False
        item = images[0]
    elif isinstance(images, (np.ndarray, torch.Tensor)) and images.ndim == 4:
        if images.shape[0] == 0:
            return False
        item = images[0]
    else:
        item = images

    item_contract = _inspect_item_contract(item)

    return not isinstance(item_contract, str) and item_contract[0] == "uint8"


def _canonicalize_batch(images) -> _CanonicalBatch:
    raw_items = _raw_batch_items(images)

    if not raw_items:
        raise ModelRuntimeError(
            message="triton-universal-v1 received an empty image batch.",
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )

    items = []
    kinds = []
    shapes = []
    for item in raw_items:
        if isinstance(item, np.ndarray):
            canonical, kind = _canonicalize_numpy(item)
        elif isinstance(item, torch.Tensor):
            canonical, kind = _canonicalize_tensor(item)
        else:
            raise ModelRuntimeError(
                message=(
                    "triton-universal-v1 accepts numpy.ndarray and torch.Tensor "
                    f"inputs, received {type(item).__name__}."
                ),
                help_url=(
                    "https://inference-models.roboflow.com/errors/input-validation/"
                    "#modelinputerror"
                ),
            )
        items.append(canonical)
        kinds.append(kind)
        if kind == "uint8":
            shapes.append((int(canonical.shape[0]), int(canonical.shape[1])))
        else:
            shapes.append((int(canonical.shape[1]), int(canonical.shape[2])))

    if len(set(kinds)) != 1:
        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 requires a homogeneous batch; mixing uint8 "
                "image semantics with floating tensor semantics is unsupported."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )
    for height, width in shapes:
        if height < 1 or width < 1:
            raise ModelRuntimeError(
                message=(
                    "triton-universal-v1 requires non-empty image dimensions; "
                    f"received height={height}, width={width}."
                ),
                help_url=(
                    "https://inference-models.roboflow.com/errors/input-validation/"
                    "#modelinputerror"
                ),
            )
    if kinds[0] == "uint8":
        mixed_shape_violation = _mixed_shape_budget_violation(shapes)
        if mixed_shape_violation is not None:
            raise ModelRuntimeError(
                message=(
                    "triton-universal-v1 cannot stage this batch: "
                    f"{mixed_shape_violation}."
                ),
                help_url=(
                    "https://inference-models.roboflow.com/errors/input-validation/"
                    "#modelinputerror"
                ),
            )
    return _CanonicalBatch(
        items=tuple(items),
        kind=kinds[0],
        shapes=tuple(shapes),
    )


def _raw_batch_items(images) -> List[Any]:
    if isinstance(images, list):
        items = list(images)
    elif isinstance(images, torch.Tensor) and images.ndim == 4:
        items = list(images.unbind(0))
    elif isinstance(images, np.ndarray) and images.ndim == 4:
        items = list(images)
    else:
        items = [images]

    return items


def _inspect_item_contract(
    image,
) -> Union[Tuple[Literal["uint8", "float"], Tuple[int, int]], str]:
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[-1] != 3:
            return f"NumPy input must be HWC with three channels: {tuple(image.shape)}"
        return "uint8", (int(image.shape[0]), int(image.shape[1]))
    if not isinstance(image, torch.Tensor):
        return f"unsupported input type: {type(image).__name__}"
    if image.ndim != 3:
        return f"tensor input must be rank 3: {tuple(image.shape)}"

    is_chw = image.shape[0] == 3
    is_hwc = image.shape[-1] == 3
    if not is_chw and not is_hwc:
        return (
            f"tensor input must be CHW or HWC with three channels: {tuple(image.shape)}"
        )
    if not image.is_floating_point() and image.dtype != torch.uint8:
        return f"integer tensor input must use uint8: {image.dtype}"

    if is_chw:
        shape = (int(image.shape[1]), int(image.shape[2]))
    else:
        shape = (int(image.shape[0]), int(image.shape[1]))
    kind = "float" if image.is_floating_point() else "uint8"

    return kind, shape


def _canonicalize_numpy(image: np.ndarray) -> Tuple[np.ndarray, Literal["uint8"]]:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 requires NumPy images in HWC layout with "
                f"three channels; received shape={tuple(image.shape)}."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image), "uint8"
    if np.issubdtype(image.dtype, np.floating):
        converted = (image * 255.0).clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(converted), "uint8"
    return np.ascontiguousarray(image.astype(np.uint8)), "uint8"


def _canonicalize_tensor(
    image: torch.Tensor,
) -> Tuple[torch.Tensor, Literal["uint8", "float"]]:
    if image.ndim != 3:
        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 requires each tensor image to be rank 3 "
                f"(CHW or HWC); received shape={tuple(image.shape)}."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )

    is_chw = image.shape[0] == 3
    is_hwc = image.shape[-1] == 3
    if not is_chw and not is_hwc:
        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 requires three-channel CHW or HWC tensors; "
                f"received shape={tuple(image.shape)}."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )

    if image.is_floating_point():
        chw = image if is_chw else image.permute(2, 0, 1)
        return chw, "float"
    if image.dtype != torch.uint8:
        raise ModelRuntimeError(
            message=(
                "triton-universal-v1 accepts only uint8 integer tensors or "
                f"floating tensors; received dtype={image.dtype}."
            ),
            help_url=(
                "https://inference-models.roboflow.com/errors/input-validation/"
                "#modelinputerror"
            ),
        )
    hwc = image.permute(1, 2, 0) if is_chw else image
    return hwc, "uint8"


def _build_metadata_batch(
    source_shapes: Sequence[SourceShape],
    target_h: int,
    target_w: int,
) -> List[PreProcessingMetadata]:
    target_size = ImageDimensions(width=target_w, height=target_h)
    metadata = []
    for source_h, source_w in source_shapes:
        original_size = ImageDimensions(width=source_w, height=source_h)
        metadata.append(
            PreProcessingMetadata(
                pad_left=0,
                pad_top=0,
                pad_right=0,
                pad_bottom=0,
                original_size=original_size,
                size_after_pre_processing=original_size,
                inference_size=target_size,
                scale_width=target_w / source_w,
                scale_height=target_h / source_h,
                static_crop_offset=StaticCropOffset(
                    offset_x=0,
                    offset_y=0,
                    crop_width=source_w,
                    crop_height=source_h,
                ),
            )
        )

    return metadata
