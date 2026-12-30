"""Shared base class for HuggingFace-transformers streaming video trackers.

SAM2 and SAM3 both expose a streaming inference interface in
``transformers`` (``Sam2VideoModel`` / ``Sam3VideoModel``).  The
per-frame shape is identical:

- A ``Sam{N}VideoProcessor.init_video_session`` creates an opaque
  ``inference_session`` object that carries the model's temporal
  memory.
- Per frame, ``processor(images=frame, device=..., return_tensors="pt")``
  prepares inputs, then ``model(inference_session=..., frame=pixel_values)``
  produces outputs that the processor post-processes into masks +
  object ids.
- Prompts (text / boxes / points) are added to the session via the
  processor's ``add_text_prompt`` / ``add_inputs_to_inference_session``
  methods.

``HFVideoModelBase`` holds the plumbing common to every HF video
tracker (construction, session init, locking).  ``HFStreamingVideoBase``
adds the SAM2-shaped visually prompted ``prompt`` / ``track`` contract
on top; SAM3's concept tracker (``sam3_video.SAM3Video``) builds its own
per-frame API on the plumbing layer instead, because its prompts are
session-wide concepts rather than per-frame visual seeds.
"""

from math import isfinite
from numbers import Real
from threading import RLock
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import supervision as sv
import torch

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.errors import ModelRuntimeError
from inference_models.models.common.torch import torch_default_dtype_lock

#: Key under which the HF ``inference_session`` lives inside the
#: opaque ``state_dict`` callers pass back on subsequent frames.
SESSION_KEY = "_video_inference_session"

#: A part of a mask is a speck when its area is below this share of the area of
#: the mask's largest part.
MIN_PART_AREA_RATIO = 0.01


class HFVideoModelBase:
    """Construction & session plumbing shared by HF video trackers.

    Holds the transformers model + processor pair, the device/dtype
    configuration, a re-entrant lock serialising frame processing, and
    the ``init_video_session`` bookkeeping.  It makes no assumption
    about the prompt vocabulary or per-frame call signature — concrete
    families layer their own ``prompt`` / ``track`` on top:

    - ``HFStreamingVideoBase`` — the SAM2-shaped visually prompted
      tracker contract (``(masks, obj_ids, state_dict)`` tuples).
    - ``SAM3Video`` — SAM3's concept tracker, whose per-frame results
      additionally carry detection scores and the prompt→objects map.

    State management
    ----------------
    Callers keep the opaque ``state_dict`` returned from ``prompt`` /
    ``track`` and pass it back on the next call.  The HF inference
    session inside is a live Python object with GPU tensor references —
    it is **not serialisable across processes**.
    """

    _transformers_model_cls: Any = None
    _transformers_processor_cls: Any = None

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self._model = model
        self._processor = processor
        self._device = device
        self._dtype = dtype
        self._lock = RLock()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: torch.device = DEFAULT_DEVICE,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ):
        """Load model + processor from a HF-layout package directory.

        ``model_name_or_path`` must point at a local directory
        containing the standard transformers files; the processor's
        own ``from_pretrained`` discovers everything it needs by
        convention.
        """
        model_cls, processor_cls = cls._resolve_transformers_classes()
        with torch_default_dtype_lock():
            model = (
                model_cls.from_pretrained(model_name_or_path, local_files_only=True)
                .eval()
                .to(device, dtype=dtype)
            )
        processor = processor_cls.from_pretrained(
            model_name_or_path, local_files_only=True
        )
        return cls(model=model, processor=processor, device=device, dtype=dtype)

    @classmethod
    def _resolve_transformers_classes(cls) -> Tuple[Any, Any]:
        """Return ``(model_cls, processor_cls)`` for the concrete subclass.

        Subclasses may override this to lazy-import the transformers
        symbols (keeping the import cost off the module import path).
        """
        if (
            cls._transformers_model_cls is None
            or cls._transformers_processor_cls is None
        ):
            raise NotImplementedError(
                f"{cls.__name__} must set _transformers_model_cls and "
                f"_transformers_processor_cls (or override "
                f"_resolve_transformers_classes)."
            )
        return cls._transformers_model_cls, cls._transformers_processor_cls

    # ------------------------------------------------------------------
    # Session plumbing
    # ------------------------------------------------------------------

    def _resolve_session(self, state_dict: Optional[dict], reset: bool) -> Any:
        if reset:
            return self._new_session()
        if state_dict is not None:
            session = state_dict.get(SESSION_KEY)
            if session is not None:
                return session
        return self._new_session()

    def _new_session(self) -> Any:
        return self._processor.init_video_session(
            inference_device=self._device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=self._dtype,
        )


class HFStreamingVideoBase(HFVideoModelBase):
    """SAM2-shaped visually prompted streaming tracker contract.

    ``prompt`` seeds a session with box, point, mask, or supported text prompts
    attached to a specific frame. ``track`` propagates the resulting tracks.
    Both return ``(masks, obj_ids, state_dict)``.
    """

    #: Whether ``prompt`` should accept ``text=...`` prompts alongside
    #: visual prompts. SAM2 does not support them.
    _supports_text_prompts: bool = False

    # ------------------------------------------------------------------
    # Streaming API — matches SAM2ForStream's shape so the two can be
    # swapped at call-sites.
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def prompt(
        self,
        image: Union[np.ndarray, torch.Tensor],
        bboxes: Optional[
            Union[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]
        ] = None,
        text: Optional[str] = None,
        state_dict: Optional[dict] = None,
        clear_old_prompts: bool = True,
        frame_idx: int = 0,
        points: Optional[List[Tuple[float, float, bool]]] = None,
        *,
        box: Optional[Sequence[float]] = None,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Seed a session and run one streaming step.

        Args:
            image: RGB frame to process.
            bboxes: XYXY boxes, each prompting a separate object.
            text: Text prompt for trackers that support it.
            state_dict: State returned by the preceding streaming step.
            clear_old_prompts: Start a new session instead of appending prompts.
            frame_idx: Session frame index at which to register the prompts.
            points: Labeled pixel coordinates for one object.
            box: Single XYXY box for the same object as any points.
            mask: Binary (height, width) seed for a single object.

        Returns:
            Binary masks, object IDs and session state for the next frame.

        Raises:
            ValueError: If single-object prompts conflict or have invalid shapes.
            ModelRuntimeError: If the tracker does not support text prompts.
        """
        if text is not None and not self._supports_text_prompts:
            raise ModelRuntimeError(
                message=(
                    f"{type(self).__name__} does not support text prompts; "
                    "use a visual prompt instead."
                ),
                help_url=(
                    "https://inference-models.roboflow.com/errors/"
                    "models-runtime/#modelruntimeerror"
                ),
            )
        with self._lock:
            image_np = _ensure_numpy_image(image)
            box_list = _normalise_bboxes(bboxes)
            point_list = _normalise_points(points)
            if mask is not None:
                if box is not None or box_list or point_list:
                    raise ValueError(
                        "mask cannot be combined with box, bboxes or points."
                    )
                if mask.shape != image_np.shape[:2]:
                    raise ValueError("mask size must match the frame height and width.")
                if not mask.any():
                    raise ValueError("mask must contain at least one foreground pixel.")
            if box is not None:
                if box_list:
                    raise ValueError("box cannot be combined with bboxes.")
                box = _normalise_single_box(box, frame_shape=image_np.shape[:2])

            session = self._resolve_session(
                state_dict=state_dict, reset=clear_old_prompts
            )

            inputs = self._processor(
                images=image_np, device=self._device, return_tensors="pt"
            )
            original_sizes = inputs.original_sizes

            if text is not None:
                session = self._processor.add_text_prompt(
                    inference_session=session,
                    text=text,
                )

            if mask is not None:
                self._processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=frame_idx,
                    obj_ids=[0],
                    input_masks=mask,
                    original_size=original_sizes[0],
                )
            elif box_list and point_list:
                # The processor replaces ``obj_with_new_inputs`` on each call.
                # Send mixed prompts in one call so all objects are conditioned
                # before the model processes the frame. Box labels 2 and 3 are
                # the processor's native top-left and bottom-right labels.
                box_points = [[[x1, y1], [x2, y2]] for x1, y1, x2, y2 in box_list]
                point_coordinates = [[x, y] for x, y, _positive in point_list]
                point_labels = [1 if positive else 0 for _x, _y, positive in point_list]
                self._processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=frame_idx,
                    obj_ids=list(range(len(box_list) + 1)),
                    input_points=[[*box_points, point_coordinates]],
                    input_labels=[[*[[2, 3] for _box in box_list], point_labels]],
                    original_size=original_sizes[0],
                )
            elif box_list:
                self._processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=frame_idx,
                    obj_ids=list(range(len(box_list))),
                    input_boxes=[[[float(v) for v in xyxy] for xyxy in box_list]],
                    original_size=original_sizes[0],
                )

            elif box is not None or point_list:
                self._processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=frame_idx,
                    obj_ids=[0],
                    input_boxes=[[box]] if box is not None else None,
                    input_points=(
                        [[[[x, y] for x, y, _positive in point_list]]]
                        if point_list
                        else None
                    ),
                    input_labels=(
                        [[[int(positive) for _x, _y, positive in point_list]]]
                        if point_list
                        else None
                    ),
                    original_size=original_sizes[0],
                )

            model_outputs = self._model(
                inference_session=session,
                frame=inputs.pixel_values[0],
                reverse=False,
            )
            self._release_old_frames(session)
            masks, object_ids = self._extract_masks_and_ids(
                session=session,
                model_outputs=model_outputs,
                original_sizes=original_sizes,
            )
            return masks, object_ids, {SESSION_KEY: session}

    @torch.inference_mode()
    def track(
        self,
        image: Union[np.ndarray, torch.Tensor],
        state_dict: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Propagate existing tracks onto ``image``.

        Requires a prior call to ``prompt`` — the state_dict returned
        there must be threaded back in here.
        """
        with self._lock:
            image_np = _ensure_numpy_image(image)
            session = state_dict.get(SESSION_KEY) if state_dict is not None else None
            if session is None:
                raise ModelRuntimeError(
                    message=(
                        "Attempt to track with no prior call to prompt; "
                        "prompt must be called first (pass the state_dict "
                        "returned from prompt back into track)"
                    ),
                    help_url=(
                        "https://inference-models.roboflow.com/errors/"
                        "models-runtime/#modelruntimeerror"
                    ),
                )

            inputs = self._processor(
                images=image_np, device=self._device, return_tensors="pt"
            )
            model_outputs = self._model(
                inference_session=session,
                frame=inputs.pixel_values[0],
                reverse=False,
            )
            self._release_old_frames(session)
            masks, object_ids = self._extract_masks_and_ids(
                session=session,
                model_outputs=model_outputs,
                original_sizes=inputs.original_sizes,
            )
            return masks, object_ids, {SESSION_KEY: session}

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _release_old_frames(self, session: Any) -> None:
        """Drop the frames of ``session`` that the model cannot read again.

        A transformers session keeps every frame, so a long video runs out of
        memory. The model reads the prompted frames and a window of recent ones.
        """
        next_frame = session.num_frames
        # The session numbers the next frame by the number of keys: keep the key.
        session.processed_frames[next_frame - 1] = None

        config = self._model.config
        window = max(config.num_maskmem, config.max_object_pointers_in_encoder)
        expired_frame = next_frame - window
        for outputs in session.output_dict_per_obj.values():
            outputs["non_cond_frame_outputs"].pop(expired_frame, None)
        for tracked_frames in session.frames_tracked_per_obj.values():
            tracked_frames.pop(expired_frame, None)

    def _extract_masks_and_ids(
        self,
        session: Any,
        model_outputs: Any,
        original_sizes: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        postprocess = getattr(self._processor, "postprocess_outputs", None)
        if callable(postprocess):
            processed = postprocess(
                session,
                model_outputs,
                original_sizes=original_sizes,
            )
            masks, object_ids = _unpack_processed_outputs(processed)
            if masks is not None:
                return _drop_specks(masks), object_ids

        pred_masks = getattr(model_outputs, "pred_masks", None)
        if pred_masks is None:
            return np.zeros((0, 0, 0), dtype=bool), np.zeros((0,), dtype=np.int64)
        masks = self._processor.post_process_masks(
            [pred_masks],
            original_sizes=original_sizes,
            binarize=True,
        )[0]
        masks_np = _drop_specks(_to_numpy_binary_masks(masks))
        object_ids = _extract_object_ids(model_outputs, n=masks_np.shape[0])
        return masks_np, object_ids


# ---------------------------------------------------------------------------
# Module-level helpers (pure, easy to unit-test)
# ---------------------------------------------------------------------------


def _ensure_numpy_image(image: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        # Workflow tensor images are channels-first (CHW); the HF processor expects
        # channels-last (HWC). Permute before the host transfer so the processor
        # receives a correctly-shaped image.
        if image.ndim == 3 and image.shape[0] in (1, 3, 4):
            image = image.permute(1, 2, 0)
        return image.detach().cpu().numpy()
    return image


def _normalise_single_box(
    box: Sequence[float], *, frame_shape: Tuple[int, int]
) -> List[float]:
    if len(box) != 4:
        raise ValueError("box requires four XYXY pixel coordinates.")
    if not all(
        isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) for v in box
    ):
        raise ValueError("box coordinates must be finite numbers.")

    coords = [float(v) for v in box]
    x1, y1, x2, y2 = coords
    height, width = frame_shape
    if not (x1 < x2 and y1 < y2):
        raise ValueError("box requires x1 < x2 and y1 < y2.")
    if frame_shape != (1, 1) and min(x1, y1) >= 0 and max(x2, y2) <= 1:
        raise ValueError(
            "box requires pixel coordinates; normalized coordinates are unsupported."
        )
    if min(x2, width) - max(x1, 0) < 1 or min(y2, height) - max(y1, 0) < 1:
        raise ValueError(
            "box must overlap the frame by at least one pixel on each axis."
        )

    return coords


def _normalise_bboxes(
    bboxes: Optional[Union[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]],
) -> List[Tuple[float, float, float, float]]:
    if bboxes is None:
        return []
    if not isinstance(bboxes, list):
        bboxes = [bboxes]
    out: List[Tuple[float, float, float, float]] = []
    for box in bboxes:
        if box is None or len(box) < 4:
            continue
        x1, y1, x2, y2 = box[:4]
        x_lt = float(min(x1, x2))
        y_lt = float(min(y1, y2))
        x_rb = float(max(x1, x2))
        y_rb = float(max(y1, y2))
        out.append((x_lt, y_lt, x_rb, y_rb))
    return out


def _normalise_points(
    points: Optional[List[Tuple[float, float, bool]]],
) -> List[Tuple[float, float, bool]]:
    if points is None:
        return []
    out: List[Tuple[float, float, bool]] = []
    for point in points:
        if point is None or len(point) < 2:
            continue
        x, y = point[:2]
        positive = point[2] if len(point) > 2 else True
        out.append((float(x), float(y), bool(positive)))
    return out


def _to_numpy_binary_masks(masks: Any) -> np.ndarray:
    if masks is None:
        return np.zeros((0, 0, 0), dtype=bool)
    if hasattr(masks, "detach"):
        arr = masks.detach().cpu().numpy()
    else:
        arr = np.asarray(masks)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 2:
        arr = arr[None, ...]
    return arr.astype(bool)


def _drop_specks(masks: np.ndarray) -> np.ndarray:
    """Leave the specks beside the largest part of each ``(N, H, W)`` mask out of it.

    For a frame or two a tracker can mark a few pixels far from the object. They add
    almost nothing to the mask, but a box measured around it covers them too. Parts
    are 8-connected and holes stay holes. Returns ``masks`` itself when no mask has
    specks.
    """
    if masks.size == 0:
        # OpenCV 4 crashes the process when it labels an image without pixels.
        return masks

    cleaned = masks
    for index, (x_min, y_min, x_max, y_max) in enumerate(sv.mask_to_xyxy(masks)):
        # Labelling the parts of the window around the object is several times faster
        # than labelling the whole frame.
        window = np.s_[index, y_min : y_max + 1, x_min : x_max + 1]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            masks[window].astype(np.uint8), connectivity=8
        )
        areas = stats[1:, cv2.CC_STAT_AREA]
        is_kept = areas >= areas.max(initial=0) * MIN_PART_AREA_RATIO
        if is_kept.all():
            continue

        if cleaned is masks:
            cleaned = masks.copy()
        cleaned[window] = np.append(False, is_kept)[labels]

    return cleaned


def _extract_object_ids(model_outputs: Any, n: int) -> np.ndarray:
    for attr in ("obj_ids", "object_ids"):
        ids = getattr(model_outputs, attr, None)
        if ids is not None:
            if hasattr(ids, "detach"):
                ids = ids.detach().cpu().numpy()
            return np.asarray(list(ids), dtype=np.int64)
    return np.arange(n, dtype=np.int64)


def _first_present(container: Any, keys: Tuple[str, ...]) -> Any:
    """Return the first value in ``container`` whose key is in ``keys``.

    Needed because ``dict.get(a) or dict.get(b)`` raises on numpy /
    tensor values (ambiguous truthiness).
    """
    for key in keys:
        if key in container and container[key] is not None:
            return container[key]
    return None


def _unpack_processed_outputs(
    processed: Any,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Best-effort extraction of ``(masks, obj_ids)`` from the
    processor's ``postprocess_outputs`` return — shape varies across
    transformers versions.
    """
    if processed is None:
        return None, np.zeros((0,), dtype=np.int64)

    if isinstance(processed, dict):
        masks = _first_present(processed, ("masks", "pred_masks"))
        ids = _first_present(processed, ("obj_ids", "object_ids", "track_ids"))
        if masks is None:
            return None, np.zeros((0,), dtype=np.int64)
        masks_np = _to_numpy_binary_masks(masks)
        if ids is None:
            ids = np.arange(masks_np.shape[0], dtype=np.int64)
        else:
            if hasattr(ids, "detach"):
                ids = ids.detach().cpu().numpy()
            ids = np.asarray(list(ids), dtype=np.int64)
        return masks_np, ids

    if isinstance(processed, (list, tuple)) and processed:
        mask_list: List[np.ndarray] = []
        id_list: List[int] = []
        for idx, item in enumerate(processed):
            if not isinstance(item, dict):
                continue
            m = _first_present(item, ("mask", "masks", "segmentation"))
            if m is None:
                continue
            oid = _first_present(item, ("obj_id", "object_id", "track_id"))
            if oid is None:
                oid = idx
            m_np = _to_numpy_binary_masks(m)
            if m_np.ndim == 3 and m_np.shape[0] == 1:
                mask_list.append(m_np[0])
            elif m_np.ndim == 2:
                mask_list.append(m_np)
            else:
                for row in m_np:
                    mask_list.append(row)
            id_list.append(int(oid))
        if mask_list:
            return (
                np.stack(mask_list, axis=0).astype(bool),
                np.asarray(id_list, dtype=np.int64),
            )

    return None, np.zeros((0,), dtype=np.int64)
