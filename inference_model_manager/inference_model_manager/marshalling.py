import copy
import dataclasses
import functools
import inspect
import io
import pickle
import sys
from typing import Any, Callable, List, Optional

import numpy as np

MODEL_CLOCK_KWARG = "model_clock"
INPUT_COLOR_FORMAT_KWARG = "input_color_format"


def to_bytes(raw_input: Any) -> bytes:
    """Serialise any input value to bytes.

    Returns:
        bytes, bytearray, memoryview  →  bytes (zero-copy when possible)
        numpy ndarray                 →  numpy .npy bytes (magic b'\\x93NUMPY')
        anything else                 →  pickle
    """
    if isinstance(raw_input, (bytes, bytearray)):
        return bytes(raw_input)
    if isinstance(raw_input, memoryview):
        return bytes(raw_input)
    if isinstance(raw_input, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, raw_input, allow_pickle=False)
        return buf.getvalue()
    return pickle.dumps(raw_input)


# Resolved once on first use; avoids importing torch when it's never needed.
_torch = None
# Larger copies stay pageable: cached pinned host blocks are rounded to powers of two.
_PINNED_TRANSFER_MAX_BYTES = 1 << 20


def tensors_to_numpy(result: Any) -> Any:
    """Convert every torch.Tensor in a result to CPU numpy.

    Pickling numpy is ~10x faster than pickling torch tensors, and keeps CUDA
    tensors off the wire so the receiver needs no GPU. Walks any result shape:
    dataclass, list/tuple, dict, bare tensor; everything else passes through.
    """
    global _torch
    if _torch is None:
        import torch  # noqa: PLC0415

        _torch = torch
    Tensor = _torch.Tensor
    pending_devices = set()
    pending_sources = []
    copies = {}

    def _walk(obj: Any) -> Any:
        if isinstance(obj, Tensor):
            t = obj.detach()
            if t.dtype == _torch.bfloat16:
                t = t.float()
            if t.is_cuda and t.numel() * t.element_size() <= _PINNED_TRANSFER_MAX_BYTES:
                pending_devices.add(t.device)
                pending_sources.append(t)
                return t.to("cpu", non_blocking=True).numpy()
            return t.cpu().numpy()
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            if id(obj) in copies:
                return copies[id(obj)]
            converted = copy.copy(obj)
            copies[id(obj)] = converted
            for f in dataclasses.fields(obj):
                object.__setattr__(converted, f.name, _walk(getattr(obj, f.name)))
            return converted
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_walk(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        return obj

    try:
        return _walk(result)
    finally:
        for device in pending_devices:
            _torch.cuda.current_stream(device).synchronize()
        pending_sources.clear()


def with_decoded_color_format(model: Any, method_name: str, kwargs: dict) -> dict:
    """Declare the colour order of decoded images to a model that accepts it.

    Decoders yield BGR HWC ndarrays or RGB device tensors. A caller-supplied
    ``input_color_format`` always wins; models whose ``method_name`` or
    ``pre_process`` does not name the parameter are left untouched.

    Args:
        model: Model the call is dispatched to.
        method_name: Name of the model method the action invokes.
        kwargs: Call kwargs with images already decoded; mutated in place.

    Returns:
        ``kwargs``, with ``input_color_format`` set when it could be derived.

    Raises:
        ValueError: If one batch mixes tensors and ndarrays.
    """
    if INPUT_COLOR_FORMAT_KWARG in kwargs:
        return kwargs
    if not _accepts_color_format(type(model), method_name):
        return kwargs

    images = kwargs.get("images")
    batch = images if isinstance(images, list) else [images]
    formats = {_decoded_color_format(image) for image in batch}
    if {"rgb", "bgr"} <= formats:
        raise ValueError(
            "Decoded batch mixes RGB tensors and BGR arrays; send "
            "input_color_format or a batch of one image type."
        )
    if len(formats) == 1 and None not in formats:
        kwargs[INPUT_COLOR_FORMAT_KWARG] = formats.pop()

    return kwargs


@functools.lru_cache(maxsize=None)
def _accepts_color_format(model_class: type, method_name: str) -> bool:
    for name in (method_name, "pre_process"):
        method = getattr(model_class, name, None)
        if method is None:
            continue
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            continue
        if INPUT_COLOR_FORMAT_KWARG in parameters:
            return True

    return False


def _decoded_color_format(image: Any) -> Optional[str]:
    if isinstance(image, np.ndarray):
        return "bgr"
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(image, torch.Tensor):
        return "rgb"

    return None


def split_batched_result(
    raw_out: Any, n_images: int, retry_single: Optional[Callable] = None
) -> List[Any]:
    """Map a raw batched model result to one result per input image.

    Handles the result shapes the model contract can produce:
      * a list whose length matches the batch (or a single-image call),
      * a tuple of per-image lists (the structured-OCR ``(texts, detections)``
        contract) — each image gets the whole tuple back with one-element
        lists, exactly the shape a single-image call returns,
      * an array/tensor whose leading dimension matches the batch,
      * anything else, which falls back to ``retry_single`` — re-invoking the
        model once per image — when one is supplied.
    """
    if isinstance(raw_out, list) and (n_images == 1 or len(raw_out) == n_images):
        return raw_out
    if (
        n_images > 1
        and isinstance(raw_out, tuple)
        and raw_out
        and all(
            isinstance(element, list) and len(element) == n_images
            for element in raw_out
        )
    ):
        return [
            tuple([element[index]] for element in raw_out) for index in range(n_images)
        ]
    shape = getattr(raw_out, "shape", None)
    if shape and n_images > 1 and shape[0] == n_images:
        return [raw_out[i : i + 1] for i in range(n_images)]
    if n_images == 1:
        return [raw_out]
    if retry_single is not None:
        results = []
        for index in range(n_images):
            single_out = retry_single(index)
            if isinstance(single_out, list):
                single_out = single_out[0] if single_out else None
            results.append(single_out)
        return results
    return [raw_out]


def post_process_capabilities(model: Any) -> Optional[dict]:
    """Describe the loaded model's postprocessing interface across a gateway.

    Only named keywords count. Variadic kwargs often absorb silently ignored
    options. Missing metadata stays distinct from a known empty option list.
    """
    method = getattr(model, "post_process", None)
    if not callable(method):
        return None
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return None

    formats = getattr(model, "supported_mask_formats", ())
    if not isinstance(formats, (set, frozenset, tuple, list)):
        formats = ()
    function = getattr(method, "__func__", method)
    result = {
        "method": f"{getattr(function, '__module__', '')}.{getattr(function, '__qualname__', '')}",
        "parameters": [
            param.name
            for param in parameters
            if param.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ],
        "mask_formats": sorted(value for value in formats if isinstance(value, str)),
    }

    return result


def model_supports_rle(model: Any) -> bool:
    """True if the model's instance masks can be requested in RLE format."""
    return "rle" in getattr(model, "supported_mask_formats", set())


def _prompt_scores_to_floats(prompt_result: Any) -> Any:
    if not isinstance(prompt_result, dict) or "scores" not in prompt_result:
        return prompt_result
    return {**prompt_result, "scores": [float(s) for s in prompt_result["scores"]]}


def sam3_text_scores_to_floats(result: Any) -> Any:
    """Return SAM3 text-prompt results with every score as a Python float.

    The library reports scores as scalar tensors; callers of the manager get
    plain floats (per image, per prompt) while masks pass through untouched.

    Args:
        result: Per-image list of per-prompt dicts, a single per-prompt list,
            or any other value, which is returned unchanged.

    Returns:
        The same structure with `scores` entries converted to floats.
    """
    if isinstance(result, dict):
        return _prompt_scores_to_floats(result)
    if not isinstance(result, list):
        return result
    converted = [
        (
            [_prompt_scores_to_floats(prompt_result) for prompt_result in item]
            if isinstance(item, list)
            else _prompt_scores_to_floats(item)
        )
        for item in result
    ]
    return converted
