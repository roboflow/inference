from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import stat
import tokenize
from dataclasses import dataclass
from typing import Any, Optional, Union
from urllib.parse import urlparse

import cv2
import meteorjson
import numpy as np
import pybase64
import requests
import tldextract
from fastapi import Request, Response
from PIL import Image
from pydantic import BaseModel

from inference_model_manager.backends.decode import (
    decoded_dims,
    guard_decoder,
    jpeg_is_truncated,
    max_decoded_pixels,
    opencv_image_dims,
    reset_exif_orientation,
)
from inference_models.errors import ModelInputError
from inference_server import configuration
from inference_server.auth import extract_bearer
from inference_server.configuration import (
    ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM,
    ALLOW_URL_INPUT,
    DEFAULT_API_KEY,
    LEGACY_OFFLINE_MODE,
)
from inference_server.errors import error_response
from inference_server.framework.input_parsers.image_limits import too_many_images
from inference_server.framework.input_parsers.url_fetch import (
    URL_FETCH_MAX_BYTES,
    DestinationPolicy,
    _normalise_host,
    _normalised_hosts,
    fetch_images_from_urls,
)
from inference_server.legacy.errors import (
    InputImageLoadError,
    InvalidImageTypeDeclared,
    InvalidNumpyInput,
    LegacyHTTPError,
)

_NPY_MAGIC = b"\x93NUMPY"
_FILE_CHUNK_BYTES = 64 * 1024
_BASE64_DATA_TYPE_PATTERN = re.compile(rb"^data:image/[a-z]+;base64,")
_IMAGE_ERROR = "Could not load valid image from request."
_IMAGE_LOAD_ERROR_PREFIX = "Could not load input image. Cause: "
_UNKNOWN_IMAGE_TYPE_ERROR = "Image declaration contains not recognised image type."
_LOCAL_FILE_DISABLED_ERROR = "Loading images from local filesystem is disabled."
_LOCAL_FILE_ERROR = "Could not load image from the local file."
_RAW_BYTES_ERROR = (
    "Invalid base64 input: the image payload contains raw bytes instead of a "
    "base64-encoded string. Please base64-encode the image before sending."
)
_MALFORMED_BASE64_ERROR = "Malformed base64 input image."
_EMPTY_PAYLOAD_ERROR = "Empty image payload."
_NUMPY_UNSUPPORTED_ERROR = (
    "NumPy image type is not supported in this configuration of `inference`."
)
_NOT_NDARRAY_ERROR = (
    "Data provided as input could not be decoded into np.ndarray object."
)
_NDARRAY_DIMENSIONS_ERROR = "For image given as np.ndarray expected 2 or 3 dimensions."
_NDARRAY_CHANNELS_ERROR = "For image given as np.ndarray expected 1 or 3 channels."
_IMAGE_TYPES = frozenset(
    {"base64", "file", "multipart", "numpy", "numpy_object", "pil", "url"}
)
_URL_OFFLINE_ERROR = "Cannot load an image from URL while OFFLINE_MODE is enabled."
_URL_INPUT_DISABLED_ERROR = (
    "Providing images via URL is not supported in this configuration of `inference`."
)
_URL_INVALID_ERROR = "Provided image URL is invalid"
_URL_NON_HTTPS_ERROR = (
    "Providing images via non https:// URL is not supported in this configuration "
    "of `inference`."
)
_URL_WITHOUT_FQDN_ERROR = (
    "Providing images via URL without FQDN is not supported in this configuration "
    "of `inference`."
)
_URL_WHITELIST_ERROR = (
    "It is not allowed to reach image URL - prohibited by whitelisted destinations."
)
_URL_BLACKLIST_ERROR = (
    "It is not allowed to reach image URL - prohibited by blacklisted destinations."
)
_URL_DESTINATION_ERROR = "URL points to a network destination that is not allowed."
_URL_FETCH_ERROR = "Data pointed by URL could not be decoded into image."
_URL_NOT_IMAGE_ERROR = "Data is not image."
_URL_REFUSED_CODE = "URL_REFUSED"
_extract_domain = tldextract.TLDExtract(suffix_list_urls=())


@dataclass(slots=True)
class ImagePayload:
    data: Union[bytes, np.ndarray]
    width: int
    height: int


def resolve_api_key(
    request: Request, query_value: Optional[str], body_value: Optional[str]
) -> Optional[str]:
    if query_value is not None:
        return query_value
    if configuration.ALLOW_API_KEY_FROM_HEADERS:
        header_value = extract_bearer(request.headers.get("authorization", ""))
        if header_value:
            return header_value
    if body_value is not None:
        return body_value
    return DEFAULT_API_KEY


def resolve_core_model_api_key(
    request: Request, body_value: Optional[str]
) -> Optional[str]:
    """Resolve the API key of a core model route like the legacy server.

    An empty ``api_key`` query parameter leaves the body value as it is, None
    included, without consulting the ``Authorization`` header or the server's
    key; any other query value resolves like ``resolve_api_key``.

    Args:
        request: Request of the core model route.
        body_value: ``api_key`` of the request body.

    Returns:
        The key the request looks the model up and runs with.
    """
    query_value = request.query_params.get("api_key")
    if query_value == "":
        return body_value

    api_key = resolve_api_key(request, query_value, body_value)

    return api_key


def load_api_key_for(api_key: Optional[str]) -> Optional[str]:
    """Name the key a model is loaded with like the legacy model adapters.

    Args:
        api_key: Key the request looks the model up with.

    Returns:
        ``api_key``, or the server's key when ``api_key`` is empty or None.
    """
    load_api_key = api_key or DEFAULT_API_KEY

    return load_api_key


def usage_api_key_for(request: Request, api_key: Optional[str]) -> Optional[str]:
    """Name the key a request's usage is attributed to like the legacy server.

    Args:
        request: Request the usage belongs to.
        api_key: Key the request runs with.

    Returns:
        ``api_key`` when it is not empty, otherwise the ``Authorization``
        header key when headers may carry keys, otherwise ``api_key``.
    """
    if api_key or not configuration.ALLOW_API_KEY_FROM_HEADERS:
        return api_key

    header_value = extract_bearer(request.headers.get("authorization", ""))

    return header_value or api_key


def image_load_error(
    public_message: str,
    error_class: type[InputImageLoadError] = InputImageLoadError,
) -> InputImageLoadError:
    return error_class(f"{_IMAGE_LOAD_ERROR_PREFIX}{public_message}")


def image_dims(
    data: bytes, *, not_image_message: str = _URL_NOT_IMAGE_ERROR
) -> tuple[int, int]:
    if data[:6] == _NPY_MAGIC:
        buffer = io.BytesIO(data)
        try:
            version = np.lib.format.read_magic(buffer)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(buffer)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(buffer)
        except (ValueError, TypeError, tokenize.TokenError) as error:
            raise image_load_error(not_image_message) from error
        if len(shape) < 2 or min(shape[:2]) <= 0:
            raise image_load_error(not_image_message)
        return int(shape[1]), int(shape[0])
    try:
        opencv_dims = opencv_image_dims(data)
    except ValueError as error:
        raise image_load_error(not_image_message) from error
    if opencv_dims is not None:
        width, height = opencv_dims
        if Image.MAX_IMAGE_PIXELS and width * height > 2 * Image.MAX_IMAGE_PIXELS:
            raise image_load_error(not_image_message)
        return width, height
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception as error:
        raise image_load_error(not_image_message) from error
    if jpeg_is_truncated(data):
        raise image_load_error(not_image_message)

    # The decoder applies EXIF orientation; report the size of what it yields.
    width, height = decoded_dims(data, width, height)
    return int(width), int(height)


def split_image(image: Any) -> tuple[Optional[str], Any]:
    """Split an image declaration into its kind and value like the legacy server.

    Args:
        image: Request image entity, ``{"type": ..., "value": ...}`` dict or a
            bare value.

    Returns:
        The declared type in lower case and the value. A bare string starting
        with ``http`` is reported as ``url``; any other bare value has kind
        ``None`` and is inferred when decoded.

    Raises:
        LegacyHTTPError: If the declared type is not recognised.
    """
    if isinstance(image, dict):
        image_type, value = image.get("type"), image.get("value")
    elif isinstance(image, BaseModel):
        image_type, value = getattr(image, "type", None), getattr(image, "value", None)
    else:
        image_type, value = None, image
    if image_type is None:
        if isinstance(value, str) and value.startswith("http"):
            return "url", value
        return None, value
    if not isinstance(image_type, str) or image_type.lower() not in _IMAGE_TYPES:
        raise image_load_error(_UNKNOWN_IMAGE_TYPE_ERROR, InvalidImageTypeDeclared)

    return image_type.lower(), value


def decode_inline_image(image: Any, *, ndarray_ok: bool) -> ImagePayload:
    image_type, value = split_image(image)
    payload = _inline_payload(
        image_type, value, ndarray_ok=ndarray_ok, file_budget=_file_budget()
    )

    return payload


async def load_request_images(
    images: list, *, ndarray_ok: bool, keep_orientation: bool = False
) -> list[ImagePayload]:
    """Load request images into payloads for the gateway like the legacy server.

    Args:
        images: Image declarations of one request.
        ndarray_ok: Whether the gateway accepts NumPy arrays as image data.
        keep_orientation: Whether the images are used as stored, ignoring
            their EXIF orientation, as ``disable_preproc_auto_orient`` asks.

    Returns:
        One payload per image, in request order.

    Raises:
        LegacyHTTPError: If an image cannot be loaded.
    """
    limit_error = too_many_images(len(images))
    if limit_error is not None:
        raise _error_from_response(limit_error)
    payloads: list[Optional[ImagePayload]] = [None] * len(images)
    url_positions: list[int] = []
    urls: list[str] = []
    file_budget = _file_budget()
    for position, image in enumerate(images):
        image_type, value = split_image(image)
        if image_type == "url":
            if LEGACY_OFFLINE_MODE or not ALLOW_URL_INPUT:
                raise _url_input_refused_error()
            url_positions.append(position)
            urls.append(value)
        else:
            payloads[position] = await _inline_payload_maybe_off_loop(
                image_type, value, ndarray_ok=ndarray_ok, file_budget=file_budget
            )
    if urls:
        fetched, fetch_error = await fetch_url_images(urls)
        if fetch_error is not None:
            raise _url_fetch_error(fetch_error)

        for position, data in zip(url_positions, fetched):
            width, height = image_dims(data)
            payloads[position] = ImagePayload(data, width, height)
    if keep_orientation:
        payloads = [_ignore_orientation(payload) for payload in payloads]
    return payloads


def _ignore_orientation(payload: ImagePayload) -> ImagePayload:
    data = payload.data
    if not isinstance(data, bytes) or data[:6] == _NPY_MAGIC:
        return payload

    data = reset_exif_orientation(data)
    width, height = image_dims(data)

    return ImagePayload(data, width, height)


async def fetch_url_images(
    urls: list[str],
) -> tuple[Optional[list[bytes]], Optional[Response]]:
    """Fetch image URLs under the URL rules of the legacy server.

    URLs ahead of the first refused one are fetched before the refusal is
    answered.

    Args:
        urls: Image URLs as given by the client.

    Returns:
        ``(images, None)`` or ``(None, error)``.
    """
    accepted_urls: list[str] = []
    refusal = None
    for url in urls:
        accepted_url, refusal = _check_url(url)
        if refusal is not None:
            break
        accepted_urls.append(accepted_url)

    images: Optional[list[bytes]] = []
    if accepted_urls:
        validate_redirect = (
            _check_url if configuration.VALIDATE_IMAGE_URL_REDIRECTS else None
        )
        images, fetch_error = await fetch_images_from_urls(
            accepted_urls,
            destination_policy=DestinationPolicy(validate_redirect=validate_redirect),
        )
        if fetch_error is not None:
            return None, fetch_error
    if refusal is not None:
        return None, refusal

    return images, None


def as_image_list(value: Any) -> tuple[list, bool]:
    if isinstance(value, list):
        return value, True
    return [value], False


def orjson_response(
    obj: Union[BaseModel, list[BaseModel]], keep_parent_id: bool = False
) -> Response:
    if isinstance(obj, list):
        content: Any = [_dump_model(item, keep_parent_id) for item in obj]
    else:
        content = _dump_model(obj, keep_parent_id)
    return Response(
        content=meteorjson.dumps(
            content,
            default=_orjson_default,
            option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY,
        ),
        media_type="application/json",
    )


def _dump_model(model: BaseModel, keep_parent_id: bool) -> dict:
    dumped = model.model_dump(by_alias=True, exclude_none=True)
    if keep_parent_id and "parent_id" not in dumped:
        dumped["parent_id"] = None
    return dumped


def _orjson_default(obj: Any) -> Any:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(obj)).decode("ascii")
    return obj


def _file_budget() -> dict:
    return {"left": configuration.MAX_BODY_BYTES}


_OFFLOAD_MIN_BASE64_LENGTH = 256 * 1024


async def _inline_payload_maybe_off_loop(
    image_type: Optional[str], value: Any, *, ndarray_ok: bool, file_budget: dict
) -> ImagePayload:
    if (
        image_type in ("base64", None)
        and isinstance(value, (str, bytes, bytearray, memoryview))
        and len(value) >= _OFFLOAD_MIN_BASE64_LENGTH
    ):
        return await asyncio.to_thread(
            _inline_payload,
            image_type,
            value,
            ndarray_ok=ndarray_ok,
            file_budget=file_budget,
        )
    return _inline_payload(
        image_type, value, ndarray_ok=ndarray_ok, file_budget=file_budget
    )


def _inline_payload(
    image_type: Optional[str], value: Any, *, ndarray_ok: bool, file_budget: dict
) -> ImagePayload:
    if image_type == "url":
        raise ValueError("url")
    if image_type == "numpy":
        raise image_load_error(_NUMPY_UNSUPPORTED_ERROR, InvalidImageTypeDeclared)
    if image_type == "numpy_object":
        return _numpy_object_payload(value, ndarray_ok=ndarray_ok)
    if image_type == "base64":
        data = _decode_base64(value)
        width, height = image_dims(data, not_image_message=_MALFORMED_BASE64_ERROR)
        return ImagePayload(data, width, height)
    if image_type == "file":
        if not ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM:
            raise image_load_error(_LOCAL_FILE_DISABLED_ERROR)
        return _local_file_payload(value, budget=file_budget)
    if image_type is None:
        return _inferred_payload(value, ndarray_ok=ndarray_ok, file_budget=file_budget)
    raise image_load_error(_UNKNOWN_IMAGE_TYPE_ERROR, InvalidImageTypeDeclared)


def keep_image_orientation(payload: ImagePayload, *, ndarray_ok: bool) -> ImagePayload:
    """Decode an encoded image payload as stored, ignoring its EXIF orientation.

    Args:
        payload: Image payload as loaded from the request.
        ndarray_ok: Whether the gateway accepts NumPy arrays as image data.

    Returns:
        The decoded BGR image as a payload; array payloads are returned as is.

    Raises:
        LegacyHTTPError: If the encoded bytes cannot be decoded as an image.
    """
    data = payload.data
    if not isinstance(data, bytes) or data[:6] == _NPY_MAGIC:
        return payload

    try:
        image = _decode_as_stored(data)
    except ValueError as error:
        raise ModelInputError(str(error)) from error
    decoded = _numpy_object_payload(image, ndarray_ok=ndarray_ok)

    return decoded


def _imdecode_as_stored(data: bytes) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None:
        raise image_load_error(_MALFORMED_BASE64_ERROR)
    opencv_dims = opencv_image_dims(data)
    if opencv_dims is not None and image.shape[1::-1] != opencv_dims:
        raise image_load_error(_MALFORMED_BASE64_ERROR)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


_decode_as_stored = guard_decoder(_imdecode_as_stored)


def _numpy_object_payload(value: Any, *, ndarray_ok: bool) -> ImagePayload:
    if not isinstance(value, np.ndarray):
        raise image_load_error(_NOT_NDARRAY_ERROR, InvalidNumpyInput)
    if value.ndim not in (2, 3):
        raise image_load_error(_NDARRAY_DIMENSIONS_ERROR, InvalidNumpyInput)
    if value.ndim == 3 and value.shape[-1] not in (1, 3):
        raise image_load_error(_NDARRAY_CHANNELS_ERROR, InvalidNumpyInput)

    width, height = int(value.shape[1]), int(value.shape[0])
    if ndarray_ok:
        return ImagePayload(value, width, height)
    if value.dtype != np.uint8 or value.flags.c_contiguous:
        buffer = io.BytesIO()
        np.save(buffer, np.ascontiguousarray(value), allow_pickle=False)
        return ImagePayload(buffer.getvalue(), width, height)
    return ImagePayload(_npy_bytes(value), width, height)


def _npy_bytes(value: np.ndarray) -> bytes:
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        {
            "descr": np.lib.format.dtype_to_descr(value.dtype),
            "fortran_order": False,
            "shape": value.shape,
        },
    )
    header_size = header.tell()
    out = np.empty(header_size + value.nbytes, dtype=np.uint8)
    out[:header_size] = np.frombuffer(header.getbuffer(), dtype=np.uint8)
    out[header_size:].view(value.dtype).reshape(value.shape)[...] = value
    return out.tobytes()


def _local_file_payload(value: Any, *, budget: dict) -> ImagePayload:
    limit = min(URL_FETCH_MAX_BYTES, budget["left"])
    try:
        data = _read_regular_file(value, max_bytes=limit + 1)
    except Exception as error:
        raise image_load_error(_LOCAL_FILE_ERROR) from error
    if len(data) > URL_FETCH_MAX_BYTES:
        raise LegacyHTTPError(
            413, f"image file exceeds {URL_FETCH_MAX_BYTES // (1024 * 1024)}MB limit"
        )
    if len(data) > limit:
        raise LegacyHTTPError(
            413,
            "combined size of image files exceeds "
            f"{configuration.MAX_BODY_BYTES} byte limit",
        )

    budget["left"] -= len(data)
    try:
        payload = _decoded_image_payload(data)
    except Exception as error:
        raise image_load_error(_LOCAL_FILE_ERROR) from error

    return payload


def _read_regular_file(value: Any, *, max_bytes: int) -> bytes:
    descriptor = os.open(os.fsdecode(value), os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("not a regular file")

        data = bytearray()
        while len(data) < max_bytes:
            chunk = os.read(descriptor, min(_FILE_CHUNK_BYTES, max_bytes - len(data)))
            if not chunk:
                break
            data.extend(chunk)
    finally:
        os.close(descriptor)

    return bytes(data)


def _decoded_image_payload(data: bytes) -> ImagePayload:
    ceilings = [
        ceiling for ceiling in (max_decoded_pixels(), Image.MAX_IMAGE_PIXELS) if ceiling
    ]
    opencv_dims = opencv_image_dims(data)
    if opencv_dims is not None:
        width, height = opencv_dims
        if ceilings and width * height > min(ceilings):
            raise ValueError("image exceeds the decoded pixel ceiling")
        _decode_as_stored(data)

        return ImagePayload(data, width, height)
    with Image.open(io.BytesIO(data)) as image:
        if ceilings and image.width * image.height > min(ceilings):
            raise ValueError("image exceeds the decoded pixel ceiling")
        image.load()
    width, height = image_dims(data)

    return ImagePayload(data, width, height)


def _inferred_payload(
    value: Any, *, ndarray_ok: bool, file_budget: dict
) -> ImagePayload:
    if isinstance(value, (np.ndarray, np.generic)):
        return _numpy_object_payload(value, ndarray_ok=ndarray_ok)
    if (
        isinstance(value, str)
        and ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM
        and os.path.isfile(value)
    ):
        return _local_file_payload(value, budget=file_budget)
    for read in (_decode_base64, _encoded_bytes, _buffer_bytes):
        try:
            payload = _decoded_image_payload(read(value))
        except Exception:
            continue
        return payload
    raise image_load_error(_NUMPY_UNSUPPORTED_ERROR, InvalidImageTypeDeclared)


def _encoded_bytes(value: Any) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError("not bytes")

    return bytes(value)


def _buffer_bytes(value: Any) -> bytes:
    value.seek(0)
    data = value.read()

    return data


def _b64decode_lenient(encoded: bytes | memoryview) -> bytes:
    """Decode base64 exactly as ``base64.b64decode(validate=False)`` does.

    Well-formed input takes the strict pybase64 fast path. Anything it
    rejects (whitespace, stray characters, padding inside the payload) is
    decoded by the standard library, because pybase64's lenient mode treats
    padding inside the payload differently from it, and the result depends on
    the Python and pybase64 versions.

    Raises:
        InputImageLoadError: When the payload is not valid base64.
    """
    try:
        return pybase64.b64decode(encoded, validate=True)
    except ValueError:
        pass
    try:
        data = base64.b64decode(encoded, validate=False)
    except Exception as error:
        raise image_load_error(_MALFORMED_BASE64_ERROR) from error

    return data


def _decode_base64(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        encoded = bytes(value)
        try:
            encoded.decode("utf-8")
        except UnicodeDecodeError as error:
            raise image_load_error(_RAW_BYTES_ERROR) from error
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
    else:
        raise image_load_error(_MALFORMED_BASE64_ERROR)
    if not encoded.isascii():
        raise image_load_error(_MALFORMED_BASE64_ERROR)

    prefix = _BASE64_DATA_TYPE_PATTERN.match(encoded)
    if prefix is not None:
        encoded = memoryview(encoded)[prefix.end() :]
    data = _b64decode_lenient(encoded)
    if not data:
        raise image_load_error(_EMPTY_PAYLOAD_ERROR)
    return data


def _url_input_refused_error() -> InputImageLoadError:
    if LEGACY_OFFLINE_MODE:
        return image_load_error(_URL_OFFLINE_ERROR)
    return image_load_error(_URL_INPUT_DISABLED_ERROR, InvalidImageTypeDeclared)


def _check_url(url: str) -> tuple[Optional[str], Optional[Response]]:
    try:
        if "\\" in urlparse(url).netloc:
            raise ValueError("URL authority contains a backslash")
        prepared_url = requests.Request(method="GET", url=url).prepare().url
        parts = urlparse(prepared_url)
    except (requests.exceptions.RequestException, ValueError):
        return None, _url_refusal(400, _URL_INVALID_ERROR)
    if parts.scheme != "https" and not configuration.ALLOW_NON_HTTPS_URL_INPUT:
        return None, _url_refusal(400, _URL_NON_HTTPS_ERROR)

    network_location = parts.hostname or ""
    if ":" in network_location:
        network_location = f"[{network_location}]"
    extraction = _extract_domain(network_location)
    if not extraction.fqdn and not configuration.ALLOW_URL_INPUT_WITHOUT_FQDN:
        return None, _url_refusal(400, _URL_WITHOUT_FQDN_ERROR)

    chunks = (extraction.subdomain, extraction.domain, extraction.suffix)
    destination = ".".join(chunk for chunk in chunks if chunk)
    if destination.startswith("[") and destination.endswith("]"):
        destination = destination[1:-1]
    destination = _normalise_host(destination)
    if destination is None:
        return None, _url_refusal(400, _URL_INVALID_ERROR)
    allowed = configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT
    if allowed is not None and destination not in _normalised_hosts(allowed):
        return None, _url_refusal(403, _URL_WHITELIST_ERROR)
    blocked = configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT
    if blocked is not None and destination in _normalised_hosts(blocked):
        return None, _url_refusal(403, _URL_BLACKLIST_ERROR)

    return prepared_url, None


def _url_refusal(status_code: int, public_message: str) -> Response:
    return error_response(status_code, _URL_REFUSED_CODE, public_message)


def _url_fetch_error(response: Response) -> LegacyHTTPError:
    try:
        body = json.loads(response.body)
    except Exception:
        body = {}
    error_code = body.get("error_code")
    if error_code == _URL_REFUSED_CODE:
        return image_load_error(body["description"])
    if error_code == "URL_INPUT_DISABLED":
        return _url_input_refused_error()
    if error_code == "URL_DESTINATION_FORBIDDEN":
        return image_load_error(_URL_DESTINATION_ERROR)
    if error_code == "INVALID_URL":
        return image_load_error(_URL_INVALID_ERROR)
    if error_code in ("URL_FETCH_FAILED", "URL_FETCH_TIMEOUT"):
        return image_load_error(_URL_FETCH_ERROR)
    return _error_from_response(response)


def _error_from_response(response: Response) -> LegacyHTTPError:
    try:
        body = json.loads(response.body)
    except Exception:
        body = {}
    return LegacyHTTPError(
        response.status_code, body.get("description") or _IMAGE_ERROR
    )
