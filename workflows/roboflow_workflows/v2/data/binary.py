"""Binary values and mixed serialized messages at workflow boundaries.

A bytes input accepts base64 text. In a heterogeneous message list, text
is always text, since no tag distinguishes ordinary strings from base64.
Only serialization and byte-oriented sinks copy tensor bytes to the host.
"""

import base64
import binascii
import json
from typing import Any

import torch
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.kinds import Kind


def is_binary(value: Any) -> bool:
    """Return whether a value contains a raw byte stream."""
    return isinstance(value, bytes) or (
        isinstance(value, torch.Tensor)
        and value.layout == torch.strided
        and not value.is_nested
        and value.device.type != "meta"
        and value.dtype == torch.uint8
        and value.ndim == 1
    )


def as_bytes(value: Any) -> bytes:
    """Snapshot binary content for a byte-oriented consumer.

    Args:
        value: Native bytes or a one-dimensional uint8 tensor.

    Returns:
        Immutable bytes in logical element order.

    Raises:
        ContractError: If the value is not a binary payload.
    """
    if isinstance(value, bytes):
        return value
    if not is_binary(value):
        raise ContractError("Expected bytes or a one-dimensional uint8 tensor")

    return value.detach().cpu().contiguous().numpy().tobytes()


def _decode(value: Any) -> Any:
    if is_binary(value):
        return value
    if not isinstance(value, str):
        raise ContractError(
            "Expected base64 text, bytes or a one-dimensional uint8 tensor"
        )

    try:
        decoded = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ContractError("Invalid base64 text for bytes") from error

    return decoded


def _encode(value: Any) -> str:
    return base64.b64encode(as_bytes(value)).decode("ascii")


def _messages(value: Any) -> bool:
    if not isinstance(value, list):
        return False

    for item in value:
        if isinstance(item, str) or is_binary(item):
            continue
        try:
            json.dumps(item, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            return False

    return True


def _serialize_messages(value: Any) -> list:
    if not _messages(value):
        raise ContractError("Expected a list of text, binary or JSON messages")

    return [_encode(item) if is_binary(item) else item for item in value]


BYTES_KIND = Kind(
    name="bytes",
    description="Bytes or a one-dimensional uint8 tensor, serialized as base64 text.",
    validate=is_binary,
    deserialize=_decode,
    serialize=_encode,
)

SERIALISED_PAYLOADS_KIND = Kind(
    name="serialised_payloads",
    description="A list of text, binary or JSON messages. Binary entries serialize as base64.",
    validate=_messages,
    serialize=_serialize_messages,
)
