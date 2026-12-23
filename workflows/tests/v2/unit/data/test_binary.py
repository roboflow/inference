"""Binary boundary codecs preserve text in mixed messages."""

import pytest
import torch
from roboflow_workflows.v2.data.binary import BYTES_KIND, SERIALISED_PAYLOADS_KIND
from roboflow_workflows.v2.data.errors import ContractError


@pytest.mark.parametrize("data", [b"", b"\x00\xff", bytes(range(256))])
def test_bytes_match_v1_base64(data):
    from roboflow_workflows.core_steps.common.deserializers import (
        deserialize_bytes_kind,
    )

    assert BYTES_KIND.to_payload(data) is data
    encoded = BYTES_KIND.to_serialized(data)
    assert (
        BYTES_KIND.to_payload(encoded)
        == deserialize_bytes_kind("field", encoded)
        == data
    )


def test_byte_tensor_stays_native_until_serialization():
    tensor = torch.tensor([0, 1, 255, 2], dtype=torch.uint8)[::2]
    BYTES_KIND.check(tensor)
    assert BYTES_KIND.to_payload(tensor) is tensor
    assert BYTES_KIND.to_serialized(tensor) == "AP8="


@pytest.mark.parametrize(
    "value",
    [
        1,
        [],
        torch.tensor(1, dtype=torch.uint8),
        torch.ones(3),
        torch.ones((1, 1), dtype=torch.uint8),
        torch.empty(1, device="meta", dtype=torch.uint8),
    ],
)
def test_invalid_byte_payloads(value):
    with pytest.raises(ContractError):
        BYTES_KIND.check(value)
    with pytest.raises(ContractError):
        BYTES_KIND.to_payload(value)
    with pytest.raises(ContractError):
        BYTES_KIND.to_serialized(value)


def test_invalid_base64_text_is_rejected():
    with pytest.raises(ContractError, match="base64"):
        BYTES_KIND.to_payload("!")


def test_mixed_messages_only_encode_binary_items():
    messages = [
        "AP8=",
        b"\x00\xff",
        {"a": [1, True]},
        torch.tensor([0], dtype=torch.uint8),
    ]
    SERIALISED_PAYLOADS_KIND.check(messages)
    encoded = SERIALISED_PAYLOADS_KIND.to_serialized(messages)
    assert encoded == ["AP8=", "AP8=", {"a": [1, True]}, "AA=="]
    assert SERIALISED_PAYLOADS_KIND.to_payload(encoded) == encoded
    assert isinstance(messages[1], bytes)


@pytest.mark.parametrize(
    "value", ["not a list", [object()], [torch.ones(2)], [{"bad": float("nan")}]]
)
def test_unserializable_messages_are_rejected(value):
    with pytest.raises(ContractError):
        SERIALISED_PAYLOADS_KIND.check(value)
    with pytest.raises(ContractError):
        SERIALISED_PAYLOADS_KIND.to_serialized(value)
