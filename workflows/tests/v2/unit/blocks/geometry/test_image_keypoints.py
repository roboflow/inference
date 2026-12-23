"""Image feature point boundaries and typed SIFT outputs."""

import json

import pytest
import torch
from roboflow_workflows.v2.blocks.geometry.sift.v1 import SiftBlock
from roboflow_workflows.v2.blocks.geometry.sift_comparison.v2 import SiftComparisonBlock
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.image_keypoints import (
    IMAGE_KEYPOINTS_KIND,
    image_keypoints_to_v1,
)
from roboflow_workflows.v2.data.predictions import TENSOR_KIND


def test_sift_declares_only_keypoints_as_image_keypoints():
    for block, suffix in [
        (SiftBlock, ""),
        (SiftComparisonBlock, "_1"),
        (SiftComparisonBlock, "_2"),
    ]:
        assert block.outputs["keypoints" + suffix].kind_names == ("image_keypoints",)
        assert block.outputs["descriptors" + suffix].kind_names == ("tensor",)


@pytest.mark.parametrize("count", [0, 1])
def test_native_and_legacy_keypoint_wire_round_trips(count):
    points = torch.tensor(
        [[2.5, 3.25, 4, 90, 0.125, 1234567, -1]], dtype=torch.float32
    )[:count]
    kind = IMAGE_KEYPOINTS_KIND
    assert kind.to_payload(points) is points
    encoded = json.loads(json.dumps(kind.to_serialized(points)))
    assert torch.equal(TENSOR_KIND.to_payload(encoded), points)
    assert torch.equal(kind.to_payload(encoded), points)
    legacy = image_keypoints_to_v1(points)
    assert (
        legacy
        == [
            {
                "pt": (2.5, 3.25),
                "size": 4.0,
                "angle": 90.0,
                "response": 0.125,
                "octave": 1234567,
                "class_id": -1,
            }
        ][:count]
    )
    assert torch.equal(kind.to_payload(json.loads(json.dumps(legacy))), points)


@pytest.mark.parametrize(
    "invalid",
    [
        torch.zeros(1, 128),
        torch.zeros(7),
        torch.zeros(2, 7, dtype=torch.int64),
        torch.zeros(2, 7, dtype=torch.float64),
    ],
)
def test_wrong_shape_or_dtype_is_rejected_at_each_boundary(invalid):
    kind = IMAGE_KEYPOINTS_KIND
    for check in (kind.check, kind.to_payload, kind.to_serialized):
        with pytest.raises(ContractError, match="image_keypoints"):
            check(invalid)
    with pytest.raises(ContractError, match="image_keypoints"):
        kind.to_payload(TENSOR_KIND.to_serialized(invalid))


@pytest.mark.parametrize(
    "bad", [{"pt": [1]}, {"size": "4"}, {"octave": 2.5}, {"class_id": True}]
)
def test_invalid_legacy_row_rejected(bad):
    point = image_keypoints_to_v1(torch.zeros(1, 7))[0]
    with pytest.raises(ContractError):
        IMAGE_KEYPOINTS_KIND.to_payload([{**point, **bad}])
