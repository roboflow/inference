"""Legacy V1 prediction JSON cannot request an unbounded placeholder image.

Regression for compiler-schema-types-7 path A: the V1 tensor deserializer
allocates ``torch.zeros((3, height, width))`` from the request's ``image`` size.
"""

import pytest
from roboflow_workflows.v2.data.boundaries import MEDIA_WILDCARD_KIND
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.predictions import (
    MAX_LEGACY_IMAGE_PIXELS,
    OBJECT_DETECTION_PREDICTION_KIND,
    _check_legacy_image_size,
)


def _legacy(width, height):
    value = {"image": {"width": width, "height": height}, "predictions": []}

    return value


def test_oversized_legacy_prediction_is_rejected_before_allocation():
    with pytest.raises(ContractError, match="exceeds the limit"):
        OBJECT_DETECTION_PREDICTION_KIND.to_payload(_legacy(20_000, 20_000))


def test_oversized_legacy_prediction_in_a_nested_media_envelope_is_rejected():
    envelope = {
        "__workflows_v2_media__": 1,
        "kind": "object_detection_prediction",
        "value": _legacy(20_000, 20_000),
    }

    with pytest.raises(ContractError, match="exceeds the limit"):
        MEDIA_WILDCARD_KIND.to_payload({"wrap": [envelope]})


@pytest.mark.parametrize("size", [-1, 1.5, True, "10"])
def test_non_integer_legacy_size_is_rejected(size):
    with pytest.raises(ContractError, match="non-negative integer"):
        _check_legacy_image_size(_legacy(size, 10))


def test_legacy_size_at_the_limit_passes_the_check():
    _check_legacy_image_size(_legacy(MAX_LEGACY_IMAGE_PIXELS, 1))
    _check_legacy_image_size({"predictions": []})
