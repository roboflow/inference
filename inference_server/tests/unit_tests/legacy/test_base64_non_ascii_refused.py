import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

MALFORMED = {
    "message": "Could not load input image. Cause: Malformed base64 input image."
}
NON_ASCII_DECORATIONS = {
    "bom_prefix": lambda text: "﻿" + text,
    "zero_width_inside": lambda text: text[:8] + "​" + text[8:],
    "accented_suffix": lambda text: text + "é",
    "no_break_space": lambda text: text[:8] + " " + text[8:],
}


def _png_base64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")

    return base64.b64encode(buffer.getvalue()).decode()


def _gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )

    return FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )


@pytest.mark.parametrize("decoration", list(NON_ASCII_DECORATIONS))
def test_typed_base64_with_non_ascii_character_is_refused(
    legacy_client, fake_stat, decoration
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    client = legacy_client(_gateway())
    value = NON_ASCII_DECORATIONS[decoration](_png_base64())

    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": value},
        },
    )

    assert response.status_code == 400
    assert response.json() == MALFORMED


@pytest.mark.parametrize("decoration", list(NON_ASCII_DECORATIONS))
def test_raw_body_base64_with_non_ascii_character_is_refused(
    legacy_client, fake_stat, decoration
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    client = legacy_client(_gateway())
    value = NON_ASCII_DECORATIONS[decoration](_png_base64())

    response = client.post(
        "/ds/1?api_key=k",
        content=value.encode("utf-8"),
        headers={"content-type": "text/plain"},
    )

    assert response.status_code == 400
    assert response.json() == MALFORMED
