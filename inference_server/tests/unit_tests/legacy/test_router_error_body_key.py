import pytest

from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import (
    _image,
    _owlv2_client,
    sam3_remote,
)

_BINARY_REFUSAL = "Binary SAM3 masks are not supported in remote execution mode."


@pytest.mark.parametrize("path", ["/sam3/visual_segment", "/sam3/concept_segment"])
def test_sam3_remote_binary_refusal_is_501_with_detail_key(
    legacy_client, sam3_remote, path
):
    sam3_remote(body={})
    r = legacy_client(FakeGateway()).post(
        path,
        json={"image": _image(), "prompts": [{"text": "cat"}], "format": "binary"},
    )
    assert r.status_code == 501, r.text
    assert r.json() == {"detail": _BINARY_REFUSAL}


def test_owlv2_text_request_with_non_owlv2_model_is_400_with_detail_key(
    monkeypatch, fake_stat
):
    fake_stat["workspace/some-yolo"] = (
        "object-detection",
        "infer",
        "yolov8",
        "yolov8n",
    )
    gw = FakeGateway()
    r = _owlv2_client(monkeypatch, fake_stat, gw).post(
        "/owlv2/infer",
        json={
            "image": _image(),
            "model_id": "workspace/some-yolo",
            "text": ["a"],
        },
    )
    assert r.status_code == 400, r.text
    assert r.json() == {"detail": "Expected an OWLv2 model."}
    assert [c for c in gw.calls if c[0] == "infer"] == []
