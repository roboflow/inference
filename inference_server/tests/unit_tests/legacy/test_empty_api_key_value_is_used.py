import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway

FORM_CONTENT_TYPE = {"Content-Type": "application/x-www-form-urlencoded"}
HEADER = {"Authorization": "Bearer header-key"}
INTERACTIVE_SAM3_MODEL_ID = "sam3/sam3_interactive"


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")

    return buf.getvalue()


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _det():
    return SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )


def _detection_gateway():
    return FakeGateway(
        predictions={("ds/1", "infer"): _det()},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )


def _clip_gateway():
    return FakeGateway(
        predictions={("clip/ViT-B-16", "embed_text"): np.array([[1.0, 2.0]])},
        model_info={"clip/ViT-B-16": {"actions": {"embed_text": {}}}},
    )


def _load_keys(gateway, call="ensure_loaded"):
    keys = {entry[2] for entry in gateway.calls if entry[0] == call}

    return keys


def _infer_calls(gateway):
    calls = [entry for entry in gateway.calls if entry[0] == "infer"]

    return calls


@pytest.fixture(autouse=True)
def _keys_from_every_channel(monkeypatch):
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")


@pytest.fixture
def private_model(key_gated_stat):
    key_gated_stat.denied_keys = {None}

    return key_gated_stat


def test_catch_all_with_empty_query_key_looks_the_model_up_without_a_key(
    legacy_client, private_model
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/ds/1?api_key=",
        content=base64.b64encode(_jpeg()),
        headers={**FORM_CONTENT_TYPE, **HEADER},
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("ds/1", None)]
    assert _infer_calls(gateway) == []


def test_catch_all_without_query_key_still_uses_the_header_key(
    legacy_client, private_model
):
    response = legacy_client(_detection_gateway()).post(
        "/ds/1",
        content=base64.b64encode(_jpeg()),
        headers={**FORM_CONTENT_TYPE, **HEADER},
    )

    assert response.status_code == 200, response.text
    assert private_model.calls == [("ds/1", "header-key")]


def test_start_with_empty_query_key_looks_the_model_up_without_a_key(
    legacy_client, private_model
):
    response = legacy_client(_detection_gateway()).get(
        "/start/ds/1?api_key=", headers=HEADER
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("ds/1", None)]


def test_infer_route_with_empty_body_key_looks_the_model_up_without_a_key(
    legacy_client, private_model
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "", "image": _image()},
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("ds/1", None)]
    assert _infer_calls(gateway) == []


def test_infer_route_with_empty_body_key_uses_the_header_key(
    legacy_client, private_model
):
    response = legacy_client(_detection_gateway()).post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "", "image": _image()},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert private_model.calls == [("ds/1", "header-key")]


def test_infer_route_ignores_an_empty_query_key(legacy_client, private_model):
    response = legacy_client(_detection_gateway()).post(
        "/infer/object_detection?api_key=",
        json={"model_id": "ds/1", "api_key": "body-key", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert private_model.calls == [("ds/1", "body-key")]


def test_infer_route_without_key_still_uses_the_server_key(
    legacy_client, private_model
):
    response = legacy_client(_detection_gateway()).post(
        "/infer/object_detection", json={"model_id": "ds/1", "image": _image()}
    )

    assert response.status_code == 200, response.text
    assert private_model.calls == [("ds/1", "env-key")]


@pytest.mark.parametrize(
    "path,body,model_id",
    [
        ("/infer/embeddings", {"model_id": "ds/1", "image": _image()}, "ds/1"),
        ("/infer/lmm", {"model_id": "ds/1", "image": _image()}, "ds/1"),
        ("/infer/lmm/ds/1", {"model_id": "ds/1", "image": _image()}, "ds/1"),
        ("/infer/depth-estimation", {"image": _image()}, "depth-anything-v2/small"),
        (
            "/infer/depth-estimation/ds/1",
            {"image": _image()},
            "ds/1",
        ),
        (
            "/infer/action_recognition",
            {
                "model_id": "ds/1",
                "video": {"type": "url", "value": "https://example.com/clip.mp4"},
            },
            "ds/1",
        ),
    ],
)
def test_empty_query_key_overrides_the_body_and_header_keys(
    legacy_client, private_model, path, body, model_id
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        f"{path}?api_key=", json={**body, "api_key": "body-key"}, headers=HEADER
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [(model_id, None)]
    assert _infer_calls(gateway) == []


def test_empty_query_key_on_lmm_without_header_overrides_the_body_key(
    legacy_client, private_model
):
    response = legacy_client(_detection_gateway()).post(
        "/infer/lmm?api_key=",
        json={"model_id": "ds/1", "image": _image(), "api_key": "body-key"},
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("ds/1", None)]


def test_lmm_without_query_key_still_uses_the_header_key(legacy_client, private_model):
    legacy_client(_detection_gateway()).post(
        "/infer/lmm",
        json={"model_id": "ds/1", "image": _image(), "api_key": "body-key"},
        headers=HEADER,
    )

    assert private_model.calls == [("ds/1", "header-key")]


def test_core_model_with_empty_query_key_keeps_the_body_key(legacy_client, fake_stat):
    gateway = _clip_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_text?api_key=",
        json={"text": "hello", "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"body-key"}


def test_core_model_with_empty_query_key_and_no_body_key_uses_the_server_key(
    legacy_client, fake_stat
):
    gateway = _clip_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_text?api_key=", json={"text": "hello"}, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"env-key"}


def test_core_model_with_empty_body_key_uses_the_header_key(legacy_client, fake_stat):
    gateway = _clip_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_text", json={"text": "hello", "api_key": ""}, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"header-key"}


def test_core_model_with_empty_body_key_and_no_header_loads_with_the_server_key(
    legacy_client, fake_stat
):
    gateway = _clip_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_text", json={"text": "hello", "api_key": ""}
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"env-key"}


def test_core_model_without_query_key_still_prefers_the_header_key(
    legacy_client, fake_stat
):
    gateway = _clip_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_text",
        json={"text": "hello", "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"header-key"}


def test_ocr_with_empty_query_key_keeps_the_body_key(legacy_client, fake_stat):
    gateway = FakeGateway(
        predictions={("trocr/trocr-base-printed", "infer"): ["hi"]},
        model_info={"trocr/trocr-base-printed": {"actions": {"infer": {}}}},
    )

    response = legacy_client(gateway).post(
        "/ocr/trocr?api_key=",
        json={"image": _image(), "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"body-key"}


def test_sam_with_empty_query_key_keeps_the_body_key(legacy_client, fake_stat):
    gateway = FakeGateway(
        predictions={
            ("sam2/hiera_large", "embed"): [SimpleNamespace(image_hash="server-hash")]
        },
        model_info={"sam2/hiera_large": {"actions": {"embed": {}}}},
    )

    response = legacy_client(gateway).post(
        "/sam2/embed_image?api_key=",
        json={"image": _image(), "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"body-key"}


def test_local_sam3_with_empty_query_key_checks_without_a_key_and_loads_with_server_key(
    legacy_client, key_gated_stat, monkeypatch
):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", True
    )
    key_gated_stat.task_type = "instance-segmentation"
    gateway = FakeGateway(
        predictions={
            (INTERACTIVE_SAM3_MODEL_ID, "embed_images"): [
                SimpleNamespace(image_hash="server-hash")
            ]
        },
        model_info={INTERACTIVE_SAM3_MODEL_ID: {"actions": {"embed_images": {}}}},
    )

    response = legacy_client(gateway).post(
        "/sam3/embed_image?api_key=",
        json={"image": _image(), "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert key_gated_stat.calls == [(INTERACTIVE_SAM3_MODEL_ID, None)]
    assert _load_keys(gateway) == {"env-key"}


def test_loaded_fine_tuned_sam3_with_empty_query_key_checks_the_body_key(
    legacy_client, private_model, monkeypatch
):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    monkeypatch.setattr(configuration, "SAM3_FINE_TUNED_MODELS_ENABLED", True)
    private_model.task_type = "instance-segmentation"
    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True
    gateway = FakeGateway(
        predictions={
            ("my-project/3", "segment_with_text_prompts"): [
                {"prompt_index": 0, "masks": masks, "scores": [0.8]}
            ]
        },
        model_info={"my-project/3": {"actions": {"segment_with_text_prompts": {}}}},
    )
    client = legacy_client(gateway)
    body = {"image": _image(), "model_id": "my-project/3", "prompts": [{"text": "a"}]}

    first = client.post("/sam3/concept_segment?api_key=query-key", json=body)
    second = client.post(
        "/sam3/concept_segment?api_key=",
        json={**body, "api_key": "body-key"},
        headers=HEADER,
    )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert [key for _, key in private_model.calls] == ["query-key", "body-key"]


def test_model_add_ignores_an_empty_query_key(legacy_client, private_model):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/model/add?api_key=", json={"model_id": "ds/1", "api_key": "body-key"}
    )

    assert response.status_code == 200, response.text
    assert private_model.calls == [("ds/1", "body-key")]
    assert _load_keys(gateway, "load") == {"body-key"}


def test_model_add_with_empty_body_key_looks_the_model_up_without_a_key(
    legacy_client, private_model
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/model/add", json={"model_id": "ds/1", "api_key": ""}
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("ds/1", None)]
    assert _load_keys(gateway, "load") == set()


def test_model_add_with_empty_body_key_loads_with_the_server_key(
    legacy_client, key_gated_stat
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/model/add", json={"model_id": "ds/1", "api_key": ""}
    )

    assert response.status_code == 200, response.text
    assert key_gated_stat.calls == [("ds/1", None)]
    assert _load_keys(gateway, "load") == {"env-key"}


def test_catch_all_with_empty_query_key_loads_with_the_server_key(
    legacy_client, key_gated_stat
):
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/ds/1?api_key=",
        content=base64.b64encode(_jpeg()),
        headers={**FORM_CONTENT_TYPE, **HEADER},
    )

    assert response.status_code == 200, response.text
    assert key_gated_stat.calls == [("ds/1", None)]
    assert _load_keys(gateway) == {"env-key"}


def test_catch_all_with_empty_query_key_and_no_server_key_loads_without_a_key(
    legacy_client, key_gated_stat, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)
    gateway = _detection_gateway()

    response = legacy_client(gateway).post(
        "/ds/1?api_key=",
        content=base64.b64encode(_jpeg()),
        headers={**FORM_CONTENT_TYPE, **HEADER},
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {""}


def test_failed_load_without_a_key_does_not_block_a_load_with_a_key(
    legacy_client, key_gated_stat, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)
    gateway = _detection_gateway()
    gateway.ensure_results = [("error", 1, "denied")]
    client = legacy_client(gateway)

    failed = client.post(
        "/ds/1?api_key=",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )
    served = client.post(
        "/ds/1?api_key=query-key",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )

    assert failed.status_code >= 400
    assert served.status_code == 200, served.text
    assert _load_keys(gateway) == {"", "query-key"}


def test_owlv2_with_empty_query_key_and_no_body_key_looks_up_without_a_key(
    monkeypatch, private_model
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from inference_server.legacy.bridge import LegacyModelBridge
    from inference_server.legacy.router import include_legacy_routers

    monkeypatch.setattr(configuration, "CORE_MODEL_OWLV2_ENABLED", True)
    private_model.task_type = "object-detection"
    gateway = FakeGateway()
    app = FastAPI()
    app.state.legacy_bridge = LegacyModelBridge(gateway)
    include_legacy_routers(app)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post(
        "/owlv2/infer?api_key=",
        json={"image": _image(), "model_id": "workspace/owl", "text": ["cat"]},
        headers=HEADER,
    )

    assert response.status_code == 401, response.text
    assert private_model.calls == [("workspace/owl", None)]
    assert _load_keys(gateway) == set()
