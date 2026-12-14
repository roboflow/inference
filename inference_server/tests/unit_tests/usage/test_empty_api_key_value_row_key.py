import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
import requests_mock
from PIL import Image

from inference_models.weights_providers import roboflow as roboflow_provider
from inference_server import configuration
from inference_server.framework import model_stat
from inference_server.gateway import ModelManagerGateway
from inference_server.usage.collector import UsageCollector
from tests.unit_tests.legacy.conftest import FakeGateway

FORM_CONTENT_TYPE = {"Content-Type": "application/x-www-form-urlencoded"}
HEADER = {"Authorization": "Bearer header-key"}
KNOWN_KEYS = ("body-key", "header-key", "env-key", "query-key", "other-key")
INTERACTIVE_SAM3_MODEL_ID = "sam3/sam3_interactive"
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}
REGISTRY_ANSWER = {
    "modelMetadata": {
        "type": "external-model-metadata-v1",
        "modelId": "ds/1",
        "modelArchitecture": "yolov8",
        "modelVariant": "yolov8-n",
        "taskType": "object-detection",
        "modelPackages": [],
    }
}

REGISTRY_LOOKUPS = {
    "get_one_page_of_model_metadata": roboflow_provider.get_one_page_of_model_metadata,
    "_get_model_stat": model_stat._get_model_stat,
}


class AdmittedRows:
    def __init__(self):
        self.collector = UsageCollector()

    def record_usage(self, **row):
        self.collector.record_usage(**row)

    def flush(self):
        pass

    def stop(self, timeout=None):
        return True

    def keys(self):
        keys = {"request": [], "model": []}
        for api_key, row in self._rows():
            if row["category"] in keys:
                keys[row["category"]].append(api_key)

        return keys

    def model_frames(self):
        frames = {
            api_key: row["processed_frames"]
            for api_key, row in self._rows()
            if row["category"] == "model"
        }

        return frames

    def _rows(self):
        names = {
            self.collector._delivery.register_api_key(key): key for key in KNOWN_KEYS
        }
        rows = [
            (names[api_key_hash], row)
            for api_key_hash, keyed_rows in self.collector._usage.items()
            for row in keyed_rows.values()
        ]

        return rows


class _ResidentModels:
    executor = None

    def __init__(self):
        self.loaded = set()

    def __contains__(self, key):
        return key in self.loaded

    def load(self, key, api_key, **kwargs):
        self.loaded.add(key)

    def unload(self, key):
        self.loaded.discard(key)

    def stats(self):
        return {"models": []}

    def shutdown(self):
        pass


class _ResidentModelGateway(FakeGateway):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.models = _ResidentModels()
        self.manager_gateway = ModelManagerGateway(self.models)

    async def ensure_loaded(self, model_id, instance="", api_key="", device=""):
        await super().ensure_loaded(model_id, instance, api_key, device)
        result = await self.manager_gateway.ensure_loaded(
            model_id, instance, api_key, device
        )

        return result

    def load_api_key(self, model_id, instance=""):
        api_key = self.manager_gateway.load_api_key(model_id, instance)

        return api_key


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")

    return buf.getvalue()


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _detection_gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway


def _clip_gateway():
    gateway = FakeGateway(
        predictions={("clip/ViT-B-16", "embed_text"): np.array([[1.0, 2.0]])},
        model_info={"clip/ViT-B-16": {"actions": {"embed_text": {}}}},
    )

    return gateway


def _load_keys(gateway):
    keys = {entry[2] for entry in gateway.calls if entry[0] == "ensure_loaded"}

    return keys


@pytest.fixture(autouse=True)
def _keys_from_every_channel(monkeypatch):
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")


@pytest.fixture
def lookup_keys(fake_stat, monkeypatch):
    keys = []
    for name, lookup in REGISTRY_LOOKUPS.items():
        monkeypatch.setattr(model_stat, name, lookup)

    def _answer(request, context):
        authorization = request.headers.get("Authorization")
        keys.append(None if authorization is None else authorization.split()[-1])

        return REGISTRY_ANSWER

    with requests_mock.Mocker() as mocker:
        mocker.get(requests_mock.ANY, json=_answer)
        yield keys


@pytest.fixture
def admitted(monkeypatch):
    rows = AdmittedRows()
    monkeypatch.setattr("inference_server.app._start_usage_collector", lambda: rows)

    return rows


@pytest.fixture
def client(legacy_client, admitted, lookup_keys):
    return legacy_client


def _post_catch_all(client, gateway, query, headers):
    response = client(gateway).post(
        f"/ds/1{query}",
        content=base64.b64encode(_jpeg()),
        headers={**FORM_CONTENT_TYPE, **headers},
    )

    return response


def test_catch_all_empty_query_key_looks_up_keyless_loads_with_server_key_bills_header(
    client, admitted, lookup_keys
):
    gateway = _detection_gateway()

    response = _post_catch_all(client, gateway, "?api_key=", HEADER)

    assert response.status_code == 200, response.text
    assert lookup_keys == [None]
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": ["header-key"], "model": ["env-key"]}


def test_catch_all_without_query_key_is_unchanged(client, admitted, lookup_keys):
    gateway = _detection_gateway()

    response = _post_catch_all(client, gateway, "", HEADER)

    assert response.status_code == 200, response.text
    assert lookup_keys == ["header-key"]
    assert _load_keys(gateway) == {"header-key"}
    assert admitted.keys() == {"request": ["header-key"], "model": ["header-key"]}


def test_lmm_empty_query_key_looks_up_keyless_loads_with_server_key_bills_header(
    client, admitted, lookup_keys
):
    gateway = _detection_gateway()

    response = client(gateway).post(
        "/infer/lmm?api_key=",
        json={"model_id": "ds/1", "api_key": "body-key", "image": _image()},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert lookup_keys == [None]
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": ["header-key"], "model": ["env-key"]}


def test_lmm_empty_query_key_without_header_bills_no_request_row(
    client, admitted, lookup_keys
):
    gateway = _detection_gateway()

    response = client(gateway).post(
        "/infer/lmm?api_key=",
        json={"model_id": "ds/1", "api_key": "body-key", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert lookup_keys == [None]
    assert admitted.keys() == {"request": [], "model": ["env-key"]}


def test_infer_route_empty_body_key_without_header_bills_only_the_model_row(
    client, admitted, lookup_keys
):
    gateway = _detection_gateway()

    response = client(gateway).post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert lookup_keys == [None]
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": [], "model": ["env-key"]}


def test_infer_route_ignoring_an_empty_query_key_uses_the_body_key(
    client, admitted, lookup_keys
):
    gateway = _detection_gateway()

    response = client(gateway).post(
        "/infer/object_detection?api_key=",
        json={"model_id": "ds/1", "api_key": "body-key", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert lookup_keys == ["body-key"]
    assert _load_keys(gateway) == {"body-key"}
    assert admitted.keys() == {"request": ["body-key"], "model": ["body-key"]}


def test_infer_route_without_key_is_unchanged(client, admitted, lookup_keys):
    gateway = _detection_gateway()

    response = client(gateway).post(
        "/infer/object_detection", json={"model_id": "ds/1", "image": _image()}
    )

    assert response.status_code == 200, response.text
    assert lookup_keys == ["env-key"]
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": ["env-key"], "model": ["env-key"]}


def test_core_model_empty_query_key_keeps_and_bills_the_body_key(client, admitted):
    gateway = _clip_gateway()

    response = client(gateway).post(
        "/clip/embed_text?api_key=",
        json={"text": "hello", "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"body-key"}
    assert admitted.keys() == {"request": ["body-key"], "model": ["body-key"]}


def test_core_model_empty_query_key_without_body_key_loads_with_server_key(
    client, admitted
):
    gateway = _clip_gateway()

    response = client(gateway).post(
        "/clip/embed_text?api_key=", json={"text": "hello"}, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": ["header-key"], "model": ["env-key"]}


def test_core_model_without_query_key_is_unchanged(client, admitted):
    gateway = _clip_gateway()

    response = client(gateway).post(
        "/clip/embed_text",
        json={"text": "hello", "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"header-key"}
    assert admitted.keys() == {"request": ["header-key"], "model": ["header-key"]}


def test_local_sam3_empty_query_key_loads_with_server_key_bills_the_body_key(
    client, admitted, monkeypatch
):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    gateway = FakeGateway(
        predictions={
            (INTERACTIVE_SAM3_MODEL_ID, "embed_images"): [
                SimpleNamespace(image_hash="server-hash")
            ]
        },
        model_info={INTERACTIVE_SAM3_MODEL_ID: {"actions": {"embed_images": {}}}},
    )

    response = client(gateway).post(
        "/sam3/embed_image?api_key=",
        json={"image": _image(), "api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert _load_keys(gateway) == {"env-key"}
    assert admitted.keys() == {"request": ["body-key"], "model": ["body-key"]}


def test_workflow_run_with_empty_body_key_bills_no_request_row(client, admitted):
    response = client(FakeGateway()).post(
        "/workflows/run",
        json={"specification": PASSTHROUGH_WF, "inputs": {"x": 1}, "api_key": ""},
    )

    assert response.status_code == 200, response.text
    assert admitted.keys()["request"] == []


@pytest.mark.parametrize("headers", [{}, HEADER])
@pytest.mark.parametrize(
    "path,body,settings",
    [
        (
            "/sam3/embed_image",
            {"image": _image()},
            {"SAM3_EXEC_MODE": "remote"},
        ),
        (
            "/sam3/concept_segment",
            {"image": _image(), "model_id": "my-project/3", "prompts": [{"text": "a"}]},
            {"SAM3_FINE_TUNED_MODELS_ENABLED": False},
        ),
        ("/grounding_dino/infer", {"image": _image(), "text": []}, {}),
    ],
)
def test_refusal_before_the_model_is_resolved_bills_the_body_key(
    client, admitted, monkeypatch, headers, path, body, settings
):
    for name, value in settings.items():
        monkeypatch.setattr(configuration, name, value)

    response = client(FakeGateway()).post(
        f"{path}?api_key=", json={**body, "api_key": "body-key"}, headers=headers
    )

    assert response.status_code == 501, response.text
    assert admitted.keys()["request"] == ["body-key"]


def _resident_detection_gateway():
    gateway = _ResidentModelGateway(
        predictions=_detection_gateway().predictions,
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway


@pytest.mark.parametrize("server_key", ["env-key", None])
def test_keyless_request_on_a_resident_model_bills_the_key_it_was_loaded_with(
    client, admitted, monkeypatch, server_key
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", server_key)
    gateway = _resident_detection_gateway()

    loading = _post_catch_all(client, gateway, "?api_key=query-key", {})
    keyless = _post_catch_all(client, gateway, "?api_key=", {})

    assert loading.status_code == 200, loading.text
    assert keyless.status_code == 200, keyless.text
    assert admitted.model_frames() == {"query-key": 2}
    assert admitted.keys()["request"] == ["query-key"]


def test_keyless_request_after_a_reload_bills_the_key_of_the_reload(
    client, admitted, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)
    gateway = _resident_detection_gateway()
    client_for = client(gateway)

    def _post(query):
        response = client_for.post(
            f"/ds/1{query}",
            content=base64.b64encode(_jpeg()),
            headers=FORM_CONTENT_TYPE,
        )
        assert response.status_code == 200, response.text

    _post("?api_key=query-key")
    gateway.models.unload("ds/1")
    _post("?api_key=other-key")
    _post("?api_key=")

    assert admitted.model_frames() == {"query-key": 1, "other-key": 2}
