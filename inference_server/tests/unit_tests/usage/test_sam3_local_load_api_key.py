import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway

INTERACTIVE_MODEL_ID = "sam3/sam3_interactive"
CORE_MODEL_ID = "sam3/sam3_final"
FINE_TUNED_MODEL_ID = "my-project/3"


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")

    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _text_prediction():
    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True

    return [{"prompt_index": 0, "masks": masks, "scores": [0.8]}]


def _embed_call():
    gateway = FakeGateway(
        predictions={
            (CORE_MODEL_ID, "embed_images"): [SimpleNamespace(image_hash="server-hash")]
        },
        model_info={CORE_MODEL_ID: {"actions": {"embed_images": {}}}},
    )

    return gateway, "/sam3/embed_image", {"image": _image()}, CORE_MODEL_ID


def _visual_call():
    prediction = SimpleNamespace(
        masks=np.zeros((1, 1, 6, 8), dtype=np.float32),
        scores=np.array([0.9]),
        logits=np.zeros((1, 1, 256, 256), dtype=np.float32),
    )
    gateway = FakeGateway(
        predictions={(CORE_MODEL_ID, "segment_with_visual_prompts"): [prediction]},
        model_info={CORE_MODEL_ID: {"actions": {"segment_with_visual_prompts": {}}}},
    )
    body = {"image": _image(), "format": "binary"}

    return gateway, "/sam3/visual_segment", body, CORE_MODEL_ID


def _concept_call(model_id):
    gateway = FakeGateway(
        predictions={(model_id, "segment_with_text_prompts"): _text_prediction()},
        model_info={model_id: {"actions": {"segment_with_text_prompts": {}}}},
    )
    body = {"image": _image(), "model_id": model_id, "prompts": [{"text": "cat"}]}

    return gateway, "/sam3/concept_segment", body, model_id


CALLS = {
    "embed_image": _embed_call,
    "visual_segment": _visual_call,
    "concept_segment": lambda: _concept_call(CORE_MODEL_ID),
    "concept_segment_fine_tuned": lambda: _concept_call(FINE_TUNED_MODEL_ID),
}
CORE_CALLS = ["embed_image", "visual_segment", "concept_segment"]


@pytest.fixture(autouse=True)
def _local_sam3(monkeypatch):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    monkeypatch.setattr(configuration, "SAM3_FINE_TUNED_MODELS_ENABLED", True)
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)


@pytest.fixture
def stat_gate(usage_client, key_gated_stat):
    key_gated_stat.task_type = "instance-segmentation"

    return key_gated_stat


@pytest.fixture
def cache_auth(monkeypatch):
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", True
    )


@pytest.fixture
def env_key(monkeypatch):
    def _set(value):
        monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", value)

    return _set


def _post(usage_client, call_name, *, body_key=None, query_key=None, header_key=None):
    gateway, path, body, model_id = CALLS[call_name]()
    if body_key is not None:
        body["api_key"] = body_key
    url = path if query_key is None else f"{path}?api_key={query_key}"
    headers = {} if header_key is None else {"Authorization": f"Bearer {header_key}"}

    response = usage_client(gateway).post(url, json=body, headers=headers)

    assert response.status_code == 200, response.text

    return gateway, model_id


def _load_keys(gateway, model_id):
    loads = [call for call in gateway.calls if call[0] == "ensure_loaded"]
    assert len(loads) >= 2
    assert {call[1] for call in loads} == {model_id}
    keys = {call[2] for call in loads}

    return keys


def _stat_keys(stat_gate, model_id):
    keys = [api_key for stat_model_id, api_key in stat_gate.calls]
    assert {stat_model_id for stat_model_id, _ in stat_gate.calls} == {model_id}

    return keys


def _row_keys(usage_collector):
    keys = {
        category: [
            row["api_key"]
            for row in usage_collector.rows
            if row["category"] == category
        ]
        for category in ("request", "model")
    }

    return keys


@pytest.mark.parametrize("call_name", list(CALLS))
def test_body_only_key_checks_access_without_a_key_and_loads_with_server_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key, call_name
):
    env_key("env-key")

    gateway, model_id = _post(usage_client, call_name, body_key="body-key")

    assert _stat_keys(stat_gate, model_id) == [None]
    assert _load_keys(gateway, model_id) == {"env-key"}
    assert _row_keys(usage_collector) == {
        "request": ["body-key"],
        "model": ["body-key"],
    }


@pytest.mark.parametrize("call_name", list(CALLS))
def test_body_only_key_without_server_key_loads_without_a_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key, call_name
):
    env_key(None)

    gateway, model_id = _post(usage_client, call_name, body_key="body-key")

    assert _stat_keys(stat_gate, model_id) == [None]
    assert _load_keys(gateway, model_id) == {""}
    assert _row_keys(usage_collector) == {
        "request": ["body-key"],
        "model": ["body-key"],
    }


@pytest.mark.parametrize("call_name", list(CALLS))
def test_body_only_key_is_refused_when_access_without_a_key_is_denied(
    usage_client, usage_collector, stat_gate, cache_auth, env_key, call_name
):
    env_key("env-key")
    stat_gate.denied_keys.add(None)
    gateway, path, body, model_id = CALLS[call_name]()
    body["api_key"] = "body-key"

    response = usage_client(gateway).post(path, json=body)

    assert response.status_code == 401, response.text
    assert [call for call in gateway.calls if call[0] == "ensure_loaded"] == []
    assert _row_keys(usage_collector)["request"] == ["body-key"]


@pytest.mark.parametrize("call_name", list(CALLS))
@pytest.mark.parametrize(
    "keys,expected",
    [
        ({"query_key": "query-key"}, "query-key"),
        ({"header_key": "header-key"}, "header-key"),
        ({"body_key": "body-key", "query_key": "query-key"}, "query-key"),
        ({"body_key": "body-key", "header_key": "header-key"}, "header-key"),
    ],
)
def test_query_or_header_key_checks_access_loads_and_is_billed(
    usage_client,
    usage_collector,
    stat_gate,
    cache_auth,
    env_key,
    call_name,
    keys,
    expected,
):
    env_key("env-key")

    gateway, model_id = _post(usage_client, call_name, **keys)

    assert _stat_keys(stat_gate, model_id) == [expected]
    assert _load_keys(gateway, model_id) == {expected}
    assert _row_keys(usage_collector) == {"request": [expected], "model": [expected]}


@pytest.mark.parametrize("call_name", list(CALLS))
def test_request_without_key_checks_access_without_a_key_and_bills_server_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key, call_name
):
    env_key("env-key")

    gateway, model_id = _post(usage_client, call_name)

    assert _stat_keys(stat_gate, model_id) == [None]
    assert _load_keys(gateway, model_id) == {"env-key"}
    assert _row_keys(usage_collector) == {"request": ["env-key"], "model": ["env-key"]}


@pytest.mark.parametrize("call_name", CORE_CALLS)
def test_body_only_key_on_core_model_without_cache_auth_uses_server_key(
    usage_client, usage_collector, stat_gate, env_key, call_name
):
    env_key("env-key")

    gateway, model_id = _post(usage_client, call_name, body_key="body-key")

    assert _stat_keys(stat_gate, model_id) == ["env-key"]
    assert _load_keys(gateway, model_id) == {"env-key"}
    assert _row_keys(usage_collector) == {
        "request": ["body-key"],
        "model": ["body-key"],
    }


def test_body_only_key_on_fine_tuned_model_without_cache_auth_checks_without_a_key(
    usage_client, usage_collector, stat_gate, env_key
):
    env_key("env-key")

    gateway, model_id = _post(
        usage_client, "concept_segment_fine_tuned", body_key="body-key"
    )

    assert _stat_keys(stat_gate, model_id) == [None]
    assert _load_keys(gateway, model_id) == {"env-key"}
    assert _row_keys(usage_collector) == {
        "request": ["body-key"],
        "model": ["body-key"],
    }


def test_sam2_route_keeps_loading_with_body_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key
):
    env_key("env-key")
    gateway = FakeGateway(
        predictions={
            ("sam2/hiera_large", "embed"): [SimpleNamespace(image_hash="server-hash")]
        },
        model_info={"sam2/hiera_large": {"actions": {"embed": {}}}},
    )

    response = usage_client(gateway).post(
        "/sam2/embed_image", json={"image": _image(), "api_key": "body-key"}
    )

    assert response.status_code == 200, response.text
    assert _stat_keys(stat_gate, "sam2/hiera_large") == ["body-key"]
    assert _load_keys(gateway, "sam2/hiera_large") == {"body-key"}


class _EvictingGateway(FakeGateway):
    def __init__(self, gateway):
        super().__init__(gateway.predictions, gateway.model_info)
        self.reload_keys = []

    async def ensure_loaded(self, model_id, instance="", api_key="", device=""):
        if any(call[0] == "ensure_loaded" for call in self.calls):
            self.loaded.pop(model_id, None)
            self.reload_keys.append(api_key)
        return await super().ensure_loaded(model_id, instance, api_key, device)


@pytest.mark.parametrize("call_name", list(CALLS))
def test_reload_after_eviction_uses_load_key_and_bills_body_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key, call_name
):
    env_key("env-key")
    fake, path, body, model_id = CALLS[call_name]()
    gateway = _EvictingGateway(fake)
    body["api_key"] = "body-key"

    response = usage_client(gateway).post(path, json=body)

    assert response.status_code == 200, response.text
    assert gateway.reload_keys == ["env-key"]
    assert _load_keys(gateway, model_id) == {"env-key"}
    assert _row_keys(usage_collector) == {
        "request": ["body-key"],
        "model": ["body-key"],
    }


def _post_twice(usage_client, stat_gate):
    stat_gate.denied_keys.add(None)
    gateway, path, body, _ = _concept_call(FINE_TUNED_MODEL_ID)
    client = usage_client(gateway)

    first = client.post(f"{path}?api_key=query-key", json=body)
    second = client.post(path, json=dict(body, api_key="body-key"))

    assert first.status_code == 200, first.text

    return second


def test_loaded_fine_tuned_model_without_cache_auth_serves_body_only_key(
    usage_client, usage_collector, stat_gate, env_key
):
    env_key("env-key")

    second = _post_twice(usage_client, stat_gate)

    assert second.status_code == 200, second.text
    assert [key for _, key in stat_gate.calls] == ["query-key", "body-key"]
    assert _row_keys(usage_collector)["request"] == ["query-key", "body-key"]


def test_loaded_fine_tuned_model_with_cache_auth_refuses_body_only_key(
    usage_client, usage_collector, stat_gate, cache_auth, env_key
):
    env_key("env-key")

    second = _post_twice(usage_client, stat_gate)

    assert second.status_code == 401, second.text
    assert [key for _, key in stat_gate.calls] == ["query-key", None]


def test_cold_fine_tuned_model_without_cache_auth_refuses_anonymous_body_only_key(
    usage_client, usage_collector, stat_gate, env_key
):
    env_key("env-key")
    stat_gate.denied_keys.add(None)
    gateway, path, body, _ = _concept_call(FINE_TUNED_MODEL_ID)

    response = usage_client(gateway).post(path, json=dict(body, api_key="body-key"))

    assert response.status_code == 401, response.text
    assert [key for _, key in stat_gate.calls] == [None]
    assert [call for call in gateway.calls if call[0] == "ensure_loaded"] == []


@pytest.mark.parametrize(
    "call_names",
    [("concept_segment", "visual_segment"), ("visual_segment", "concept_segment")],
)
def test_text_and_interactive_requests_share_one_model_and_bill_their_own_id(
    usage_client, usage_collector, stat_gate, call_names
):
    calls = {name: CALLS[name]() for name in call_names}
    gateway = FakeGateway(
        predictions={
            key: value
            for fake, *_ in calls.values()
            for key, value in fake.predictions.items()
        },
        model_info={
            CORE_MODEL_ID: {
                "actions": {
                    "segment_with_text_prompts": {},
                    "segment_with_visual_prompts": {},
                }
            }
        },
    )
    client = usage_client(gateway)
    requested = {
        "concept_segment": CORE_MODEL_ID,
        "visual_segment": INTERACTIVE_MODEL_ID,
    }

    for name, (_, path, body, _) in calls.items():
        response = client.post(path, json=body)
        assert response.status_code == 200, response.text
        assert response.headers["X-Model-Id"] == requested[name]

    assert list(gateway.loaded) == [CORE_MODEL_ID]
    assert [
        row["resource_id"] for row in usage_collector.rows if row["category"] == "model"
    ] == [requested[name] for name in call_names]
    assert {
        row["model_id"] for row in client.get("/model/registry").json()["models"]
    } == {CORE_MODEL_ID, INTERACTIVE_MODEL_ID}
