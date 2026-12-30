import json

import pytest
import requests

from inference_server import configuration
from inference_server.workflows import definition_cache, host
from inference_server.workflows.redis_cache import RedisWorkflowsCache
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.workflows.test_redis_cache import FakeRedis, LockNotOwned

SPECIFICATION = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}
CACHED_SPECIFICATION = {**SPECIFICATION, "id": "wf-internal"}
PLATFORM_PAYLOAD = json.dumps(
    {
        "workflow": {
            "id": "wf-internal",
            "config": json.dumps({"specification": SPECIFICATION}),
        }
    }
).encode()

UNPINNED_KEY_A = (
    "workflow_definition:v2:"
    "25c89f89901406bcf44fa507bc6eb23c8bffffaddc98f4081ce45935e8366b05:"
    "a06c989bdf6db0c386bcc5a2f5db7e241796fba8861c9276ed571ac396150a5d"
)
UNPINNED_KEY_B = (
    "workflow_definition:v2:"
    "25c89f89901406bcf44fa507bc6eb23c8bffffaddc98f4081ce45935e8366b05:"
    "3496e96ea2e6ea1186422dceef3668032b7730acdcbca5af5f3cacc5d1afbb52"
)
UNPINNED_NO_KEY = (
    "workflow_definition:v2:"
    "25c89f89901406bcf44fa507bc6eb23c8bffffaddc98f4081ce45935e8366b05:"
    "cedf8cfe6a81077bee33fc8f55a395e10be4a9eed0a656f786f4898af02521f7"
)
NONE_STRING_KEY_A = (
    "workflow_definition:v2:"
    "d12f61fc81db572f976c6370a88031179a52d2011fc23e582620cbe08842a218:"
    "a06c989bdf6db0c386bcc5a2f5db7e241796fba8861c9276ed571ac396150a5d"
)
UNPINNED_SINGLE_TENANT = (
    "workflow_definition:v2:"
    "25c89f89901406bcf44fa507bc6eb23c8bffffaddc98f4081ce45935e8366b05"
)
NONE_STRING_SINGLE_TENANT = (
    "workflow_definition:v2:"
    "d12f61fc81db572f976c6370a88031179a52d2011fc23e582620cbe08842a218"
)

SAVED_WORKFLOW_ROUTES = [
    ("/ws/workflows/wf", {"inputs": {"x": 1}}),
    ("/ws/workflows/wf/describe_interface", {}),
    ("/ws/workflows/wf/describe_workload", {}),
]


def _platform_response(status_code, content):
    response = requests.Response()
    response.status_code = status_code
    response._content = content

    return response


@pytest.fixture
def redis_store(monkeypatch):
    client = FakeRedis()
    monkeypatch.setattr(
        host,
        "WORKFLOWS_CACHE",
        RedisWorkflowsCache(client, lock_not_owned_error=LockNotOwned),
    )
    monkeypatch.setattr(
        configuration, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", False
    )
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", False)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)

    return client.store


@pytest.fixture
def definition_fetches(monkeypatch):
    fetches = []

    def _request(method, url, **kwargs):
        if "/ws/workflows/wf" not in url:
            raise AssertionError(f"unexpected platform call: {url}")
        fetches.append(url)
        if "workflow_version=" in url:
            return _platform_response(404, b"{}")
        if "api_key=key-a" in url:
            return _platform_response(200, PLATFORM_PAYLOAD)
        return _platform_response(403, b"{}")

    monkeypatch.setattr(host, "_platform_request", _request)

    return fetches


def _definition_keys(store):
    return sorted(key for key in store if key.startswith("workflow_definition:"))


def _run(client, api_key, **fields):
    return client.post(
        "/ws/workflows/wf", json={"api_key": api_key, "inputs": {"x": 1}, **fields}
    )


@pytest.mark.parametrize(
    "api_key,workflow_version_id,expected_key",
    [
        ("key-a", None, UNPINNED_KEY_A),
        ("key-a", "", UNPINNED_KEY_A),
        ("key-b", None, UNPINNED_KEY_B),
        ("local", None, UNPINNED_NO_KEY),
        (None, None, UNPINNED_NO_KEY),
        ("", None, UNPINNED_NO_KEY),
        ("key-a", "None", NONE_STRING_KEY_A),
    ],
)
def test_ephemeral_key_matches_the_legacy_tenant_key(
    monkeypatch, api_key, workflow_version_id, expected_key
):
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", False)

    key = definition_cache.ephemeral_cache_key(
        "ws", "wf", api_key=api_key, workflow_version_id=workflow_version_id
    )

    assert key == expected_key


@pytest.mark.parametrize(
    "api_key,workflow_version_id,expected_key",
    [
        ("key-a", None, UNPINNED_SINGLE_TENANT),
        ("key-b", "", UNPINNED_SINGLE_TENANT),
        ("key-a", "None", NONE_STRING_SINGLE_TENANT),
    ],
)
def test_ephemeral_key_drops_the_tenant_under_single_tenant_caching(
    monkeypatch, api_key, workflow_version_id, expected_key
):
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", True)

    key = definition_cache.ephemeral_cache_key(
        "ws", "wf", api_key=api_key, workflow_version_id=workflow_version_id
    )

    assert key == expected_key


def test_fetched_definition_is_stored_under_the_legacy_key(
    legacy_client, redis_store, definition_fetches
):
    response = _run(legacy_client(FakeGateway()), "key-a")

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert _definition_keys(redis_store) == [UNPINNED_KEY_A]
    assert json.loads(redis_store[UNPINNED_KEY_A]) == CACHED_SPECIFICATION


@pytest.mark.parametrize("path,payload", SAVED_WORKFLOW_ROUTES)
def test_entry_written_by_the_legacy_server_is_served_without_a_fetch(
    legacy_client, redis_store, definition_fetches, path, payload
):
    redis_store[UNPINNED_KEY_A] = json.dumps(CACHED_SPECIFICATION).encode()

    response = legacy_client(FakeGateway()).post(
        path, json={"api_key": "key-a", **payload}
    )

    assert response.status_code == 200, response.text
    assert definition_fetches == []


def test_local_key_reads_the_entry_without_a_tenant_key(
    legacy_client, redis_store, definition_fetches
):
    redis_store[UNPINNED_NO_KEY] = json.dumps(CACHED_SPECIFICATION).encode()

    response = _run(legacy_client(FakeGateway()), "local")

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert definition_fetches == []


def test_another_key_is_not_served_from_the_first_keys_entry(
    legacy_client, redis_store, definition_fetches
):
    client = legacy_client(FakeGateway())

    first = _run(client, "key-a")
    second = _run(client, "key-b")

    assert first.status_code == 200, first.text
    assert second.status_code == 403, second.text
    assert len(definition_fetches) == 2


def test_single_tenant_cache_serves_another_key_from_the_first_keys_entry(
    legacy_client, redis_store, definition_fetches, monkeypatch
):
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", True)
    client = legacy_client(FakeGateway())

    first = _run(client, "key-a")
    second = _run(client, "key-b")

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.json()["outputs"] == [{"y": 1}]
    assert len(definition_fetches) == 1
    assert _definition_keys(redis_store) == [UNPINNED_SINGLE_TENANT]


def test_version_string_none_is_fetched_rather_than_served_from_the_latest(
    legacy_client, redis_store, definition_fetches
):
    client = legacy_client(FakeGateway())

    latest = _run(client, "key-a")
    pinned = _run(client, "key-a", workflow_version_id="None")

    assert latest.status_code == 200, latest.text
    assert pinned.status_code == 404, pinned.text
    assert len(definition_fetches) == 2
    assert "workflow_version=None" in definition_fetches[1]


def test_empty_version_is_served_from_the_latest_entry(
    legacy_client, redis_store, definition_fetches
):
    client = legacy_client(FakeGateway())

    latest = _run(client, "key-a")
    unpinned = _run(client, "key-a", workflow_version_id="")

    assert latest.status_code == 200, latest.text
    assert unpinned.status_code == 200, unpinned.text
    assert unpinned.json()["outputs"] == [{"y": 1}]
    assert len(definition_fetches) == 1
