import re
import uuid

import pytest

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway


@pytest.mark.parametrize(
    "incoming",
    [
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        "00000000-0000-0000-0000-000000000000",
        "{6ba7b810-9dad-11d1-80b4-00c04fd430c8}",
    ],
)
def test_non_v4_uuid_correlation_id_is_replaced_when_logging_is_disabled(
    legacy_client, monkeypatch, incoming
):
    monkeypatch.setattr(configuration, "API_LOGGING_ENABLED", False)
    client = legacy_client(FakeGateway())

    response = client.get("/v2/server/health", headers={"X-Request-ID": incoming})

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])
    assert response.headers.get_list("x-request-id") == [
        response.headers["X-Request-ID"]
    ]


@pytest.mark.parametrize("form", ["{}", "urn:uuid:{}", "{{{}}}"])
def test_v4_uuid_correlation_id_is_kept_when_logging_is_disabled(
    legacy_client, monkeypatch, form
):
    monkeypatch.setattr(configuration, "API_LOGGING_ENABLED", False)
    client = legacy_client(FakeGateway())
    incoming = form.format(uuid.uuid4())

    response = client.get("/v2/server/health", headers={"X-Request-ID": incoming})

    assert response.headers["X-Request-ID"] == incoming
