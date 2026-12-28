import logging
import traceback
import urllib.parse
from unittest.mock import patch

import pytest
import requests_mock as rm

from inference_models.errors import ModelNotFoundError
from inference_models.weights_providers import roboflow as roboflow_provider
from inference_server import configuration, gateway_resolver, platform_http
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_stat import (
    _reset_cache_for_tests,
    stat_model_details_while_checking_auth,
    stat_model_while_checking_auth,
)
from inference_server.gateway import ModelManagerGateway
from inference_server.legacy.errors import legacy_error_response
from inference_server.legacy.router import _sam3_remote_headers

DUMMY_INTERNAL_SECRET = "dummy-internal-service-secret"
EXTRA_HEADERS = '{"X-Extra-Dummy": "extra-value"}'
ARTEFACTS_HEADER = "x-enforce-internal-artefacts-urls"
CREDITS_HEADER = "x-enforce-credits-verification"
SECRET_HEADER = "X-Roboflow-Internal-Service-Secret"


@pytest.fixture(autouse=True)
def _reset_stat_cache():
    _reset_cache_for_tests()
    yield
    _reset_cache_for_tests()


@pytest.fixture
def platform_flags(monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_API_EXTRA_HEADERS", EXTRA_HEADERS)
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", False)
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", None)
    monkeypatch.delenv("INFERENCE_GATEWAY", raising=False)

    def set_flags(gcp_serverless: bool, internal_secret: bool) -> None:
        monkeypatch.setattr(configuration, "GCP_SERVERLESS", gcp_serverless)
        monkeypatch.setattr(
            configuration,
            "ROBOFLOW_INTERNAL_SERVICE_SECRET",
            DUMMY_INTERNAL_SECRET if internal_secret else None,
        )

    return set_flags


def _expected_bundle(gcp_serverless: bool, internal_secret: bool) -> dict:
    expected = {
        "X-Extra-Dummy": "extra-value",
        "x-roboflow-inference-version": configuration.SERVER_VERSION,
        "X-Allow-Chunked": "true",
    }
    if gcp_serverless:
        expected[ARTEFACTS_HEADER] = "true"
    if internal_secret:
        expected[SECRET_HEADER] = DUMMY_INTERNAL_SECRET

    return expected


FLAG_COMBINATIONS = [(False, False), (True, False), (False, True), (True, True)]


async def _weights_headers_of_one_load(gateway, model_id: str) -> dict:
    calls = []

    def _record(model_id_or_path, **kwargs):
        calls.append(kwargs)
        raise ModelNotFoundError("not here")

    try:
        with patch(
            "inference_models.models.auto_loaders.core.AutoModel.from_pretrained",
            side_effect=_record,
        ):
            result = await gateway.ensure_loaded(model_id, api_key="k")
    finally:
        await gateway.shutdown()
    assert result[0] == "error"

    return calls[0].get("weights_provider_extra_headers")


@pytest.mark.asyncio
@pytest.mark.parametrize(("gcp_serverless", "internal_secret"), FLAG_COMBINATIONS)
@pytest.mark.parametrize("model_id", ["acme/1", "pp_ocr/small-small"])
async def test_default_gateway_loads_send_the_platform_headers(
    platform_flags, gcp_serverless, internal_secret, model_id
):
    platform_flags(gcp_serverless, internal_secret)

    headers = await _weights_headers_of_one_load(
        gateway_resolver.resolve_gateway(), model_id
    )

    assert headers == _expected_bundle(gcp_serverless, internal_secret)


@pytest.mark.asyncio
async def test_default_gateway_loads_leave_credits_verification_to_the_lookup(
    platform_flags, monkeypatch
):
    platform_flags(True, True)
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", True)

    headers = await _weights_headers_of_one_load(
        gateway_resolver.resolve_gateway(), "acme/1"
    )

    assert CREDITS_HEADER not in headers
    assert headers == _expected_bundle(True, True)


@pytest.mark.asyncio
async def test_gateway_built_with_its_own_weights_headers_sends_them_unchanged(
    platform_flags,
):
    from inference_model_manager.model_manager import ModelManager

    platform_flags(True, True)
    own_headers = {"X-Own": "own-value"}

    headers = await _weights_headers_of_one_load(
        ModelManagerGateway(
            ModelManager(), load_kwargs={"weights_provider_extra_headers": own_headers}
        ),
        "acme/1",
    )

    assert headers == own_headers


def _registry_body() -> dict:
    body = {
        "modelMetadata": {
            "type": "external-model-metadata-v1",
            "modelId": "acme/1",
            "modelArchitecture": "yolov8",
            "modelVariant": "n",
            "taskType": "object-detection",
            "modelLatencyMs": 12.5,
            "modelPackages": [],
        }
    }

    return body


def _sent_headers_match(sent, expected: dict) -> bool:
    matches = all(sent.headers.get(name) == value for name, value in expected.items())

    return matches


def _flag_headers_absent(sent, gcp_serverless: bool, internal_secret: bool) -> bool:
    absent = (gcp_serverless or ARTEFACTS_HEADER not in sent.headers) and (
        internal_secret or SECRET_HEADER not in sent.headers
    )

    return absent


@pytest.mark.asyncio
@pytest.mark.parametrize(("gcp_serverless", "internal_secret"), FLAG_COMBINATIONS)
async def test_legacy_route_lookup_asks_the_stat_route_with_the_platform_headers(
    platform_flags, gcp_serverless, internal_secret
):
    platform_flags(gcp_serverless, internal_secret)

    with rm.Mocker() as mocker:
        mocker.get(
            rm.ANY,
            json={
                "modelMetadata": {
                    "modelArchitecture": "yolov8",
                    "modelVariant": "n",
                    "taskType": "object-detection",
                    "modelLatencyMs": 12.5,
                }
            },
        )
        stat = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
            allow_passthrough_ids=False,
            via_stat_route=True,
        )

    assert stat.task_type == "object-detection"
    assert stat.default_action == "infer"
    assert stat.model_architecture == "yolov8"
    assert stat.model_variant == "n"
    assert stat.model_latency_ms == 12.5
    sent = mocker.request_history[0]
    assert sent.url == (
        f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/stat"
        "?modelId=acme%2F1"
    )
    assert _sent_headers_match(
        sent,
        {
            **_expected_bundle(gcp_serverless, internal_secret),
            "Authorization": "Bearer dummy-key",
        },
    )
    assert _flag_headers_absent(sent, gcp_serverless, internal_secret)
    assert CREDITS_HEADER not in sent.headers


@pytest.mark.asyncio
async def test_stat_route_lookup_only_reads_the_fields_the_legacy_server_reads(
    platform_flags,
):
    platform_flags(False, False)

    with rm.Mocker() as mocker:
        mocker.get(
            rm.ANY,
            json={
                "modelMetadata": {
                    "modelArchitecture": "yolov8",
                    "taskType": "instance-segmentation",
                }
            },
        )
        stat = await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
            via_stat_route=True,
        )

    assert stat.task_type == "instance-segmentation"
    assert stat.model_architecture == "yolov8"
    assert stat.model_variant is None
    assert stat.model_latency_ms is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [(401, PermissionError), (404, LookupError), (500, RuntimeError)],
)
async def test_stat_route_errors_map_like_the_weights_route_errors(
    platform_flags, status_code, expected_error
):
    platform_flags(False, False)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, status_code=status_code, json={})
        with pytest.raises(expected_error):
            await stat_model_details_while_checking_auth(
                CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
                via_stat_route=True,
            )


@pytest.mark.asyncio
async def test_stat_route_answer_is_not_served_to_a_weights_route_lookup(
    platform_flags,
):
    platform_flags(False, False)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_registry_body())
        await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
            via_stat_route=True,
        )
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key")
        )

    paths = [urllib.parse.urlsplit(sent.url).path for sent in mocker.request_history]
    assert paths == ["/models/v1/external/stat", "/models/v1/external/weights"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("gcp_serverless", "internal_secret"), FLAG_COMBINATIONS)
async def test_v2_lookup_keeps_the_weights_route_and_gains_the_platform_headers(
    platform_flags, gcp_serverless, internal_secret
):
    platform_flags(gcp_serverless, internal_secret)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_registry_body())
        result = await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key")
        )

    assert result == ("object-detection", "infer")
    sent = mocker.request_history[0]
    assert sent.url == (
        f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/weights"
        "?modelId=acme%2F1"
    )
    assert _sent_headers_match(
        sent,
        {
            **_expected_bundle(gcp_serverless, internal_secret),
            "Authorization": "Bearer dummy-key",
        },
    )
    assert _flag_headers_absent(sent, gcp_serverless, internal_secret)


@pytest.mark.asyncio
async def test_v2_lookup_keeps_sending_credits_verification_when_enforced(
    platform_flags, monkeypatch
):
    platform_flags(False, False)
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", True)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_registry_body())
        await stat_model_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key")
        )

    assert mocker.request_history[0].headers.get(CREDITS_HEADER) == "true"


def _stat_answer() -> dict:
    answer = {
        "modelMetadata": {"modelArchitecture": "yolov8", "taskType": "object-detection"}
    }

    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize("verify_ssl", [True, False])
async def test_stat_route_lookup_uses_the_platform_timeout_and_tls_option(
    platform_flags, monkeypatch, verify_ssl
):
    from inference_server import platform_http

    platform_flags(False, False)
    monkeypatch.setattr(platform_http, "API_REQUEST_TIMEOUT_S", 37.0)
    monkeypatch.setattr(configuration, "ROBOFLOW_API_VERIFY_SSL", verify_ssl)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_stat_answer())
        await stat_model_details_while_checking_auth(
            CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
            via_stat_route=True,
        )

    sent = mocker.request_history[0]
    assert sent.timeout == 37.0
    assert (sent.verify is False) is (not verify_ssl)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("location", "keeps_secrets"),
    [
        ("https://elsewhere.example.com/moved", False),
        (f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/moved", True),
    ],
)
async def test_stat_route_redirect_keeps_the_secrets_on_their_origin(
    platform_flags, monkeypatch, location, keeps_secrets
):
    from inference_server.hosted.assume_identity import (
        ASSUME_IDENTITY_ACCESS_TOKEN_HEADER,
        ASSUME_IDENTITY_AUTHORISED_WORKSPACE_HEADER,
        assume_identity_authorised_workspace_db_id,
    )

    platform_flags(False, True)
    monkeypatch.setattr(
        configuration, "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", "dummy-token"
    )
    stat_url = f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/stat"
    secrets = {
        "Authorization": "Bearer dummy-key",
        SECRET_HEADER: DUMMY_INTERNAL_SECRET,
        ASSUME_IDENTITY_ACCESS_TOKEN_HEADER: "dummy-token",
        ASSUME_IDENTITY_AUTHORISED_WORKSPACE_HEADER: "dummy-workspace",
    }

    reset = assume_identity_authorised_workspace_db_id.set("dummy-workspace")
    try:
        with rm.Mocker() as mocker:
            mocker.get(stat_url, status_code=302, headers={"Location": location})
            mocker.get(location, json=_stat_answer())
            stat = await stat_model_details_while_checking_auth(
                CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
                via_stat_route=True,
            )
    finally:
        assume_identity_authorised_workspace_db_id.reset(reset)

    assert stat.task_type == "object-detection"
    first, redirected = mocker.request_history
    assert redirected.url.startswith(location)
    for name, value in secrets.items():
        assert first.headers.get(name) == value
        assert redirected.headers.get(name) == (value if keeps_secrets else None)


PADDED_SECRETS = [
    f" {DUMMY_INTERNAL_SECRET}",
    f"{DUMMY_INTERNAL_SECRET}\n",
    f"\t{DUMMY_INTERNAL_SECRET} \r\n",
]
UNSENDABLE_SECRETS = [
    f"{DUMMY_INTERNAL_SECRET}\nx",
    f"{DUMMY_INTERNAL_SECRET}\r\nX-Injected: 1",
    f"{DUMMY_INTERNAL_SECRET}\u4e2d",
]
BLANK_SECRETS = ["", " ", "\r\n"]


def _set_secret(monkeypatch, secret: str) -> None:
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", secret)


async def _look_up_model(via_stat_route: bool):
    stat = await stat_model_details_while_checking_auth(
        CommonRequestParams(model_id="acme/1", api_key="dummy-key"),
        via_stat_route=via_stat_route,
    )

    return stat


@pytest.mark.asyncio
@pytest.mark.parametrize("via_stat_route", [True, False])
@pytest.mark.parametrize("secret", PADDED_SECRETS)
async def test_model_lookup_sends_the_secret_without_surrounding_whitespace(
    platform_flags, monkeypatch, secret, via_stat_route
):
    platform_flags(False, True)
    _set_secret(monkeypatch, secret)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_registry_body())
        stat = await _look_up_model(via_stat_route)

    assert stat.task_type == "object-detection"
    assert mocker.request_history[0].headers[SECRET_HEADER] == DUMMY_INTERNAL_SECRET


@pytest.mark.asyncio
@pytest.mark.parametrize("via_stat_route", [True, False])
@pytest.mark.parametrize("secret", UNSENDABLE_SECRETS + BLANK_SECRETS)
async def test_model_lookup_does_not_send_an_unsendable_secret(
    platform_flags, monkeypatch, secret, via_stat_route
):
    platform_flags(False, True)
    _set_secret(monkeypatch, secret)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, json=_registry_body())
        stat = await _look_up_model(via_stat_route)

    assert stat.task_type == "object-detection"
    assert SECRET_HEADER not in mocker.request_history[0].headers
    assert "X-Injected" not in mocker.request_history[0].headers


@pytest.mark.asyncio
@pytest.mark.parametrize("via_stat_route", [True, False])
@pytest.mark.parametrize("secret", PADDED_SECRETS + UNSENDABLE_SECRETS)
async def test_failed_model_lookup_never_exposes_the_secret(
    platform_flags, monkeypatch, caplog, secret, via_stat_route
):
    platform_flags(False, True)
    _set_secret(monkeypatch, secret)
    caplog.set_level(logging.DEBUG)

    with rm.Mocker() as mocker:
        mocker.get(rm.ANY, status_code=404, json={})
        with pytest.raises(Exception) as caught:
            await _look_up_model(via_stat_route)
    response = legacy_error_response(caught.value)

    assert response.status_code == 404
    assert DUMMY_INTERNAL_SECRET not in caplog.text
    assert DUMMY_INTERNAL_SECRET not in response.body.decode()
    assert DUMMY_INTERNAL_SECRET not in "".join(
        traceback.format_exception(caught.value)
    )


@pytest.mark.parametrize("secret", UNSENDABLE_SECRETS)
def test_unsendable_secret_is_warned_about_once_without_its_value(
    monkeypatch, caplog, secret
):
    _set_secret(monkeypatch, secret)
    platform_http._sendable_secret.cache_clear()
    caplog.set_level(logging.DEBUG)

    for _ in range(3):
        assert platform_http.sendable_internal_service_secret() is None

    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert "ROBOFLOW_INTERNAL_SERVICE_SECRET" in record.getMessage()
    assert DUMMY_INTERNAL_SECRET not in caplog.text


@pytest.mark.parametrize(
    "build_headers",
    [
        platform_http.build_platform_service_headers,
        lambda: platform_http.internal_service_secret_headers(direct_to_api=True),
        _sam3_remote_headers,
    ],
    ids=["model-load-and-lookup", "usage-check", "sam3-proxy"],
)
@pytest.mark.parametrize(
    ("secret", "expected"),
    [(secret, DUMMY_INTERNAL_SECRET) for secret in PADDED_SECRETS]
    + [(secret, None) for secret in UNSENDABLE_SECRETS + BLANK_SECRETS],
)
def test_every_platform_header_builder_sends_only_a_sendable_secret(
    monkeypatch, build_headers, secret, expected
):
    _set_secret(monkeypatch, secret)

    assert build_headers().get(SECRET_HEADER) == expected
