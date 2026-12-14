import importlib
from types import SimpleNamespace

import pytest

from inference_server import configuration

DUMMY_INTERNAL_SECRET = "dummy-internal-service-secret"
DUMMY_SERVICE_SECRET = "dummy-service-secret"


@pytest.fixture
def platform_flags(monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_API_EXTRA_HEADERS", None)
    monkeypatch.setattr(
        configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", DUMMY_INTERNAL_SECRET
    )
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", DUMMY_SERVICE_SECRET)

    def set_flags(gcp_serverless: bool, enforce_credits_verification: bool) -> None:
        monkeypatch.setattr(configuration, "GCP_SERVERLESS", gcp_serverless)
        monkeypatch.setattr(
            configuration,
            "ENFORCE_CREDITS_VERIFICATION",
            enforce_credits_verification,
        )

    return set_flags


def _expected_headers(**flag_headers: str) -> dict:
    expected = {
        **flag_headers,
        "X-Roboflow-Internal-Service-Secret": DUMMY_INTERNAL_SECRET,
        "x-roboflow-inference-version": configuration.SERVER_VERSION,
        "X-Allow-Chunked": "true",
    }

    return expected


@pytest.mark.parametrize(
    ("gcp_serverless", "enforce_credits_verification", "flag_headers"),
    [
        (False, False, {}),
        (True, False, {"x-enforce-internal-artefacts-urls": "true"}),
        (False, True, {"x-enforce-credits-verification": "true"}),
        (
            True,
            True,
            {
                "x-enforce-internal-artefacts-urls": "true",
                "x-enforce-credits-verification": "true",
            },
        ),
    ],
)
def test_weights_provider_headers_follow_the_hosted_platform_flags(
    platform_flags, gcp_serverless, enforce_credits_verification, flag_headers
):
    import inference_server.workflows.host as host

    platform_flags(gcp_serverless, enforce_credits_verification)

    headers = host.PLATFORM_CLIENT.build_weights_provider_headers()

    assert headers == _expected_headers(**flag_headers)


def test_weights_provider_headers_skip_credits_for_uncounted_service_calls(
    platform_flags,
):
    import inference_server.workflows.host as host

    platform_flags(False, True)

    uncounted = host.PLATFORM_CLIENT.build_weights_provider_headers(
        countinference=False, service_secret=DUMMY_SERVICE_SECRET
    )
    wrong_secret = host.PLATFORM_CLIENT.build_weights_provider_headers(
        countinference=False, service_secret="other"
    )

    assert uncounted == _expected_headers()
    assert wrong_secret == _expected_headers(
        **{"x-enforce-credits-verification": "true"}
    )


@pytest.mark.parametrize(
    ("block_module", "block_class", "model_id"),
    [
        (
            "segment_anything2_video.v1",
            "SegmentAnything2VideoBlockV1",
            "sam2video/small",
        ),
        (
            "segment_anything2_video.v1_tensor",
            "SegmentAnything2VideoBlockV1",
            "sam2video/small",
        ),
        (
            "segment_anything3_video.v1",
            "SegmentAnything3VideoBlockV1",
            "sam3video/sam3_final",
        ),
        (
            "segment_anything3_video.v1_tensor",
            "SegmentAnything3VideoBlockV1",
            "sam3video/sam3_final",
        ),
    ],
)
def test_video_block_weights_load_sends_the_hosted_platform_headers(
    platform_flags, monkeypatch, block_module, block_class, model_id
):
    from roboflow_workflows.prototypes.block import StepExecutionMode

    import inference_server.workflows.host as host
    from inference_models import AutoModel

    platform_flags(True, True)
    calls = []

    def fake_from_pretrained(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(AutoModel, "from_pretrained", fake_from_pretrained)
    module = importlib.import_module(
        f"roboflow_workflows.core_steps.models.foundation.{block_module}"
    )
    platform_client = host.workflows_platform_bindings()[
        "workflows_core.platform_client"
    ]
    block = getattr(module, block_class)(
        model_manager=SimpleNamespace(content_addressed_artifact_cache=None),
        api_key="dummy-api-key",
        step_execution_mode=StepExecutionMode.LOCAL,
        platform_client=platform_client,
    )

    block._get_model(model_id)

    assert len(calls) == 1
    assert calls[0]["model_id_or_path"] == model_id
    assert calls[0]["weights_provider_extra_headers"] == _expected_headers(
        **{
            "x-enforce-internal-artefacts-urls": "true",
            "x-enforce-credits-verification": "true",
        }
    )
