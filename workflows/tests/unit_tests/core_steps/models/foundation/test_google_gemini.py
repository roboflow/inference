from importlib import import_module
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.models.foundation.google_gemini.v2 import (
    MODEL_VERSION_IDS,
    BlockManifest,
    execute_gemini_request,
    prepare_generation_config,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v3 import (
    MODEL_VERSION_IDS as V3_MODEL_VERSION_IDS,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v3 import (
    BlockManifest as V3BlockManifest,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v4 import (
    MODEL_VERSION_IDS as V4_MODEL_VERSION_IDS,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v4 import (
    execute_gemini_request as execute_v4_gemini_request,
)

STALE_MODEL_IDS = {
    "gemini-3-pro-preview",
    "gemini-3.1-flash-lite-preview",
}


def test_gemini_step_validation_when_input_is_valid() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "$inputs.prompt",
        "api_key": "$inputs.google_api_key",
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.type == "roboflow_core/google_gemini@v2"
    assert result.name == "step_1"
    assert result.images == "$inputs.image"
    assert result.task_type == "unconstrained"
    assert result.prompt == "$inputs.prompt"
    assert result.api_key == "$inputs.google_api_key"
    assert result.model_version == "gemini-3.1-pro-preview"


def test_gemini_v3_step_validation_when_input_is_valid() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v3",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "$inputs.prompt",
    }

    # when
    result = V3BlockManifest.model_validate(specification)

    # then
    assert result.type == "roboflow_core/google_gemini@v3"
    assert result.model_version == "gemini-3.1-pro-preview"


@pytest.mark.parametrize(
    "model_ids",
    [MODEL_VERSION_IDS, V3_MODEL_VERSION_IDS, V4_MODEL_VERSION_IDS],
)
def test_gemini_model_catalog_uses_available_google_models(
    model_ids: list[str],
) -> None:
    assert not STALE_MODEL_IDS.intersection(model_ids)
    assert "gemini-3.1-pro-preview" in model_ids
    assert "gemini-3.1-flash-lite" in model_ids


@pytest.mark.parametrize("value", [None, 1, "a", True])
def test_gemini_step_validation_when_image_is_invalid(value: Any) -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": value,
        "task_type": "unconstrained",
        "prompt": "$inputs.prompt",
        "api_key": "$inputs.google_api_key",
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(specification)


def test_gemini_step_validation_when_prompt_is_given_directly() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "This is my prompt",
        "api_key": "$inputs.google_api_key",
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.prompt == "This is my prompt"


@pytest.mark.parametrize(
    "model_version",
    [
        "gemini-3.5-flash",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "$inputs.model",
    ],
)
def test_gemini_step_validation_when_model_version_valid(model_version: str) -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "model_version": model_version,
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.model_version == model_version


def test_gemini_step_validation_with_model_alias() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "model_version": "gemini-2.5-pro-preview-05-06",  # This is an alias
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    # Should be converted to the canonical name
    assert result.model_version == "gemini-2.5-pro"


@pytest.mark.parametrize("thinking_level", ["low", "high", "$inputs.thinking"])
def test_gemini_step_validation_with_thinking_level(thinking_level: str) -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "model_version": "gemini-3.1-pro-preview",
        "thinking_level": thinking_level,
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.thinking_level == thinking_level


@pytest.mark.parametrize("value", ["invalid", 123])
def test_gemini_step_validation_when_thinking_level_invalid(value: Any) -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "model_version": "gemini-3.1-pro-preview",
        "thinking_level": value,
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(specification)


def test_gemini_step_validation_with_temperature() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "model_version": "gemini-2.5-pro",
        "temperature": 0.7,
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.temperature == 0.7


@pytest.mark.parametrize("value", [-0.1, 2.1, "invalid"])
def test_gemini_step_validation_when_temperature_invalid(value: Any) -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "temperature": value,
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(specification)


def test_gemini_step_validation_with_max_tokens() -> None:
    # given
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "caption",
        "api_key": "$inputs.google_api_key",
        "max_tokens": 100,
    }

    # when
    result = BlockManifest.model_validate(specification)

    # then
    assert result.max_tokens == 100


def test_gemini_step_validation_without_required_prompt() -> None:
    # given - unconstrained requires prompt
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "api_key": "$inputs.google_api_key",
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(specification)


def test_gemini_step_validation_without_required_classes() -> None:
    # given - classification requires classes
    specification = {
        "type": "roboflow_core/google_gemini@v2",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "classification",
        "api_key": "$inputs.google_api_key",
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(specification)


def test_prepare_generation_config_with_max_tokens() -> None:
    # when
    result = prepare_generation_config(
        max_tokens=500,
        temperature=None,
        thinking_level=None,
        model_version="gemini-2.5-pro",
    )

    # then
    assert result["max_output_tokens"] == 500


def test_prepare_generation_config_without_max_tokens() -> None:
    # when
    result = prepare_generation_config(
        max_tokens=None,
        temperature=None,
        thinking_level=None,
        model_version="gemini-2.5-pro",
    )

    # then
    assert "max_output_tokens" not in result


def test_prepare_generation_config_with_temperature_for_older_models() -> None:
    # when
    result = prepare_generation_config(
        max_tokens=None,
        temperature=0.8,
        thinking_level=None,
        model_version="gemini-2.5-pro",
    )

    # then
    assert result["temperature"] == 0.8


def test_prepare_generation_config_with_temperature_for_newer_models() -> None:
    # when - temperature is forwarded for thinking-level models too; the Gemini
    # API accepts it alongside thinking_config, and dropping it silently left
    # no way to make structured extraction deterministic on Gemini 3.x
    result = prepare_generation_config(
        max_tokens=None,
        temperature=0.8,
        thinking_level=None,
        model_version="gemini-3.1-pro-preview",
    )

    # then
    assert result["temperature"] == 0.8


def test_prepare_generation_config_with_temperature_and_thinking_level() -> None:
    # when - both explicitly set on a thinking-level model
    result = prepare_generation_config(
        max_tokens=None,
        temperature=0.0,
        thinking_level="high",
        model_version="gemini-3.1-pro-preview",
    )

    # then - both reach the request
    assert result["thinking_config"] == {"thinking_level": "high"}
    assert result["temperature"] == 0.0


def test_prepare_generation_config_with_thinking_level_for_newer_models() -> None:
    # when
    result = prepare_generation_config(
        max_tokens=None,
        temperature=None,
        thinking_level="high",
        model_version="gemini-3.1-pro-preview",
    )

    # then
    assert result["thinking_config"] == {"thinking_level": "high"}


def test_prepare_generation_config_with_thinking_level_for_older_models() -> None:
    # when - thinking_level should be ignored for older models
    result = prepare_generation_config(
        max_tokens=None,
        temperature=None,
        thinking_level="high",
        model_version="gemini-2.5-pro",
    )

    # then
    assert "thinking_config" not in result


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v2.requests.post")
def test_execute_gemini_request_success(mock_post: Mock) -> None:
    # given
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {"parts": [{"text": "This is the generated response"}]},
                "finishReason": "STOP",
            }
        ]
    }
    mock_post.return_value = mock_response

    # when
    result = execute_gemini_request(
        prompt={"contents": {"parts": [{"text": "test"}]}},
        model_version="gemini-2.5-pro",
        google_api_key="test-key",
    )

    # then
    assert result == "This is the generated response"


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v2.requests.post")
def test_execute_gemini_request_max_tokens_error(mock_post: Mock) -> None:
    # given
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {
                "finishReason": "MAX_TOKENS",
            }
        ]
    }
    mock_post.return_value = mock_response

    # when/then
    with pytest.raises(ValueError) as exc_info:
        execute_gemini_request(
            prompt={"contents": {"parts": [{"text": "test"}]}},
            model_version="gemini-2.5-pro",
            google_api_key="test-key",
        )

    assert "max_tokens limit was reached" in str(exc_info.value)
    assert "increase the max_tokens parameter" in str(exc_info.value)


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v2.requests.post")
def test_execute_gemini_request_safety_error(mock_post: Mock) -> None:
    # given
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {
                "finishReason": "SAFETY",
            }
        ]
    }
    mock_post.return_value = mock_response

    # when/then
    with pytest.raises(ValueError) as exc_info:
        execute_gemini_request(
            prompt={"contents": {"parts": [{"text": "test"}]}},
            model_version="gemini-2.5-pro",
            google_api_key="test-key",
        )

    assert "SAFETY" in str(exc_info.value)


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v2.requests.post")
def test_execute_gemini_request_http_error(mock_post: Mock) -> None:
    # given
    mock_response = Mock()
    mock_response.status_code = 400
    mock_response.url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key=test-key"
    mock_response.raise_for_status.side_effect = Exception("HTTP Error")
    mock_response.json.return_value = {"error": "Invalid request"}
    mock_post.return_value = mock_response

    # when/then
    with pytest.raises(Exception) as exc_info:
        execute_gemini_request(
            prompt={"contents": {"parts": [{"text": "test"}]}},
            model_version="gemini-2.5-pro",
            google_api_key="test-key",
        )

    assert "HTTP Error" in str(exc_info.value)


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v4.requests.post")
def test_v4_own_key_request_waits_up_to_300_seconds(mock_post: Mock) -> None:
    # given
    prompt = {"contents": {"parts": [{"text": "test"}]}}
    mock_post.return_value = Mock(status_code=200)
    mock_post.return_value.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]
    }

    # when
    result = execute_v4_gemini_request(
        roboflow_api_key=None,
        platform_client=Mock(),
        google_api_key="google-key",
        prompt=prompt,
        model_version="gemini-2.5-pro",
    )

    # then
    assert result == "ok"
    mock_post.assert_called_once_with(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-pro:generateContent",
        headers={"Content-Type": "application/json", "x-goog-api-key": "google-key"},
        json=prompt,
        timeout=300,
    )


@pytest.mark.parametrize("version", ["v4", "v5", "v6", "v7", "v8"])
def test_queued_requests_do_not_start_after_a_request_fails(version: str) -> None:
    # given
    block_module = import_module(
        f"roboflow_workflows.core_steps.models.foundation.google_gemini.{version}"
    )
    queued_request_started = Event()

    def execute_request(prompt: str, **_: Any) -> None:
        if prompt == "queued":
            queued_request_started.set()
        if prompt == "failing last":
            # Ends early only when the queued request starts, which fails the test.
            queued_request_started.wait(0.2)

        raise RuntimeError(prompt)

    # when
    with patch.object(block_module, "execute_gemini_request", execute_request):
        with pytest.raises(RuntimeError, match="failing last"):
            block_module.execute_gemini_requests(
                roboflow_api_key=None,
                platform_client=Mock(),
                google_api_key="google-key",
                gemini_prompts=["failing last", "failing at once", "queued"],
                model_version="gemini-2.5-pro",
                max_concurrent_requests=2,
            )

    # then
    assert not queued_request_started.is_set()
