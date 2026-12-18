import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inference.core import env as env_module


def _resolve_runs_on_jetson(monkeypatch, runs_on_jetson=None, running_on_jetson=None):
    with monkeypatch.context() as env_context:
        if runs_on_jetson is None:
            env_context.delenv("RUNS_ON_JETSON", raising=False)
        else:
            env_context.setenv("RUNS_ON_JETSON", runs_on_jetson)
        if running_on_jetson is None:
            env_context.delenv("RUNNING_ON_JETSON", raising=False)
        else:
            env_context.setenv("RUNNING_ON_JETSON", running_on_jetson)
        importlib.reload(env_module)
        result = env_module.RUNS_ON_JETSON
    importlib.reload(env_module)
    return result


def test_runs_on_jetson_uses_running_on_jetson_fallback_when_unset(
    monkeypatch,
) -> None:
    assert (
        _resolve_runs_on_jetson(
            monkeypatch, runs_on_jetson=None, running_on_jetson="True"
        )
        is True
    )


def test_runs_on_jetson_explicit_false_overrides_running_on_jetson(
    monkeypatch,
) -> None:
    assert (
        _resolve_runs_on_jetson(
            monkeypatch, runs_on_jetson="False", running_on_jetson="True"
        )
        is False
    )


def test_runs_on_jetson_preserves_false_default_when_both_names_unset(
    monkeypatch,
) -> None:
    assert (
        _resolve_runs_on_jetson(
            monkeypatch, runs_on_jetson=None, running_on_jetson=None
        )
        is False
    )


def test_assume_identity_service_access_token_uses_roboflow_env_name() -> None:
    original_scoped_token = os.environ.get(
        "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN"
    )
    original_token = os.environ.get("ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN")
    try:
        os.environ.pop("ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", None)
        os.environ["ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN"] = "assume-token"

        importlib.reload(env_module)

        assert (
            env_module.ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN == "assume-token"
        )
    finally:
        if original_scoped_token is None:
            os.environ.pop("ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", None)
        else:
            os.environ["ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN"] = (
                original_scoped_token
            )
        if original_token is None:
            os.environ.pop("ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", None)
        else:
            os.environ["ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN"] = original_token
        importlib.reload(env_module)


def test_workflows_remote_api_key_transport_allowed_values_stay_in_sync_with_sdk() -> (
    None
):
    # given - env.py duplicates the allowed values on purpose (it must not
    # import inference_sdk); this test is the enforcement of the KEEP IN SYNC
    # comment next to _ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS.
    from inference.core.env import _ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS
    from inference_sdk.http.entities import ApiKeyTransport

    # then
    assert set(_ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS) == {
        transport.value for transport in ApiKeyTransport
    }


def test_workflows_remote_api_key_transport_rejects_invalid_value() -> None:
    # given - env.py validates at import time, hence the subprocess
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["WORKFLOWS_REMOTE_API_KEY_TRANSPORT"] = "invalid"

    # when
    result = subprocess.run(
        [sys.executable, "-c", "import inference.core.env"],
        capture_output=True,
        text=True,
        env=env,
    )

    # then
    assert result.returncode != 0
    assert "Invalid WORKFLOWS_REMOTE_API_KEY_TRANSPORT" in result.stderr


@pytest.mark.parametrize("offline_mode", [False, True])
@pytest.mark.parametrize("cache_auth", [False, True])
@pytest.mark.parametrize("local_packages", [False, True])
def test_local_packages_require_model_authorization_to_be_disabled(
    offline_mode: bool, cache_auth: bool, local_packages: bool
) -> None:
    env = {
        **os.environ,
        "DISABLE_VERSION_CHECK": "True",
        "USE_INFERENCE_MODELS": "True",
        "OFFLINE_MODE": str(offline_mode),
        "_ROBOFLOW_INFERENCE_OFFLINE_MODE_AT_PROCESS_START": str(offline_mode),
        "ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS": "True",
        "MODELS_CACHE_AUTH_ENABLED": str(cache_auth),
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES": str(local_packages),
    }
    result = subprocess.run(
        [sys.executable, "-c", "import inference.core.env"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    if cache_auth and local_packages and not offline_mode:
        assert result.returncode != 0
        assert "cannot authorize local model paths" in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, {"*"}),
        (" * ", {"*"}),
        ("", set()),
        (" , ", set()),
        (
            " https://approved.example/v1/, http://localhost:8000/v1/ ",
            {"https://approved.example/v1", "http://localhost:8000/v1"},
        ),
    ],
)
def test_openai_compatible_allowed_base_urls_configuration(
    monkeypatch, value, expected
) -> None:
    try:
        with monkeypatch.context() as env_context:
            if value is None:
                env_context.delenv("OPENAI_COMPATIBLE_ALLOWED_BASE_URLS", raising=False)
            else:
                env_context.setenv("OPENAI_COMPATIBLE_ALLOWED_BASE_URLS", value)
            importlib.reload(env_module)
            assert env_module.OPENAI_COMPATIBLE_ALLOWED_BASE_URLS == expected
    finally:
        importlib.reload(env_module)


def _resolve_api_proxy_request_timeout(
    monkeypatch, request_timeout=None, proxy_request_timeout=None
):
    with monkeypatch.context() as env_context:
        for name, value in (
            ("ROBOFLOW_API_REQUEST_TIMEOUT", request_timeout),
            ("ROBOFLOW_API_PROXY_REQUEST_TIMEOUT", proxy_request_timeout),
        ):
            if value is None:
                env_context.delenv(name, raising=False)
            else:
                env_context.setenv(name, value)
        importlib.reload(env_module)
        result = env_module.ROBOFLOW_API_PROXY_REQUEST_TIMEOUT
    importlib.reload(env_module)
    return result


@pytest.mark.parametrize(
    "request_timeout, proxy_request_timeout, expected",
    [
        (None, None, 120),
        ("90", None, 90),
        (None, "330", 330),
        ("90", "330", 330),
        ("90", "", 90),
        (None, "  ", 120),
        ("90", "  ", 90),
    ],
)
def test_api_proxy_request_timeout_is_the_api_request_timeout_unless_set(
    monkeypatch, request_timeout, proxy_request_timeout, expected
) -> None:
    assert (
        _resolve_api_proxy_request_timeout(
            monkeypatch,
            request_timeout=request_timeout,
            proxy_request_timeout=proxy_request_timeout,
        )
        == expected
    )


@pytest.mark.parametrize("value, expected", [(None, 0), ("8", 8)], ids=["unset", "set"])
def test_serverless_image_embeddings_limit_applies_only_when_set(
    monkeypatch, value, expected
) -> None:
    with monkeypatch.context() as env_context:
        if value is None:
            env_context.delenv(
                "SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE", raising=False
            )
        else:
            env_context.setenv("SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE", value)
        importlib.reload(env_module)
        result = env_module.SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE
    importlib.reload(env_module)

    assert result == expected


REPOSITORY_ROOT = Path(env_module.__file__).resolve().parents[2]


def _import_env_module(env: dict, cwd: Path) -> subprocess.CompletedProcess:
    # env.py reads .env from the working directory; run outside the repository
    # so a developer's .env cannot set the variables under test.
    python_path = os.pathsep.join(
        entry for entry in (str(REPOSITORY_ROOT), env.get("PYTHONPATH")) if entry
    )
    result = subprocess.run(
        [sys.executable, "-c", "import inference.core.env"],
        capture_output=True,
        text=True,
        env={**env, "PYTHONPATH": python_path},
        cwd=cwd,
    )
    return result


@pytest.mark.parametrize(
    "primary_name",
    ["ROBOFLOW_SERVICE_SECRET", "ROBOFLOW_INTERNAL_SERVICE_SECRET"],
)
@pytest.mark.parametrize("primary_value", [None, ""])
def test_secondary_secret_without_primary_is_rejected(
    primary_name: str, primary_value, tmp_path: Path
) -> None:
    # given - env.py validates at import time, hence the subprocess
    env = dict(os.environ)
    env.pop(primary_name, None)
    if primary_value is not None:
        env[primary_name] = primary_value
    env[f"{primary_name}_SECONDARY"] = "secondary-value"

    # when
    result = _import_env_module(env=env, cwd=tmp_path)

    # then
    assert result.returncode != 0
    assert f"{primary_name}_SECONDARY is set but {primary_name} is not" in (
        result.stderr
    )
    assert "secondary-value" not in result.stderr


@pytest.mark.parametrize(
    "primary_name",
    ["ROBOFLOW_SERVICE_SECRET", "ROBOFLOW_INTERNAL_SERVICE_SECRET"],
)
@pytest.mark.parametrize(
    "primary_value,secondary_value",
    [("primary-value", "secondary-value"), (None, ""), ("", "")],
)
def test_secondary_secret_with_primary_or_empty_is_accepted(
    primary_name: str, primary_value, secondary_value: str, tmp_path: Path
) -> None:
    env = dict(os.environ)
    env.pop(primary_name, None)
    if primary_value is not None:
        env[primary_name] = primary_value
    env[f"{primary_name}_SECONDARY"] = secondary_value

    result = _import_env_module(env=env, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
