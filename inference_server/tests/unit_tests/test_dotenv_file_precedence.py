import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from inference_server.legacy_env import (
    DERIVED_URL_DEFAULTS,
    LEGACY_DEFAULTS,
    LEGACY_ENV_ALIASES,
    LEGACY_FLAG_ALIASES,
)

_SERVER_ROOT = Path(__file__).resolve().parents[2]
_STRIPPED_NAMES = (
    set(LEGACY_ENV_ALIASES)
    | set(LEGACY_ENV_ALIASES.values())
    | set(LEGACY_FLAG_ALIASES)
    | set(LEGACY_FLAG_ALIASES.values())
    | set(LEGACY_DEFAULTS)
    | set(DERIVED_URL_DEFAULTS)
    | {"ROBOFLOW_REGION", "ROBOFLOW_ENVIRONMENT", "PROJECT", "ROBOFLOW_API_HOST"}
)

_SETTINGS_PROBE = """
import json

import inference_server.entrypoints.cpu_http
from inference_model_manager import configuration as manager_configuration
from inference_models import configuration as models_configuration
from inference_server import configuration

print(json.dumps({
    "local_filesystem": configuration.ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM,
    "non_global_addresses": configuration.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES,
    "url_redirects": configuration.MAX_IMAGE_URL_REDIRECTS,
    "max_active_models": manager_configuration.INFERENCE_MAX_ACTIVE_MODELS,
    "api_base_url": configuration.API_BASE_URL,
    "runs_on_jetson": configuration.RUNS_ON_JETSON,
    "models_running_on_jetson": models_configuration.RUNNING_ON_JETSON,
    "api_key": configuration.DEFAULT_API_KEY,
    "models_api_key": models_configuration.ROBOFLOW_API_KEY,
}))
"""

_HTTP_PROBE = """
import json
import sys

import inference_server.entrypoints.cpu_http as entry

sys.path.insert(0, sys.argv[2])
from types import SimpleNamespace

import aiohttp
import numpy as np
import requests
from fastapi.testclient import TestClient

import inference_model_manager.watchdogs as watchdogs
import inference_server.app as app_mod
import inference_server.gateway_resolver as resolver
from inference_server.framework import model_stat
from inference_server.framework.input_parsers import url_fetch
from tests.unit_tests.legacy.conftest import FakeGateway

fetched = []


async def _resolve_host(host):
    return ["169.254.169.254"]


def _get(session, url, **kwargs):
    fetched.append(url)
    raise aiohttp.ClientConnectionError("network disabled in this probe")


watchdogs.start_enabled_watchdogs = lambda: []
app_mod._start_usage_collector = lambda: None
model_stat.get_one_page_of_model_metadata = lambda model_id, api_key=None, **_: (
    SimpleNamespace(task_type="object-detection")
)
model_stat._get_model_stat = lambda model_id, api_key=None, **_: SimpleNamespace(
    task_type="object-detection",
    model_architecture=None,
    model_variant=None,
    model_latency_ms=None,
)
detection = SimpleNamespace(
    xyxy=np.array([[1, 1, 3, 5]], dtype=float),
    confidence=np.array([0.9]),
    class_id=np.array([0]),
)
gateway = FakeGateway(
    predictions={("ds/1", "infer"): detection},
    model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
)
resolver.resolve_gateway = lambda: gateway
url_fetch.resolve_host = _resolve_host
aiohttp.ClientSession.get = _get


def _send(session, request, **kwargs):
    raise requests.exceptions.ConnectionError("network disabled in this probe")


requests.Session.send = _send

answers = {}
with TestClient(entry.app, raise_server_exceptions=False) as client:
    for name, image in (
        ("file", {"type": "file", "value": sys.argv[1]}),
        ("url", {"type": "url", "value": "https://images.example.com/a.png"}),
    ):
        response = client.post(
            "/infer/object_detection",
            json={"model_id": "ds/1", "api_key": "k", "image": image},
        )
        answers[name] = [response.status_code, response.json()]
answers["fetched"] = fetched
print(json.dumps(answers))
"""

_IDEMPOTENCE_PROBE = """
import json
import os

from inference_server.legacy_env import apply_legacy_env

apply_legacy_env()
after_first_call = dict(os.environ)
apply_legacy_env()

print(json.dumps({
    "unchanged": dict(os.environ) == after_first_call,
    "local_filesystem": os.environ["ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM"],
    "max_active_models": os.environ["INFERENCE_MAX_ACTIVE_MODELS"],
    "running_on_jetson": os.environ["RUNNING_ON_JETSON"],
    "api_key": os.environ["ROBOFLOW_API_KEY"],
}))
"""

_IMAGE_LOAD_PREFIX = "Could not load input image. Cause: "


def _run_probe(tmp_path, probe, *, dotenv_text=None, process_env=None):
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    if dotenv_text is not None:
        (working_directory / ".env").write_text(dotenv_text)
    image_path = tmp_path / "image.png"
    Image.new("RGB", (7, 5)).save(image_path)
    env = {
        name: value for name, value in os.environ.items() if name not in _STRIPPED_NAMES
    }
    env.update(process_env or {})

    result = subprocess.run(
        [sys.executable, "-c", probe, str(image_path), str(_SERVER_ROOT)],
        cwd=working_directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout.strip().splitlines()[-1])

    return values


def test_settings_keep_legacy_defaults_without_a_dotenv_file(tmp_path):
    values = _run_probe(tmp_path, _SETTINGS_PROBE)

    assert values == {
        "local_filesystem": True,
        "non_global_addresses": True,
        "url_redirects": 30,
        "max_active_models": 8,
        "api_base_url": "https://api.roboflow.com",
        "runs_on_jetson": False,
        "models_running_on_jetson": None,
        "api_key": None,
        "models_api_key": None,
    }


@pytest.mark.parametrize(
    "process_env,dotenv_text,expected",
    [
        pytest.param(
            {},
            "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM=False\n"
            "ALLOW_URL_TO_NON_GLOBAL_ADDRESSES=False\n"
            "MAX_IMAGE_URL_REDIRECTS=5\n"
            "PROJECT=roboflow-staging\n",
            {
                "local_filesystem": False,
                "non_global_addresses": False,
                "url_redirects": 5,
                "api_base_url": "https://api.roboflow.one",
            },
            id="plain-names-from-dotenv",
        ),
        pytest.param(
            {
                "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM": "True",
                "ALLOW_URL_TO_NON_GLOBAL_ADDRESSES": "True",
                "MAX_IMAGE_URL_REDIRECTS": "11",
                "PROJECT": "roboflow-platform",
            },
            "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM=False\n"
            "ALLOW_URL_TO_NON_GLOBAL_ADDRESSES=False\n"
            "MAX_IMAGE_URL_REDIRECTS=5\n"
            "PROJECT=roboflow-staging\n",
            {
                "local_filesystem": True,
                "non_global_addresses": True,
                "url_redirects": 11,
                "api_base_url": "https://api.roboflow.com",
            },
            id="plain-names-process-beats-dotenv",
        ),
        pytest.param(
            {}, "MAX_ACTIVE_MODELS=2\n", {"max_active_models": 2}, id="alias-dotenv"
        ),
        pytest.param(
            {"MAX_ACTIVE_MODELS": "3"},
            "MAX_ACTIVE_MODELS=2\n",
            {"max_active_models": 3},
            id="alias-process-beats-dotenv-same-name",
        ),
        pytest.param(
            {"MAX_ACTIVE_MODELS": "2"},
            "INFERENCE_MAX_ACTIVE_MODELS=8\n",
            {"max_active_models": 2},
            id="alias-process-legacy-name-beats-dotenv-new-name",
        ),
        pytest.param(
            {"INFERENCE_MAX_ACTIVE_MODELS": "3"},
            "MAX_ACTIVE_MODELS=2\n",
            {"max_active_models": 3},
            id="alias-process-new-name-beats-dotenv-legacy-name",
        ),
        pytest.param(
            {},
            "RUNS_ON_JETSON=True\n",
            {"runs_on_jetson": True, "models_running_on_jetson": "True"},
            id="flag-alias-dotenv",
        ),
        pytest.param(
            {"RUNS_ON_JETSON": "True"},
            "RUNNING_ON_JETSON=False\n",
            {"runs_on_jetson": True, "models_running_on_jetson": "True"},
            id="flag-alias-process-legacy-name-beats-dotenv-new-name",
        ),
        pytest.param(
            {"ROBOFLOW_API_KEY": "process-new", "API_KEY": "process-legacy"},
            None,
            {"api_key": "process-new", "models_api_key": "process-new"},
            id="api-key-both-in-process",
        ),
        pytest.param(
            {},
            "ROBOFLOW_API_KEY=dotenv-new\nAPI_KEY=dotenv-legacy\n",
            {"api_key": "dotenv-new", "models_api_key": "dotenv-new"},
            id="api-key-both-in-dotenv",
        ),
        pytest.param(
            {"ROBOFLOW_API_KEY": "process-new"},
            "API_KEY=dotenv-legacy\n",
            {"api_key": "process-new", "models_api_key": "process-new"},
            id="api-key-new-name-in-process",
        ),
        pytest.param(
            {"API_KEY": "process-legacy"},
            "ROBOFLOW_API_KEY=dotenv-new\n",
            {"api_key": "dotenv-new", "models_api_key": "dotenv-new"},
            id="api-key-new-name-in-dotenv",
        ),
        pytest.param(
            {},
            "API_KEY=dotenv-legacy\n",
            {"api_key": "dotenv-legacy", "models_api_key": "dotenv-legacy"},
            id="api-key-legacy-name-in-dotenv",
        ),
    ],
)
def test_process_environment_beats_dotenv_which_beats_legacy_defaults(
    tmp_path, process_env, dotenv_text, expected
):
    values = _run_probe(
        tmp_path, _SETTINGS_PROBE, dotenv_text=dotenv_text, process_env=process_env
    )

    assert {name: values[name] for name in expected} == expected


def test_dotenv_restrictions_refuse_local_file_and_non_global_url_over_http(
    tmp_path,
):
    dotenv_text = (
        "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM=False\n"
        "ALLOW_URL_TO_NON_GLOBAL_ADDRESSES=False\n"
    )

    answers = _run_probe(tmp_path, _HTTP_PROBE, dotenv_text=dotenv_text)

    assert answers == {
        "file": [
            400,
            {
                "message": f"{_IMAGE_LOAD_PREFIX}"
                "Loading images from local filesystem is disabled."
            },
        ],
        "url": [
            400,
            {
                "message": f"{_IMAGE_LOAD_PREFIX}"
                "URL points to a network destination that is not allowed."
            },
        ],
        "fetched": [],
    }


def test_legacy_defaults_allow_local_file_and_non_global_url_over_http(tmp_path):
    answers = _run_probe(tmp_path, _HTTP_PROBE)

    assert answers["file"][0] == 200
    assert answers["fetched"] == ["https://images.example.com/a.png"]


def test_applying_legacy_env_twice_keeps_the_precedence(tmp_path):
    dotenv_text = (
        "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM=False\n"
        "INFERENCE_MAX_ACTIVE_MODELS=8\n"
        "RUNNING_ON_JETSON=False\n"
        "ROBOFLOW_API_KEY=dotenv-new\n"
    )
    process_env = {
        "MAX_ACTIVE_MODELS": "2",
        "RUNS_ON_JETSON": "True",
        "API_KEY": "process-legacy",
    }

    values = _run_probe(
        tmp_path, _IDEMPOTENCE_PROBE, dotenv_text=dotenv_text, process_env=process_env
    )

    assert values == {
        "unchanged": True,
        "local_filesystem": "False",
        "max_active_models": "2",
        "running_on_jetson": "True",
        "api_key": "dotenv-new",
    }
