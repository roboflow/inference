import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from queue import Empty
from types import ModuleType, SimpleNamespace

import pytest
import requests
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
)
from streamvision.webrtc_worker.entities import WebRTCWorkerRequest

from inference_server import configuration
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.webrtc_worker import modal_worker
from inference_server.workflows import host as workflows_host

ANSWER = {"answer": {"type": "answer", "sdp": "answer-sdp"}, "process_id": "fc-1"}
SPECIFICATION = {"version": "1.0", "steps": []}
FETCHED_SPECIFICATION = {"version": "1.0", "steps": [], "id": "fetched"}
PLANS = {
    "webrtc-gpu-small": {"gpu": "T4", "ram_mb": 8192, "cpu_cores": 4},
    "webrtc-gpu-large": {"gpu": "A10G", "ram_mb": 16384, "cpu_cores": 8},
    "webrtc-cpu": {"ram_mb": 2048},
}


class FakeModal(ModuleType):
    def __init__(self):
        super().__init__("modal")
        self.calls = []
        self.answer = ANSWER
        self.app_deployed = True
        self.cancel_error = None
        self.on_spawn = None
        self.client = object()
        self.queue = SimpleNamespace(get=self._get)
        self.exception = SimpleNamespace(
            NotFoundError=type("NotFoundError", (Exception,), {})
        )
        self.Client = SimpleNamespace(from_credentials=self._from_credentials)
        self.App = SimpleNamespace(
            lookup=self._lookup,
            deploy=lambda *args, **kwargs: self._record("App.deploy", kwargs),
        )
        self.Cls = SimpleNamespace(from_name=self._from_name)
        self.Queue = SimpleNamespace(ephemeral=self._ephemeral)

    def called(self, name):
        return [kwargs for call_name, kwargs in self.calls if call_name == name]

    def _record(self, name, kwargs):
        self.calls.append((name, kwargs))

    def _from_credentials(self, **kwargs):
        self._record("Client.from_credentials", kwargs)
        return self.client

    def _lookup(self, **kwargs):
        self._record("App.lookup", kwargs)
        if not self.app_deployed:
            raise self.exception.NotFoundError("no such app")

    def _from_name(self, **kwargs):
        self._record("Cls.from_name", kwargs)
        return FakeWorkerClass(self)

    @contextmanager
    def _ephemeral(self, **kwargs):
        self._record("Queue.ephemeral", kwargs)
        yield self.queue

    def _get(self, **kwargs):
        self._record("get", kwargs)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def _spawn(self, options, parameters, **kwargs):
        self._record("spawn", {**kwargs, "options": options, "parameters": parameters})
        if self.on_spawn is not None:
            self.on_spawn()
        return SimpleNamespace(cancel=self._cancel)

    def _cancel(self):
        self._record("cancel", {})
        if self.cancel_error is not None:
            raise self.cancel_error


class FakeWorkerClass:
    def __init__(self, modal, options=None):
        self._modal = modal
        self._options = options or {}

    def hydrate(self, **kwargs):
        self._modal._record("hydrate", kwargs)

    def with_options(self, **kwargs):
        self._modal._record("with_options", kwargs)
        return FakeWorkerClass(self._modal, options={**self._options, **kwargs})

    def __call__(self, **kwargs):
        self._modal._record("instantiate", kwargs)
        return SimpleNamespace(
            rtc_peer_connection_modal=SimpleNamespace(
                spawn=partial(self._modal._spawn, self._options, kwargs)
            )
        )


class FakePlatform:
    def __init__(self):
        self.modal = FakeModal()
        self.plans_status = 200
        self.plans = {}
        self.plans_requests = []
        self.workspace_calls = []
        self.workspace_error = None
        self.on_workspace_lookup = None
        self.specification_calls = []

    @property
    def spawned_request(self):
        (spawn,) = self.modal.called("spawn")
        return spawn["webrtc_request"]

    @property
    def spawned_options(self):
        (spawn,) = self.modal.called("spawn")
        return spawn["options"]

    @property
    def spawned_parameters(self):
        (spawn,) = self.modal.called("spawn")
        return spawn["parameters"]

    def get_plans(self, url, **kwargs):
        self.plans_requests.append((url, kwargs))
        if isinstance(self.plans, Exception):
            raise self.plans
        return SimpleNamespace(status_code=self.plans_status, json=lambda: self.plans)

    def get_workspace(self, api_key):
        self.workspace_calls.append(api_key)
        if self.on_workspace_lookup is not None:
            self.on_workspace_lookup()
        if self.workspace_error is not None:
            raise self.workspace_error
        return "resolved-workspace"

    def get_specification(self, **kwargs):
        self.specification_calls.append(kwargs)
        return FETCHED_SPECIFICATION


def _refuse_connection(*args, **kwargs):
    raise AssertionError("A test tried to open a network connection")


def install_fake_platform(monkeypatch) -> FakePlatform:
    platform = FakePlatform()
    monkeypatch.setattr(socket.socket, "connect", _refuse_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse_connection)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse_connection)
    monkeypatch.setitem(sys.modules, "modal", platform.modal)
    monkeypatch.setattr(requests, "get", platform.get_plans)
    monkeypatch.setattr(
        workflows_host.PLATFORM_CLIENT,
        "get_roboflow_workspace",
        platform.get_workspace,
    )
    monkeypatch.setattr(
        workflows_host, "get_workflow_specification", platform.get_specification
    )
    monkeypatch.setattr(modal_worker, "_WEBRTC_PLANS", {})
    for name, value in {
        "ALLOW_API_KEY_FROM_HEADERS": True,
        "BUILDER_ORIGIN": "https://app.roboflow.com",
        "METRICS_COLLECTOR_BASE_URL": "https://metrics.example.com",
        "OFFLINE_MODE": False,
        "WEBRTC_MODAL_TOKEN_ID": "token-id",
        "WEBRTC_MODAL_TOKEN_SECRET": "token-secret",
        "WEBRTC_MODAL_APP_NAME": "webrtc-app",
        "WEBRTC_MODAL_RESPONSE_TIMEOUT": 17,
        "WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT": 98765,
        "WEBRTC_MODAL_PRELOAD_HF_IDS": None,
        "WEBRTC_MODAL_PRELOAD_MODELS": None,
    }.items():
        monkeypatch.setattr(configuration, name, value)

    return platform


def request_payload(**overrides) -> dict:
    payload = {
        "api_key": "body-key",
        "workflow_configuration": {
            "type": "WorkflowConfiguration",
            "workflow_specification": SPECIFICATION,
        },
        "webrtc_offer": {"type": "offer", "sdp": "offer-sdp"},
        "processing_timeout": 120,
        **overrides,
    }

    return payload


def _request(**overrides) -> WebRTCWorkerRequest:
    return WebRTCWorkerRequest.model_validate(request_payload(**overrides))


@pytest.fixture
def platform(monkeypatch):
    return install_fake_platform(monkeypatch)


def test_worker_is_started_on_the_deployed_application(platform):
    result = modal_worker.start_worker(_request())

    modal = platform.modal
    assert result.answer.sdp == "answer-sdp"
    assert [name for name, _ in modal.calls] == [
        "Client.from_credentials",
        "App.lookup",
        "Cls.from_name",
        "hydrate",
        "with_options",
        "instantiate",
        "Queue.ephemeral",
        "spawn",
        "get",
    ]
    assert modal.called("Client.from_credentials") == [
        {"token_id": "token-id", "token_secret": "token-secret"}
    ]
    assert modal.called("App.lookup") == [
        {"name": "webrtc-app", "client": modal.client, "create_if_missing": False}
    ]
    assert modal.called("hydrate") == [{"client": modal.client}]
    assert modal.called("instantiate") == [{"preload_hf_ids": "", "preload_models": ""}]
    assert modal.called("Queue.ephemeral") == [{"client": modal.client}]
    assert modal.called("spawn")[0]["q"] is modal.queue
    assert modal.called("get") == [{"block": True, "timeout": 17}]


def test_turn_config_becomes_the_webrtc_config(platform):
    turn_config = {"urls": "turn:host", "username": "user", "credential": "pass"}

    modal_worker.start_worker(
        _request(
            webrtc_turn_config=turn_config,
            webrtc_config={"iceServers": [{"urls": ["stun:other"]}]},
        )
    )

    assert platform.spawned_request.webrtc_config.model_dump() == {
        "iceServers": [{**turn_config, "urls": ["turn:host"]}]
    }


def test_webrtc_config_is_kept_without_a_turn_config(platform):
    modal_worker.start_worker(
        _request(webrtc_config={"iceServers": [{"urls": ["stun:other"]}]})
    )

    (server,) = platform.spawned_request.webrtc_config.iceServers
    assert server.urls == ["stun:other"]


def test_empty_plans_start_a_cpu_worker_with_only_a_timeout(platform):
    modal_worker.start_worker(_request(requested_plan="unknown", requested_gpu="T4"))

    assert platform.modal.called("Cls.from_name") == [
        {"app_name": "webrtc-app", "name": "RTCPeerConnectionModalCPU"}
    ]
    assert platform.modal.called("with_options") == [{"timeout": 120}]
    assert platform.spawned_options == {"timeout": 120}


def test_plan_resources_and_region_are_applied_in_order(platform):
    platform.plans = PLANS

    modal_worker.start_worker(
        _request(requested_plan="webrtc-gpu-small", requested_region="eu-west")
    )

    assert platform.modal.called("Cls.from_name") == [
        {"app_name": "webrtc-app", "name": "RTCPeerConnectionModalGPU"}
    ]
    assert platform.modal.called("with_options") == [
        {"timeout": 120},
        {"gpu": "T4"},
        {"region": "eu-west"},
        {"memory": 8192},
        {"cpu": 4},
    ]
    assert platform.spawned_options == {
        "timeout": 120,
        "gpu": "T4",
        "region": "eu-west",
        "memory": 8192,
        "cpu": 4,
    }


def test_plan_without_a_gpu_starts_a_cpu_worker(platform):
    platform.plans = PLANS

    modal_worker.start_worker(_request(requested_plan="webrtc-cpu"))

    assert platform.modal.called("Cls.from_name")[0]["name"] == (
        "RTCPeerConnectionModalCPU"
    )
    assert platform.modal.called("with_options") == [{"timeout": 120}, {"memory": 2048}]
    assert platform.spawned_options == {"timeout": 120, "memory": 2048}


def test_requested_gpu_without_a_plan_maps_to_the_plan(platform):
    platform.plans = PLANS

    modal_worker.start_worker(_request(requested_plan=None, requested_gpu="A10G"))

    assert platform.spawned_request.requested_plan == "webrtc-gpu-large"
    assert platform.modal.called("Cls.from_name")[0]["name"] == (
        "RTCPeerConnectionModalGPU"
    )
    assert platform.modal.called("with_options") == [{"timeout": 120}, {"gpu": "A10G"}]
    assert platform.spawned_options == {"timeout": 120, "gpu": "A10G"}


@pytest.mark.parametrize(
    "overrides",
    [
        {"requested_plan": "unknown"},
        {"requested_plan": None, "requested_gpu": "unknown"},
    ],
)
def test_unknown_plan_or_gpu_is_refused(platform, overrides):
    platform.plans = PLANS

    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        modal_worker.start_worker(_request(**overrides))

    assert platform.modal.calls == []


@pytest.mark.parametrize("name", ["WEBRTC_MODAL_TOKEN_ID", "WEBRTC_MODAL_TOKEN_SECRET"])
@pytest.mark.parametrize("value", [None, ""])
def test_missing_credentials_stop_before_any_call(platform, monkeypatch, name, value):
    monkeypatch.setattr(configuration, name, value)

    with pytest.raises(LegacyHTTPError) as raised:
        modal_worker.start_worker(_request())

    assert raised.value.status_code == 501
    assert platform.workspace_calls == []
    assert platform.plans_requests == []
    assert platform.modal.calls == []


def test_missing_application_is_never_deployed(platform):
    platform.modal.app_deployed = False

    with pytest.raises(LegacyHTTPError) as raised:
        modal_worker.start_worker(_request())

    assert raised.value.status_code == 503
    assert [name for name, _ in platform.modal.calls] == [
        "Client.from_credentials",
        "App.lookup",
    ]


def test_missing_workflow_definition_is_fetched(platform):
    modal_worker.start_worker(
        _request(
            workflow_configuration={
                "type": "WorkflowConfiguration",
                "workspace_name": "claimed-workspace",
                "workflow_id": "wf",
                "workflow_version_id": "v7",
            }
        )
    )

    assert platform.specification_calls == [
        {
            "api_key": "body-key",
            "workspace_id": "resolved-workspace",
            "workflow_id": "wf",
            "workflow_version_id": "v7",
        }
    ]
    workflow = platform.spawned_request.workflow_configuration
    assert workflow.workflow_specification == FETCHED_SPECIFICATION


def test_given_workflow_definition_is_not_fetched(platform):
    modal_worker.start_worker(_request())

    assert platform.specification_calls == []
    workflow = platform.spawned_request.workflow_configuration
    assert workflow.workflow_specification == SPECIFICATION


def test_missing_processing_timeout_becomes_the_maximum(platform):
    modal_worker.start_worker(_request(processing_timeout=None))

    assert platform.modal.called("with_options") == [{"timeout": 98765}]
    assert platform.spawned_options == {"timeout": 98765}
    assert platform.spawned_request.processing_timeout == 98765


HF_IDS = "org/first, org/second"
PRELOADED_MODELS = "a/b, c/d"
DETECTION_STEP_TYPE = "roboflow_core/roboflow_object_detection_model@v2"


class _UnreadableDefinition(dict):
    def _refuse(self, *args, **kwargs):
        raise AssertionError("The workflow definition was read")

    __getitem__ = __iter__ = __contains__ = get = items = values = _refuse


def _start_with_steps(steps) -> None:
    modal_worker.start_worker(
        _request(
            workflow_configuration={
                "type": "WorkflowConfiguration",
                "workflow_specification": {"version": "1.0", "steps": steps},
            }
        )
    )


@pytest.mark.parametrize("value", [None, ""])
def test_definition_is_not_inspected_without_preload_settings(
    platform, monkeypatch, value
):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_HF_IDS", value)
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_MODELS", value)
    request = _request()
    request.workflow_configuration.workflow_specification = _UnreadableDefinition(
        steps=[]
    )

    modal_worker.start_worker(request)

    assert platform.spawned_parameters == {"preload_hf_ids": "", "preload_models": ""}


@pytest.mark.parametrize(
    "step_type, model_id, expected",
    [
        (DETECTION_STEP_TYPE, "workspace/some-name", HF_IDS),
        (DETECTION_STEP_TYPE, "some-name", HF_IDS),
        (DETECTION_STEP_TYPE, "yolo26n-sem-1024", HF_IDS),
        (DETECTION_STEP_TYPE, "project/3", ""),
        (DETECTION_STEP_TYPE, "yolov8n-640", ""),
        (DETECTION_STEP_TYPE, "workspace/project/3", ""),
        (DETECTION_STEP_TYPE, "workspace/project/name", ""),
        ("roboflow_core/roboflow_classification_model@v2", "some-name", ""),
    ],
)
def test_hf_ids_are_preloaded_for_an_instant_model(
    platform, monkeypatch, step_type, model_id, expected
):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_HF_IDS", HF_IDS)

    _start_with_steps(
        [
            {"type": "roboflow_core/crop@v1"},
            {"type": step_type, "model_id": model_id},
        ]
    )

    assert platform.spawned_parameters == {
        "preload_hf_ids": expected,
        "preload_models": "",
    }


@pytest.mark.parametrize(
    "setting, model_id, expected",
    [
        (PRELOADED_MODELS, "a/b", PRELOADED_MODELS),
        (PRELOADED_MODELS, "c/d", PRELOADED_MODELS),
        (PRELOADED_MODELS, "e/f", ""),
        (PRELOADED_MODELS, "a/b, c/d", ""),
        ("a/b, coco/3", "yolov8n-640", "a/b, coco/3"),
        ("a/b, yolov8n-640", "yolov8n-640", "a/b, yolov8n-640"),
    ],
)
def test_models_are_preloaded_when_a_step_uses_one(
    platform, monkeypatch, setting, model_id, expected
):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_MODELS", setting)

    _start_with_steps([{"type": "any/step@v1"}, {"type": "any", "model_id": model_id}])

    assert platform.spawned_parameters == {
        "preload_hf_ids": "",
        "preload_models": expected,
    }


@pytest.mark.parametrize(
    "definition",
    [
        {"version": "1.0"},
        {"steps": None},
        {"steps": 7},
        {"steps": {"model_id": "a/b"}},
        {"steps": [None, 7, "model_id", ["model_id"]]},
        {"steps": [{"model_id": 7, "type": DETECTION_STEP_TYPE}]},
        {"steps": [{"model_id": ["a/b"], "type": DETECTION_STEP_TYPE}]},
        {"steps": [{"type": DETECTION_STEP_TYPE}]},
        {"steps": [{"model_id": "some-name"}]},
        {"steps": [{"model_id": "some-name", "type": None}]},
        {"steps": [{"model_id": "some-name", "type": [DETECTION_STEP_TYPE]}]},
    ],
)
def test_malformed_definition_preloads_nothing(platform, monkeypatch, definition):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_HF_IDS", HF_IDS)
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_MODELS", PRELOADED_MODELS)

    modal_worker.start_worker(
        _request(
            workflow_configuration={
                "type": "WorkflowConfiguration",
                "workflow_specification": definition,
            }
        )
    )

    assert platform.spawned_parameters == {"preload_hf_ids": "", "preload_models": ""}


def test_malformed_step_does_not_hide_a_later_match(platform, monkeypatch):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_HF_IDS", HF_IDS)
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_MODELS", PRELOADED_MODELS)

    _start_with_steps([None, {"type": DETECTION_STEP_TYPE, "model_id": "a/b"}])

    assert platform.spawned_parameters == {
        "preload_hf_ids": HF_IDS,
        "preload_models": PRELOADED_MODELS,
    }


def test_fetched_definition_is_inspected(platform, monkeypatch):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_PRELOAD_MODELS", PRELOADED_MODELS)
    monkeypatch.setattr(
        workflows_host,
        "get_workflow_specification",
        lambda **kwargs: {"steps": [{"type": "any", "model_id": "c/d"}]},
    )

    modal_worker.start_worker(
        _request(
            workflow_configuration={
                "type": "WorkflowConfiguration",
                "workflow_id": "wf",
            }
        )
    )

    assert platform.spawned_parameters["preload_models"] == PRELOADED_MODELS


@pytest.mark.parametrize("cancel_error", [None, RuntimeError("cancel failed")])
def test_worker_that_does_not_answer_is_cancelled(platform, cancel_error):
    platform.modal.answer = Empty()
    platform.modal.cancel_error = cancel_error

    with pytest.raises(RoboflowAPITimeoutError):
        modal_worker.start_worker(_request())

    assert len(platform.modal.called("cancel")) == 1


def test_text_of_a_failed_cancel_is_not_logged(platform, caplog):
    platform.modal.answer = Empty()
    platform.modal.cancel_error = RuntimeError("private-cancel-detail")

    with caplog.at_level("DEBUG", logger="inference_server"):
        with pytest.raises(RoboflowAPITimeoutError):
            modal_worker.start_worker(_request())

    assert "RuntimeError" in caplog.text
    assert "private-cancel-detail" not in caplog.text


def test_plans_are_requested_with_the_key_and_cached(platform):
    platform.plans = PLANS

    first = modal_worker.get_webrtc_plans("plans-key")
    second = modal_worker.get_webrtc_plans("other-key")

    assert first["webrtc-gpu-small"].model_dump() == PLANS["webrtc-gpu-small"]
    assert second == first
    assert platform.plans_requests == [
        (
            "https://metrics.example.com/webrtc_plans",
            {
                "headers": {"Authorization": "Bearer plans-key"},
                "timeout": 1,
                "verify": True,
            },
        )
    ]


def test_plans_address_has_a_single_slash(platform, monkeypatch):
    monkeypatch.setattr(
        configuration, "METRICS_COLLECTOR_BASE_URL", "https://metrics.example.com/"
    )

    modal_worker.get_webrtc_plans("plans-key")

    ((url, _),) = platform.plans_requests
    assert url == "https://metrics.example.com/webrtc_plans"


def test_empty_plans_are_not_cached(platform):
    assert modal_worker.get_webrtc_plans("plans-key") == {}

    platform.plans = PLANS

    assert set(modal_worker.get_webrtc_plans("plans-key")) == set(PLANS)
    assert len(platform.plans_requests) == 2


@pytest.mark.parametrize(
    "status, plans",
    [
        (500, PLANS),
        (200, ["not", "an", "object"]),
        (200, requests.exceptions.ConnectionError("unreachable")),
    ],
)
def test_failed_plans_request_answers_no_plans(platform, status, plans):
    platform.plans_status = status
    platform.plans = plans

    assert modal_worker.get_webrtc_plans("plans-key") == {}
    assert len(platform.plans_requests) == 1


def test_plans_body_that_is_not_json_answers_no_plans(platform, monkeypatch):
    def broken_json():
        raise requests.exceptions.JSONDecodeError("broken", "", 0)

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kwargs: SimpleNamespace(status_code=200, json=broken_json),
    )

    assert modal_worker.get_webrtc_plans("plans-key") == {}


def test_plans_are_not_requested_in_offline_mode(platform, monkeypatch):
    monkeypatch.setattr(configuration, "OFFLINE_MODE", True)
    platform.plans = PLANS

    assert modal_worker.get_webrtc_plans("plans-key") == {}
    assert platform.plans_requests == []


def test_plan_that_does_not_parse_is_skipped(platform):
    platform.plans = {
        "wrong-type": {"ram_mb": "plenty"},
        "not-an-object": "T4",
        "valid": {"gpu": "T4"},
    }

    assert set(modal_worker.get_webrtc_plans("plans-key")) == {"valid"}


def test_key_quoted_by_a_request_error_is_not_logged(platform, caplog):
    platform.plans = requests.exceptions.InvalidHeader("Bearer plans-key")

    with caplog.at_level("DEBUG", logger="inference_server"):
        modal_worker.get_webrtc_plans("plans-key")

    assert "InvalidHeader" in caplog.text
    assert "plans-key" not in caplog.text


UNSUPPORTED_SWITCHES = [
    "WEBRTC_MODAL_USAGE_QUOTA_ENABLED",
    "WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED",
    "WEBRTC_MODAL_ENFORCE_REGION",
]

_SETTINGS_CODE = (
    "import json; from inference_server import configuration as c; "
    "print(json.dumps({name: getattr(c, name) for name in dir(c) "
    "if name.startswith(('WEBRTC_WORK', 'WEBRTC_MODAL'))}))"
)


def _settings(**overrides) -> dict:
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("WEBRTC_", "PROJECT", "OFFLINE_MODE"))
    }
    env.update(overrides)
    result = subprocess.run(
        [sys.executable, "-c", _SETTINGS_CODE], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    settings = json.loads(result.stdout.strip().splitlines()[-1])

    return settings


def test_settings_defaults():
    assert _settings() == {
        "WEBRTC_WORKER_ENABLED": False,
        "WEBRTC_MODAL_TOKEN_ID": None,
        "WEBRTC_MODAL_TOKEN_SECRET": None,
        "WEBRTC_MODAL_APP_NAME": "inference-webrtc-roboflow-platform",
        "WEBRTC_MODAL_RESPONSE_TIMEOUT": 60,
        "WEBRTC_MODAL_FUNCTION_TIME_LIMIT": 3600,
        "WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT": 604800,
        "WEBRTC_MODAL_PRELOAD_HF_IDS": None,
        "WEBRTC_MODAL_PRELOAD_MODELS": None,
        "WEBRTC_MODAL_USAGE_QUOTA_ENABLED": False,
        "WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED": False,
        "WEBRTC_MODAL_ENFORCE_REGION": False,
    }


def test_settings_read_from_the_environment():
    settings = _settings(
        PROJECT="roboflow-staging",
        WEBRTC_WORKER_ENABLED="True",
        WEBRTC_MODAL_TOKEN_ID="\"token-id'",
        WEBRTC_MODAL_TOKEN_SECRET="'token-secret'",
        WEBRTC_MODAL_PRELOAD_HF_IDS=HF_IDS,
        WEBRTC_MODAL_PRELOAD_MODELS=PRELOADED_MODELS,
        **{name: "True" for name in UNSUPPORTED_SWITCHES},
    )

    assert settings["WEBRTC_WORKER_ENABLED"] is True
    assert settings["WEBRTC_MODAL_TOKEN_ID"] == "token-id"
    assert settings["WEBRTC_MODAL_TOKEN_SECRET"] == "token-secret"
    assert settings["WEBRTC_MODAL_APP_NAME"] == "inference-webrtc-roboflow-staging"
    assert settings["WEBRTC_MODAL_PRELOAD_HF_IDS"] == HF_IDS
    assert settings["WEBRTC_MODAL_PRELOAD_MODELS"] == PRELOADED_MODELS
    assert [settings[name] for name in UNSUPPORTED_SWITCHES] == [True, True, True]


def test_offline_mode_drops_the_modal_credentials():
    settings = _settings(
        OFFLINE_MODE="True",
        WEBRTC_MODAL_TOKEN_ID="token-id",
        WEBRTC_MODAL_TOKEN_SECRET="token-secret",
    )

    assert settings["WEBRTC_MODAL_TOKEN_ID"] is None
    assert settings["WEBRTC_MODAL_TOKEN_SECRET"] is None


_APPLICATION_CODE = (
    "import json; from inference_server.app import app; "
    "from streamvision.webrtc_worker.entities import WebRTCWorkerRequest; "
    "print(json.dumps(["
    "'/initialise_webrtc_worker' in app.openapi()['paths'], "
    "WebRTCWorkerRequest.model_fields['processing_timeout'].default]))"
)


def _import_application(tmp_path, **overrides) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "MODEL_CACHE_DIR": str(tmp_path / "cache"),
        "OFFLINE_MODE": "true",
        "_ROBOFLOW_INFERENCE_OFFLINE_MODE_AT_PROCESS_START": "true",
        **overrides,
    }
    result = subprocess.run(
        [sys.executable, "-c", _APPLICATION_CODE],
        env=env,
        capture_output=True,
        text=True,
    )

    return result


def test_application_applies_the_time_limit_to_requests_without_a_timeout(tmp_path):
    result = _import_application(
        tmp_path,
        WEBRTC_WORKER_ENABLED="True",
        WEBRTC_MODAL_FUNCTION_TIME_LIMIT="600",
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [True, 600]


@pytest.mark.parametrize(
    "enabled", [*([name] for name in UNSUPPORTED_SWITCHES), UNSUPPORTED_SWITCHES]
)
def test_application_refuses_unsupported_switches(tmp_path, enabled):
    result = _import_application(
        tmp_path, WEBRTC_WORKER_ENABLED="True", **{name: "True" for name in enabled}
    )

    assert result.returncode != 0
    error_line = result.stderr.strip().splitlines()[-1]
    assert error_line.startswith("RuntimeError: ")
    assert "not supported by this server" in error_line
    assert [name for name in UNSUPPORTED_SWITCHES if name in error_line] == enabled


def test_unsupported_switches_are_ignored_without_the_route(tmp_path):
    result = _import_application(
        tmp_path, **{name: "True" for name in UNSUPPORTED_SWITCHES}
    )

    assert result.returncode == 0, result.stderr
    route_is_served, _ = json.loads(result.stdout.strip().splitlines()[-1])
    assert route_is_served is False


def test_delegated_worker_plan_requires_direct_https(monkeypatch):
    monkeypatch.setattr(modal_worker, "_WEBRTC_PLANS", {})
    monkeypatch.setattr(configuration, "API_BASE_URL", "https://api.example.com")
    monkeypatch.setattr(
        configuration, "METRICS_COLLECTOR_BASE_URL", "https://other.example"
    )
    seen = []

    def get(url, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(status_code=307)

    monkeypatch.setattr(modal_worker.requests, "get", get)
    assert not modal_worker.get_webrtc_plans("wfgr_test")
    assert not seen
    monkeypatch.setattr(
        configuration, "METRICS_COLLECTOR_BASE_URL", configuration.API_BASE_URL
    )
    assert not modal_worker.get_webrtc_plans("wfgr_test")
    assert len(seen) == 1 and seen[0]["verify"] and not seen[0]["allow_redirects"]


def test_delegated_spawn_requires_worker_deadline_support(platform, monkeypatch):
    request = _request(api_key="wfgr_test")
    expires_at = 4_000_000_000
    assert request.bind_workflow_grant(expires_at)
    modal_worker.start_worker(request)
    (call,) = platform.modal.called("spawn")
    assert call["workflow_grant_expires_at"] == expires_at

    def old_worker(options, parameters, webrtc_request, q):
        pytest.fail("Worker without a deadline must not start")

    monkeypatch.setattr(platform.modal, "_spawn", old_worker)
    with pytest.raises(TypeError, match="workflow_grant_expires_at"):
        modal_worker.start_worker(request)
