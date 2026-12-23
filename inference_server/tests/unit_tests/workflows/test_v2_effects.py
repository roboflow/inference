"""Request-scoped background effect ownership without a network sink."""

import threading
from unittest.mock import Mock

import pytest

from inference_server.workflows import v2


def test_http_request_defers_drain_and_owns_its_runner(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    runners = []

    def slow_effect():
        started.set()
        assert release.wait(timeout=5)
        return False, ""

    def execute(definition, *, payload, provider, effects):
        runners.append(effects)
        if len(runners) == 1:
            assert effects.deliver(slow_effect, label="fake")[0] is False
        return "response"

    monkeypatch.setattr(v2, "_execute", execute)
    tasks = Mock()
    try:
        for _ in range(2):
            assert (
                v2.execute({}, payload=None, provider=None, background_tasks=tasks)
                == "response"
            )
        assert started.wait(timeout=2)
        assert runners[0] is not runners[1]
        assert runners[0].stats().pending == 1
        assert runners[1].stats().pending == 0
    finally:
        release.set()
        for call in tasks.add_task.call_args_list:
            call.args[0](**call.kwargs)

    assert runners[0].stats().completed == 1
    for runner in runners:
        with pytest.raises(RuntimeError, match="closed"):
            runner.deliver(slow_effect, label="closed")


def test_failed_http_request_closes_runner_without_response(monkeypatch):
    execute = Mock(side_effect=RuntimeError("failed"))
    monkeypatch.setattr(v2, "_execute", execute)
    tasks = Mock()

    with pytest.raises(RuntimeError, match="failed"):
        v2.execute({}, payload=None, provider=None, background_tasks=tasks)

    tasks.add_task.assert_not_called()
    runner = execute.call_args.kwargs["effects"]
    with pytest.raises(RuntimeError, match="closed"):
        runner.deliver(lambda: (False, ""), label="closed")


def test_real_webhook_step_schedules_only_the_injected_transport(monkeypatch):
    from types import SimpleNamespace

    from roboflow_workflows.v2.blocks.sinks.runtime import BACKGROUND_MESSAGE
    from roboflow_workflows.v2.blocks.sinks.webhook_sink.v1 import WebhookSinkBlock
    from roboflow_workflows.v2.engine import Catalogue, compile_workflow

    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowBatchInput", "name": "values", "kind": ["float"]}],
        "steps": [
            {
                "type": WebhookSinkBlock.type,
                "name": "hook",
                "url": "https://hooks.invalid/send",
                "method": "POST",
                "json_payload": {"value": "$inputs.values"},
                "fire_and_forget": True,
                "cooldown_seconds": 0,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "message", "selector": "$steps.hook.message"}
        ],
    }
    plan = compile_workflow(definition, catalogue=Catalogue([WebhookSinkBlock]))
    monkeypatch.setattr(v2, "prepare", lambda *args, **kwargs: plan)
    transport = Mock()
    monkeypatch.setattr(
        v2, "resources", lambda *args, **kwargs: {"webhook_client": transport}
    )
    tasks = Mock()
    payload = SimpleNamespace(
        inputs={"values": [3.0]},
        workflow_id=None,
        debug=False,
        enable_profiling=False,
        disable_sinks=False,
        excluded_fields=[],
    )

    response = v2.execute(
        definition, payload=payload, provider=None, background_tasks=tasks
    )
    cleanup = tasks.add_task.call_args
    cleanup.args[0](**cleanup.kwargs)

    assert response.outputs == [{"message": BACKGROUND_MESSAGE}]
    transport.assert_called_once()
