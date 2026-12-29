"""Tests for the Docker Hub tag guard, without network or credentials."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "docker_hub_tag_state.py"
SPEC = importlib.util.spec_from_file_location("docker_hub_tag_state", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = guard
SPEC.loader.exec_module(guard)

CONTROL = "known-tag"
TARGET = "new-tag"


def registry(**statuses):
    """A fake HEAD function: tag -> status (None = network error)."""
    calls = []

    def head(tag):
        calls.append(tag)
        return statuses[tag]

    head.calls = calls
    return head


def test_absent_only_after_the_control_tag_is_visible():
    head = registry(**{CONTROL: 200, TARGET: 404})

    assert guard.tag_state(head, TARGET, CONTROL) == "absent"
    assert head.calls == [CONTROL, TARGET]


def test_present():
    assert guard.tag_state(registry(**{CONTROL: 200, TARGET: 200}), TARGET, CONTROL) == "present"


def test_a_404_is_not_trusted_when_the_control_tag_is_invisible():
    # A token without access to a private repository gets 404 for every tag.
    with pytest.raises(guard.TagStateUnknown):
        guard.tag_state(registry(**{CONTROL: 404, TARGET: 404}), TARGET, CONTROL)


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503, None])
def test_registry_errors_are_unknown(status):
    with pytest.raises(guard.TagStateUnknown):
        guard.tag_state(registry(**{CONTROL: 200, TARGET: status}), TARGET, CONTROL)


@pytest.mark.parametrize("status", [401, 429, 502, None])
def test_control_errors_are_unknown(status):
    with pytest.raises(guard.TagStateUnknown):
        guard.tag_state(registry(**{CONTROL: status, TARGET: 404}), TARGET, CONTROL)


def test_transient_errors_are_retried_until_a_definite_answer():
    answers = iter([503, None, 404])
    sleeps = []
    head = guard.with_retries(lambda tag: next(answers), sleep=sleeps.append)

    assert head(TARGET) == 404
    assert sleeps == [2, 4]


def test_persistent_rate_limit_stays_an_error():
    head = guard.with_retries(lambda tag: 429, sleep=lambda seconds: None)

    assert head(TARGET) == 429


def test_definite_answers_are_not_retried():
    calls = []
    head = guard.with_retries(lambda tag: calls.append(tag) or 401, sleep=lambda seconds: None)

    assert head(TARGET) == 401
    assert len(calls) == 1


def test_missing_credentials_are_unknown(monkeypatch):
    monkeypatch.delenv("DOCKERHUB_USERNAME", raising=False)
    monkeypatch.delenv("DOCKERHUB_TOKEN", raising=False)

    assert guard.main(["roboflow/l4t-ml", TARGET, CONTROL]) == guard.EXIT_UNKNOWN


def test_wrong_arguments_are_unknown():
    assert guard.main(["roboflow/l4t-ml"]) == guard.EXIT_UNKNOWN
