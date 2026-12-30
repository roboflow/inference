"""Unit tests for structured error responses."""

import json
import pickle

from inference_server.errors import (
    REFUSAL_HEADER,
    REFUSAL_LOAD_TIMEOUT,
    REFUSAL_NO_ROOM,
    ServerBusyError,
    error_response,
    refusal_headers,
)


def test_basic_error():
    resp = error_response(400, "MISSING_PARAM", "model_id required")
    assert resp.status_code == 400
    body = json.loads(resp.body)
    assert body["error_code"] == "MISSING_PARAM"
    assert body["description"] == "model_id required"
    assert "actionable_follow_up" not in body
    assert "help_url" not in body


def test_error_with_follow_up():
    resp = error_response(
        404, "NOT_FOUND", "model not loaded", follow_up="load it first"
    )
    body = json.loads(resp.body)
    assert body["actionable_follow_up"] == "load it first"


def test_error_with_help_url():
    resp = error_response(500, "ERR", "failed", help_url="https://docs.example.com")
    body = json.loads(resp.body)
    assert body["help_url"] == "https://docs.example.com"


def test_error_with_headers():
    resp = error_response(503, "LOADING", "loading", headers={"Retry-After": "5"})
    assert resp.headers.get("Retry-After") == "5"


def test_content_type_is_json():
    resp = error_response(400, "ERR", "msg")
    assert resp.media_type == "application/json"


def test_refusal_constants():
    assert REFUSAL_HEADER == "X-Inference-Refusal"
    assert REFUSAL_NO_ROOM == "no_room"
    assert REFUSAL_LOAD_TIMEOUT == "load_timeout"


def test_refusal_headers_with_a_reason():
    assert refusal_headers(7, refusal="no_room") == {
        "Retry-After": "7",
        "X-Inference-Refusal": "no_room",
    }


def test_refusal_headers_without_a_reason():
    assert refusal_headers(1) == {"Retry-After": "1"}
    assert refusal_headers(1, refusal=None) == {"Retry-After": "1"}
    assert refusal_headers(1, refusal="") == {"Retry-After": "1"}


def test_server_busy_error_has_no_reason_by_default():
    assert ServerBusyError("x").refusal is None


def test_server_busy_error_keeps_message_with_a_reason():
    error = ServerBusyError("x", refusal="no_room")

    assert error.refusal == "no_room"
    assert str(error) == "x"


def test_server_busy_error_survives_pickling():
    restored = pickle.loads(pickle.dumps(ServerBusyError("x", refusal="no_room")))

    assert isinstance(restored, ServerBusyError)
    assert str(restored) == "x"
    assert restored.refusal == "no_room"
