import logging
from unittest import mock

import pytest

from inference_server import credentials
from inference_server.credentials import (
    any_secret_configured,
    primary_or_secondary_secret_matches,
    secret_matches_any,
)


@pytest.fixture(autouse=True)
def _reset_secondary_match_log(monkeypatch):
    monkeypatch.setattr(credentials, "_last_secondary_match_log", {})


@pytest.mark.parametrize(
    "presented,candidates,expected",
    [
        ("primary", ("primary", "secondary"), 0),
        ("secondary", ("primary", "secondary"), 1),
        ("other", ("primary", "secondary"), None),
        ("primary", ("primary", None), 0),
        ("primary", ("primary", ""), 0),
        ("secondary", (None, "secondary"), 1),
        ("same", ("same", "same"), 0),
        ("", ("primary", ""), None),
        ("", ("", ""), None),
        (None, ("primary", "secondary"), None),
        (None, (None, None), None),
        (b"primary", ("primary", "secondary"), None),
        ("1", (1, "secondary"), None),
        ("\ud800", ("\ud800", "secondary"), None),
        ("secondary", ("\ud800", "secondary"), 1),
        ("primary", (), None),
    ],
)
def test_secret_matches_any(presented, candidates, expected):
    assert secret_matches_any(presented, candidates) == expected


def test_secret_matches_any_stops_at_first_match_and_skips_unusable_candidates():
    with mock.patch.object(
        credentials.hmac, "compare_digest", wraps=credentials.hmac.compare_digest
    ) as compare_digest:
        assert secret_matches_any("primary", ("primary", "secondary")) == 0
        assert secret_matches_any("secondary", (None, "", "primary", "secondary")) == 3

    assert compare_digest.call_count == 3


@pytest.mark.parametrize(
    "values,expected",
    [
        (("primary", "secondary"), True),
        ((None, "secondary"), True),
        (("primary", None), True),
        ((None, ""), False),
        (("", ""), False),
        ((None, None), False),
        ((), False),
    ],
)
def test_any_secret_configured(values, expected):
    assert any_secret_configured(*values) is expected


def test_secondary_match_is_logged_without_value_at_most_once_per_interval(caplog):
    clock = [1000.0]
    with mock.patch.object(
        credentials.time, "monotonic", side_effect=lambda: clock[0]
    ), caplog.at_level(logging.INFO, logger=credentials.__name__):
        for _ in range(3):
            assert primary_or_secondary_secret_matches(
                presented="secondary-value",
                primary="primary-value",
                secondary="secondary-value",
                credential_name="SOME_CREDENTIAL",
            )
        clock[0] += credentials.SECONDARY_MATCH_LOG_INTERVAL_S
        assert primary_or_secondary_secret_matches(
            presented="secondary-value",
            primary="primary-value",
            secondary="secondary-value",
            credential_name="SOME_CREDENTIAL",
        )

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    for message in messages:
        assert "SOME_CREDENTIAL" in message
        assert "secondary-value" not in message
        assert "primary-value" not in message


def test_primary_match_is_not_logged(caplog):
    with caplog.at_level(logging.INFO, logger=credentials.__name__):
        assert primary_or_secondary_secret_matches(
            presented="primary-value",
            primary="primary-value",
            secondary="secondary-value",
            credential_name="SOME_CREDENTIAL",
        )

    assert caplog.records == []
