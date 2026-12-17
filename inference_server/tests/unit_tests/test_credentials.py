from unittest import mock

import pytest

from inference_server import credentials
from inference_server.credentials import (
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


def _warnings(logger):
    return [call.args[0] % call.args[1:] for call in logger.warning.call_args_list]


def test_secondary_match_is_logged_without_value_at_most_once_per_interval():
    clock = [1000.0]
    with mock.patch.object(
        credentials.time, "monotonic", side_effect=lambda: clock[0]
    ), mock.patch.object(credentials, "logger") as logger:
        for _ in range(3):
            assert primary_or_secondary_secret_matches(
                "secondary-value",
                primary="primary-value",
                secondary="secondary-value",
                credential_name="SOME_CREDENTIAL",
            )
        clock[0] += credentials.SECONDARY_MATCH_LOG_INTERVAL_S
        assert primary_or_secondary_secret_matches(
            "secondary-value",
            primary="primary-value",
            secondary="secondary-value",
            credential_name="SOME_CREDENTIAL",
        )

    assert (
        _warnings(logger)
        == ["Request matched the secondary value of SOME_CREDENTIAL."] * 2
    )
    logger.info.assert_not_called()


def test_primary_match_is_not_logged():
    with mock.patch.object(credentials, "logger") as logger:
        assert primary_or_secondary_secret_matches(
            "primary-value",
            primary="primary-value",
            secondary="secondary-value",
            credential_name="SOME_CREDENTIAL",
        )

    assert logger.method_calls == []


def test_each_credential_name_has_its_own_log_interval():
    with mock.patch.object(credentials, "logger") as logger:
        for credential_name in ("FIRST_CREDENTIAL", "SECOND_CREDENTIAL"):
            assert primary_or_secondary_secret_matches(
                "secondary-value",
                primary="primary-value",
                secondary="secondary-value",
                credential_name=credential_name,
            )

    assert _warnings(logger) == [
        "Request matched the secondary value of FIRST_CREDENTIAL.",
        "Request matched the secondary value of SECOND_CREDENTIAL.",
    ]
