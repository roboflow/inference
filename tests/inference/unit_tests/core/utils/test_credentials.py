from typing import Optional
from unittest import mock

import pytest

from inference.core.utils import credentials
from inference.core.utils.credentials import (
    primary_or_secondary_secret_matches,
    secret_matches_any,
)


@pytest.fixture(autouse=True)
def _reset_secondary_match_log(monkeypatch) -> None:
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
def test_secret_matches_any(
    presented: object, candidates: tuple, expected: Optional[int]
) -> None:
    assert secret_matches_any(presented, candidates) == expected


def test_secret_matches_any_stops_at_first_match_and_skips_unusable_candidates() -> (
    None
):
    with mock.patch.object(
        credentials.hmac, "compare_digest", wraps=credentials.hmac.compare_digest
    ) as compare_digest:
        assert secret_matches_any("primary", ("primary", "secondary")) == 0
        assert secret_matches_any("secondary", (None, "", "primary", "secondary")) == 3

    assert compare_digest.call_count == 3


def test_secondary_match_is_logged_without_value_at_most_once_per_interval() -> None:
    clock = [1000.0]
    with mock.patch.object(
        credentials.time, "monotonic", side_effect=lambda: clock[0]
    ), mock.patch.object(credentials, "logger") as logger:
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

    assert logger.warning.call_count == 2
    logger.info.assert_not_called()
    for call in logger.warning.call_args_list:
        rendered = " ".join(str(arg) for arg in call.args)
        assert "SOME_CREDENTIAL" in rendered
        assert "secondary-value" not in rendered
        assert "primary-value" not in rendered


def test_primary_match_is_not_logged() -> None:
    with mock.patch.object(credentials, "logger") as logger:
        assert primary_or_secondary_secret_matches(
            presented="primary-value",
            primary="primary-value",
            secondary="secondary-value",
            credential_name="SOME_CREDENTIAL",
        )

    logger.warning.assert_not_called()


def test_each_credential_name_has_its_own_log_interval() -> None:
    with mock.patch.object(credentials, "logger") as logger:
        for credential_name in ("FIRST_CREDENTIAL", "SECOND_CREDENTIAL"):
            assert primary_or_secondary_secret_matches(
                "secondary-value",
                primary="primary-value",
                secondary="secondary-value",
                credential_name=credential_name,
            )

    rendered = [str(call.args[0]) for call in logger.warning.call_args_list]
    assert len(rendered) == 2
    assert "FIRST_CREDENTIAL" in rendered[0]
    assert "SECOND_CREDENTIAL" in rendered[1]
