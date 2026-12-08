"""Tests of the rule that decides when billed `token_expensive` tests may run."""

from typing import Set

import pytest

from tests.workflows.integration_tests.token_expensive_selection import (
    selects_token_expensive,
)


@pytest.mark.parametrize(
    "mark_expression",
    [
        "token_expensive",
        " token_expensive ",
        "(token_expensive)",
        "token_expensive and not slow",
        "token_expensive or slow",
    ],
)
def test_expression_that_names_the_marker_selects_the_test(
    mark_expression: str,
) -> None:
    # when
    result = selects_token_expensive(mark_expression, markers={"token_expensive"})

    # then
    assert result is True


@pytest.mark.parametrize(
    "mark_expression",
    [
        "",
        "not slow",
        "slow",
        "not token_expensive",
        "not token_expensive_typo",
        "token_expensive_typo",
        "slow or not token_expensive",
        "token_expensive and slow",
    ],
)
def test_expression_that_does_not_ask_for_the_marker_keeps_the_test_skipped(
    mark_expression: str,
) -> None:
    # when
    result = selects_token_expensive(mark_expression, markers={"token_expensive"})

    # then
    assert result is False


@pytest.mark.parametrize(
    "mark_expression, markers, expected_result",
    [
        # selected by `slow` alone, so the run did not ask to spend tokens
        ("slow or not token_expensive", {"token_expensive", "slow"}, False),
        ("slow", {"token_expensive", "slow"}, False),
        ("token_expensive and slow", {"token_expensive", "slow"}, True),
        ("token_expensive and not slow", {"token_expensive", "slow"}, False),
    ],
)
def test_other_markers_of_the_test_are_taken_into_account(
    mark_expression: str, markers: Set[str], expected_result: bool
) -> None:
    # when
    result = selects_token_expensive(mark_expression, markers=markers)

    # then
    assert result is expected_result


@pytest.mark.parametrize(
    "mark_expression",
    ["token_expensive and", "token_expensive(cost=1)", "token_expensive == 1", "1"],
)
def test_expression_that_cannot_be_read_keeps_the_test_skipped(
    mark_expression: str,
) -> None:
    # when
    result = selects_token_expensive(mark_expression, markers={"token_expensive"})

    # then
    assert result is False
