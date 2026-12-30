"""Decides whether a `-m` expression asks for `token_expensive` tests.

Kept apart from `conftest.py` so that it can be tested without loading models.
"""

import ast
from typing import Collection

TOKEN_EXPENSIVE_MARKER = "token_expensive"


def selects_token_expensive(mark_expression: str, markers: Collection[str]) -> bool:
    """Tell whether `-m <mark_expression>` selects a test because of the marker.

    A test spends tokens only when the expression asks for it by name. The
    expression must match the test with its markers and must stop matching once
    `token_expensive` is taken away. `not slow` and `not token_expensive_typo`
    match either way, so they do not count.

    Args:
        mark_expression: Value of pytest's `-m` option.
        markers: Names of the markers the test carries.

    Returns:
        True when the test may run. False for an empty expression and for one
        this function cannot read, which keeps the test skipped.
    """
    other_markers = set(markers) - {TOKEN_EXPENSIVE_MARKER}
    try:
        expression = ast.parse(mark_expression.strip(), mode="eval").body
        matches_with_marker = _matches(
            expression, markers={*other_markers, TOKEN_EXPENSIVE_MARKER}
        )
        matches_without_marker = _matches(expression, markers=other_markers)
    except (SyntaxError, ValueError):
        return False

    return matches_with_marker and not matches_without_marker


def _matches(node: ast.expr, *, markers: Collection[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in markers

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _matches(node.operand, markers=markers)

    if isinstance(node, ast.BoolOp):
        results = [_matches(value, markers=markers) for value in node.values]
        return all(results) if isinstance(node.op, ast.And) else any(results)

    raise ValueError(f"unsupported element of a marker expression: {ast.dump(node)}")
