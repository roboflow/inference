"""Public contract changes need an explicit review of the affected IDs."""

import json

from tests.v2.support.block_contracts import SNAPSHOT, shipped_contracts


def test_shipped_block_contracts():
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    actual = shipped_contracts()
    changed = sorted(
        identity
        for identity in expected.keys() | actual.keys()
        if expected.get(identity) != actual.get(identity)
    )
    assert not changed, (
        f"Review new, removed or changed contracts {changed}. "
        "To regenerate, run python -m tests.v2.support.block_contracts"
    )
    assert list(actual) == list(expected), "Review the shipped registration order"
