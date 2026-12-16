"""Keep live-server tests out of ordinary unit and repository collection."""

from pathlib import Path

import pytest

pytest.register_assert_rewrite("scenarios", "load.v1_workflows", "load.v2_workflows")


def pytest_ignore_collect(collection_path, config):
    """Require the dedicated pytest configuration for the live suites."""
    if config.rootpath != Path(__file__).resolve().parent:
        return True
    return None
