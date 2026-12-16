"""Keep live-server tests out of ordinary unit and repository collection."""

from pathlib import Path


def pytest_ignore_collect(collection_path, config):
    """Require the dedicated pytest configuration for the live suites."""
    if config.rootpath != Path(__file__).resolve().parent:
        return True
    return None
