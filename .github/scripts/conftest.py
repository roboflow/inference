"""Shared checkout for offline tests of the standalone Python package builds."""

import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def pypi_build_checkout(tmp_path):
    """Copy the build inputs, including local sources used by uv lock --check."""
    checkout = tmp_path / "checkout"
    for relative in (
        "Makefile",
        "README.md",
        ".release/pypi/build-requirements.txt",
        ".release/pypi/inference.sdk.setup.py",
        "inference/core/version.py",
        "requirements/requirements.sdk.http.txt",
        "requirements/requirements.sdk.webrtc.txt",
    ):
        destination = checkout / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    for project in (".release/pypi/sdk", "inference_sdk", "workflows", "stream_vision"):
        shutil.copytree(
            ROOT / project,
            checkout / project,
            ignore=shutil.ignore_patterns(
                ".venv", "dist", "build", "*.egg-info", "tests", "__pycache__"
            ),
        )
    return checkout
