"""Expose the release SDK build as a local project for uv dependency resolution."""

import os
import runpy
from pathlib import Path

root = Path(__file__).resolve().parents[3]
os.chdir(root)
runpy.run_path(str(root / ".release/pypi/inference.sdk.setup.py"), run_name="__main__")
