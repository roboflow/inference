"""Serves the real ``modal/modal_app.py`` on localhost, in its own process.

Run as ``python sandbox_server.py PORT``. Used by ``test_sandbox_end_to_end.py``.
"""

import sys

import pytest
import uvicorn
from conftest import load_modal_app


def main(port: int) -> None:
    modal_app = load_modal_app(pytest.MonkeyPatch(), "modal_app")
    executor = modal_app.Executor()
    executor.workspace_id = "workspace-a"
    executor.identify()
    executor.preload_legacy_workflows_modules()
    uvicorn.run(executor.wsapp(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main(port=int(sys.argv[1]))
