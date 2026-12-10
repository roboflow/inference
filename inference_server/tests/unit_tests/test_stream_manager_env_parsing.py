import os
import subprocess
import sys

import pytest

_SCRIPT = (
    "from inference_server import configuration as c;"
    "print(c.STREAM_MANAGER_PORT, c.STREAM_MANAGER_SOCKET_TIMEOUT,"
    " c.STREAM_MANAGER_OPERATIONS_TIMEOUT)"
)


def _import_configuration(**overrides: str) -> subprocess.CompletedProcess:
    env = {**os.environ, **overrides}
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT], env=env, capture_output=True, text=True
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("STREAM_MANAGER_PORT", "auto"),
        ("STREAM_MANAGER_SOCKET_TIMEOUT", ""),
        ("STREAM_MANAGER_SOCKET_TIMEOUT", "soon"),
        ("STREAM_MANAGER_OPERATIONS_TIMEOUT", "never"),
    ],
)
def test_malformed_stream_manager_address_is_ignored_when_stream_api_is_off(
    name: str, value: str
) -> None:
    result = _import_configuration(ENABLE_STREAM_API="False", **{name: value})

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["7070", "5.0", "None"]


@pytest.mark.parametrize(
    "name, value",
    [
        ("STREAM_MANAGER_PORT", "auto"),
        ("STREAM_MANAGER_SOCKET_TIMEOUT", "soon"),
        ("STREAM_MANAGER_OPERATIONS_TIMEOUT", "never"),
    ],
)
def test_malformed_stream_manager_address_is_rejected_when_stream_api_is_on(
    name: str, value: str
) -> None:
    result = _import_configuration(ENABLE_STREAM_API="True", **{name: value})

    assert result.returncode != 0
    assert name in result.stderr


def test_stream_manager_address_is_read_when_stream_api_is_on() -> None:
    result = _import_configuration(
        ENABLE_STREAM_API="True",
        STREAM_MANAGER_PORT="7171",
        STREAM_MANAGER_SOCKET_TIMEOUT="2.5",
        STREAM_MANAGER_OPERATIONS_TIMEOUT="9",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["7171", "2.5", "9.0"]
