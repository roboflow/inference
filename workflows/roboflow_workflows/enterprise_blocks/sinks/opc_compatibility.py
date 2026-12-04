"""Guard for the OPC UA blocks on interpreters their client library cannot serve."""

import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Optional, Tuple

from roboflow_workflows.errors import WorkflowEnvironmentConfigurationError

# asyncua 1.x cannot open a connection on Python 3.14: decoding the server's type
# descriptions raises `TypeError: issubclass() arg 1 must be a class`. asyncua 2.x
# works there, but the OPC UA blocks use 1.x client internals and are not ported yet.
FIRST_PYTHON_REQUIRING_ASYNCUA_2 = (3, 14)


def opc_ua_client_supported(
    python_version: Optional[Tuple[int, int]] = None,
    asyncua_version: Optional[str] = None,
) -> bool:
    """Tell whether the installed asyncua can connect on this interpreter.

    Args:
        python_version: `(major, minor)` to check. Defaults to the running interpreter.
        asyncua_version: asyncua version to check. Defaults to the installed one.

    Returns:
        False for asyncua 1.x (or an unknown version) on Python 3.14 and newer.
    """
    if python_version is None:
        python_version = (sys.version_info.major, sys.version_info.minor)
    if python_version < FIRST_PYTHON_REQUIRING_ASYNCUA_2:
        return True
    if asyncua_version is None:
        try:
            asyncua_version = version("asyncua")
        except PackageNotFoundError:
            return False
    try:
        return int(asyncua_version.split(".")[0]) >= 2
    except ValueError:
        return False


def ensure_opc_ua_client_supported(block_name: str) -> None:
    """Fail the step initialisation with a clear message instead of a retry loop.

    Args:
        block_name: Name of the block, used in the error message.

    Raises:
        WorkflowEnvironmentConfigurationError: The installed asyncua cannot connect
            on this Python version.
    """
    if opc_ua_client_supported():
        return
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    raise WorkflowEnvironmentConfigurationError(
        public_message=(
            f"The {block_name} block is not supported on Python {python_version} yet. "
            "Its OPC UA client library (asyncua 1.x) cannot connect to a server on "
            "Python 3.14 and newer. Run this workflow on Python 3.11, 3.12 or 3.13."
        ),
        context="workflow_compilation | steps_initialisation",
    )
