import asyncio
import os
import sys
import threading
import time
from typing import Optional, Union
from unittest.mock import MagicMock, patch

import pytest
from asyncua import Server
from asyncua.client import Client as AsyncClient

# asyncua 1.x cannot open a connection on Python 3.14 (`TypeError: issubclass()
# arg 1 must be a class`), so the OPC UA blocks are not supported there yet.
pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="asyncua 1.x does not work on Python 3.14",
)


try:
    from asyncua.server.users import User, UserRole
except ImportError:
    from asyncua.crypto.permission_rules import User, UserRole

from asyncua.server.internal_session import InternalSession
from asyncua.sync import Client, sync_async_client_method
from asyncua.ua import NodeId
from asyncua.ua.uaerrors import BadNoMatch, BadTypeMismatch, BadUserAccessDenied

from inference.core.env import WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.workflows.execution_engine.core import ExecutionEngine
from inference.enterprise.workflows.enterprise_blocks.sinks.opc_writer import (
    v1 as opc_writer_v1,
)
from inference.enterprise.workflows.enterprise_blocks.sinks.opc_writer.v1 import (
    SESSION_TIMEOUT_SECONDS,
    OPCUAConnectionManager,
    get_connection_manager,
    opc_connect_and_write_value,
)
from tests.workflows.integration_tests.execution.conftest import bool_env
from tests.workflows.integration_tests.execution.workflows_gallery_collector.decorators import (
    add_to_workflows_gallery,
)

WORKFLOW_OPC_WRITER = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceParameter", "name": "opc_url"},
        {"type": "InferenceParameter", "name": "opc_namespace"},
        {"type": "InferenceParameter", "name": "opc_user_name"},
        {"type": "InferenceParameter", "name": "opc_password"},
        {"type": "InferenceParameter", "name": "opc_object_name"},
        {"type": "InferenceParameter", "name": "opc_variable_name"},
        {"type": "InferenceParameter", "name": "opc_value"},
        {"type": "InferenceParameter", "name": "opc_value_type"},
    ],
    "steps": [
        {
            "type": "roboflow_enterprise/opc_writer_sink@v1",
            "name": "opc_writer",
            "url": "$inputs.opc_url",
            "namespace": "$inputs.opc_namespace",
            "user_name": "$inputs.opc_user_name",
            "password": "$inputs.opc_password",
            "object_name": "$inputs.opc_object_name",
            "variable_name": "$inputs.opc_variable_name",
            "value": "$inputs.opc_value",
            "value_type": "$inputs.opc_value_type",
            "fire_and_forget": False,
        }
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "opc_writer_results",
            "selector": "$steps.opc_writer.*",
        }
    ],
}

WORKFLOW_OPC_WRITER_DIRECT_MODE = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceParameter", "name": "opc_url"},
        {"type": "InferenceParameter", "name": "opc_namespace"},
        {"type": "InferenceParameter", "name": "opc_user_name"},
        {"type": "InferenceParameter", "name": "opc_password"},
        {"type": "InferenceParameter", "name": "opc_object_name"},
        {"type": "InferenceParameter", "name": "opc_variable_name"},
        {"type": "InferenceParameter", "name": "opc_value"},
        {"type": "InferenceParameter", "name": "opc_value_type"},
    ],
    "steps": [
        {
            "type": "roboflow_enterprise/opc_writer_sink@v1",
            "name": "opc_writer",
            "url": "$inputs.opc_url",
            "namespace": "$inputs.opc_namespace",
            "user_name": "$inputs.opc_user_name",
            "password": "$inputs.opc_password",
            "object_name": "$inputs.opc_object_name",
            "variable_name": "$inputs.opc_variable_name",
            "value": "$inputs.opc_value",
            "value_type": "$inputs.opc_value_type",
            "fire_and_forget": False,
            "node_lookup_mode": "direct",
        }
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "opc_writer_results",
            "selector": "$steps.opc_writer.*",
        }
    ],
}


OPC_SERVER_STARTED = False
STOP_OPC_SERVER = False
SERVER_TASK = None


def start_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


users_db = {"user1": "password1"}


class UserManager:
    def get_user(self, iserver, username=None, password=None, certificate=None):
        if username in users_db and password == users_db[username]:
            return User(role=UserRole.User)
        return None


async def start_test_opc_server(
    url: str,
    namespace: str,
    object_name: str,
    variable_name: str,
    initial_value: float,
):
    global OPC_SERVER_STARTED
    global STOP_OPC_SERVER
    global SERVER_TASK

    server = Server(user_manager=UserManager())
    await server.init()
    server.set_endpoint(url)

    uri = namespace
    idx = await server.register_namespace(uri)

    # Support multi-level object hierarchy by splitting on "/"
    object_components = object_name.split("/")
    current_obj = server.nodes.objects

    # Create nested objects for each component in the path
    for component in object_components:
        current_obj = await current_obj.add_object(idx, component)

    # Add the main variable to the deepest object
    myvar = await current_obj.add_variable(idx, variable_name, initial_value)
    await myvar.set_writable()

    # Pre-create variables of all types for parametrized tests
    from asyncua.ua import VariantType

    # Boolean variables
    for val in [True, False]:
        var = await current_obj.add_variable(
            idx, f"BoolVar_{val}", val, varianttype=VariantType.Boolean
        )
        await var.set_writable()

    # Numeric type variables
    type_configs = [
        ("Double", 0.0, VariantType.Double),
        ("Float", 0.0, VariantType.Float),
        ("Int16", 0, VariantType.Int16),
        ("Int32", 0, VariantType.Int32),
        ("Int64", 0, VariantType.Int64),
        ("SByte", 0, VariantType.SByte),
        ("UInt16", 0, VariantType.UInt16),
        ("UInt32", 0, VariantType.UInt32),
        ("UInt64", 0, VariantType.UInt64),
    ]

    for type_name, init_val, variant_type in type_configs:
        var = await current_obj.add_variable(
            idx, f"{type_name}Var", init_val, varianttype=variant_type
        )
        await var.set_writable()

    # String variable
    str_var = await current_obj.add_variable(
        idx, "StringVar", "", varianttype=VariantType.String
    )
    await str_var.set_writable()

    # Also create a variable with string-based NodeId for direct mode testing
    # This allows both hierarchical and direct access to work
    direct_node_id = NodeId(f"{object_name}/{variable_name}", idx)
    direct_var = await server.nodes.objects.add_variable(
        direct_node_id, f"Direct_{variable_name}", initial_value
    )
    await direct_var.set_writable()

    async def run_server():
        global OPC_SERVER_STARTED

        async with server:
            # `async with` has started the server, so it accepts connections now
            OPC_SERVER_STARTED = True
            while not STOP_OPC_SERVER:
                await asyncio.sleep(0.1)

    loop = asyncio.get_event_loop()
    SERVER_TASK = loop.create_task(run_server())
    try:
        await SERVER_TASK
    except asyncio.CancelledError:
        pass


async def start_test_opc_server_with_string_nodeid(
    url: str,
    namespace: str,
    object_name: str,
    variable_name: str,
    initial_value: float,
):
    """Create an OPC UA server with string-based NodeIds (Ignition-style)"""
    global OPC_SERVER_STARTED
    global STOP_OPC_SERVER
    global SERVER_TASK

    server = Server(user_manager=UserManager())
    await server.init()
    server.set_endpoint(url)

    uri = namespace
    idx = await server.register_namespace(uri)

    # Create a variable with a string-based NodeId directly (like Ignition does)
    node_id = NodeId(f"{object_name}/{variable_name}", idx)
    myvar = await server.nodes.objects.add_variable(
        node_id, variable_name, initial_value
    )
    await myvar.set_writable()
    OPC_SERVER_STARTED = True

    async def run_server():
        async with server:
            while not STOP_OPC_SERVER:
                await asyncio.sleep(0.1)

    loop = asyncio.get_event_loop()
    SERVER_TASK = loop.create_task(run_server())
    try:
        await SERVER_TASK
    except asyncio.CancelledError:
        pass


# Wall-clock bound on each blocking call of the read-back client below (connect,
# browse, read). A connect takes several round trips between this thread, the client's
# loop thread and the server's, and a busy CI runner can pause the whole process
# mid-handshake. A healthy read-back returns long before the bound.
READ_BACK_TIMEOUT_SECONDS = 5.0


def _opc_connect_and_read_value(
    url: str,
    namespace: str,
    user_name: Optional[str],
    password: Optional[str],
    object_name: str,
    variable_name: str,
    direct_mode: bool = False,
) -> Union[bool, float, int, str]:
    client = Client(url=url, sync_wrapper_timeout=READ_BACK_TIMEOUT_SECONDS)
    if user_name and password:
        client.set_user(user_name)
        client.set_password(password)
    try:
        client.connect()
    except BadUserAccessDenied as exc:
        client.disconnect()
        raise Exception(f"AUTH ERROR: {exc}")
    except OSError as exc:
        client.disconnect()
        raise Exception(f"NETWORK ERROR: {exc}")
    except Exception as exc:
        client.disconnect()
        raise Exception(f"UNHANDLED ERROR: {type(exc)} {exc}")
    get_namespace_index = sync_async_client_method(AsyncClient.get_namespace_index)(
        client
    )

    try:
        if namespace.isdigit():
            nsidx = int(namespace)
        else:
            nsidx = get_namespace_index(namespace)
    except ValueError as exc:
        client.disconnect()
        raise Exception(f"WRONG NAMESPACE ERROR: {exc}")
    except Exception as exc:
        client.disconnect()
        raise Exception(f"UNHANDLED ERROR: {type(exc)} {exc}")

    try:
        if direct_mode:
            # Direct NodeId access for Ignition-style string identifiers
            node_id = f"ns={nsidx};s={object_name}/{variable_name}"
            var = client.get_node(node_id)
        else:
            # Hierarchical path navigation - split object_name and prepend namespace to each component
            object_components = object_name.split("/")
            object_path = "/".join([f"{nsidx}:{comp}" for comp in object_components])
            var = client.nodes.root.get_child(
                f"0:Objects/{object_path}/{nsidx}:{variable_name}"
            )
    except BadNoMatch as exc:
        client.disconnect()
        raise Exception(f"WRONG OBJECT OR PROPERTY ERROR: {exc}")
    except Exception as exc:
        client.disconnect()
        raise Exception(f"UNHANDLED ERROR: {type(exc)} {exc}")

    try:
        value = var.read_value()
    except BadTypeMismatch as exc:
        client.disconnect()
        raise Exception(f"WRONG TYPE ERROR: {exc}")
    except Exception as exc:
        client.disconnect()
        raise Exception(f"UNHANDLED ERROR: {type(exc)} {exc}")

    client.disconnect()
    return value


@pytest.fixture(scope="module")
def test_opc_server():
    """Create one OPC server that will be reused for all tests"""
    global SERVER_TASK, OPC_SERVER_STARTED, STOP_OPC_SERVER

    # Reset global state
    OPC_SERVER_STARTED = False
    STOP_OPC_SERVER = False
    SERVER_TASK = None

    loop = asyncio.new_event_loop()
    t = threading.Thread(target=start_loop, args=(loop,), daemon=True)
    t.start()

    opc_url = "opc.tcp://localhost:4840/freeopcua/server/"
    opc_namespace = "http://examples.freeopcua.github.io"
    opc_user_name = "user1"
    opc_password = users_db[opc_user_name]
    opc_object_name = "MyObject1"
    opc_variable_name = "MyVariable1"
    opc_initial_value = 1

    server_future = asyncio.run_coroutine_threadsafe(
        start_test_opc_server(
            url=opc_url,
            namespace=opc_namespace,
            object_name=opc_object_name,
            variable_name=opc_variable_name,
            initial_value=opc_initial_value,
        ),
        loop,
    )

    # Wait until the server accepts connections; if it fails to start, raise its error
    while not OPC_SERVER_STARTED:
        if server_future.done():
            server_future.result()
        time.sleep(0.01)

    yield {
        "url": opc_url,
        "namespace": opc_namespace,
        "user_name": opc_user_name,
        "password": opc_password,
        "object_name": opc_object_name,
        "variable_name": opc_variable_name,
        "loop": loop,
        "thread": t,
    }

    # Cleanup
    manager = get_connection_manager()
    manager.close_all()
    OPCUAConnectionManager._instance = None

    STOP_OPC_SERVER = True
    if SERVER_TASK:
        SERVER_TASK.cancel()
    loop.call_soon_threadsafe(loop.stop)


@add_to_workflows_gallery(
    category="Basic Workflows",
    use_case_title="Workflow writing data to OPC server",
    use_case_description="""
In this example data is written to OPC server.

In order to write to OPC this block is making use of [asyncua](https://github.com/FreeOpcUa/opcua-asyncio) package.

Writing to OPC enables workflows to expose insights extracted from camera to PLC controllers
allowing factory automation engineers to take advantage of machine vision when building PLC logic.
    """,
    workflow_definition=WORKFLOW_OPC_WRITER,
    workflow_name_in_app="opc_writer",
)
@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "value_type,variable_name,test_value,expected_value",
    [
        ("Boolean", "BoolVar_True", True, True),
        ("Boolean", "BoolVar_True", "true", True),
        ("Boolean", "BoolVar_True", "1", True),
        ("Boolean", "BoolVar_False", False, False),
        ("Boolean", "BoolVar_False", "false", False),
        ("Double", "DoubleVar", 3.14159265359, 3.14159265359),
        ("Float", "FloatVar", 3.14, 3.14),
        ("Int16", "Int16Var", 100, 100),
        ("Int16", "Int16Var", "100", 100),  # string to int conversion
        ("Int32", "Int32Var", 1000, 1000),
        ("Int32", "Int32Var", "1000", 1000),  # string to int conversion
        ("Int64", "Int64Var", 100000, 100000),
        ("Int64", "Int64Var", "100000", 100000),  # string to int conversion
        ("Integer", "Int64Var", 41, 41),  # backwards compatibility
        ("SByte", "SByteVar", -50, -50),
        ("SByte", "SByteVar", "-50", -50),  # string to int conversion
        ("String", "StringVar", "test", "test"),
        ("String", "StringVar", 123, "123"),  # int to string conversion
        ("String", "StringVar", 3.14, "3.14"),  # float to string conversion
        ("UInt16", "UInt16Var", 200, 200),
        ("UInt16", "UInt16Var", "200", 200),  # string to int conversion
        ("UInt32", "UInt32Var", 2000, 2000),
        ("UInt32", "UInt32Var", "2000", 2000),  # string to int conversion
        ("UInt64", "UInt64Var", 200000, 200000),
        ("UInt64", "UInt64Var", "200000", 200000),  # string to int conversion
    ],
)
def test_workflow_with_opc_writer_sink(
    test_opc_server, value_type, variable_name, test_value, expected_value
) -> None:
    # given - use pre-created variables from the server
    execution_engine = ExecutionEngine.init(
        workflow_definition=WORKFLOW_OPC_WRITER,
        init_parameters={},
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "opc_url": test_opc_server["url"],
            "opc_namespace": test_opc_server["namespace"],
            "opc_user_name": test_opc_server["user_name"],
            "opc_password": test_opc_server["password"],
            "opc_object_name": test_opc_server["object_name"],
            "opc_variable_name": variable_name,
            "opc_value": test_value,
            "opc_value_type": value_type,
        }
    )

    result_value = _opc_connect_and_read_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name=variable_name,
    )

    assert set(result[0].keys()) == {
        "opc_writer_results",
    }, "Expected all declared outputs to be delivered"
    assert result[0]["opc_writer_results"]["error_status"] == False
    assert result[0]["opc_writer_results"]["disabled"] == False
    assert result[0]["opc_writer_results"]["throttling_status"] == False
    assert result[0]["opc_writer_results"]["message"] == "Value set successfully"

    # For floats, use approximate comparison
    if value_type in ["Float", "Double"]:
        assert abs(result_value - expected_value) < 0.01
    else:
        assert result_value == expected_value


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_workflow_with_opc_writer_sink_direct_mode(test_opc_server) -> None:
    """Test OPC writer with direct NodeId lookup mode using the shared server"""
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=WORKFLOW_OPC_WRITER_DIRECT_MODE,
        init_parameters={},
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when - use direct mode with the hierarchical server's object
    result = execution_engine.run(
        runtime_parameters={
            "opc_url": test_opc_server["url"],
            "opc_namespace": test_opc_server["namespace"],
            "opc_user_name": test_opc_server["user_name"],
            "opc_password": test_opc_server["password"],
            "opc_object_name": test_opc_server["object_name"],
            "opc_variable_name": test_opc_server["variable_name"],
            "opc_value": 42,
            "opc_value_type": "Integer",
        }
    )

    result_value = _opc_connect_and_read_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name=test_opc_server["variable_name"],
        direct_mode=True,
    )

    # then
    assert set(result[0].keys()) == {
        "opc_writer_results",
    }, "Expected all declared outputs to be delivered"
    assert result[0]["opc_writer_results"]["error_status"] == False
    assert result[0]["opc_writer_results"]["disabled"] == False
    assert result[0]["opc_writer_results"]["throttling_status"] == False
    assert result[0]["opc_writer_results"]["message"] == "Value set successfully"
    assert result_value == 42


@pytest.fixture
def reset_connection_manager():
    """Reset the connection manager singleton before and after each test."""
    # Get the manager and close all connections before test
    manager = get_connection_manager()
    manager._shutting_down = False
    manager.close_all()

    yield manager

    # Clean up after test
    manager.close_all()
    manager._shutting_down = False


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_connection_pooling_reuses_connections(
    test_opc_server, reset_connection_manager
) -> None:
    """Test that the connection manager reuses connections for the same server."""
    manager = reset_connection_manager

    # First write - should create a new connection
    error_status1, message1 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=100,
        timeout=2,
        value_type="Int32",
    )

    assert error_status1 == False
    assert message1 == "Value set successfully"

    # Check pool stats - should have 1 connection
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 1

    # Second write - should reuse the connection
    error_status2, message2 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=200,
        timeout=2,
        value_type="Int32",
    )

    assert error_status2 == False
    assert message2 == "Value set successfully"

    # Still should have only 1 connection (reused)
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 1

    # Verify the value was actually written
    result_value = _opc_connect_and_read_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
    )
    assert result_value == 200


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_connection_invalidation_creates_new_connection(
    test_opc_server, reset_connection_manager
) -> None:
    """Test that invalidating a connection causes a new one to be created."""
    manager = reset_connection_manager

    # Create initial connection
    error_status1, message1 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=300,
        timeout=2,
        value_type="Int32",
    )

    assert error_status1 == False
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 1

    # Invalidate the connection
    manager.invalidate_connection(
        test_opc_server["url"],
        test_opc_server["user_name"],
        test_opc_server["password"],
    )

    # Should have 0 connections now
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 0

    # Next write should create a new connection
    error_status2, message2 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=400,
        timeout=2,
        value_type="Int32",
    )

    assert error_status2 == False
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 1


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_connection_failure_fails_fast(reset_connection_manager) -> None:
    """Test that connection failures fail fast without blocking."""
    manager = reset_connection_manager

    # Try to connect to a non-existent server with default settings (no retries)
    error_status, message = opc_connect_and_write_value(
        url="opc.tcp://localhost:59999/nonexistent/",  # Non-existent server
        namespace="http://test.namespace",
        user_name=None,
        password=None,
        object_name="TestObject",
        variable_name="TestVar",
        value=123,
        timeout=1,
        value_type="Int32",
        # Use defaults: max_retries=1, retry_backoff_seconds=0.0
    )

    # Should fail quickly
    assert error_status == True
    assert "Failed to write" in message


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_different_servers_get_different_connections(
    test_opc_server, reset_connection_manager
) -> None:
    """Test that different server URLs get separate pooled connections."""
    manager = reset_connection_manager

    # Connect to the real server
    error_status1, message1 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=500,
        timeout=2,
        value_type="Int32",
    )

    assert error_status1 == False
    stats = manager.get_pool_stats()
    assert stats["total_connections"] == 1

    # Now connect with a different user (should create separate connection key)
    # This will fail because user2 doesn't exist, but it demonstrates separate pooling
    error_status2, message2 = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name="different_user",
        password="different_pass",
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=600,
        timeout=1,
        value_type="Int32",
        max_retries=1,
    )

    # This should fail due to auth, but the point is it tried a separate connection
    assert error_status2 == True
    assert "AUTH ERROR" in message2


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_OPC_WRITER_TEST", False)),
    reason="Skipping OPC writer test due to flag `SKIP_OPC_WRITER_TEST`",
)
@pytest.mark.timeout(10)
def test_close_all_connections(test_opc_server, reset_connection_manager) -> None:
    """Test that close_all properly closes all pooled connections."""
    manager = reset_connection_manager

    # Create a connection
    error_status, _ = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=700,
        timeout=2,
        value_type="Int32",
    )

    assert error_status == False
    assert manager.get_pool_stats()["total_connections"] == 1

    # Close all connections
    manager.close_all()

    # Should have no connections
    assert manager.get_pool_stats()["total_connections"] == 0

    # Next write should work fine (creates new connection)
    error_status2, _ = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=800,
        timeout=2,
        value_type="Int32",
    )

    assert error_status2 == False
    assert manager.get_pool_stats()["total_connections"] == 1


@pytest.mark.timeout(40)
def test_pooled_session_survives_idling_past_its_own_session_timeout(
    test_opc_server, reset_connection_manager
) -> None:
    """
    The premise of shortening the requested session timeout is that an idle pooled session
    still survives it, because asyncua keeps the session warm on its own. That only means
    anything if the idle window is longer than the timeout, so shorten the timeout to a few
    seconds and idle well past it. asyncua's own server enforces this: its
    `_session_watchdog_loop` closes any session whose last activity is older than the
    timeout, so a broken keepalive fails the write below rather than passing silently.
    """
    manager = reset_connection_manager
    short_timeout_seconds = 3.0
    idle_seconds = short_timeout_seconds * 2

    with patch.object(opc_writer_v1, "SESSION_TIMEOUT_SECONDS", short_timeout_seconds):
        error_status, _ = opc_connect_and_write_value(
            url=test_opc_server["url"],
            namespace=test_opc_server["namespace"],
            user_name=test_opc_server["user_name"],
            password=test_opc_server["password"],
            object_name=test_opc_server["object_name"],
            variable_name="Int32Var",
            value=900,
            timeout=2,
            value_type="Int32",
        )
        assert error_status == False

        key = manager._get_connection_key(
            test_opc_server["url"],
            test_opc_server["user_name"],
            test_opc_server["password"],
        )
        client = manager._connections[key]
        # The server echoes the request back, so this is what it will actually hold
        assert client.aio_obj.session_timeout == int(short_timeout_seconds * 1000)

        # No block-level traffic at all for twice the session timeout
        time.sleep(idle_seconds)

        error_status_after_idle, message_after_idle = opc_connect_and_write_value(
            url=test_opc_server["url"],
            namespace=test_opc_server["namespace"],
            user_name=test_opc_server["user_name"],
            password=test_opc_server["password"],
            object_name=test_opc_server["object_name"],
            variable_name="Int32Var",
            value=901,
            timeout=2,
            value_type="Int32",
        )

    # then - the same pooled session is still usable, never having been reconnected
    assert error_status_after_idle == False
    assert message_after_idle == "Value set successfully"
    assert manager.get_pool_stats()["total_connections"] == 1
    assert manager._connections[key] is client
    assert client.aio_obj._monitor_server_task is not None
    assert not client.aio_obj._monitor_server_task.done()


@pytest.mark.timeout(20)
def test_pooled_session_asks_the_server_for_the_configured_timeout(
    test_opc_server, reset_connection_manager
) -> None:
    """The default path asks for SESSION_TIMEOUT_SECONDS rather than asyncua's 1 hour."""
    manager = reset_connection_manager

    error_status, _ = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=902,
        timeout=2,
        value_type="Int32",
    )
    assert error_status == False

    client = manager._connections[
        manager._get_connection_key(
            test_opc_server["url"],
            test_opc_server["user_name"],
            test_opc_server["password"],
        )
    ]
    assert client.aio_obj.session_timeout == int(SESSION_TIMEOUT_SECONDS * 1000)


@pytest.mark.timeout(20)
def test_shutdown_hands_the_session_back_to_the_server(
    test_opc_server, reset_connection_manager
) -> None:
    """Shutdown must release the server-side session instead of leaving it to time out."""
    manager = reset_connection_manager
    sessions_before = InternalSession._current_connections

    error_status, _ = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=1000,
        timeout=2,
        value_type="Int32",
    )
    assert error_status == False
    assert InternalSession._current_connections == sessions_before + 1

    manager.shutdown()

    assert manager.get_pool_stats()["total_connections"] == 0
    assert InternalSession._current_connections == sessions_before

    # No further sessions are opened once the process is on its way out
    error_status_after_shutdown, message_after_shutdown = opc_connect_and_write_value(
        url=test_opc_server["url"],
        namespace=test_opc_server["namespace"],
        user_name=test_opc_server["user_name"],
        password=test_opc_server["password"],
        object_name=test_opc_server["object_name"],
        variable_name="Int32Var",
        value=1001,
        timeout=2,
        value_type="Int32",
    )
    assert error_status_after_shutdown == True
    assert "SHUTTING DOWN" in message_after_shutdown
    assert InternalSession._current_connections == sessions_before


@pytest.mark.timeout(20)
@pytest.mark.parametrize("wrong_password", ["wrong-password", "", None])
def test_real_server_rejects_password_mismatch_without_reusing_pooled_session(
    test_opc_server, reset_connection_manager, wrong_password
):
    """A disposable local server must reject writes with mismatched credentials."""
    manager = reset_connection_manager
    params = {
        "url": test_opc_server["url"],
        "namespace": test_opc_server["namespace"],
        "user_name": test_opc_server["user_name"],
        "object_name": test_opc_server["object_name"],
        "variable_name": "Int32Var",
    }
    password = test_opc_server["password"]
    error, message = opc_connect_and_write_value(
        **params, password=password, value=1001, value_type="Int32", timeout=2
    )
    assert error is False, message
    key = manager._get_connection_key(params["url"], params["user_name"], password)
    original_client = manager._connections[key]

    error, message = opc_connect_and_write_value(
        **params, password=wrong_password, value=2002, value_type="Int32", timeout=2
    )
    assert error is True
    assert "AUTH ERROR" in message
    assert _opc_connect_and_read_value(**params, password=password) == 1001
    assert manager._connections[key] is original_client

    error, message = opc_connect_and_write_value(
        **params, password=password, value=1002, value_type="Int32", timeout=2
    )
    assert error is False, message
    assert manager._connections[key] is original_client
    assert _opc_connect_and_read_value(**params, password=password) == 1002
