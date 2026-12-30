from types import SimpleNamespace

import pytest
from roboflow_workflows.enterprise_blocks.sinks import opc_compatibility
from roboflow_workflows.enterprise_blocks.sinks.opc_compatibility import (
    ensure_opc_ua_client_supported,
    opc_ua_client_supported,
)
from roboflow_workflows.enterprise_blocks.sinks.opc_reader.v1 import OPCReaderBlockV1
from roboflow_workflows.enterprise_blocks.sinks.opc_writer.v1 import (
    OPCWriterSinkBlockV1,
)
from roboflow_workflows.errors import WorkflowEnvironmentConfigurationError


@pytest.mark.parametrize(
    "python_version, asyncua_version, expected",
    [
        ((3, 11), "1.1.8", True),
        ((3, 13), "1.1.8", True),
        ((3, 14), "1.1.8", False),
        ((3, 15), "1.1.8", False),
        ((3, 14), "2.0.1", True),
        ((3, 14), "2.1.0", True),
        ((3, 14), "not-a-version", False),
    ],
)
def test_opc_ua_client_supported(
    python_version: tuple, asyncua_version: str, expected: bool
) -> None:
    # when
    result = opc_ua_client_supported(
        python_version=python_version, asyncua_version=asyncua_version
    )

    # then
    assert result is expected


def test_ensure_opc_ua_client_supported_passes_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(opc_compatibility, "opc_ua_client_supported", lambda: True)

    # when / then - no error
    ensure_opc_ua_client_supported(block_name="OPC UA Reader")


def test_ensure_opc_ua_client_supported_names_the_block_and_the_way_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(opc_compatibility, "opc_ua_client_supported", lambda: False)

    # when
    with pytest.raises(WorkflowEnvironmentConfigurationError) as error:
        ensure_opc_ua_client_supported(block_name="OPC UA Reader")

    # then
    assert "OPC UA Reader block is not supported" in error.value.public_message
    assert "Python 3.11, 3.12 or 3.13" in error.value.public_message


def test_opc_blocks_refuse_to_initialise_when_client_is_not_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(opc_compatibility, "opc_ua_client_supported", lambda: False)

    # when / then
    with pytest.raises(WorkflowEnvironmentConfigurationError, match="OPC UA Reader"):
        OPCReaderBlockV1()
    with pytest.raises(WorkflowEnvironmentConfigurationError, match="OPC UA Writer"):
        OPCWriterSinkBlockV1(
            background_tasks=None, thread_pool_executor=None, disable_sinks=False
        )


def test_disabled_opc_writer_initialises_when_client_is_not_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(opc_compatibility, "opc_ua_client_supported", lambda: False)

    # when / then - a disabled sink never connects, so there is nothing to refuse
    OPCWriterSinkBlockV1(
        background_tasks=None, thread_pool_executor=None, disable_sinks=True
    )


def test_opc_reader_refuses_to_initialise_on_python_314_with_asyncua_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given - the real predicate, fed by the interpreter and package lookups it uses
    monkeypatch.setattr(
        opc_compatibility,
        "sys",
        SimpleNamespace(version_info=SimpleNamespace(major=3, minor=14)),
    )
    monkeypatch.setattr(opc_compatibility, "version", lambda name: "1.1.8")

    # when / then
    with pytest.raises(WorkflowEnvironmentConfigurationError, match="Python 3.14"):
        OPCReaderBlockV1()


def test_opc_ua_client_supported_by_default_on_python_313(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(
        opc_compatibility,
        "sys",
        SimpleNamespace(version_info=SimpleNamespace(major=3, minor=13)),
    )
    monkeypatch.setattr(opc_compatibility, "version", lambda name: "1.1.8")

    # when / then
    assert opc_ua_client_supported() is True
