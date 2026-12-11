import json

import pytest
from fastapi import HTTPException

from inference.core.exceptions import (
    CannotInitialiseModelDueToInputSizeError,
    InputImageLoadError,
    InvalidImageTypeDeclared,
    ModelDeploymentNotSupportedError,
    PayloadTooLargeError,
    PreProcessingError,
    RoboflowAPIUsagePausedError,
)
from inference.core.interfaces.http.error_handlers import (
    server_error_status,
    with_route_exceptions,
    with_route_exceptions_async,
)
from inference.core.utils import image_utils
from inference.core.utils.image_utils import load_image_base64
from inference.core.workflows.errors import (
    ClientCausedStepExecutionError,
    RuntimeLimitsCausedStepExecutionError,
)
from inference.core.workflows.execution_engine.v1.inner_workflow.errors import (
    InnerWorkflowCompositionCycleError,
    InnerWorkflowInliningStructureError,
    InnerWorkflowParameterBindingsUnknownInputError,
)
from inference.models.vllm_proxy.errors import VLLMConnectionError, VLLMHTTPError
from inference.usage_tracking.decorator_helpers import usage_failure_status
from inference_models.errors import (
    FileHashSumMissmatch,
    ModelInputError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelPackageAlternativesExhaustedError,
    ModelPackageNegotiationError,
    ModelPackageRestrictedError,
    ModelRetrievalError,
    UnauthorizedModelAccessError,
    UntrustedFileError,
)


class ModelRetrievalErrorWithStatus(ModelRetrievalError):

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "error, status_code",
    [
        (RuntimeError("CUDA out of memory"), 500),
        (PreProcessingError("could not resize"), 500),
        (ModelDeploymentNotSupportedError("fine-tuned SAM3 disabled"), 501),
        (VLLMConnectionError("vLLM is down", status_code=503), 503),
        (ModelPackageRestrictedError("too large for this server"), 507),
        (InputImageLoadError(message="bad image", public_message="bad image"), None),
        (InvalidImageTypeDeclared(message="no URLs", public_message="no URLs"), None),
        (PayloadTooLargeError(message="too large", public_message="too large"), None),
        (ModelInputError("bad shape"), None),
        (ModelNotFoundError("model not found"), None),
        (RoboflowAPIUsagePausedError("usage paused"), None),
    ],
    ids=[
        "out_of_memory",
        "pre_processing_error",
        "deployment_not_supported",
        "vllm_unavailable",
        "package_restricted",
        "image_load_error",
        "image_type_error",
        "payload_too_large",
        "model_input_error",
        "model_not_found",
        "usage_paused",
    ],
)
def test_server_error_status_is_the_status_of_a_server_error_answer(error, status_code):
    @with_route_exceptions
    def model_route():
        raise error

    response = model_route()

    assert server_error_status(error) == status_code
    if status_code is None:
        assert response.status_code < 500
    else:
        assert response.status_code == status_code


def test_with_route_exceptions_binds_the_server_error_status_while_the_route_runs():
    bound = []

    @with_route_exceptions
    def model_route():
        bound.append(usage_failure_status.get())
        raise RuntimeError("CUDA out of memory")

    response = model_route()

    assert response.status_code == 500
    assert bound == [server_error_status]
    assert usage_failure_status.get() is None


@pytest.mark.asyncio
async def test_with_route_exceptions_async_binds_the_server_error_status_while_the_route_runs():
    bound = []

    @with_route_exceptions_async
    async def model_route():
        bound.append(usage_failure_status.get())
        raise RuntimeError("CUDA out of memory")

    response = await model_route()

    assert response.status_code == 500
    assert bound == [server_error_status]
    assert usage_failure_status.get() is None


def test_with_route_exceptions_unbinds_the_status_when_it_reraises():
    @with_route_exceptions
    def model_route():
        raise HTTPException(status_code=404, detail="not here")

    with pytest.raises(HTTPException):
        model_route()

    assert usage_failure_status.get() is None


def test_with_route_exceptions_reports_non_ascii_image_as_bad_request():
    @with_route_exceptions
    def image_route():
        load_image_base64(value="not-base64-猫")

    response = image_route()

    assert response.status_code == 400
    assert "Malformed base64 input image" in response.body.decode()


def test_with_route_exceptions_reports_non_ascii_inferred_image_as_bad_request(
    monkeypatch,
):
    monkeypatch.setattr(image_utils, "ALLOW_NUMPY_INPUT", True)

    @with_route_exceptions
    def image_route():
        image_utils.load_image("not-base64-猫")

    response = image_route()

    assert response.status_code == 400
    assert "not-base64-猫" not in response.body.decode()


def test_with_route_exceptions_when_usage_paused_error_raised():
    @with_route_exceptions
    def my_route():
        raise RoboflowAPIUsagePausedError("usage paused")

    # when
    resp = my_route()

    # then
    assert resp.status_code == 423
    assert "paused" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_usage_paused_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise RoboflowAPIUsagePausedError("usage paused")

    # when
    resp = await my_route()

    # then
    assert resp.status_code == 423
    assert "paused" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_not_found_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelNotFoundError("model not found")

    resp = my_route()

    assert resp.status_code == 404
    assert "not found" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_not_found_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelNotFoundError("model not found")

    resp = await my_route()

    assert resp.status_code == 404
    assert "not found" in resp.body.decode().lower()


def test_with_route_exceptions_when_unauthorized_model_access_error_raised():
    @with_route_exceptions
    def my_route():
        raise UnauthorizedModelAccessError("unauthorized")

    resp = my_route()

    assert resp.status_code == 401
    assert "unauthorized" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_unauthorized_model_access_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise UnauthorizedModelAccessError("unauthorized")

    resp = await my_route()

    assert resp.status_code == 401
    assert "unauthorized" in resp.body.decode().lower()


@pytest.mark.parametrize(
    ("error", "expected_status_code"),
    [
        (ModelRetrievalErrorWithStatus("payment required", 402), 402),
        (ModelRetrievalErrorWithStatus("forbidden", 403), 403),
        (ModelRetrievalErrorWithStatus("usage paused", 423), 423),
    ],
)
def test_with_route_exceptions_when_model_access_is_denied(
    error: Exception, expected_status_code: int
):
    @with_route_exceptions
    def my_route():
        raise error

    resp = my_route()

    assert resp.status_code == expected_status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_status_code"),
    [
        (ModelRetrievalErrorWithStatus("payment required", 402), 402),
        (ModelRetrievalErrorWithStatus("forbidden", 403), 403),
        (ModelRetrievalErrorWithStatus("usage paused", 423), 423),
    ],
)
async def test_with_route_exceptions_async_when_model_access_is_denied(
    error: Exception, expected_status_code: int
):
    @with_route_exceptions_async
    async def my_route():
        raise error

    resp = await my_route()

    assert resp.status_code == expected_status_code


def test_with_route_exceptions_when_model_input_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelInputError("bad input")

    resp = my_route()

    assert resp.status_code == 400
    assert "model input" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_input_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelInputError("bad input")

    resp = await my_route()

    assert resp.status_code == 400
    assert "model input" in resp.body.decode().lower()


def test_with_route_exceptions_when_inner_workflow_parameter_bindings_error_raised():
    @with_route_exceptions
    def my_route():
        raise InnerWorkflowParameterBindingsUnknownInputError(
            public_message="inner workflow parameter bindings reference unknown input"
        )

    resp = my_route()

    assert resp.status_code == 400
    assert "unknown input" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_inner_workflow_parameter_bindings_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise InnerWorkflowParameterBindingsUnknownInputError(
            public_message="inner workflow parameter bindings reference unknown input"
        )

    resp = await my_route()

    assert resp.status_code == 400
    assert "unknown input" in resp.body.decode().lower()


def test_with_route_exceptions_when_inner_workflow_composition_error_raised():
    @with_route_exceptions
    def my_route():
        raise InnerWorkflowCompositionCycleError(
            public_message="inner workflow composition contains a cycle"
        )

    resp = my_route()

    assert resp.status_code == 400
    assert "cycle" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_inner_workflow_composition_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise InnerWorkflowCompositionCycleError(
            public_message="inner workflow composition contains a cycle"
        )

    resp = await my_route()

    assert resp.status_code == 400
    assert "cycle" in resp.body.decode().lower()


def test_with_route_exceptions_when_inner_workflow_inlining_structure_error_raised():
    @with_route_exceptions
    def my_route():
        raise InnerWorkflowInliningStructureError(
            public_message="inner workflow inlining made no progress"
        )

    resp = my_route()

    assert resp.status_code == 500


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_inner_workflow_inlining_structure_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise InnerWorkflowInliningStructureError(
            public_message="inner workflow inlining made no progress"
        )

    resp = await my_route()

    assert resp.status_code == 500


def test_with_route_exceptions_when_cannot_initialise_model_due_to_input_size_error_raised():
    @with_route_exceptions
    def my_route():
        raise CannotInitialiseModelDueToInputSizeError("input too large")

    resp = my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_cannot_initialise_model_due_to_input_size_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise CannotInitialiseModelDueToInputSizeError("input too large")

    resp = await my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_deployment_not_supported_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelDeploymentNotSupportedError("fine-tuned SAM3 disabled")

    resp = my_route()

    assert resp.status_code == 501
    assert "fine-tuned sam3 disabled" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_deployment_not_supported_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelDeploymentNotSupportedError("fine-tuned SAM3 disabled")

    resp = await my_route()

    assert resp.status_code == 501
    assert "fine-tuned sam3 disabled" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_restricted_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelPackageRestrictedError("input too large")

    resp = my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_model_restricted_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelPackageRestrictedError("input too large")

    resp = await my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_package_alternatives_exhausted_with_restricted_error():
    @with_route_exceptions
    def my_route():
        restricted = ModelPackageRestrictedError("input size too large")
        raise ModelPackageAlternativesExhaustedError(
            "all alternatives exhausted",
            alternatives_errors=[restricted],
        )

    resp = my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_package_alternatives_exhausted_with_restricted_error():
    @with_route_exceptions_async
    async def my_route():
        restricted = ModelPackageRestrictedError("input size too large")
        raise ModelPackageAlternativesExhaustedError(
            "all alternatives exhausted",
            alternatives_errors=[restricted],
        )

    resp = await my_route()

    assert resp.status_code == 507
    assert "restrictions" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_package_alternatives_exhausted_without_restricted_error():
    @with_route_exceptions
    def my_route():
        raise ModelPackageAlternativesExhaustedError(
            "all alternatives exhausted",
            alternatives_errors=[Exception("generic failure")],
        )

    resp = my_route()

    assert resp.status_code == 500
    assert "failed" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_package_alternatives_exhausted_without_restricted_error():
    @with_route_exceptions_async
    async def my_route():
        raise ModelPackageAlternativesExhaustedError(
            "all alternatives exhausted",
            alternatives_errors=[Exception("generic failure")],
        )

    resp = await my_route()

    assert resp.status_code == 500
    assert "failed" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_package_negotiation_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelPackageNegotiationError("negotiation failed")

    resp = my_route()

    assert resp.status_code == 500
    assert "negotiate" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_package_negotiation_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelPackageNegotiationError("negotiation failed")

    resp = await my_route()

    assert resp.status_code == 500
    assert "negotiate" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_loading_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelLoadingError("loading failed")

    resp = my_route()

    assert resp.status_code == 500
    assert "loading failed" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_loading_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelLoadingError("loading failed")

    resp = await my_route()

    assert resp.status_code == 500
    assert "loading failed" in resp.body.decode().lower()


def test_with_route_exceptions_when_model_retrieval_error_raised():
    @with_route_exceptions
    def my_route():
        raise ModelRetrievalError("retrieval failed")

    resp = my_route()

    assert resp.status_code == 500
    assert "retrieve" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_model_retrieval_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ModelRetrievalError("retrieval failed")

    resp = await my_route()

    assert resp.status_code == 500
    assert "retrieve" in resp.body.decode().lower()


def test_with_route_exceptions_when_untrusted_file_error_raised():
    @with_route_exceptions
    def my_route():
        raise UntrustedFileError("file not trusted")

    resp = my_route()

    assert resp.status_code == 500
    assert "model package file" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_untrusted_file_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise UntrustedFileError("file not trusted")

    resp = await my_route()

    assert resp.status_code == 500
    assert "model package file" in resp.body.decode().lower()


def test_with_route_exceptions_when_file_hash_sum_missmatch_raised():
    @with_route_exceptions
    def my_route():
        raise FileHashSumMissmatch("hash mismatch")

    resp = my_route()

    assert resp.status_code == 500
    assert "model package file" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_file_hash_sum_missmatch_raised():
    @with_route_exceptions_async
    async def my_route():
        raise FileHashSumMissmatch("hash mismatch")

    resp = await my_route()

    assert resp.status_code == 500
    assert "model package file" in resp.body.decode().lower()


def test_with_route_exceptions_when_client_caused_step_execution_error_raised():
    @with_route_exceptions
    def my_route():
        raise ClientCausedStepExecutionError(
            block_id="step_1",
            status_code=400,
            public_message="Client provided invalid input",
            context="workflow_execution | step_execution",
            inner_error=ValueError("bad value"),
        )

    resp = my_route()

    assert resp.status_code == 400
    assert "invalid input" in resp.body.decode().lower()


def test_with_route_exceptions_when_client_caused_step_execution_error_with_507():
    @with_route_exceptions
    def my_route():
        raise ClientCausedStepExecutionError(
            block_id="step_1",
            status_code=507,
            public_message="Runtime constraints exceeded",
            context="workflow_execution | step_execution",
            inner_error=ValueError("too large"),
        )

    resp = my_route()

    assert resp.status_code == 507
    assert "constraints" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_client_caused_step_execution_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise ClientCausedStepExecutionError(
            block_id="step_1",
            status_code=400,
            public_message="Client provided invalid input",
            context="workflow_execution | step_execution",
            inner_error=ValueError("bad value"),
        )

    resp = await my_route()

    assert resp.status_code == 400
    assert "invalid input" in resp.body.decode().lower()


def test_with_route_exceptions_when_runtime_limits_step_execution_error_raised():
    @with_route_exceptions
    def my_route():
        raise RuntimeLimitsCausedStepExecutionError(
            block_id="step_1",
            status_code=507,
            public_message="Model input size exceeds runtime limit",
            context="workflow_execution | step_execution",
            inner_error=CannotInitialiseModelDueToInputSizeError("too large"),
        )

    resp = my_route()

    assert resp.status_code == 507
    assert "runtime limit" in resp.body.decode().lower()


@pytest.mark.asyncio
async def test_with_route_exceptions_async_when_runtime_limits_step_execution_error_raised():
    @with_route_exceptions_async
    async def my_route():
        raise RuntimeLimitsCausedStepExecutionError(
            block_id="step_1",
            status_code=507,
            public_message="Model input size exceeds runtime limit",
            context="workflow_execution | step_execution",
            inner_error=CannotInitialiseModelDueToInputSizeError("too large"),
        )

    resp = await my_route()

    assert resp.status_code == 507
    assert "runtime limit" in resp.body.decode().lower()


def test_with_route_exceptions_does_not_echo_credentials_from_a_rejected_workflow(
    monkeypatch,
):
    # compiling a step with credentials in its URL fails validation; neither the
    # response nor the logged traceback may carry them
    import io
    import logging

    from inference.core.interfaces.http import error_handlers
    from inference.core.workflows.execution_engine.core import ExecutionEngine
    from inference.core.workflows.execution_engine.introspection import blocks_loader

    monkeypatch.setenv(
        "WORKFLOWS_PLUGINS", "roboflow_workflows.enterprise_blocks.loader"
    )
    blocks_loader.clear_caches()
    log_buffer = io.StringIO()
    capture_logger = logging.getLogger("test-workflow-syntax-error-capture")
    capture_logger.propagate = False
    capture_logger.setLevel(logging.DEBUG)
    capture_handler = logging.StreamHandler(log_buffer)
    capture_logger.addHandler(capture_handler)
    monkeypatch.setattr(error_handlers, "logger", capture_logger)
    definition = {
        "version": "1.0",
        "inputs": [],
        "steps": [
            {
                # first, where a rendered input (truncated in the middle) shows it
                "url": "opc.tcp://Qz7u:Xk9p@h",
                "type": "roboflow_enterprise/opc_reader@v1",
                "name": "reader",
                "namespace": "2",
                "object_name": "Line1",
                "variable_name": "LineRunning",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "out", "selector": "$steps.reader.*"}
        ],
    }

    @with_route_exceptions
    def my_route():
        ExecutionEngine.init(workflow_definition=definition, init_parameters={})

    try:
        resp = my_route()
    finally:
        capture_logger.removeHandler(capture_handler)
        blocks_loader.clear_caches()

    body = resp.body.decode()
    logged = log_buffer.getvalue()
    assert resp.status_code == 400
    assert "credentials in the url are not accepted" in body
    assert "WorkflowSyntaxError" in logged
    assert "input_value" not in body
    assert "input_value" not in logged
    for secret in ("Qz7u", "Xk9p"):
        assert secret not in body
        assert secret not in logged


def test_with_route_exceptions_does_not_echo_a_password_from_describe_interface(
    monkeypatch,
):
    # input discovery validates each block manifest directly, outside the compiler;
    # a step with a literal password that fails validation must not be echoed
    import io
    import logging

    from inference.core.interfaces.http import error_handlers
    from inference.core.interfaces.http.handlers.workflows import (
        handle_describe_workflows_interface,
    )
    from inference.core.workflows.execution_engine.introspection import blocks_loader

    monkeypatch.setenv(
        "WORKFLOWS_PLUGINS", "roboflow_workflows.enterprise_blocks.loader"
    )
    blocks_loader.clear_caches()
    log_buffer = io.StringIO()
    capture_logger = logging.getLogger("test-describe-interface-capture")
    capture_logger.propagate = False
    capture_logger.setLevel(logging.DEBUG)
    capture_handler = logging.StreamHandler(log_buffer)
    capture_logger.addHandler(capture_handler)
    monkeypatch.setattr(error_handlers, "logger", capture_logger)
    definition = {
        "version": "1.0",
        "inputs": [],
        "steps": [
            {
                # a step-level check fails (hierarchical lookup without a variable),
                # so the rendered input is the whole step; the credentials sit at
                # either end, where a rendered input (truncated in the middle) shows it
                "user_name": "Qz7u",
                "type": "roboflow_enterprise/opc_reader@v1",
                "name": "reader",
                "url": "opc.tcp://host:4840",
                "namespace": "2",
                "object_name": "Line1",
                "password": "Xk9p",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "out", "selector": "$steps.reader.*"}
        ],
    }

    @with_route_exceptions
    def my_route():
        handle_describe_workflows_interface(definition=definition)

    try:
        resp = my_route()
    finally:
        capture_logger.removeHandler(capture_handler)
        blocks_loader.clear_caches()

    body = resp.body.decode()
    logged = log_buffer.getvalue()
    assert resp.status_code == 400
    assert "variable_name is required" in body
    assert "input_value" not in body
    assert "input_value" not in logged
    for secret in ("Qz7u", "Xk9p"):
        assert secret not in body
        assert secret not in logged


@pytest.mark.parametrize(
    "status_code, expected_message",
    [
        (504, "Timed out waiting for the model serving backend."),
        (
            503,
            "Model serving backend is temporarily unavailable - retry request.",
        ),
    ],
)
def test_with_route_exceptions_when_vllm_connection_error_raised(
    status_code: int, expected_message: str
):
    @with_route_exceptions
    def my_route():
        raise VLLMConnectionError(
            "Could not reach vLLM sidecar at http://vllm:8000/v1/chat/completions",
            status_code=status_code,
        )

    resp = my_route()

    assert resp.status_code == status_code
    assert json.loads(resp.body) == {"message": expected_message}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code, expected_message",
    [
        (504, "Timed out waiting for the model serving backend."),
        (
            503,
            "Model serving backend is temporarily unavailable - retry request.",
        ),
    ],
)
async def test_with_route_exceptions_async_when_vllm_connection_error_raised(
    status_code: int, expected_message: str
):
    @with_route_exceptions_async
    async def my_route():
        raise VLLMConnectionError(
            "Could not reach vLLM sidecar at http://vllm:8000/v1/chat/completions",
            status_code=status_code,
        )

    resp = await my_route()

    assert resp.status_code == status_code
    assert json.loads(resp.body) == {"message": expected_message}


def test_with_route_exceptions_when_vllm_http_error_raised():
    @with_route_exceptions
    def my_route():
        raise VLLMHTTPError(
            message="vLLM sidecar returned HTTP 502",
            status_code=502,
            response_body="bad gateway",
        )

    resp = my_route()

    assert resp.status_code == 500
    assert json.loads(resp.body) == {"message": "Internal error."}
