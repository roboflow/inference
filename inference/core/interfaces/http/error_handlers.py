from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Dict, Literal, Optional

from fastapi import HTTPException
from starlette.responses import JSONResponse

from inference.core import logger
from inference.core.entities.responses.workflows import WorkflowErrorResponse
from inference.core.exceptions import (
    CannotInitialiseModelDueToInputSizeError,
    ContentTypeInvalid,
    ContentTypeMissing,
    CreditsExceededError,
    FeatureDeprecatedError,
    InferenceModelNotFound,
    InputImageLoadError,
    InvalidEnvironmentVariableError,
    InvalidMaskDecodeArgument,
    InvalidModelIDError,
    MalformedRoboflowAPIResponseError,
    MalformedWorkflowResponseError,
    MissingApiKeyError,
    MissingServiceSecretError,
    ModelArtefactError,
    ModelDeploymentNotSupportedError,
    ModelManagerLockAcquisitionError,
    OnnxProviderNotAvailable,
    PayloadTooLargeError,
    PaymentRequiredError,
    PostProcessingError,
    PreProcessingError,
    RequestDataContradiction,
    RoboflowAPIConnectionError,
    RoboflowAPIForbiddenError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
    RoboflowAPIUsagePausedError,
    ServiceConfigurationError,
    WebRTCConfigurationError,
    WorkspaceLoadError,
    WorkspaceStreamQuotaError,
)
from inference.core.interfaces.stream_manager.api.errors import (
    ProcessesManagerAuthorisationError,
    ProcessesManagerClientError,
    ProcessesManagerInvalidPayload,
    ProcessesManagerNotFoundError,
)
from inference.core.interfaces.stream_manager.manager_app.errors import (
    CommunicationProtocolError,
    MalformedPayloadError,
    MessageToBigError,
)
from inference.core.telemetry import record_error, record_error_metric
from inference.core.workflows.core_steps.common.query_language.errors import (
    InvalidInputTypeError,
    OperationTypeNotRecognisedError,
)
from inference.core.workflows.errors import (
    ClientCausedStepExecutionError,
    DynamicBlockCodeError,
    DynamicBlockError,
    ExecutionGraphStructureError,
    InvalidReferenceTargetError,
    NotSupportedExecutionEngineError,
    ReferenceTypeError,
    RuntimeInputError,
    RuntimeLimitsCausedStepExecutionError,
    StepExecutionError,
    StepInputDimensionalityError,
    WorkflowBlockError,
    WorkflowDefinitionError,
    WorkflowError,
    WorkflowExecutionEngineVersionError,
    WorkflowsInvalidEnvironmentValueError,
    WorkflowSyntaxError,
)
from inference.core.workflows.execution_engine.v1.inner_workflow.errors import (
    InnerWorkflowCompositionCycleError,
    InnerWorkflowInvalidStepEntryError,
    InnerWorkflowNestingDepthError,
    InnerWorkflowParameterBindingsError,
    InnerWorkflowTotalCountError,
)
from inference.models.vllm_proxy.errors import (
    VLLM_TIMEOUT_STATUS_CODE,
    VLLMConnectionError,
)
from inference.usage_tracking.decorator_helpers import usage_failure_status
from inference_models.errors import (
    EnvironmentConfigurationError,
    FileHashSumMissmatch,
    InvalidEnvVariable,
    InvalidParameterError,
    JetsonTypeResolutionError,
    MissingDependencyError,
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

MODEL_ACCESS_ERROR_MESSAGES = {
    402: "Not enough credits to perform this request. Verify your workspace billing page.",
    403: "Unauthorized access to roboflow API - check API key and make sure the key is valid and "
    "have required scopes. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one.",
    423: "Roboflow API usage is paused. Please contact your workspace administrator to re-enable api keys.",
}

VLLM_TIMEOUT_MESSAGE = "Timed out waiting for the model serving backend."
VLLM_UNAVAILABLE_MESSAGE = (
    "Model serving backend is temporarily unavailable - retry request."
)

MODEL_RESTRICTED_MESSAGE = (
    "Model loading failed due to restrictions of server configuration - "
    "usually due to excessive runtime memory requirement of the model (for instance "
    "caused by large input size)."
)


@dataclass(frozen=True)
class _RouteErrorAnswer:
    """The answer a route wrapped by ``with_route_exceptions`` gives an error.

    ``content`` builds the body only when the route answers, so reading the
    status takes no more than the error's own attributes. ``log_method`` names
    the ``logger`` method the route logs the error with.
    """

    status_code: int
    content: Callable[[], Dict[str, Any]]
    headers: Optional[Dict[str, str]] = None
    log_method: Literal["exception", "error", "warning"] = "exception"


def _model_retrieval_error_answer(error: ModelRetrievalError) -> _RouteErrorAnswer:
    status_code = getattr(error, "status_code", None)
    if status_code in MODEL_ACCESS_ERROR_MESSAGES:
        message = MODEL_ACCESS_ERROR_MESSAGES[status_code]
        return _RouteErrorAnswer(
            status_code=status_code, content=lambda: {"message": message}
        )

    return _RouteErrorAnswer(
        status_code=500,
        content=lambda: {
            "message": f"Could not retrieve model {error}",
            "help_url": error.help_url,
        },
    )


def _vllm_connection_error_answer(error: VLLMConnectionError) -> _RouteErrorAnswer:
    """Answer with the status the error carries, as usage tracking records it."""
    message = (
        VLLM_TIMEOUT_MESSAGE
        if error.status_code == VLLM_TIMEOUT_STATUS_CODE
        else VLLM_UNAVAILABLE_MESSAGE
    )

    return _RouteErrorAnswer(
        status_code=error.status_code, content=lambda: {"message": message}
    )


def _build_execution_error_response(
    error: "DynamicBlockCodeError | StepExecutionError",
) -> "WorkflowErrorResponse":
    """Build a WorkflowErrorResponse for execution errors."""
    if isinstance(error, DynamicBlockCodeError):
        block_id = error.block_type_name or "Dynamic Block"
        block_type = error.block_type_name
        property_name = "Python code"
        property_details = error.public_message
    elif isinstance(error, StepExecutionError):
        block_id = error.block_id
        block_type = error.block_type
        property_name = None
        property_details = str(error.inner_error)
    else:
        raise ValueError(f"Unsupported error type: {type(error)}")

    return WorkflowErrorResponse(
        message=error.public_message,
        error_type=error.__class__.__name__,
        context=error.context,
        inner_error_type=error.inner_error_type,
        inner_error_message=str(error.inner_error) if error.inner_error else None,
        blocks_errors=[
            WorkflowBlockError(
                block_id=block_id,
                block_type=block_type,
                property_name=property_name,
                property_details=property_details,
                block_traceback=error.block_traceback,
            ),
        ],
        # Attached by the workflow-run route when `debug=True` and the run
        # failed; carries logs of python blocks executed before the failure.
        python_blocks_output_streams=getattr(
            error, "python_blocks_output_streams", None
        ),
        python_blocks_debug_traces=getattr(error, "python_blocks_debug_traces", None),
    )


def _route_error_answer(error: BaseException) -> Optional[_RouteErrorAnswer]:
    """How a route wrapped by ``with_route_exceptions`` answers ``error``.

    The first type that matches wins, as in an ``except`` chain. None for an
    ``HTTPException``, which the route re-raises for FastAPI to answer, and for
    an error that is not an ``Exception``, which the route does not catch.
    """
    if isinstance(error, ContentTypeInvalid):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": "Invalid Content-Type header provided with request."
            },
        )
    if isinstance(error, ContentTypeMissing):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": "Content-Type header not provided with request."
            },
        )
    if isinstance(error, PayloadTooLargeError):
        return _RouteErrorAnswer(
            status_code=413,
            content=lambda: {"message": error.get_public_error_details()},
        )
    if isinstance(error, InputImageLoadError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": f"Could not load input image. Cause: {error.get_public_error_details()}"
            },
        )
    if isinstance(error, ModelInputError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": f"Error with model input. Cause: {error}",
                "help_url": error.help_url,
            },
        )
    if isinstance(error, RequestDataContradiction):
        return _RouteErrorAnswer(
            status_code=400, content=lambda: {"message": str(error)}
        )
    if isinstance(error, InvalidModelIDError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {"message": "Invalid Model ID sent in request."},
        )
    if isinstance(error, InvalidMaskDecodeArgument):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": "Invalid mask decode argument sent. tradeoff_factor must be in [0.0, 1.0], "
                "mask_decode_mode: must be one of ['accurate', 'fast', 'tradeoff']"
            },
        )
    if isinstance(error, MissingApiKeyError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": "Required Roboflow API key is missing. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                "to learn how to retrieve one."
            },
        )
    if isinstance(
        error,
        (
            WorkflowSyntaxError,
            InvalidReferenceTargetError,
            ExecutionGraphStructureError,
            StepInputDimensionalityError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: WorkflowErrorResponse(
                message=str(error.public_message),
                error_type=error.__class__.__name__,
                context=str(error.context),
                inner_error_type=str(error.inner_error_type),
                inner_error_message=str(error.inner_error),
                blocks_errors=error.blocks_errors,
            ).model_dump(),
        )
    if isinstance(error, DynamicBlockCodeError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: _build_execution_error_response(error).model_dump(),
        )
    if isinstance(
        error,
        (
            WorkflowDefinitionError,
            ReferenceTypeError,
            RuntimeInputError,
            InvalidInputTypeError,
            OperationTypeNotRecognisedError,
            DynamicBlockError,
            InnerWorkflowCompositionCycleError,
            InnerWorkflowInvalidStepEntryError,
            InnerWorkflowNestingDepthError,
            InnerWorkflowTotalCountError,
            InnerWorkflowParameterBindingsError,
            WorkflowExecutionEngineVersionError,
            NotSupportedExecutionEngineError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": error.public_message,
                "error_type": error.__class__.__name__,
                "context": error.context,
                "inner_error_type": error.inner_error_type,
                "inner_error_message": str(error.inner_error),
            },
        )
    if isinstance(
        error,
        (
            ProcessesManagerInvalidPayload,
            MalformedPayloadError,
            MessageToBigError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": error.public_message,
                "error_type": error.__class__.__name__,
                "inner_error_type": error.inner_error_type,
            },
        )
    if isinstance(
        error,
        (
            RoboflowAPINotAuthorizedError,
            ProcessesManagerAuthorisationError,
            UnauthorizedModelAccessError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=401,
            content=lambda: {
                "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid for "
                "workspace you use. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                "to learn how to retrieve one."
            },
        )
    if isinstance(error, PaymentRequiredError):
        return _RouteErrorAnswer(
            status_code=402,
            content=lambda: {
                "message": "Not enough credits to perform this request. Verify your workspace billing page."
            },
            log_method="warning",
        )
    if isinstance(error, RoboflowAPIForbiddenError):
        return _RouteErrorAnswer(
            status_code=403,
            content=lambda: {
                "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid and "
                "have required scopes. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                "to learn how to retrieve one."
            },
        )
    if isinstance(error, RoboflowAPIUsagePausedError):
        return _RouteErrorAnswer(
            status_code=423,
            content=lambda: {
                "message": "Roboflow API usage is paused. Please contact your workspace administrator to re-enable api keys."
            },
        )
    if isinstance(error, (RoboflowAPINotNotFoundError, ModelNotFoundError)):
        return _RouteErrorAnswer(
            status_code=404,
            content=lambda: {
                "message": "Requested Roboflow resource not found. Make sure that workspace, project or model "
                "you referred in request exists."
            },
        )
    if isinstance(error, ProcessesManagerNotFoundError):
        return _RouteErrorAnswer(
            status_code=404,
            content=lambda: {
                "message": error.public_message,
                "error_type": error.__class__.__name__,
                "inner_error_type": error.inner_error_type,
            },
        )
    if isinstance(error, ModelPackageNegotiationError):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": f"Could not negotiate model package - {error}",
                "help_url": error.help_url,
            },
        )
    if isinstance(error, ModelDeploymentNotSupportedError):
        return _RouteErrorAnswer(
            status_code=501, content=lambda: {"message": str(error)}
        )
    if isinstance(
        error,
        (
            InvalidEnvironmentVariableError,
            WorkflowsInvalidEnvironmentValueError,
            MissingServiceSecretError,
            ServiceConfigurationError,
            EnvironmentConfigurationError,
            InvalidEnvVariable,
            JetsonTypeResolutionError,
            MissingDependencyError,
            InvalidParameterError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=500, content=lambda: {"message": "Service misconfiguration."}
        )
    if isinstance(error, (PreProcessingError, PostProcessingError)):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": "Model configuration related to pre- or post-processing is invalid."
            },
        )
    if isinstance(error, ModelArtefactError):
        return _RouteErrorAnswer(
            status_code=500, content=lambda: {"message": "Model package is broken."}
        )
    if isinstance(
        error, (CannotInitialiseModelDueToInputSizeError, ModelPackageRestrictedError)
    ):
        return _RouteErrorAnswer(
            status_code=507, content=lambda: {"message": MODEL_RESTRICTED_MESSAGE}
        )
    if isinstance(error, ModelPackageAlternativesExhaustedError):
        inner_errors = error.alternatives_errors or []
        if any(isinstance(e, ModelPackageRestrictedError) for e in inner_errors):
            return _RouteErrorAnswer(
                status_code=507,
                content=lambda: {
                    "message": MODEL_RESTRICTED_MESSAGE,
                    "help_url": error.help_url,
                },
            )
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": f"Model loading failed: {error}",
                "help_url": error.help_url,
            },
        )
    if isinstance(error, ModelLoadingError):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": f"Model loading failed: {error}",
                "help_url": error.help_url,
            },
        )
    if isinstance(error, (UntrustedFileError, FileHashSumMissmatch)):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": f"Issue with model package file: {error}",
                "help_url": error.help_url,
            },
        )
    if isinstance(error, ModelRetrievalError):
        return _model_retrieval_error_answer(error)
    if isinstance(error, OnnxProviderNotAvailable):
        return _RouteErrorAnswer(
            status_code=501,
            content=lambda: {
                "message": "Could not find requested ONNX Runtime Provider. Check that you are using "
                "the correct docker image on a supported device."
            },
        )
    if isinstance(
        error,
        (
            MalformedRoboflowAPIResponseError,
            RoboflowAPIUnsuccessfulRequestError,
            WorkspaceLoadError,
            MalformedWorkflowResponseError,
        ),
    ):
        return _RouteErrorAnswer(
            status_code=502,
            content=lambda: {
                "message": "Internal error. Request to Roboflow API failed."
            },
        )
    if isinstance(error, InferenceModelNotFound):
        return _RouteErrorAnswer(
            status_code=503,
            content=lambda: {
                "message": "Model is temporarily not ready - retry request."
            },
            headers={"Retry-After": "1"},
        )
    if isinstance(error, RoboflowAPIConnectionError):
        return _RouteErrorAnswer(
            status_code=503,
            content=lambda: {
                "message": "Internal error. Could not connect to Roboflow API."
            },
        )
    if isinstance(error, ModelManagerLockAcquisitionError):
        return _RouteErrorAnswer(
            status_code=503,
            content=lambda: {
                "message": "Could not acquire model manager lock due to other request performing "
                "blocking operation. Try again...."
            },
            headers={"Retry-After": "1"},
        )
    if isinstance(error, RoboflowAPITimeoutError):
        return _RouteErrorAnswer(
            status_code=504,
            content=lambda: {
                "message": "Timeout when attempting to connect to Roboflow API."
            },
        )
    if isinstance(
        error, (ClientCausedStepExecutionError, RuntimeLimitsCausedStepExecutionError)
    ):
        return _RouteErrorAnswer(
            status_code=error.status_code,
            content=lambda: WorkflowErrorResponse(
                message=str(error.public_message),
                error_type=error.__class__.__name__,
                context=str(error.context),
                inner_error_type=str(error.inner_error_type),
                inner_error_message=str(error.inner_error),
                blocks_errors=[
                    WorkflowBlockError(
                        block_id=error.block_id,
                    ),
                ],
                # Attached by the workflow-run route when `debug=True` and the run
                # failed; carries logs of python blocks executed before the failure.
                python_blocks_output_streams=getattr(
                    error, "python_blocks_output_streams", None
                ),
                python_blocks_debug_traces=getattr(
                    error, "python_blocks_debug_traces", None
                ),
            ).model_dump(),
        )
    if isinstance(error, StepExecutionError):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: _build_execution_error_response(error).model_dump(),
        )
    if isinstance(error, WorkflowError):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": error.public_message,
                "error_type": error.__class__.__name__,
                "context": error.context,
                "inner_error_type": error.inner_error_type,
                "inner_error_message": str(error.inner_error),
                # Attached by the workflow-run route when `debug=True` and the
                # run failed; carries logs of python blocks executed before the
                # failure.
                "python_blocks_output_streams": getattr(
                    error, "python_blocks_output_streams", None
                ),
                "python_blocks_debug_traces": getattr(
                    error, "python_blocks_debug_traces", None
                ),
            },
        )
    if isinstance(error, (ProcessesManagerClientError, CommunicationProtocolError)):
        return _RouteErrorAnswer(
            status_code=500,
            content=lambda: {
                "message": error.public_message,
                "error_type": error.__class__.__name__,
                "inner_error_type": error.inner_error_type,
            },
        )
    if isinstance(error, WebRTCConfigurationError):
        return _RouteErrorAnswer(
            status_code=400,
            content=lambda: {
                "message": str(error),
                "error_type": "WebRTCConfigurationError",
            },
            log_method="error",
        )
    if isinstance(error, CreditsExceededError):
        return _RouteErrorAnswer(
            status_code=402,
            content=lambda: {
                "message": "Not enough credits to perform this request.",
                "error_type": "CreditsExceededError",
            },
            log_method="error",
        )
    if isinstance(error, WorkspaceStreamQuotaError):
        return _RouteErrorAnswer(
            status_code=429,
            content=lambda: {
                "message": str(error),
                "error_type": "WorkspaceStreamQuotaError",
            },
            log_method="error",
        )
    if isinstance(error, FeatureDeprecatedError):
        return _RouteErrorAnswer(
            status_code=410,
            content=lambda: {
                "message": str(error),
                "error_type": "FeatureDeprecatedError",
                **error.get_structured_public_error_details(),
            },
            log_method="warning",
        )
    if isinstance(error, VLLMConnectionError):
        return _vllm_connection_error_answer(error)
    if isinstance(error, HTTPException) or not isinstance(error, Exception):
        return None

    return _RouteErrorAnswer(
        status_code=500, content=lambda: {"message": "Internal error."}
    )


def server_error_status(error: BaseException) -> Optional[int]:
    """Status of the server error a route answers ``error`` with.

    Every route wrapped by ``with_route_exceptions`` binds it as the status the
    usage rows of a failed call report when their error carries none of its
    own, so the platform can tell a server error from an error of the caller.

    Args:
        error: What the route, or a call it made, raised.

    Returns:
        The status of the answer when it is a server error (5xx), else None.
    """
    answer = _route_error_answer(error)
    if answer is None or answer.status_code < 500:
        return None

    return answer.status_code


def with_route_exceptions(route):
    """
    A decorator that wraps a FastAPI route to handle specific exceptions. If an exception
    is caught, it returns a JSON response with the error message.

    While the route runs, the usage rows of a failed call, its ``request`` row
    included, report the status of a server error it answers with (see
    ``server_error_status``).

    Args:
        route (Callable): The FastAPI route to be wrapped.

    Returns:
        Callable: The wrapped route.
    """

    @wraps(route)
    def wrapped_route(*args, **kwargs):
        failure_status_token = usage_failure_status.set(server_error_status)
        try:
            try:
                return route(*args, **kwargs)
            except Exception as error:
                record_error(error)
                record_error_metric(type(error).__name__)
                raise
        except Exception as error:
            answer = _route_error_answer(error)
            if answer is None:
                raise

            getattr(logger, answer.log_method)("%s: %s", type(error).__name__, error)
            return JSONResponse(
                status_code=answer.status_code,
                content=answer.content(),
                headers=answer.headers,
            )
        finally:
            usage_failure_status.reset(failure_status_token)

    return wrapped_route


def with_route_exceptions_async(route):
    """
    A decorator that wraps a FastAPI route to handle specific exceptions. If an exception
    is caught, it returns a JSON response with the error message.

    While the route runs, the usage rows of a failed call, its ``request`` row
    included, report the status of a server error it answers with (see
    ``server_error_status``).

    Args:
        route (Callable): The FastAPI route to be wrapped.

    Returns:
        Callable: The wrapped route.
    """

    @wraps(route)
    async def wrapped_route(*args, **kwargs):
        failure_status_token = usage_failure_status.set(server_error_status)
        try:
            try:
                return await route(*args, **kwargs)
            except Exception as error:
                record_error(error)
                record_error_metric(type(error).__name__)
                raise
        except Exception as error:
            answer = _route_error_answer(error)
            if answer is None:
                raise

            getattr(logger, answer.log_method)("%s: %s", type(error).__name__, error)
            return JSONResponse(
                status_code=answer.status_code,
                content=answer.content(),
                headers=answer.headers,
            )
        finally:
            usage_failure_status.reset(failure_status_token)

    return wrapped_route
