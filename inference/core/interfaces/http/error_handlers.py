from functools import wraps
from typing import Optional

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


def _build_model_retrieval_error_response(
    error: ModelRetrievalError,
) -> JSONResponse:
    status_code = getattr(error, "status_code", None)
    if status_code in MODEL_ACCESS_ERROR_MESSAGES:
        return JSONResponse(
            status_code=status_code,
            content={"message": MODEL_ACCESS_ERROR_MESSAGES[status_code]},
        )
    return JSONResponse(
        status_code=500,
        content={
            "message": f"Could not retrieve model {error}",
            "help_url": error.help_url,
        },
    )


VLLM_TIMEOUT_MESSAGE = "Timed out waiting for the model serving backend."
VLLM_UNAVAILABLE_MESSAGE = (
    "Model serving backend is temporarily unavailable - retry request."
)


def _build_vllm_connection_error_response(
    error: VLLMConnectionError,
) -> JSONResponse:
    """Answer with the status the error carries, as usage tracking records it."""
    message = (
        VLLM_TIMEOUT_MESSAGE
        if error.status_code == VLLM_TIMEOUT_STATUS_CODE
        else VLLM_UNAVAILABLE_MESSAGE
    )
    return JSONResponse(status_code=error.status_code, content={"message": message})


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


def model_call_server_error_status(error: BaseException) -> Optional[int]:
    """Status of the server error a route answers a failed model call with.

    A model call fails on its input when an image cannot be loaded or is too
    large, or when the model rejects it, and ``with_route_exceptions`` answers
    those with a 4xx. It answers any other error of a model call with a 5xx,
    reported here as 500.

    Args:
        error: What the model call raised.

    Returns:
        500 for a server error, or None for an error of the caller's input.
    """
    if isinstance(error, (InputImageLoadError, ModelInputError, PayloadTooLargeError)):
        return None

    return 500


# A request middleware checks the API key before any route runs, so the route
# handlers below never see a Roboflow API error raised by that check.
API_KEY_CHECK_FAILED_ERRORS = (
    MalformedRoboflowAPIResponseError,
    RoboflowAPIUnsuccessfulRequestError,
    RoboflowAPIConnectionError,
    RoboflowAPITimeoutError,
)
API_KEY_CHECK_RETRY_AFTER_SECONDS = 5


def api_key_check_failed_response(error: Exception) -> Optional[JSONResponse]:
    """Answer a request whose API key could not be checked.

    The status and body are the ones the route handlers below give for the
    same Roboflow API error, so a client sees one contract. Retry-After is
    added: the check failed on a fault of the Roboflow API, not of the request.
    Returns None for an error that refuses the key or its workspace (401, 402,
    403, 404, 423): those keep their current handling.
    """
    if isinstance(
        error,
        (
            RoboflowAPINotAuthorizedError,
            PaymentRequiredError,
            RoboflowAPIForbiddenError,
            RoboflowAPINotNotFoundError,
            RoboflowAPIUsagePausedError,
        ),
    ):
        return None
    if isinstance(
        error,
        (MalformedRoboflowAPIResponseError, RoboflowAPIUnsuccessfulRequestError),
    ):
        status_code = 502
        message = "Internal error. Request to Roboflow API failed."
    elif isinstance(error, RoboflowAPIConnectionError):
        status_code = 503
        message = "Internal error. Could not connect to Roboflow API."
    elif isinstance(error, RoboflowAPITimeoutError):
        status_code = 504
        message = "Timeout when attempting to connect to Roboflow API."
    else:
        return None
    # Type and upstream status only: the error text can hold the request URL.
    logger.warning(
        "API key check failed: %s (upstream status: %s)",
        type(error).__name__,
        getattr(error.__cause__, "status", None),
    )
    return JSONResponse(
        status_code=status_code,
        content={"message": message},
        headers={"Retry-After": str(API_KEY_CHECK_RETRY_AFTER_SECONDS)},
    )


def with_route_exceptions(route):
    """
    A decorator that wraps a FastAPI route to handle specific exceptions. If an exception
    is caught, it returns a JSON response with the error message.

    Args:
        route (Callable): The FastAPI route to be wrapped.

    Returns:
        Callable: The wrapped route.
    """

    @wraps(route)
    def wrapped_route(*args, **kwargs):
        try:
            try:
                return route(*args, **kwargs)
            except Exception as error:
                record_error(error)
                record_error_metric(type(error).__name__)
                raise
        except ContentTypeInvalid as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Invalid Content-Type header provided with request."
                },
            )
        except ContentTypeMissing as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={"message": "Content-Type header not provided with request."},
            )
        except PayloadTooLargeError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=413,
                content={"message": error.get_public_error_details()},
            )
        except InputImageLoadError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": f"Could not load input image. Cause: {error.get_public_error_details()}"
                },
            )
        except ModelInputError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": f"Error with model input. Cause: {error}",
                    "help_url": error.help_url,
                },
            )
        except RequestDataContradiction as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": str(error),
                },
            )
        except InvalidModelIDError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={"message": "Invalid Model ID sent in request."},
            )
        except InvalidMaskDecodeArgument as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Invalid mask decode argument sent. tradeoff_factor must be in [0.0, 1.0], "
                    "mask_decode_mode: must be one of ['accurate', 'fast', 'tradeoff']"
                },
            )
        except MissingApiKeyError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Required Roboflow API key is missing. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except (
            WorkflowSyntaxError,
            InvalidReferenceTargetError,
            ExecutionGraphStructureError,
            StepInputDimensionalityError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = WorkflowErrorResponse(
                message=str(error.public_message),
                error_type=error.__class__.__name__,
                context=str(error.context),
                inner_error_type=str(error.inner_error_type),
                inner_error_message=str(error.inner_error),
                blocks_errors=error.blocks_errors,
            )
            resp = JSONResponse(status_code=400, content=content.model_dump())
        except DynamicBlockCodeError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = _build_execution_error_response(error)
            resp = JSONResponse(status_code=400, content=content.model_dump())
        except (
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
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "context": error.context,
                    "inner_error_type": error.inner_error_type,
                    "inner_error_message": str(error.inner_error),
                },
            )
        except (
            ProcessesManagerInvalidPayload,
            MalformedPayloadError,
            MessageToBigError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except (
            RoboflowAPINotAuthorizedError,
            ProcessesManagerAuthorisationError,
            UnauthorizedModelAccessError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=401,
                content={
                    "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid for "
                    "workspace you use. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except PaymentRequiredError as error:
            logger.warning("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=402,
                content={
                    "message": "Not enough credits to perform this request. Verify your workspace billing page."
                },
            )
        except RoboflowAPIForbiddenError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=403,
                content={
                    "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid and "
                    "have required scopes. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except RoboflowAPIUsagePausedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=423,
                content={
                    "message": "Roboflow API usage is paused. Please contact your workspace administrator to re-enable api keys."
                },
            )
        except (RoboflowAPINotNotFoundError, ModelNotFoundError) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=404,
                content={
                    "message": "Requested Roboflow resource not found. Make sure that workspace, project or model "
                    "you referred in request exists."
                },
            )
        except ProcessesManagerNotFoundError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=404,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except ModelPackageNegotiationError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Could not negotiate model package - {error}",
                    "help_url": error.help_url,
                },
            )
        except ModelDeploymentNotSupportedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=501,
                content={"message": str(error)},
            )
        except (
            InvalidEnvironmentVariableError,
            WorkflowsInvalidEnvironmentValueError,
            MissingServiceSecretError,
            ServiceConfigurationError,
            EnvironmentConfigurationError,
            InvalidEnvVariable,
            JetsonTypeResolutionError,
            MissingDependencyError,
            InvalidParameterError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500, content={"message": "Service misconfiguration."}
            )
        except (
            PreProcessingError,
            PostProcessingError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": "Model configuration related to pre- or post-processing is invalid."
                },
            )
        except ModelArtefactError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500, content={"message": "Model package is broken."}
            )
        except (
            CannotInitialiseModelDueToInputSizeError,
            ModelPackageRestrictedError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=507,
                content={
                    "message": "Model loading failed due to restrictions of server configuration - "
                    "usually due to excessive runtime memory requirement of the model (for instance "
                    "caused by large input size).",
                },
            )
        except ModelPackageAlternativesExhaustedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            inner_errors = error.alternatives_errors or []
            if any(isinstance(e, ModelPackageRestrictedError) for e in inner_errors):
                resp = JSONResponse(
                    status_code=507,
                    content={
                        "message": "Model loading failed due to restrictions of server configuration - "
                        "usually due to excessive runtime memory requirement of the model (for instance "
                        "caused by large input size).",
                        "help_url": error.help_url,
                    },
                )
            else:
                resp = JSONResponse(
                    status_code=500,
                    content={
                        "message": f"Model loading failed: {error}",
                        "help_url": error.help_url,
                    },
                )
        except ModelLoadingError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Model loading failed: {error}",
                    "help_url": error.help_url,
                },
            )
        except (UntrustedFileError, FileHashSumMissmatch) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Issue with model package file: {error}",
                    "help_url": error.help_url,
                },
            )
        except ModelRetrievalError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = _build_model_retrieval_error_response(error=error)
        except OnnxProviderNotAvailable as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=501,
                content={
                    "message": "Could not find requested ONNX Runtime Provider. Check that you are using "
                    "the correct docker image on a supported device."
                },
            )
        except (
            MalformedRoboflowAPIResponseError,
            RoboflowAPIUnsuccessfulRequestError,
            WorkspaceLoadError,
            MalformedWorkflowResponseError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=502,
                content={"message": "Internal error. Request to Roboflow API failed."},
            )
        except InferenceModelNotFound as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={"message": "Model is temporarily not ready - retry request."},
                headers={"Retry-After": "1"},
            )
        except RoboflowAPIConnectionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={
                    "message": "Internal error. Could not connect to Roboflow API."
                },
            )
        except ModelManagerLockAcquisitionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={
                    "message": "Could not acquire model manager lock due to other request performing "
                    "blocking operation. Try again...."
                },
                headers={"Retry-After": "1"},
            )
        except RoboflowAPITimeoutError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=504,
                content={
                    "message": "Timeout when attempting to connect to Roboflow API."
                },
            )
        except (
            ClientCausedStepExecutionError,
            RuntimeLimitsCausedStepExecutionError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = WorkflowErrorResponse(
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
            )
            resp = JSONResponse(
                status_code=error.status_code,
                content=content.model_dump(),
            )
        except StepExecutionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = _build_execution_error_response(error)
            resp = JSONResponse(
                status_code=500,
                content=content.model_dump(),
            )
        except WorkflowError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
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
        except (
            ProcessesManagerClientError,
            CommunicationProtocolError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except WebRTCConfigurationError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": str(error),
                    "error_type": "WebRTCConfigurationError",
                },
            )
        except CreditsExceededError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=402,
                content={
                    "message": "Not enough credits to perform this request.",
                    "error_type": "CreditsExceededError",
                },
            )
        except WorkspaceStreamQuotaError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=429,
                content={
                    "message": str(error),
                    "error_type": "WorkspaceStreamQuotaError",
                },
            )
        except FeatureDeprecatedError as error:
            logger.warning("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=410,
                content={
                    "message": str(error),
                    "error_type": "FeatureDeprecatedError",
                    **error.get_structured_public_error_details(),
                },
            )
        except VLLMConnectionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = _build_vllm_connection_error_response(error)
        except HTTPException:
            raise
        except Exception as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(status_code=500, content={"message": "Internal error."})
        return resp

    return wrapped_route


def with_route_exceptions_async(route):
    """
    A decorator that wraps a FastAPI route to handle specific exceptions. If an exception
    is caught, it returns a JSON response with the error message.

    Args:
        route (Callable): The FastAPI route to be wrapped.

    Returns:
        Callable: The wrapped route.
    """

    @wraps(route)
    async def wrapped_route(*args, **kwargs):
        try:
            try:
                return await route(*args, **kwargs)
            except Exception as error:
                record_error(error)
                record_error_metric(type(error).__name__)
                raise
        except ContentTypeInvalid as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Invalid Content-Type header provided with request."
                },
            )
        except ContentTypeMissing as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={"message": "Content-Type header not provided with request."},
            )
        except PayloadTooLargeError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=413,
                content={"message": error.get_public_error_details()},
            )
        except InputImageLoadError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": f"Could not load input image. Cause: {error.get_public_error_details()}"
                },
            )
        except ModelInputError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": f"Error with model input. Cause: {error}",
                    "help_url": error.help_url,
                },
            )
        except RequestDataContradiction as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": str(error),
                },
            )
        except InvalidModelIDError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={"message": "Invalid Model ID sent in request."},
            )
        except InvalidMaskDecodeArgument as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Invalid mask decode argument sent. tradeoff_factor must be in [0.0, 1.0], "
                    "mask_decode_mode: must be one of ['accurate', 'fast', 'tradeoff']"
                },
            )
        except MissingApiKeyError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": "Required Roboflow API key is missing. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except (
            WorkflowSyntaxError,
            InvalidReferenceTargetError,
            ExecutionGraphStructureError,
            StepInputDimensionalityError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = WorkflowErrorResponse(
                message=str(error.public_message),
                error_type=error.__class__.__name__,
                context=str(error.context),
                inner_error_type=str(error.inner_error_type),
                inner_error_message=str(error.inner_error),
                blocks_errors=error.blocks_errors,
            )
            resp = JSONResponse(status_code=400, content=content.model_dump())
        except DynamicBlockCodeError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = _build_execution_error_response(error)
            resp = JSONResponse(status_code=400, content=content.model_dump())
        except (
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
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "context": error.context,
                    "inner_error_type": error.inner_error_type,
                    "inner_error_message": str(error.inner_error),
                },
            )
        except (
            ProcessesManagerInvalidPayload,
            MalformedPayloadError,
            MessageToBigError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except (
            RoboflowAPINotAuthorizedError,
            ProcessesManagerAuthorisationError,
            UnauthorizedModelAccessError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=401,
                content={
                    "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid for "
                    "workspace you use. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except PaymentRequiredError as error:
            logger.warning("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=402,
                content={
                    "message": "Not enough credits to perform this request. Verify your workspace billing page."
                },
            )
        except RoboflowAPIForbiddenError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=403,
                content={
                    "message": "Unauthorized access to roboflow API - check API key and make sure the key is valid and "
                    "have required scopes. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
                    "to learn how to retrieve one."
                },
            )
        except RoboflowAPIUsagePausedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=423,
                content={
                    "message": "Roboflow API usage is paused. Please contact your workspace administrator to re-enable api keys."
                },
            )
        except (RoboflowAPINotNotFoundError, ModelNotFoundError) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=404,
                content={
                    "message": "Requested Roboflow resource not found. Make sure that workspace, project or model "
                    "you referred in request exists."
                },
            )
        except ProcessesManagerNotFoundError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=404,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except ModelPackageNegotiationError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Could not negotiate model package - {error}",
                    "help_url": error.help_url,
                },
            )
        except ModelDeploymentNotSupportedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=501,
                content={"message": str(error)},
            )
        except (
            InvalidEnvironmentVariableError,
            WorkflowsInvalidEnvironmentValueError,
            MissingServiceSecretError,
            ServiceConfigurationError,
            EnvironmentConfigurationError,
            InvalidEnvVariable,
            JetsonTypeResolutionError,
            MissingDependencyError,
            InvalidParameterError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500, content={"message": "Service misconfiguration."}
            )
        except (
            PreProcessingError,
            PostProcessingError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": "Model configuration related to pre- or post-processing is invalid."
                },
            )
        except ModelArtefactError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500, content={"message": "Model package is broken."}
            )
        except (
            CannotInitialiseModelDueToInputSizeError,
            ModelPackageRestrictedError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=507,
                content={
                    "message": "Model loading failed due to restrictions of server configuration - "
                    "usually due to excessive runtime memory requirement of the model (for instance "
                    "caused by large input size).",
                },
            )
        except ModelPackageAlternativesExhaustedError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            inner_errors = error.alternatives_errors or []
            if any(isinstance(e, ModelPackageRestrictedError) for e in inner_errors):
                resp = JSONResponse(
                    status_code=507,
                    content={
                        "message": "Model loading failed due to restrictions of server configuration - "
                        "usually due to excessive runtime memory requirement of the model (for instance "
                        "caused by large input size).",
                        "help_url": error.help_url,
                    },
                )
            else:
                resp = JSONResponse(
                    status_code=500,
                    content={
                        "message": f"Model loading failed: {error}",
                        "help_url": error.help_url,
                    },
                )
        except ModelLoadingError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Model loading failed: {error}",
                    "help_url": error.help_url,
                },
            )
        except (UntrustedFileError, FileHashSumMissmatch) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": f"Issue with model package file: {error}",
                    "help_url": error.help_url,
                },
            )
        except ModelRetrievalError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = _build_model_retrieval_error_response(error=error)
        except OnnxProviderNotAvailable as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=501,
                content={
                    "message": "Could not find requested ONNX Runtime Provider. Check that you are using "
                    "the correct docker image on a supported device."
                },
            )
        except (
            MalformedRoboflowAPIResponseError,
            RoboflowAPIUnsuccessfulRequestError,
            WorkspaceLoadError,
            MalformedWorkflowResponseError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=502,
                content={"message": "Internal error. Request to Roboflow API failed."},
            )
        except InferenceModelNotFound as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={"message": "Model is temporarily not ready - retry request."},
                headers={"Retry-After": "1"},
            )
        except RoboflowAPIConnectionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={
                    "message": "Internal error. Could not connect to Roboflow API."
                },
            )
        except ModelManagerLockAcquisitionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=503,
                content={
                    "message": "Could not acquire model manager lock due to other request performing "
                    "blocking operation. Try again...."
                },
                headers={"Retry-After": "1"},
            )
        except RoboflowAPITimeoutError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=504,
                content={
                    "message": "Timeout when attempting to connect to Roboflow API."
                },
            )
        except (
            ClientCausedStepExecutionError,
            RuntimeLimitsCausedStepExecutionError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = WorkflowErrorResponse(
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
            )
            resp = JSONResponse(
                status_code=error.status_code,
                content=content.model_dump(),
            )
        except StepExecutionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            content = _build_execution_error_response(error)
            resp = JSONResponse(
                status_code=500,
                content=content.model_dump(),
            )
        except WorkflowError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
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
        except (
            ProcessesManagerClientError,
            CommunicationProtocolError,
        ) as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=500,
                content={
                    "message": error.public_message,
                    "error_type": error.__class__.__name__,
                    "inner_error_type": error.inner_error_type,
                },
            )
        except WebRTCConfigurationError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=400,
                content={
                    "message": str(error),
                    "error_type": "WebRTCConfigurationError",
                },
            )
        except CreditsExceededError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=402,
                content={
                    "message": "Not enough credits to perform this request.",
                    "error_type": "CreditsExceededError",
                },
            )
        except WorkspaceStreamQuotaError as error:
            logger.error("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=429,
                content={
                    "message": str(error),
                    "error_type": "WorkspaceStreamQuotaError",
                },
            )
        except FeatureDeprecatedError as error:
            logger.warning("%s: %s", type(error).__name__, error)
            resp = JSONResponse(
                status_code=410,
                content={
                    "message": str(error),
                    "error_type": "FeatureDeprecatedError",
                    **error.get_structured_public_error_details(),
                },
            )
        except VLLMConnectionError as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = _build_vllm_connection_error_response(error)
        except HTTPException:
            raise
        except Exception as error:
            logger.exception("%s: %s", type(error).__name__, error)
            resp = JSONResponse(status_code=500, content={"message": "Internal error."})
        return resp

    return wrapped_route
