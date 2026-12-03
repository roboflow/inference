import pytest
from roboflow_workflows.core_steps.common.model_discontinuation import (
    ModelDiscontinuationError,
)

from inference.core.exceptions import (
    CannotInitialiseModelDueToInputSizeError,
    FeatureDeprecatedError,
    InferenceModelNotFound,
    InvalidModelIDError,
    ModelDeploymentNotSupportedError,
    ModelManagerLockAcquisitionError,
    PaymentRequiredError,
    RoboflowAPIForbiddenError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPIRateLimitedError,
    RoboflowAPIUsagePausedError,
)
from inference.core.interfaces.workflows_step_error_handlers import (
    extended_roboflow_errors_handler,
    legacy_step_error_handler,
)
from inference.core.workflows.errors import (
    ClientCausedStepExecutionError,
    RuntimeLimitsCausedStepExecutionError,
)
from inference_models.errors import (
    ModelPackageAlternativesExhaustedError,
    ModelPackageRestrictedError,
    ModelRetrievalError,
)
from inference_sdk.http.errors import HTTPCallErrorError


class ModelRetrievalErrorWithStatus(ModelRetrievalError):

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "error", (ModelManagerLockAcquisitionError(), InferenceModelNotFound())
)
def test_legacy_step_error_handler_when_error_should_be_raised(
    error: Exception,
) -> None:
    # when
    with pytest.raises(type(error)):
        legacy_step_error_handler("some", error)


def test_legacy_step_error_handler_when_error_should_not_be_raised() -> None:
    # when
    legacy_step_error_handler("some", Exception())

    # then - no error


@pytest.mark.parametrize(
    "error", (ModelManagerLockAcquisitionError(), InferenceModelNotFound())
)
def test_extended_roboflow_errors_handler_when_error_should_be_handled_as_in_legacy_case(
    error: Exception,
) -> None:
    # when
    with pytest.raises(type(error)):
        extended_roboflow_errors_handler("some", error)


def test_extended_roboflow_errors_handler_when_invalid_model_id_defined() -> None:
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", InvalidModelIDError())

    # then
    assert error.value.status_code == 400


def test_extended_roboflow_errors_handler_when_invalid_model_id_defined_while_remote_execution() -> (
    None
):
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 400, None))

    # then
    assert error.value.status_code == 400


def test_extended_roboflow_errors_handler_when_not_authorised_error_occurs() -> None:
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", RoboflowAPINotAuthorizedError())

    # then
    assert error.value.status_code == 401


def test_extended_roboflow_errors_handler_when_not_authorised_error_occurs_while_remote_execution() -> (
    None
):
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 401, None))

    # then
    assert error.value.status_code == 401


def test_extended_roboflow_errors_handler_when_forbidden_error_occurs() -> None:
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", RoboflowAPIForbiddenError())

    # then
    assert error.value.status_code == 403


def test_extended_roboflow_errors_handler_when_forbidden_error_occurs_while_remote_execution() -> (
    None
):
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 403, None))

    # then
    assert error.value.status_code == 403


def test_extended_roboflow_errors_handler_when_payment_required_error_occurs() -> None:
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", PaymentRequiredError())

    # then
    assert error.value.status_code == 402


@pytest.mark.parametrize(
    ("model_access_error", "expected_status_code"),
    [
        (ModelRetrievalErrorWithStatus("payment required", 402), 402),
        (ModelRetrievalErrorWithStatus("forbidden", 403), 403),
        (ModelRetrievalErrorWithStatus("usage paused", 423), 423),
    ],
)
def test_extended_roboflow_errors_handler_when_model_access_is_denied(
    model_access_error: Exception, expected_status_code: int
) -> None:
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", model_access_error)

    assert error.value.status_code == expected_status_code


def test_extended_roboflow_errors_handler_when_usage_is_paused() -> None:
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", RoboflowAPIUsagePausedError())

    assert error.value.status_code == 423


def test_extended_roboflow_errors_handler_when_rate_limited() -> None:
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", RoboflowAPIRateLimitedError())

    assert error.value.status_code == 429


def test_extended_roboflow_errors_handler_when_payment_required_error_occurs_while_remote_execution() -> (
    None
):
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 402, None))

    # then
    assert error.value.status_code == 402


def test_extended_roboflow_errors_handler_when_usage_is_paused_while_remote_execution() -> (
    None
):
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 423, None))

    assert error.value.status_code == 423


def test_extended_roboflow_errors_handler_when_not_found_error_occurs() -> None:
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", RoboflowAPINotNotFoundError())

    # then
    assert error.value.status_code == 404


def test_extended_roboflow_errors_handler_when_not_found_error_occurs_while_remote_execution() -> (
    None
):
    # when
    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("some", HTTPCallErrorError("", 404, None))

    # then
    assert error.value.status_code == 404


def test_extended_roboflow_errors_handler_when_remote_deployment_is_not_supported() -> (
    None
):
    api_message = "Fine-tuned SAM 3 models are not supported on Serverless."
    upstream_error = HTTPCallErrorError(
        "501 Server Error for url: http://producer:8080/sam3/concept_segment",
        501,
        api_message,
    )

    with pytest.raises(ClientCausedStepExecutionError) as error:
        extended_roboflow_errors_handler("sam_3", upstream_error)

    assert error.value.status_code == 501
    assert error.value.public_message == api_message
    assert error.value.context.endswith("deployment_not_supported")
    assert isinstance(error.value.inner_error, ModelDeploymentNotSupportedError)
    assert "producer" not in str(error.value.inner_error)


def test_extended_roboflow_errors_handler_when_http_507_occurs() -> None:
    # when
    with pytest.raises(RuntimeLimitsCausedStepExecutionError) as error:
        extended_roboflow_errors_handler(
            "some",
            HTTPCallErrorError(
                "", 507, "Could not load model due to input resolution constraint"
            ),
        )

    # then
    assert error.value.status_code == 507


def test_extended_roboflow_errors_handler_when_old_inference_input_size_error_occurs() -> (
    None
):
    # when
    with pytest.raises(RuntimeLimitsCausedStepExecutionError) as error:
        extended_roboflow_errors_handler(
            "some",
            CannotInitialiseModelDueToInputSizeError(
                "Could not load model due to input resolution constraint"
            ),
        )

    # then
    assert error.value.status_code == 507


def test_extended_roboflow_errors_handler_when_new_inference_model_loading_failed_without_package_restriction_errors() -> (
    None
):
    # when
    extended_roboflow_errors_handler(
        "some",
        ModelPackageAlternativesExhaustedError(
            "Could not load model due to input resolution constraint"
        ),
    )

    # then
    # expected not to raise


def test_extended_roboflow_errors_handler_when_new_inference_model_loading_failed_with_package_restriction_errors() -> (
    None
):
    # when
    with pytest.raises(RuntimeLimitsCausedStepExecutionError) as error:
        extended_roboflow_errors_handler(
            "some",
            ModelPackageAlternativesExhaustedError(
                "Could not load model due to input resolution constraint",
                alternatives_errors=[
                    ModelPackageRestrictedError(
                        "Could not load model due to input resolution constraint"
                    )
                ],
            ),
        )

    # then
    assert error.value.status_code == 507


def test_extended_roboflow_errors_handler_when_new_inference_model_loading_failed_with_package_restriction_errors_directly() -> (
    None
):
    # when
    with pytest.raises(RuntimeLimitsCausedStepExecutionError) as error:
        extended_roboflow_errors_handler(
            "some",
            ModelPackageRestrictedError(
                "Could not load model due to input resolution constraint"
            ),
        )

    # then
    assert error.value.status_code == 507


def test_legacy_step_error_handler_translates_feature_deprecated_error_to_410() -> None:
    # given
    inner = FeatureDeprecatedError(feature="example/feature@v1", reason="gone")

    # when
    with pytest.raises(ClientCausedStepExecutionError) as captured:
        legacy_step_error_handler("step-id", inner)

    # then
    assert captured.value.status_code == 410
    assert captured.value.inner_error is inner
    assert isinstance(captured.value.inner_error, FeatureDeprecatedError)
    assert "feature_deprecated" in captured.value.context


def test_extended_roboflow_errors_handler_translates_feature_deprecated_error_to_410() -> (
    None
):
    # given
    inner = FeatureDeprecatedError(feature="example/feature@v1", reason="gone")

    # when
    with pytest.raises(ClientCausedStepExecutionError) as captured:
        extended_roboflow_errors_handler("step-id", inner)

    # then
    assert captured.value.status_code == 410
    assert captured.value.inner_error is inner
    assert isinstance(captured.value.inner_error, FeatureDeprecatedError)
    assert "feature_deprecated" in captured.value.context


@pytest.mark.parametrize(
    "handler", [legacy_step_error_handler, extended_roboflow_errors_handler]
)
def test_step_error_handlers_translate_model_discontinuation_error_to_400(
    handler,
) -> None:
    # given: a block refused to run a model its provider discontinued
    inner = ModelDiscontinuationError("Model `gpt-5` was discontinued by OpenAI.")

    # when
    with pytest.raises(ClientCausedStepExecutionError) as captured:
        handler("step-id", inner)

    # then: a client error, as when the same check fails at compilation
    assert captured.value.status_code == 400
    assert captured.value.block_id == "step-id"
    assert captured.value.inner_error is inner
    assert "Model `gpt-5` was discontinued by OpenAI." in captured.value.public_message
    assert "model_discontinued" in captured.value.context
