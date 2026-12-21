import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    apply_auth_mode,
)
from tests.inference.owlv2_fixture import (
    TEXT_PROMPTS,
    assert_dogs_detected,
    owlv2_workflow,
)


@pytest.mark.flaky(retries=4, delay=1)
def test_hosted_workflow_with_uploaded_owlv2(
    object_detection_service_url, owlv2_model_id, dogs_image, auth_mode
):
    client = apply_auth_mode(
        InferenceHTTPClient(
            api_url=object_detection_service_url, api_key=ROBOFLOW_API_KEY
        ),
        auth_mode,
    )
    (result,) = client.run_workflow(
        specification=owlv2_workflow(owlv2_model_id),
        images={"image": dogs_image},
        parameters={"prompts": TEXT_PROMPTS},
    )
    assert_dogs_detected(result["boxes"]["predictions"])
