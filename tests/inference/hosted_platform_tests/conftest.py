import logging
import os
from dataclasses import replace
from enum import Enum
from functools import lru_cache, partial
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest
import requests

from inference_sdk import InferenceHTTPClient


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if not issubclass(type(value), str):
        raise ValueError(
            f"Expected a boolean environment variable (true or false) but got '{value}'"
        )
    if value.lower() == "true":
        return True
    elif value.lower() == "false":
        return False
    else:
        raise ValueError(
            f"Expected a boolean environment variable (true or false) but got '{value}'"
        )


MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS = int(
    os.getenv("HOSTED_PLATFORM_TESTS_MAX_WARMUP_CONSECUTIVE_ERRORS", 10)
)
MINIMUM_NUMBER_OF_SUCCESSFUL_RESPONSES = int(
    os.getenv("HOSTED_PLATFORM_TESTS_MIN_WARMUP_SUCCESS_RESPONSES", 5)
)
SKIP_WARMUP = str2bool(os.getenv("SKIP_WARMUP", False))
IMAGE_URL = "https://media.roboflow.com/inference/dog.jpeg"

# The two API-key transports every authenticated test runs under. The header
# lane runs unconditionally: it fails against a platform deployment that does
# not accept `Authorization: Bearer <api_key>` yet, which is deliberate - the
# E2E suite is the tripwire for that rollout. Trimming this list back to
# ["legacy"] is the single switch disabling the header lane.
API_KEY_AUTH_MODES = ["legacy", "header"]


@pytest.fixture(params=API_KEY_AUTH_MODES)
def auth_mode(request) -> str:
    """Duplicate a test over the two API-key transports.

    "legacy" - api_key travels in the query string / JSON body, byte-identical
    to how the tests always sent it. "header" - api_key is stripped from
    query/body and travels as `Authorization: Bearer <api_key>` instead.
    """
    return request.param


def apply_auth_mode(client: InferenceHTTPClient, auth_mode: str) -> InferenceHTTPClient:
    """Select the API-key transport under test on an InferenceHTTPClient.

    Re-applies the client's current configuration with only the transport
    swapped, so any knobs the test configured earlier are preserved.
    """
    if auth_mode == "header":
        return client.configure(
            replace(client.inference_configuration, api_key_transport="header")
        )
    return client


def api_key_auth_headers(auth_mode: str, api_key: Optional[str]) -> Dict[str, str]:
    """Return headers carrying the api key - non-empty only in "header" mode."""
    if auth_mode == "header" and api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def without_api_key_in_header_mode(
    auth_mode: str, payload: Optional[dict]
) -> Optional[dict]:
    """Strip `api_key` from a JSON payload / query-params dict in "header" mode.

    In "legacy" mode the payload is returned unchanged (same object), keeping
    the wire bytes identical to the pre-dual-mode tests.
    """
    if auth_mode != "header" or payload is None:
        return payload
    return {key: value for key, value in payload.items() if key != "api_key"}


def api_key_query_suffix(auth_mode: str, api_key: Optional[str]) -> str:
    """`?api_key=...` suffix for hand-assembled URLs ("legacy" mode only)."""
    if auth_mode == "header":
        return ""
    return f"?api_key={api_key}"


class PlatformEnvironment(Enum):
    ROBOFLOW_STAGING_LAMBDA = "roboflow-staging-lambda"
    ROBOFLOW_PLATFORM_LAMBDA = "roboflow-platform-lambda"
    ROBOFLOW_STAGING_SERVERLESS = "roboflow-staging-serverless"
    ROBOFLOW_PLATFORM_SERVERLESS = "roboflow-platform-serverless"
    ROBOFLOW_STAGING_LOCALHOST = "roboflow-staging-localhost"
    ROBOFLOW_PLATFORM_LOCALHOST = "roboflow-platform-localhost"


SERVICES_URLS = {
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA: {
        "object-detection": "https://detect.roboflow.com",
        "instance-segmentation": "https://outline.roboflow.com",
        "classification": "https://classify.roboflow.com",
        "core-models": "https://infer.roboflow.com",
    },
    PlatformEnvironment.ROBOFLOW_PLATFORM_SERVERLESS: {
        "object-detection": "https://serverless.roboflow.com",
        "instance-segmentation": "https://serverless.roboflow.com",
        "classification": "https://serverless.roboflow.com",
        "core-models": "https://serverless.roboflow.com",
    },
    PlatformEnvironment.ROBOFLOW_PLATFORM_LOCALHOST: {
        "object-detection": "http://127.0.0.1:9001",
        "instance-segmentation": "http://127.0.0.1:9001",
        "classification": "http://127.0.0.1:9001",
        "core-models": "http://127.0.0.1:9001",
    },
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA: {
        "object-detection": "https://lambda-object-detection.staging.roboflow.com",
        "instance-segmentation": "https://lambda-instance-segmentation.staging.roboflow.com",
        "classification": "https://lambda-classification.staging.roboflow.com",
        "core-models": "https://3hkaykeh3j.execute-api.us-east-1.amazonaws.com",
    },
    PlatformEnvironment.ROBOFLOW_STAGING_SERVERLESS: {
        "object-detection": "https://serverless.roboflow.one",
        "instance-segmentation": "https://serverless.roboflow.one",
        "classification": "https://serverless.roboflow.one",
        "core-models": "https://serverless.roboflow.one",
    },
}
SERVICES_URLS[PlatformEnvironment.ROBOFLOW_STAGING_LOCALHOST] = SERVICES_URLS[
    PlatformEnvironment.ROBOFLOW_PLATFORM_LOCALHOST
]

MODELS_TO_BE_USED = {
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA: {
        "object-detection": "coin-counting/137",
        "instance-segmentation": "asl-poly-instance-seg/53",
        "classification": "catdog-w9i9e/18",
        "multi_class_classification": "vehicle-classification-eapcd/2",
        "yolov8n-640": "yolov8n-640",
        "yolov8n-pose-640": "yolov8n-pose-640",
        "owlv2": "paul-guerrie-tang1/owlv2-google-base-ensemble",
        "rfdetr-od": "rfdetr-nano",
        "rfdetr-is": "rfdetr-seg-nano",
        "rfdetr-obb": "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1",
        "anomaly-foundad": "paul-guerrie-tang1/anomaly-det-algbq-1-foundad-t1",
        "anomaly-patchcore": "paul-guerrie-tang1/anomaly-det-algbq-1-patchcore-t2",
    },
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA: {
        "object-detection": "eye-detection/35",
        "instance-segmentation": "asl-instance-seg/116",
        "classification": "catdog/28",
        "multi_class_classification": "car-classification/23",
        "yolov8n-640": "microsoft-coco-obj-det/8",
        "yolov8n-pose-640": "microsoft-coco-pose/1",
        "owlv2": "paul-guerrie/owlv2-google-base-ensemble",
        "rfdetr-od": "rfdetr-nano",
        "rfdetr-is": "asl-instance-seg/160",
        "rfdetr-obb": "paul-guerrie/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1",
        "anomaly-foundad": "paul-guerrie/anomaly-det-1-foundad-t1",
        "anomaly-patchcore": "paul-guerrie/anomaly-det-1-patchcore-t2",
    },
}
MODELS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_SERVERLESS] = MODELS_TO_BE_USED[
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA
]
MODELS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_LOCALHOST] = MODELS_TO_BE_USED[
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA
]
MODELS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_SERVERLESS] = MODELS_TO_BE_USED[
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA
]
MODELS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_LOCALHOST] = MODELS_TO_BE_USED[
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA
]

TARGET_PROJECTS_TO_BE_USED = {
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA: "active-learning-demo",
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA: "coin-counting",
}
TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_SERVERLESS] = (
    TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA]
)
TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_LOCALHOST] = (
    TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA]
)
TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_SERVERLESS] = (
    TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA]
)
TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_LOCALHOST] = (
    TARGET_PROJECTS_TO_BE_USED[PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA]
)

INTERFACE_DISCOVERING_WORKFLOW = {
    PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA: (
        "paul-guerrie",
        "staging-test-workflow",
    ),
    PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA: (
        "paul-guerrie-tang1",
        "prod-test-workflow",
    ),
}
INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_STAGING_SERVERLESS] = (
    INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA]
)
INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_STAGING_LOCALHOST] = (
    INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_STAGING_LAMBDA]
)
INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_PLATFORM_SERVERLESS] = (
    INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA]
)
INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_PLATFORM_LOCALHOST] = (
    INTERFACE_DISCOVERING_WORKFLOW[PlatformEnvironment.ROBOFLOW_PLATFORM_LAMBDA]
)

ROBOFLOW_API_KEY = os.getenv("HOSTED_PLATFORM_TESTS_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_VISION_API_KEY = os.getenv("GOOGLE_VISION_API_KEY")
ROBOFLOW_MANAGED_API_KEY = "rf_key:account"


YOLO_WORLD_UNSUPPORTED_MESSAGE = (
    "YOLO-World is not supported by this inference server configuration."
)


@lru_cache(maxsize=None)
def yolo_world_supported(service_url: str) -> bool:
    """Probe once per service URL whether the deployment serves YOLO-World.

    Args:
        service_url (str): Base URL of the deployment under test.

    Returns:
        False only when the server declares YOLO-World unsupported. Any other
        answer counts as supported, so real failures still surface in tests.
    """
    response = requests.post(
        f"{service_url}/yolo_world/infer",
        params={"api_key": ROBOFLOW_API_KEY},
        json={"image": {"type": "url", "value": IMAGE_URL}, "text": ["cat", "dog"]},
    )
    declared_unsupported = (
        response.status_code == 404 and YOLO_WORLD_UNSUPPORTED_MESSAGE in response.text
    )

    return not declared_unsupported


def skip_when_yolo_world_unsupported(service_url: str) -> None:
    """Skip the running test when the deployment does not serve YOLO-World.

    Args:
        service_url (str): Base URL of the deployment under test.
    """
    if not yolo_world_supported(service_url):
        pytest.skip("YOLO-World is not served by this deployment")


@pytest.fixture(scope="session")
def platform_environment() -> PlatformEnvironment:
    return PlatformEnvironment(os.environ["HOSTED_PLATFORM_TESTS_PROJECT"])


@pytest.fixture(scope="session")
def classification_service_url(platform_environment: PlatformEnvironment) -> str:
    return SERVICES_URLS[platform_environment]["classification"]


@pytest.fixture(scope="session")
def object_detection_service_url(platform_environment: PlatformEnvironment) -> str:
    return SERVICES_URLS[platform_environment]["object-detection"]


@pytest.fixture(scope="session")
def instance_segmentation_service_url(platform_environment: PlatformEnvironment) -> str:
    return SERVICES_URLS[platform_environment]["instance-segmentation"]


@pytest.fixture(scope="session")
def core_models_service_url(platform_environment: PlatformEnvironment) -> str:
    return SERVICES_URLS[platform_environment]["core-models"]


@pytest.fixture(scope="session")
def classification_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["classification"]


@pytest.fixture(scope="session")
def multi_class_classification_model_id(
    platform_environment: PlatformEnvironment,
) -> str:
    return MODELS_TO_BE_USED[platform_environment]["multi_class_classification"]


@pytest.fixture(scope="session", params=["anomaly-foundad", "anomaly-patchcore"])
def anomaly_detection_model_id(
    platform_environment: PlatformEnvironment, request: pytest.FixtureRequest
) -> str:
    return MODELS_TO_BE_USED[platform_environment][request.param]


@pytest.fixture(scope="session")
def detection_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["object-detection"]


@pytest.fixture(scope="session")
def yolov8n_640_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["yolov8n-640"]


@pytest.fixture(scope="session")
def yolov8n_pose_640_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["yolov8n-pose-640"]


@pytest.fixture(scope="session")
def segmentation_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["instance-segmentation"]


@pytest.fixture(scope="session")
def owlv2_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["owlv2"]


@pytest.fixture(scope="session")
def rfdetr_od_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["rfdetr-od"]


@pytest.fixture(scope="session")
def rfdetr_is_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["rfdetr-is"]


@pytest.fixture(scope="session")
def rfdetr_obb_model_id(platform_environment: PlatformEnvironment) -> str:
    return MODELS_TO_BE_USED[platform_environment]["rfdetr-obb"]


@pytest.fixture(scope="session")
def target_project(platform_environment: PlatformEnvironment) -> str:
    return TARGET_PROJECTS_TO_BE_USED[platform_environment]


@pytest.fixture(scope="session")
def interface_discovering_workflow(
    platform_environment: PlatformEnvironment,
) -> Tuple[str, str]:
    return INTERFACE_DISCOVERING_WORKFLOW[platform_environment]


@pytest.fixture(scope="session", autouse=True)
def warm_up_classification_lambda(
    classification_service_url: str,
    classification_model_id: str,
) -> None:
    if SKIP_WARMUP:
        return None
    warm_up_service_with_roboflow_model(
        api_url=classification_service_url,
        model_id=classification_model_id,
        api_key=ROBOFLOW_API_KEY,
    )


@pytest.fixture(scope="session", autouse=True)
def warm_up_instance_segmentation_lambda(
    instance_segmentation_service_url: str,
    segmentation_model_id: str,
) -> None:
    if SKIP_WARMUP:
        return None
    warm_up_service_with_roboflow_model(
        api_url=instance_segmentation_service_url,
        model_id=segmentation_model_id,
        api_key=ROBOFLOW_API_KEY,
    )


@pytest.fixture(scope="session", autouse=True)
def warm_up_detection_lambda(
    object_detection_service_url: str,
    detection_model_id: str,
) -> None:
    if SKIP_WARMUP:
        return None
    warm_up_service_with_roboflow_model(
        api_url=object_detection_service_url,
        model_id=detection_model_id,
        api_key=ROBOFLOW_API_KEY,
    )


@pytest.fixture(scope="session", autouse=True)
def warm_up_ocr_model(
    core_models_service_url: str,
) -> None:
    if SKIP_WARMUP:
        return None
    client = InferenceHTTPClient(
        api_url=core_models_service_url,
        api_key=ROBOFLOW_API_KEY,
    ).select_api_v0()
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    function = partial(client.ocr_image, inference_input=image)
    for _ in range(MINIMUM_NUMBER_OF_SUCCESSFUL_RESPONSES):
        retry_at_max_n_times(
            function=function,
            n=MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS,
            function_description=f"warm up of OCR model",
        )


@pytest.fixture(scope="session", autouse=True)
def warm_up_clip_model(
    core_models_service_url: str,
) -> None:
    if SKIP_WARMUP:
        return None
    client = InferenceHTTPClient(
        api_url=core_models_service_url,
        api_key=ROBOFLOW_API_KEY,
    ).select_api_v0()
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    function = partial(client.clip_compare, subject=image, prompt=["cat", "dog"])
    for _ in range(MINIMUM_NUMBER_OF_SUCCESSFUL_RESPONSES):
        retry_at_max_n_times(
            function=function,
            n=MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS,
            function_description=f"warm up of CLIP model",
        )


@pytest.fixture(scope="session", autouse=True)
def warm_up_yolo_world_model(
    core_models_service_url: str,
) -> None:
    if SKIP_WARMUP:
        return None
    retry_at_max_n_times(
        function=partial(yolo_world_supported, core_models_service_url),
        n=MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS,
        function_description="probe of YOLO-World support",
    )
    if not yolo_world_supported(core_models_service_url):
        return None
    client = InferenceHTTPClient(
        api_url=core_models_service_url,
        api_key=ROBOFLOW_API_KEY,
    ).select_api_v0()
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    function = partial(
        client.infer_from_yolo_world, inference_input=image, class_names=["cat", "dog"]
    )
    for _ in range(MINIMUM_NUMBER_OF_SUCCESSFUL_RESPONSES):
        retry_at_max_n_times(
            function=function,
            n=MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS,
            function_description=f"warm up of CLIP model",
        )


def warm_up_service_with_roboflow_model(
    api_url: str,
    model_id: str,
    api_key: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=api_url,
        api_key=api_key,
    ).select_api_v0()
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    function = partial(client.infer, inference_input=image, model_id=model_id)
    for _ in range(MINIMUM_NUMBER_OF_SUCCESSFUL_RESPONSES):
        retry_at_max_n_times(
            function=function,
            n=MAXIMUM_CONSECUTIVE_INVOCATION_ERRORS,
            function_description=f"warm up of {api_url}",
        )


def retry_at_max_n_times(function: callable, n: int, function_description: str) -> None:
    attempts = 1
    while attempts <= n:
        try:
            function()
        except Exception as e:
            logging.warning(
                f"Retrying function call. Error: {e}. Attempts: {attempts}/{n}"
            )
        else:
            return None
        attempts += 1
    raise Exception(f"Could not achieve success of {function_description}")
