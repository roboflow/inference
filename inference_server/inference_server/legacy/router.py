import asyncio
import base64
import fnmatch
import logging
import string
import time
from typing import Any, List, Literal, Optional, Tuple, Union

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
)
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from inference_model_manager.registry_defaults import (
    FAST_PLATE_OCR_ACTION,
    IMAGE_EMBEDDINGS_ACTION,
)
from inference_models.errors import ModelInputError
from inference_sdk.http.utils.aliases import resolve_roboflow_model_alias
from inference_server import (
    configuration,
    pingback,
    platform_http,
    server_identity,
    telemetry,
)
from inference_server.auth import extract_bearer
from inference_server.dependencies import get_model_manager
from inference_server.hosted.common import service_secret_is_valid
from inference_server.legacy.action_recognition import (
    ACTION_RECOGNITION_TASK,
    classify_video,
    ensure_action_recognition_response_fits,
    ensure_action_recognition_route,
)
from inference_server.legacy.active_learning_registration import (
    register_inference,
    registration_possible,
)
from inference_server.legacy.bridge import (
    LegacyModelBridge,
    Route,
    _cache_auth_applies,
    is_pretrained_image_embedding_model,
    legacy_task_type,
    registry_id_for,
    request_alias_for,
    requested_model_id_for,
    resolved_model_for,
)
from inference_server.legacy.common import (
    _NUMPY_UNSUPPORTED_ERROR,
    as_image_list,
    image_load_error,
    keep_image_orientation,
    load_request_images,
    orjson_response,
    resolve_api_key,
    resolve_core_model_api_key,
)
from inference_server.legacy.cuda_health import check_cuda_health
from inference_server.legacy.entities import (
    ActionRecognitionInferenceRequest,
    ActionRecognitionInferenceResponse,
    AddModelRequest,
    AnomalyDetectionResponse,
    ClassificationInferenceRequest,
    ClassificationInferenceResponse,
    ClearModelRequest,
    ClipCompareRequest,
    ClipCompareResponse,
    ClipEmbeddingResponse,
    ClipImageEmbeddingRequest,
    ClipTextEmbeddingRequest,
    Confidence,
    DepthEstimationRequest,
    DepthEstimationResponse,
    DoctrOCRInferenceRequest,
    EasyOCRInferenceRequest,
    FastPlateOCRInferenceRequest,
    GroundingDINOInferenceRequest,
    ImageEmbeddingRequest,
    ImageEmbeddingResponse,
    InferenceRequestImage,
    InferenceRequestVideo,
    InstanceSegmentationInferenceRequest,
    InstanceSegmentationInferenceResponse,
    KeypointsDetectionInferenceRequest,
    KeypointsDetectionInferenceResponse,
    LMMInferenceRequest,
    LMMInferenceResponse,
    ModelDescriptionEntity,
    ModelsDescriptions,
    MultiLabelClassificationInferenceResponse,
    ObjectDetectionInferenceRequest,
    ObjectDetectionInferenceResponse,
    OCRInferenceResponse,
    OrientedObjectDetectionInferenceRequest,
    OrientedObjectDetectionInferenceResponse,
    OwlV2InferenceRequest,
    OwlV2TextInferenceRequest,
    PerceptionEncoderCompareRequest,
    PerceptionEncoderCompareResponse,
    PerceptionEncoderEmbeddingResponse,
    PerceptionEncoderImageEmbeddingRequest,
    PerceptionEncoderTextEmbeddingRequest,
    PPOCRInferenceRequest,
    Sam2EmbeddingRequest,
    Sam2EmbeddingResponse,
    Sam2SegmentationRequest,
    Sam2SegmentationResponse,
    Sam3_3D_Objects_InferenceRequest,
    Sam3EmbeddingResponse,
    Sam3SegmentationRequest,
    Sam3SegmentationResponse,
    SamEmbeddingRequest,
    SamEmbeddingResponse,
    SamSegmentationRequest,
    SamSegmentationResponse,
    SemanticSegmentationInferenceRequest,
    SemanticSegmentationInferenceResponse,
    ServerVersionInfo,
    StubResponse,
    TrOCRInferenceRequest,
    YOLOWorldInferenceRequest,
)
from inference_server.legacy.errors import (
    FINE_TUNED_SAM3_DEPLOYMENT_ERROR,
    SERVICE_MISCONFIGURATION_MESSAGE,
    InvalidImageTypeDeclared,
    LegacyHTTPError,
    MissingServiceSecretError,
    redact_text,
    server_error_status,
    with_legacy_errors,
)
from inference_server.legacy.telemetry_recording import record_telemetry
from inference_server.legacy.translation import (
    IMAGE_EMBEDDING_TASK_TYPES,
    PRETRAINED_IMAGE_EMBEDDING_TASK_TYPE,
    build_embedding_calls,
    build_few_shot_params,
    build_image_embedding_params,
    build_interactive_segmentation_params,
    build_open_vocabulary_params,
    build_task_params,
    build_vlm_params,
    encode_normalized_depth_to_png8,
    encode_normalized_depth_to_png16,
    ensure_mask_decode_arguments_valid,
    ensure_ocr_request_supported,
    ensure_request_supported,
    few_shot_class_names,
    is_metric_depth_model_class,
    repack_depth_estimation,
    repack_embedding_response,
    repack_image_embeddings,
    repack_interactive_segmentation_response,
    repack_moondream_detection,
    repack_object_detection_response,
    repack_prediction,
    repack_structured_ocr_response,
    repack_text_ocr_response,
    repack_vlm_response,
    requested_open_vocabulary_classes,
    require_feature_vector_output,
    resolve_request_action,
    text_image_embeddings_enabled,
    text_image_embeddings_for,
)
from inference_server.legacy.visualization import (
    encode_image_to_jpeg_bytes,
    render_visualization,
)
from inference_server.prometheus import measure_inference
from inference_server.routing import (
    IMAGE_EMBEDDINGS,
    capability_instance,
    registration_key,
    routed_instance,
    routed_model_id,
)
from inference_server.usage.request_hook import (
    attribute_request_usage,
    report_request_usage,
)
from inference_server.usage.rows import failure_status_reported_by

logger = logging.getLogger(__name__)

router = APIRouter(tags=["legacy"])
infer_router = APIRouter(tags=["legacy"])
embeddings_router = APIRouter(tags=["legacy"])
control_plane_router = APIRouter(tags=["legacy"])
registry_router = APIRouter(tags=["legacy"])
catch_all_router = APIRouter(tags=["legacy"])
clip_router = APIRouter(tags=["legacy"])
perception_encoder_router = APIRouter(tags=["legacy"])
doctr_router = APIRouter(tags=["legacy"])
easy_ocr_router = APIRouter(tags=["legacy"])
trocr_router = APIRouter(tags=["legacy"])
pp_ocr_router = APIRouter(tags=["legacy"])
fast_plate_ocr_router = APIRouter(tags=["legacy"])
yolo_world_router = APIRouter(tags=["legacy"])
grounding_dino_router = APIRouter(tags=["legacy"])
owlv2_router = APIRouter(tags=["legacy"])
gaze_router = APIRouter(tags=["legacy"])
lmm_router = APIRouter(tags=["legacy"])
depth_router = APIRouter(tags=["legacy"])
sam_router = APIRouter(tags=["legacy"])
sam2_router = APIRouter(tags=["legacy"])
sam3_router = APIRouter(tags=["legacy"])
sam3_3d_router = APIRouter(tags=["legacy"])
action_recognition_router = APIRouter(tags=["legacy"])

_CORE_MODEL_ROUTER_GROUPS = (
    (("CORE_MODEL_CLIP_ENABLED",), clip_router),
    (("CORE_MODEL_PE_ENABLED",), perception_encoder_router),
    (("CORE_MODEL_DOCTR_ENABLED",), doctr_router),
    (("CORE_MODEL_EASYOCR_ENABLED",), easy_ocr_router),
    (("CORE_MODEL_TROCR_ENABLED",), trocr_router),
    (("CORE_MODEL_PPOCR_ENABLED",), pp_ocr_router),
    (("CORE_MODELS_ENABLED",), fast_plate_ocr_router),
    (("CORE_MODEL_YOLO_WORLD_ENABLED",), yolo_world_router),
    (("CORE_MODEL_GROUNDINGDINO_ENABLED",), grounding_dino_router),
    (("CORE_MODEL_OWLV2_ENABLED",), owlv2_router),
    (("CORE_MODEL_GAZE_ENABLED",), gaze_router),
    (("DEPTH_ESTIMATION_ENABLED",), depth_router),
    (("CORE_MODEL_SAM_ENABLED",), sam_router),
    (("CORE_MODEL_SAM2_ENABLED",), sam2_router),
    (("CORE_MODEL_SAM3_ENABLED",), sam3_router),
    (("SAM3_3D_OBJECTS_ENABLED",), sam3_3d_router),
    (("ACTION_RECOGNITION_ENABLED",), action_recognition_router),
)

_VISUALIZATION_FORMATS = ("image", "image_and_json")
_CONTENT_TYPE_MISSING_MESSAGE = "Content-Type header not provided with request."
_CONTENT_TYPE_INVALID_MESSAGE = "Invalid Content-Type header provided with request."
_MULTIPART_PART_MISSING_MESSAGE = (
    "Expected image to be send in part named 'file' of multipart/form-data request"
)
_YOLO_WORLD_UNSUPPORTED_MESSAGE = (
    "YOLO-World is not supported by this inference server configuration."
)

_TASK_UNAVAILABLE_MESSAGE = (
    "{route} is not available on inference_server: no model class for this task is "
    "registered with the model manager"
)
SAM3_CONCEPT_REMOTE_FAILURE_MESSAGE = "SAM3 remote request failed."
SAM3_VISUAL_REMOTE_FAILURE_MESSAGE = "SAM3 visual_segment remote request failed."
SAM3_EMBEDDING_REMOTE_UNSUPPORTED_MESSAGE = (
    "SAM3 embedding is not supported in remote execution mode."
)
SAM3_BINARY_REMOTE_UNSUPPORTED_MESSAGE = (
    "Binary SAM3 masks are not supported in remote execution mode."
)
_DEPTH_SINGLE_IMAGE_MESSAGE = "Depth estimation accepts a single image."
_EMBEDDINGS_CACHE_MISS_MESSAGE = "no embeddings were found in the cache"
_LMM_NATIVE_BODY_TASK_TYPES = frozenset(
    [
        "object-detection",
        "instance-segmentation",
        "keypoint-detection",
        "classification",
        "multi-label-classification",
        "semantic-segmentation",
    ]
)
_ROBOFLOW_INSTANT_MODEL_CLASS = "RoboflowInstantHF"
_IMAGE_EMBEDDINGS_UNSUPPORTED_MESSAGE = (
    "Image embeddings require a ResNet, ConvNeXt, ViT or DINOv3 "
    "classifier, or a pretrained embedding model (CLIP, "
    "DINOv2, DINOv3, SigLIP2)."
)
# Model IDs that legacy's body_routed_request_path accepts in a request path.
_BODY_ROUTED_MODEL_ID_MAX_LENGTH = 200
_BODY_ROUTED_MODEL_ID_MAX_SEGMENTS = 4
_BODY_ROUTED_MODEL_ID_CHARACTERS = frozenset(
    string.ascii_letters + string.digits + "._-"
)
# Paths that legacy's body_routed_request_path leaves on the route's own path:
# async-serverless's producer keeps them on the endpoint's queue.
_BODY_ROUTED_EXCLUDED_PATH_PATTERNS = ("*/workflows/*",)
SAM3_INTERACTIVE_MODEL_ID = "sam3/sam3_interactive"
_GAZE_DEPRECATION_BODY = {
    "message": (
        "Feature '/gaze/gaze_detection' has been removed from inference. Reason: "
        "MediaPipe dependency removed from inference; endpoint is a 410 stub.. "
        "Removed in end of Q2 2026. No drop-in replacement is provided; contact "
        "Roboflow if you require this capability."
    ),
    "error_type": "FeatureDeprecatedError",
    "feature": "/gaze/gaze_detection",
    "removal_release": "end of Q2 2026",
    "replacement": None,
    "reason": "MediaPipe dependency removed from inference; endpoint is a 410 stub.",
}
_OCR_ROUTE_OPTIONS: dict[str, dict[str, Any]] = {
    "easy_ocr": {
        "structured": True,
        "generate_bounding_boxes": True,
        "class_from_text": True,
        "params": {"confidence": 0.0},
    },
    "trocr": {"structured": False},
    "pp_ocr": {
        "structured": True,
        "generate_bounding_boxes": True,
        "class_from_text": True,
    },
}
_OCR_FAMILY_ROUTERS = {
    "easy_ocr": easy_ocr_router,
    "trocr": trocr_router,
    "pp_ocr": pp_ocr_router,
}


def get_bridge(request: Request) -> LegacyModelBridge:
    return request.app.state.legacy_bridge


def _router_group_enabled(group_router: APIRouter) -> bool:
    enabled = any(
        any(getattr(configuration, name) for name in flag_names)
        for flag_names, candidate in _CORE_MODEL_ROUTER_GROUPS
        if candidate is group_router
    )

    return enabled


def include_legacy_routers(app: FastAPI) -> None:
    hosted = configuration.LAMBDA or configuration.GCP_SERVERLESS
    app.include_router(router)
    if not hosted:
        app.include_router(infer_router)
    # Unlike infer_router, this one can be enabled on GCP_SERVERLESS deployments.
    if not configuration.LAMBDA and (
        not configuration.GCP_SERVERLESS
        or configuration.SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED
    ):
        app.include_router(embeddings_router)
    if not configuration.LAMBDA and (
        configuration.LMM_ENABLED or configuration.MOONDREAM2_ENABLED
    ):
        app.include_router(lmm_router)
    if configuration.CORE_MODELS_ENABLED:
        for _, group_router in _CORE_MODEL_ROUTER_GROUPS:
            if _router_group_enabled(group_router):
                app.include_router(group_router)
    if configuration.LEGACY_CONTROL_PLANE_ROUTES_ENABLED:
        if not hosted:
            app.include_router(control_plane_router)
        if not configuration.LAMBDA and configuration.GET_MODEL_REGISTRY_ENABLED:
            app.include_router(registry_router)


def include_legacy_catch_all(app: FastAPI) -> None:
    if configuration.LEGACY_CATCH_ALL_ROUTE_ENABLED:
        app.include_router(catch_all_router)


@router.get(
    "/info",
    response_model=ServerVersionInfo,
    summary="Info",
    description="Get the server name and version number",
)
async def info() -> ServerVersionInfo:
    server_id = await asyncio.to_thread(server_identity.get_inference_server_id)

    return ServerVersionInfo(
        name="Roboflow Inference Server",
        version=configuration.SERVER_VERSION,
        uuid=server_id,
    )


@router.get("/healthz", status_code=200)
async def healthz() -> Response:
    is_healthy, error = await asyncio.to_thread(check_cuda_health)
    if is_healthy:
        return JSONResponse(content={"status": "healthy"})
    logger.error("CUDA health check failed: %s", error)
    return JSONResponse(
        content={"status": "unhealthy", "reason": "cuda_error"}, status_code=503
    )


@router.get("/readiness", status_code=200)
async def readiness(
    request: Request, model_manager: Any = Depends(get_model_manager)
) -> Response:
    try:
        await model_manager.stats()
    except Exception:
        return JSONResponse(content={"status": "not ready"}, status_code=503)
    if not request.app.state.preload_finished:
        return JSONResponse(content={"status": "not ready"}, status_code=503)
    return JSONResponse(content={"status": "ready"})


async def _models_descriptions(bridge: LegacyModelBridge) -> ModelsDescriptions:
    routes = await bridge.describe()
    descriptions = []
    for route in routes:
        if not route.requested_at:
            descriptions.append(
                _model_description(
                    route,
                    model_id=registration_key(
                        routed_model_id(route.registry_id),
                        routed_instance(route.registry_id),
                    ),
                    request_aliases=[],
                    request_paths=[],
                )
            )
            continue
        for model_id in sorted(route.requested_at):
            descriptions.append(
                _model_description(
                    route,
                    model_id=model_id,
                    request_aliases=sorted(
                        route.request_aliases_by_id.get(model_id, ())
                    ),
                    request_paths=sorted(route.request_paths_by_id.get(model_id, {})),
                )
            )

    models_descriptions = await asyncio.to_thread(
        ModelsDescriptions.from_models_descriptions,
        descriptions,
        model_vram_bytes=[route.vram_bytes for route in routes],
    )

    return models_descriptions


def _model_description(
    route: Route,
    *,
    model_id: str,
    request_aliases: list[str],
    request_paths: list[str],
) -> ModelDescriptionEntity:
    return ModelDescriptionEntity(
        model_id=model_id,
        task_type=legacy_task_type(route, model_id),
        input_height=route.input_height,
        input_width=route.input_width,
        vram_bytes=route.vram_bytes,
        request_aliases=request_aliases,
        request_paths=request_paths,
    )


@registry_router.get(
    "/model/registry",
    response_model=ModelsDescriptions,
    summary="Get model keys",
    description="Get the ID of each loaded model",
)
@with_legacy_errors
async def registry(bridge: LegacyModelBridge = Depends(get_bridge)):
    return await _models_descriptions(bridge)


@control_plane_router.post(
    "/model/add",
    response_model=ModelsDescriptions,
    summary="Load a model",
    description="Load the model with the given model ID",
)
@with_legacy_errors
async def model_add(
    request: Request,
    add_model_request: AddModelRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
):
    api_key = resolve_api_key(
        request, request.query_params.get("api_key") or None, add_model_request.api_key
    )
    row_key = resolve_roboflow_model_alias(add_model_request.model_id)
    route = await bridge.load(
        add_model_request.model_id,
        api_key,
        row_key=row_key,
        path=request.scope["path"],
        report_canonical_model_id=True,
    )
    bridge.record_request(route, row_key, request.scope["path"])
    return await _models_descriptions(bridge)


@control_plane_router.post(
    "/model/remove",
    response_model=ModelsDescriptions,
    summary="Remove a model",
    description="Remove the model with the given model ID",
)
@with_legacy_errors
async def model_remove(
    clear_model_request: ClearModelRequest,
    bridge: LegacyModelBridge = Depends(get_bridge),
):
    await bridge.remove(clear_model_request.model_id)
    return await _models_descriptions(bridge)


@control_plane_router.post(
    "/model/clear",
    response_model=ModelsDescriptions,
    summary="Remove all models",
    description="Remove all loaded models",
)
@with_legacy_errors
async def model_clear(bridge: LegacyModelBridge = Depends(get_bridge)):
    await bridge.unload_all()
    return await _models_descriptions(bridge)


@control_plane_router.get("/clear_cache", response_model=str)
@with_legacy_errors
async def clear_cache(bridge: LegacyModelBridge = Depends(get_bridge)):
    await bridge.unload_all()
    return "Cache Cleared"


@control_plane_router.get("/start/{dataset_id}/{version_id}")
@with_legacy_errors
async def model_add_legacy(
    request: Request,
    dataset_id: str = Path(
        description="ID of a Roboflow dataset corresponding to the model to use for inference"
    ),
    version_id: str = Path(
        description="ID of a Roboflow dataset version corresponding to the model to use for inference"
    ),
    api_key: Optional[str] = Query(
        None,
        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
    ),
    countinference: Optional[bool] = Query(True, include_in_schema=False),
    service_secret: Optional[str] = Query(None, include_in_schema=False),
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    model_id = f"{dataset_id}/{version_id}"
    resolved_key = resolve_api_key(request, api_key, None)
    route = await bridge.load(
        model_id,
        resolved_key,
        row_key=model_id,
        path=request.scope["path"],
        refuse_gaze=False,
    )
    bridge.record_request(route, model_id, request.scope["path"])
    return JSONResponse(
        {"status": 200, "message": "inference session started from local memory."}
    )


async def _run_cv_inference(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    *,
    expected_task_types: Tuple[str, ...],
    active_learning_eligible: bool = False,
) -> Response:
    api_key = resolve_api_key(
        request, request.query_params.get("api_key") or None, inference_request.api_key
    )
    attribute_request_usage(request, api_key)
    inference_request.api_key = api_key
    alias = request_alias_for(inference_request.model_id)
    route = await bridge.resolve(
        inference_request.model_id,
        api_key,
        row_key=inference_request.model_id,
        path=request.scope["path"],
        alias=alias,
    )
    bridge.record_request(
        route,
        inference_request.model_id,
        request.scope["path"],
        alias=alias,
    )
    if route.is_stub:
        stub_response = _stub_response(inference_request, route)
        await _register_stub_inference(
            inference_request,
            bridge,
            route,
            stub_response,
            active_learning_eligible=active_learning_eligible,
        )

        return orjson_response(stub_response)

    if route.task_type not in expected_task_types:
        raise LegacyHTTPError(
            400,
            f"Model {inference_request.model_id!r} is a {route.task_type} model.",
        )
    return await _infer_and_repack(
        inference_request,
        bridge,
        route,
        api_key,
        active_learning_eligible=active_learning_eligible,
    )


def _model_monitoring_enabled(inference_request) -> bool:
    return not getattr(inference_request, "disable_model_monitoring", False)


def _stub_response(inference_request, route: Route) -> StubResponse:
    started = time.perf_counter()
    visualization = None
    if getattr(inference_request, "visualize_predictions", False):
        visualization = encode_image_to_jpeg_bytes(
            np.zeros((128, 128, 3), dtype=np.uint8)
        )
    response = StubResponse(
        is_stub=True,
        model_id=resolve_roboflow_model_alias(route.model_id),
        task_type=route.task_type,
        visualization=visualization,
    )
    response.time = time.perf_counter() - started

    return response


async def _register_stub_inference(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    stub_response: StubResponse,
    *,
    active_learning_eligible: bool,
) -> None:
    if not active_learning_eligible or not registration_possible(inference_request):
        return None

    try:
        images, _ = as_image_list(inference_request.image)
        payloads = await load_request_images(
            images,
            ndarray_ok=bridge.accepts_ndarray,
            keep_orientation=bool(
                getattr(inference_request, "disable_preproc_auto_orient", False)
            ),
        )
    except Exception:
        return None

    await register_inference(
        inference_request,
        task_type=route.task_type,
        payloads=payloads,
        responses=[stub_response] * len(payloads),
        eligible=active_learning_eligible,
    )


def _ensure_mask_decode_arguments(
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    inference_request,
    payloads: list,
) -> None:
    try:
        ensure_mask_decode_arguments_valid(inference_request)
    except LegacyHTTPError:
        with bridge.usage_call(route, api_key, images=payloads):
            raise


async def _infer_and_repack(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    image_format: Optional[str] = None,
    active_learning_eligible: bool = False,
    default_params: Optional[dict] = None,
) -> Response:
    ensure_request_supported(inference_request.model_id, inference_request, route)
    visualize = image_format in _VISUALIZATION_FORMATS or bool(
        getattr(inference_request, "visualize_predictions", False)
    )
    images, is_batch = as_image_list(inference_request.image)
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(
            images,
            ndarray_ok=bridge.accepts_ndarray,
            keep_orientation=bool(
                getattr(inference_request, "disable_preproc_auto_orient", False)
            ),
        )
    _ensure_mask_decode_arguments(bridge, route, api_key, inference_request, payloads)
    params = {
        **(default_params or {}),
        **build_task_params(route.task_type, route.action, inference_request, route),
    }
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        route.action,
        payloads,
        params,
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    elapsed = time.perf_counter() - started

    def _repack_all():
        repacked = []
        for prediction, payload in zip(predictions, payloads):
            response = repack_prediction(
                route.task_type,
                route.action,
                prediction,
                (payload.width, payload.height),
                route,
                inference_request,
            )
            response.time = elapsed
            response.inference_id = inference_request.id
            response.resolved_model = resolved_model_for(route)
            if visualize:
                response.visualization = render_visualization(
                    route, inference_request, response, payload
                )
            repacked.append(response)

        return repacked

    responses = await asyncio.to_thread(_repack_all)
    pingback.record_inference(route.registry_id, inference_request, responses)
    if image_format == "image":
        http_response = Response(
            content=responses[0].visualization if responses else None,
            media_type="image/jpeg",
        )
    else:
        http_response = orjson_response(responses if is_batch else responses[0])
    await register_inference(
        inference_request,
        task_type=route.task_type,
        payloads=payloads,
        responses=responses,
        eligible=active_learning_eligible,
    )
    return http_response


@infer_router.post(
    "/infer/object_detection",
    response_model=Union[
        ObjectDetectionInferenceResponse,
        List[ObjectDetectionInferenceResponse],
        StubResponse,
    ],
    summary="Object detection infer",
    description="Run inference with the specified object detection model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_object_detection(
    request: Request,
    inference_request: ObjectDetectionInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("object-detection",),
        active_learning_eligible=True,
    )


@infer_router.post(
    "/infer/instance_segmentation",
    response_model=Union[
        InstanceSegmentationInferenceResponse,
        List[InstanceSegmentationInferenceResponse],
        StubResponse,
    ],
    summary="Instance segmentation infer",
    description="Run inference with the specified instance segmentation model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_instance_segmentation(
    request: Request,
    inference_request: InstanceSegmentationInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("instance-segmentation",),
        active_learning_eligible=True,
    )


@infer_router.post(
    "/infer/semantic_segmentation",
    response_model=Union[
        SemanticSegmentationInferenceResponse,
        List[SemanticSegmentationInferenceResponse],
        StubResponse,
    ],
    summary="Semantic segmentation infer",
    description="Run inference with the specified semantic segmentation model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_semantic_segmentation(
    request: Request,
    inference_request: SemanticSegmentationInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    inference_request.response_mask_format = "base64_png"
    return await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("semantic-segmentation",),
        active_learning_eligible=True,
    )


@infer_router.post(
    "/infer/classification",
    response_model=Union[
        ClassificationInferenceResponse,
        List[ClassificationInferenceResponse],
        MultiLabelClassificationInferenceResponse,
        List[MultiLabelClassificationInferenceResponse],
        AnomalyDetectionResponse,
        List[AnomalyDetectionResponse],
        StubResponse,
    ],
    summary="Classification infer",
    description="Run inference with the specified classification model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_classification(
    request: Request,
    inference_request: ClassificationInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("classification", "multi-label-classification"),
        active_learning_eligible=True,
    )


@embeddings_router.post(
    "/infer/embeddings",
    response_model=ImageEmbeddingResponse,
    summary="Image embeddings",
    description="Extract raw features or logits from a ResNet, ConvNeXt, ViT or "
    "DINOv3 classification model, or raw features from a pretrained embedding "
    "model (CLIP, DINOv2, DINOv3, SigLIP2)",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_embeddings(
    request: Request,
    inference_request: ImageEmbeddingRequest,
    api_key: Optional[str] = Query(default=None, description="Roboflow API key"),
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    if (
        configuration.GCP_SERVERLESS
        and configuration.SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE > 0
        and isinstance(inference_request.image, list)
        and len(inference_request.image)
        > configuration.SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE
    ):
        raise LegacyHTTPError(
            413,
            "The maximum number of images that can be embedded at once is "
            f"{configuration.SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE}",
        )

    api_key = resolve_api_key(request, api_key, inference_request.api_key)
    inference_request.api_key = api_key

    instance = capability_instance([IMAGE_EMBEDDINGS], inference_request.output_type)
    action = IMAGE_EMBEDDINGS_ACTION
    text_image = text_image_embeddings_for(inference_request.model_id)
    if text_image is not None and text_image.action is not None:
        # AutoModel refuses CLIP the image-embeddings capability.
        instance = ""
        action = text_image.action

    task_type = await bridge.stat_task_type(
        inference_request.model_id, api_key, instance
    )
    if task_type is not None and task_type not in IMAGE_EMBEDDING_TASK_TYPES:
        raise LegacyHTTPError(501, _IMAGE_EMBEDDINGS_UNSUPPORTED_MESSAGE)

    if text_image is not None:
        if not text_image_embeddings_enabled(text_image):
            raise LegacyHTTPError(500, SERVICE_MISCONFIGURATION_MESSAGE)

        if text_image.action is None:
            raise LegacyHTTPError(501, _IMAGE_EMBEDDINGS_UNSUPPORTED_MESSAGE)

    # Offline the registry reports no task type; legacy still knows these full ids.
    pretrained = task_type == PRETRAINED_IMAGE_EMBEDDING_TASK_TYPE or (
        is_pretrained_image_embedding_model(inference_request.model_id)
    )
    if text_image is not None or pretrained:
        require_feature_vector_output(inference_request.output_type)

    alias = request_alias_for(inference_request.model_id)
    row_key = registration_key(inference_request.model_id, instance)
    request_path = _embeddings_request_path(
        request, model_id=inference_request.model_id
    )
    route = await bridge.resolve(
        inference_request.model_id,
        api_key,
        row_key=row_key,
        path=request_path,
        alias=alias,
        instance=instance,
    )
    bridge.record_request(route, row_key, request_path, alias=alias)
    if route.is_stub or (text_image is not None and action not in route.actions):
        raise LegacyHTTPError(501, _IMAGE_EMBEDDINGS_UNSUPPORTED_MESSAGE)

    # The model row of a call that fails with a server error reports its status,
    # so the platform does not bill it.
    with failure_status_reported_by(server_error_status):
        response = await _embed_images(
            inference_request, bridge, route, api_key, action=action
        )

    return orjson_response(response)


def _embeddings_request_path(request: Request, *, model_id: str) -> str:
    """Path recorded for an embeddings request, as legacy records it.

    On GCP Serverless it is ``/infer/embeddings/<model_id>``, the queue
    async-serverless puts each model's requests on. Elsewhere, for a model ID
    that is not one to four segments of letters, digits, ``.``, ``_`` and ``-``,
    and for a path the producer keeps on the route's queue (``*/workflows/*``),
    it is the route's own path.
    """
    path = request.scope["path"]
    if not configuration.GCP_SERVERLESS:
        return path

    if len(model_id) > _BODY_ROUTED_MODEL_ID_MAX_LENGTH:
        return path

    segments = model_id.split("/")
    if len(segments) > _BODY_ROUTED_MODEL_ID_MAX_SEGMENTS:
        return path

    for segment in segments:
        if segment in {"", ".", ".."}:
            return path

        if not _BODY_ROUTED_MODEL_ID_CHARACTERS.issuperset(segment):
            return path

    model_path = f"{path}/{model_id}"
    for pattern in _BODY_ROUTED_EXCLUDED_PATH_PATTERNS:
        if fnmatch.fnmatchcase(model_path, pattern):
            return path

    return model_path


async def _embed_images(
    inference_request: ImageEmbeddingRequest,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    *,
    action: str,
) -> ImageEmbeddingResponse:
    images, _ = as_image_list(inference_request.image)
    started = time.perf_counter()
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(images, ndarray_ok=bridge.accepts_ndarray)
    if inference_request.disable_preproc_auto_orient:
        payloads = [
            await asyncio.to_thread(
                keep_image_orientation, payload, ndarray_ok=bridge.accepts_ndarray
            )
            for payload in payloads
        ]
    params = build_image_embedding_params(inference_request)
    results = await bridge.infer(
        route,
        api_key,
        action,
        payloads,
        params,
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    response = repack_image_embeddings(
        results,
        resolve_roboflow_model_alias(inference_request.model_id),
        inference_request,
    )
    response.time = time.perf_counter() - started
    pingback.record_inference(route.registry_id, inference_request, response)

    return response


@infer_router.post(
    "/infer/oriented_object_detection",
    response_model=Union[
        OrientedObjectDetectionInferenceResponse,
        List[OrientedObjectDetectionInferenceResponse],
    ],
    summary="Native oriented object detection",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_oriented_objects(
    request: Request,
    inference_request: OrientedObjectDetectionInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    response = await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("oriented-object-detection",),
    )

    return response


@infer_router.post(
    "/infer/keypoints_detection",
    response_model=Union[
        KeypointsDetectionInferenceResponse,
        List[KeypointsDetectionInferenceResponse],
        StubResponse,
    ],
    summary="Keypoints detection infer",
    description="Run inference with the specified keypoints detection model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_keypoints(
    request: Request,
    inference_request: KeypointsDetectionInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_cv_inference(
        request,
        inference_request,
        bridge,
        expected_task_types=("keypoint-detection",),
    )


@action_recognition_router.post(
    "/infer/action_recognition",
    response_model=Union[ActionRecognitionInferenceResponse, StubResponse],
    summary="Action Recognition",
    description=(
        "Classify the actions in a video clip. The model states how the clip is "
        "cut and how its frames are sampled, so a caller sends the clip and "
        "nothing else. Frame indices in the response count from the first frame "
        "of the clip, and windows_classified reports how many calls the clip was "
        "cut into. A fine-tuned model reports its own classes. A zero-shot model "
        "names the events it finds in its own words. Frames are chosen by the "
        "clip's nominal frame rate, so a variable-frame-rate source is sampled at "
        "different instants than the model trained on. Send the clip as a URL. "
        "Base64 grows it by a third and holds the whole request in memory, so it "
        "suits short clips only."
    ),
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_action_recognition(
    request: Request,
    inference_request: ActionRecognitionInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    api_key = resolve_api_key(
        request, request.query_params.get("api_key"), inference_request.api_key
    )
    inference_request.api_key = api_key
    alias = request_alias_for(inference_request.model_id)
    route = await bridge.resolve(
        inference_request.model_id,
        api_key,
        row_key=inference_request.model_id,
        path=request.scope["path"],
        alias=alias,
    )
    bridge.record_request(
        route,
        inference_request.model_id,
        request.scope["path"],
        alias=alias,
    )
    if route.is_stub:
        return orjson_response(_stub_response(inference_request, route))

    ensure_action_recognition_route(inference_request.model_id, route)
    http_response = await _classify_and_repack(
        request, inference_request, bridge, route
    )

    return http_response


async def _classify_and_repack(
    request: Request,
    inference_request: ActionRecognitionInferenceRequest,
    bridge: LegacyModelBridge,
    route: Route,
) -> Response:
    started = time.perf_counter()
    response = await classify_video(
        route,
        inference_request.api_key,
        bridge,
        video_type=inference_request.video.type,
        video_value=inference_request.video.value,
        class_filter=inference_request.class_filter or None,
        confidence=inference_request.confidence,
        include_candidates=inference_request.include_candidates,
        model_monitoring=_model_monitoring_enabled(inference_request),
        is_disconnected=request.is_disconnected,
    )
    response.time = time.perf_counter() - started
    response.inference_id = inference_request.id
    response.resolved_model = resolved_model_for(route)
    pingback.record_inference(route.registry_id, inference_request, response)
    http_response = await asyncio.to_thread(orjson_response, response)
    ensure_action_recognition_response_fits(len(http_response.body))

    return http_response


def _parse_legacy_class_filter(class_filter: Optional[str]) -> Optional[List[str]]:
    if not class_filter:
        return None
    classes = [entry.strip() for entry in class_filter.split(",") if entry.strip()]
    return classes or None


@sam3_3d_router.post("/sam3_3d/infer")
@with_legacy_errors
@report_request_usage
async def infer_sam3_3d(
    request: Request,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
) -> Response:
    try:
        sam3_3d_request = Sam3_3D_Objects_InferenceRequest.model_validate(
            await request.json()
        )
    except ValueError:
        sam3_3d_request = None
    if sam3_3d_request is not None:
        api_key = resolve_api_key(
            request, request.query_params.get("api_key"), sam3_3d_request.api_key
        )
        await get_bridge(request).record_model_access(sam3_3d_request.model_id, api_key)
    raise LegacyHTTPError(501, _TASK_UNAVAILABLE_MESSAGE.format(route="/sam3_3d/infer"))


@owlv2_router.post(
    "/owlv2/infer",
    response_model=Union[
        ObjectDetectionInferenceResponse, List[ObjectDetectionInferenceResponse]
    ],
    summary="OWLv2 object detection",
    description="Detect with text queries and a pretrained or uploaded OWLv2 model, or with visual examples and a core OWLv2 model.",
)
@with_legacy_errors
@report_request_usage
async def infer_owlv2(
    request: Request,
    inference_request: Union[OwlV2InferenceRequest, OwlV2TextInferenceRequest],
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    if isinstance(inference_request, OwlV2TextInferenceRequest):
        return await _run_open_vocabulary_detection(
            request, inference_request, bridge, "owlv2"
        )
    return await _run_few_shot_detection(request, inference_request, bridge, "owlv2")


async def _require_multipart_file_part(request: Request) -> None:
    content_type = request.headers.get("Content-Type")
    if content_type is not None and "multipart/form-data" in content_type:
        form = await request.form()
        if "file" not in form:
            raise image_load_error(_MULTIPART_PART_MISSING_MESSAGE)


async def _catch_all_image(
    request: Request, image: Optional[str], image_type: Optional[str]
) -> InferenceRequestImage:
    content_type = request.headers.get("Content-Type")
    part = None
    if content_type is not None and "multipart/form-data" in content_type:
        part = (await request.form())["file"]
    if image is not None:
        return InferenceRequestImage(type="url", value=image)
    if content_type is None:
        raise LegacyHTTPError(400, _CONTENT_TYPE_MISSING_MESSAGE)
    if isinstance(part, UploadFile):
        data = await part.read()
        return InferenceRequestImage(
            type="base64", value=base64.b64encode(data).decode("ascii")
        )
    if part is not None:
        raise LegacyHTTPError(400, _CONTENT_TYPE_INVALID_MESSAGE)

    body = await request.body()
    return InferenceRequestImage(type=image_type, value=body)


@catch_all_router.get(
    "/{dataset_id}/{version_id}", dependencies=[Depends(_require_multipart_file_part)]
)
@catch_all_router.post(
    "/{dataset_id}/{version_id}", dependencies=[Depends(_require_multipart_file_part)]
)
@with_legacy_errors
@report_request_usage
async def legacy_infer_from_request(
    request: Request,
    dataset_id: str = Path(
        description="ID of a Roboflow dataset corresponding to the model to use for inference OR workspace ID"
    ),
    version_id: str = Path(
        description="ID of a Roboflow dataset version corresponding to the model to use for inference OR model ID"
    ),
    api_key: Optional[str] = Query(
        None,
        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
    ),
    confidence: Confidence = Query(
        configuration.DEFAULT_CONFIDENCE,
        description=(
            "The confidence threshold used to filter out predictions. "
            'Pass a float in [0, 1], or "best" to use F1-optimal thresholds from '
            'model evaluation, or "default" to use the model\'s built-in default.'
        ),
    ),
    keypoint_confidence: Optional[float] = Query(
        None,
        description="The confidence threshold used to filter out keypoints that are not visible based on model confidence",
    ),
    format: str = Query(
        "json",
        description="One of 'json' or 'image'. If 'json' prediction data is return as a JSON string. If 'image' prediction data is visualized and overlayed on the original input image.",
    ),
    image: Optional[str] = Query(
        None,
        description="The publically accessible URL of an image to use for inference.",
    ),
    image_type: Optional[str] = Query(
        "base64",
        description="One of base64 or numpy. Note, numpy input is not supported for Roboflow Hosted Inference.",
    ),
    class_filter: Optional[str] = Query(
        None,
        description=(
            "Action recognition only: comma separated classes. The subset of a "
            "fine-tuned model's classes to report."
        ),
    ),
    include_candidates: bool = Query(
        False,
        description="Action recognition only: return raw scored candidates",
    ),
    labels: Optional[bool] = Query(
        False,
        description="If true, labels will be include in any inference visualization.",
    ),
    mask_decode_mode: Optional[str] = Query(
        "accurate",
        description="One of 'accurate' or 'fast'. If 'accurate' the mask will be decoded using the original image size.",
    ),
    allow_reduced_mask_resolution: bool = Query(
        False,
        description="Opt into mask_decode_mode and tradeoff_factor. Otherwise masks "
        "stay at image resolution.",
    ),
    tradeoff_factor: Optional[float] = Query(
        0.0, description="The amount to tradeoff between 0='fast' and 1='accurate'"
    ),
    max_detections: int = Query(
        300, description="The maximum number of detections to return."
    ),
    overlap: float = Query(
        0.3,
        description="The IoU threhsold that must be met for a box pair to be considered duplicate during NMS",
    ),
    stroke: int = Query(
        1, description="The stroke width used when visualizing predictions"
    ),
    countinference: Optional[bool] = Query(
        True,
        description="If false, does not track inference against usage.",
        include_in_schema=False,
    ),
    service_secret: Optional[str] = Query(
        None,
        description="Shared secret used to authenticate requests to the inference server from internal services",
        include_in_schema=False,
    ),
    disable_preproc_auto_orient: Optional[bool] = Query(
        False, description="If true, disables automatic image orientation"
    ),
    disable_preproc_contrast: Optional[bool] = Query(
        False, description="If true, disables automatic contrast adjustment"
    ),
    disable_preproc_grayscale: Optional[bool] = Query(
        False, description="If true, disables automatic grayscale conversion"
    ),
    disable_preproc_static_crop: Optional[bool] = Query(
        False, description="If true, disables automatic static crop"
    ),
    disable_active_learning: Optional[bool] = Query(
        False,
        description="If true, the predictions will be prevented from registration by Active Learning",
    ),
    active_learning_target_dataset: Optional[str] = Query(
        None,
        description="Parameter to be used when Active Learning data registration should happen against different dataset than the one pointed by model_id",
    ),
    include_anomaly_map: Optional[bool] = Query(
        False,
        description="Anomaly detection only: include the raw anomaly heatmap in original image coordinates",
    ),
    source: Optional[str] = Query(
        "external", description="The source of the inference request"
    ),
    source_info: Optional[str] = Query(
        "external",
        description="The detailed source information of the inference request",
    ),
    disable_model_monitoring: Optional[bool] = Query(
        False,
        description="If true, disables model monitoring for this request",
        include_in_schema=False,
    ),
    response_mask_format: Optional[Literal["polygon", "rle"]] = Query(
        "polygon",
        description="The format of the prediction mask - polygon (default) or rle",
    ),
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    model_id = f"{dataset_id}/{version_id}"
    resolved_key = resolve_api_key(request, api_key, None)
    request_image = await _catch_all_image(request, image, image_type)
    if not countinference and not service_secret_is_valid(service_secret):
        raise MissingServiceSecretError()
    ocr_family = registry_id_for(model_id).partition("/")[0]
    if ocr_family in _OCR_FAMILY_ROUTERS and not _router_group_enabled(
        _OCR_FAMILY_ROUTERS[ocr_family]
    ):
        raise LegacyHTTPError(500, SERVICE_MISCONFIGURATION_MESSAGE)

    route = await bridge.resolve(
        model_id, resolved_key, row_key=model_id, path=request.scope["path"]
    )
    bridge.record_request(route, model_id, request.scope["path"])
    if isinstance(confidence, (int, float)) and confidence >= 1:
        confidence /= 100

    if route.task_type == ACTION_RECOGNITION_TASK and not route.is_stub:
        try:
            inference_request = ActionRecognitionInferenceRequest(
                api_key=resolved_key,
                model_id=model_id,
                video=InferenceRequestVideo(
                    type=request_image.type, value=request_image.value
                ),
                class_filter=_parse_legacy_class_filter(class_filter),
                confidence=confidence if "confidence" in request.query_params else None,
                include_candidates=include_candidates,
            )
        except ValidationError as error:
            raise LegacyHTTPError(400, str(error)) from error

        http_response = await _classify_and_repack(
            request, inference_request, bridge, route
        )

        return http_response

    if (
        isinstance(confidence, (int, float))
        and confidence < configuration.CONFIDENCE_LOWER_BOUND_OOM_PREVENTION
    ):
        confidence = configuration.CONFIDENCE_LOWER_BOUND_OOM_PREVENTION
    if overlap >= 1:
        overlap /= 100
    request_type = ObjectDetectionInferenceRequest
    extra_args: dict = {}
    if route.task_type == "instance-segmentation":
        request_type = InstanceSegmentationInferenceRequest
        extra_args = {
            "mask_decode_mode": mask_decode_mode,
            "tradeoff_factor": tradeoff_factor,
            "allow_reduced_mask_resolution": allow_reduced_mask_resolution,
        }
        if response_mask_format:
            extra_args["response_mask_format"] = response_mask_format
    elif route.task_type == "classification":
        request_type = ClassificationInferenceRequest
        extra_args = {"include_anomaly_map": include_anomaly_map}
    elif route.task_type == "keypoint-detection":
        request_type = KeypointsDetectionInferenceRequest
        extra_args = {"keypoint_confidence": keypoint_confidence}
    elif route.task_type == "semantic-segmentation":
        request_type = SemanticSegmentationInferenceRequest
    # Leave an omitted confidence unset so anomaly detection models can tell it
    # apart from an explicit one and use the model-eval value.
    if route.task_type != "classification" or "confidence" in request.query_params:
        extra_args["confidence"] = confidence
    try:
        inference_request = request_type(
            api_key=resolved_key,
            model_id=model_id,
            image=request_image,
            iou_threshold=overlap,
            max_detections=max_detections,
            visualization_labels=labels,
            visualization_stroke_width=stroke,
            visualize_predictions=format in _VISUALIZATION_FORMATS,
            disable_preproc_auto_orient=disable_preproc_auto_orient,
            disable_preproc_contrast=disable_preproc_contrast,
            disable_preproc_grayscale=disable_preproc_grayscale,
            disable_preproc_static_crop=disable_preproc_static_crop,
            disable_active_learning=disable_active_learning,
            active_learning_target_dataset=active_learning_target_dataset,
            source=source,
            source_info=source_info,
            usage_billable=countinference,
            disable_model_monitoring=disable_model_monitoring,
            **extra_args,
        )
    except ValidationError as error:
        raise LegacyHTTPError(400, str(error)) from error
    if route.is_stub:
        stub_response = _stub_response(inference_request, route)
        await _register_stub_inference(
            inference_request,
            bridge,
            route,
            stub_response,
            active_learning_eligible=route.task_type != "oriented-object-detection",
        )
        if format == "image":
            return Response(
                content=stub_response.visualization, media_type="image/jpeg"
            )
        return orjson_response(stub_response)

    ocr_options = _OCR_ROUTE_OPTIONS.get(ocr_family)
    if ocr_options is not None and format != "image":
        http_response = await _infer_ocr(
            inference_request,
            bridge,
            route,
            resolved_key,
            ocr_family,
            keep_parent_id=False,
            active_learning_eligible=True,
            **ocr_options,
        )

        return http_response

    if route.task_type == "vlm":
        http_response = await _infer_vlm_without_prompt(
            inference_request, bridge, route, resolved_key
        )

        return http_response

    return await _infer_and_repack(
        inference_request,
        bridge,
        route,
        resolved_key,
        image_format=format if format in _VISUALIZATION_FORMATS else None,
        active_learning_eligible=route.task_type != "oriented-object-detection",
    )


async def _infer_vlm_without_prompt(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
) -> Response:
    if inference_request.visualize_predictions:
        raise LegacyHTTPError(
            501, f"Visualization is not supported for task type '{route.task_type}'."
        )

    payloads, responses, is_batch = await _infer_vlm(
        inference_request, bridge, route, api_key, default_prompt=""
    )
    http_response = orjson_response(responses if is_batch else responses[0])
    await register_inference(
        inference_request,
        task_type=legacy_task_type(route, route.registry_id),
        payloads=payloads,
        responses=responses,
        eligible=True,
    )

    return http_response


def _core_model_api_key(request: Request, body_api_key: Optional[str]) -> Optional[str]:
    api_key = resolve_core_model_api_key(request, body_api_key)
    attribute_request_usage(request, api_key)

    return api_key


async def _resolve_core_model(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    core: str,
) -> Tuple[Route, str, Optional[str]]:
    api_key = _core_model_api_key(request, inference_request.api_key)
    inference_request.api_key = api_key
    if isinstance(
        inference_request, (OwlV2TextInferenceRequest, FastPlateOCRInferenceRequest)
    ):
        core_model_id = inference_request.model_id
    else:
        core_model_id = f"{core}/{getattr(inference_request, f'{core}_version_id')}"
    route = await bridge.resolve(
        core_model_id, api_key, row_key=core_model_id, path=request.scope["path"]
    )
    if (
        isinstance(inference_request, OwlV2TextInferenceRequest)
        and route.model_architecture != "owlv2"
        and route.model_class_name != "OWLv2HF"
    ):
        raise HTTPException(status_code=400, detail="Expected an OWLv2 model.")
    bridge.record_request(route, core_model_id, request.scope["path"])
    return route, core_model_id, api_key


async def _load_images(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
):
    images, is_batch = as_image_list(inference_request.image)
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(
            images,
            ndarray_ok=bridge.accepts_ndarray,
            keep_orientation=bool(
                getattr(inference_request, "disable_preproc_auto_orient", False)
            ),
        )
    return payloads, is_batch


async def _run_embedding(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    core: str,
) -> Any:
    route, _, api_key = await _resolve_core_model(
        request, inference_request, bridge, core
    )
    action = resolve_request_action(route, inference_request)
    calls, prompt_keys = build_embedding_calls(action, inference_request)
    image_positions = [
        position for position, call in enumerate(calls) if call["image"] is not None
    ]
    with bridge.image_load_usage(route, api_key, len(image_positions)):
        payloads = await load_request_images(
            [calls[position]["image"] for position in image_positions],
            ndarray_ok=bridge.accepts_ndarray,
        )
    payload_by_position = dict(zip(image_positions, payloads))
    await bridge.ensure_loaded(route, api_key)
    model_monitoring = _model_monitoring_enabled(inference_request)
    started = time.perf_counter()
    results = []
    with measure_inference(
        route.registry_id,
        responses=1,
        monitoring=model_monitoring,
    ), bridge.usage_call(route, api_key, images=payloads):
        for position, call in enumerate(calls):
            payload = payload_by_position.get(position)
            if payload is None:
                results.append(
                    await bridge.infer_params_only(
                        route,
                        api_key,
                        call["action"],
                        call["params"],
                        model_monitoring=model_monitoring,
                        record=False,
                    )
                )
                continue
            results.extend(
                await bridge.infer(
                    route,
                    api_key,
                    call["action"],
                    [payload],
                    call["params"],
                    model_monitoring=model_monitoring,
                    record=False,
                )
            )
    elapsed = time.perf_counter() - started
    record_telemetry(
        telemetry.record_inference, requested_model_id_for(route.registry_id), elapsed
    )
    response = repack_embedding_response(
        action, inference_request, results, prompt_keys
    )
    response.time = elapsed
    response.resolved_model = resolved_model_for(route)
    pingback.record_inference(route.registry_id, inference_request, response)
    return response


async def _run_ocr(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    core: str,
    *,
    structured: bool,
    generate_bounding_boxes: Optional[bool] = None,
    class_from_text: bool = False,
    constant_confidence: Optional[float] = None,
    params: Optional[dict] = None,
) -> Response:
    ensure_ocr_request_supported(inference_request)
    route, _, api_key = await _resolve_core_model(
        request, inference_request, bridge, core
    )
    http_response = await _infer_ocr(
        inference_request,
        bridge,
        route,
        api_key,
        core,
        keep_parent_id=True,
        structured=structured,
        generate_bounding_boxes=generate_bounding_boxes,
        class_from_text=class_from_text,
        constant_confidence=constant_confidence,
        params=params,
    )

    return http_response


async def _infer_ocr(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    core: str,
    *,
    keep_parent_id: bool,
    structured: bool,
    generate_bounding_boxes: Optional[bool] = None,
    class_from_text: bool = False,
    constant_confidence: Optional[float] = None,
    params: Optional[dict] = None,
    active_learning_eligible: bool = False,
) -> Response:
    images, is_batch = as_image_list(inference_request.image)
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(images, ndarray_ok=bridge.accepts_ndarray)
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        route.action,
        payloads,
        params or {},
        model_monitoring=_model_monitoring_enabled(inference_request),
        runs_per_image=core != "trocr",
    )
    elapsed = time.perf_counter() - started
    responses = []
    for prediction, payload in zip(predictions, payloads):
        dims = (payload.width, payload.height)
        if structured:
            response = repack_structured_ocr_response(
                prediction,
                dims,
                route.class_names,
                inference_request,
                generate_bounding_boxes=generate_bounding_boxes,
                class_from_text=class_from_text,
                constant_confidence=constant_confidence,
            )
        else:
            response = repack_text_ocr_response(prediction, dims)
        response.time = elapsed
        if core != "pp_ocr":
            response.resolved_model = resolved_model_for(route)
        responses.append(response)
    pingback.record_inference(route.registry_id, inference_request, responses)
    http_response = orjson_response(
        responses if is_batch else responses[0], keep_parent_id=keep_parent_id
    )
    await register_inference(
        inference_request,
        task_type=legacy_task_type(route, route.registry_id),
        payloads=payloads,
        responses=responses,
        eligible=active_learning_eligible,
    )

    return http_response


async def _run_open_vocabulary_detection(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    core: str,
) -> Any:
    _core_model_api_key(request, inference_request.api_key)
    params = build_open_vocabulary_params(inference_request)
    route, core_model_id, api_key = await _resolve_core_model(
        request, inference_request, bridge, core
    )
    if core == "grounding_dino" and isinstance(inference_request.image, list):
        with bridge.image_load_usage(route, api_key, len(inference_request.image)):
            raise image_load_error(_NUMPY_UNSUPPORTED_ERROR, InvalidImageTypeDeclared)
    ensure_request_supported(core_model_id, inference_request, route)
    class_names = requested_open_vocabulary_classes(inference_request)
    payloads, is_batch = await _load_images(inference_request, bridge, route, api_key)
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        route.action,
        payloads,
        params,
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    elapsed = time.perf_counter() - started
    responses = []
    for prediction, payload in zip(predictions, payloads):
        response = repack_object_detection_response(
            prediction, (payload.width, payload.height), class_names, inference_request
        )
        response.time = elapsed
        response.inference_id = inference_request.id
        response.resolved_model = resolved_model_for(route)
        responses.append(response)
    pingback.record_inference(route.registry_id, inference_request, responses)
    return responses if is_batch else responses[0]


async def _run_few_shot_detection(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    core: str,
) -> Any:
    route, _, api_key = await _resolve_core_model(
        request, inference_request, bridge, core
    )
    payloads, is_batch = await _load_images(inference_request, bridge, route, api_key)
    with bridge.image_load_usage(route, api_key, len(payloads)):
        references = await load_request_images(
            [example.image for example in inference_request.training_data],
            ndarray_ok=False,
        )
    params = build_few_shot_params(
        inference_request, [reference.data for reference in references]
    )
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        "infer_with_reference_examples",
        payloads,
        params,
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    elapsed = time.perf_counter() - started

    def _repack_all():
        repacked = []
        for prediction, payload in zip(predictions, payloads):
            response = repack_object_detection_response(
                prediction,
                (payload.width, payload.height),
                few_shot_class_names(prediction, inference_request),
                inference_request,
            )
            response.time = elapsed
            response.inference_id = inference_request.id
            response.resolved_model = resolved_model_for(route)
            if inference_request.visualize_predictions:
                response.visualization = render_visualization(
                    route, inference_request, response, payload
                )
            repacked.append(response)

        return repacked

    responses = await asyncio.to_thread(_repack_all)
    pingback.record_inference(route.registry_id, inference_request, responses)
    return responses if is_batch else responses[0]


@clip_router.post(
    "/clip/embed_image",
    response_model=ClipEmbeddingResponse,
    summary="CLIP Image Embeddings",
    description="Run the Open AI CLIP model to embed image data.",
)
@with_legacy_errors
@report_request_usage
async def clip_embed_image(
    request: Request,
    inference_request: ClipImageEmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(request, inference_request, bridge, "clip")


@clip_router.post(
    "/clip/embed_text",
    response_model=ClipEmbeddingResponse,
    summary="CLIP Text Embeddings",
    description="Run the Open AI CLIP model to embed text data.",
)
@with_legacy_errors
@report_request_usage
async def clip_embed_text(
    request: Request,
    inference_request: ClipTextEmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(request, inference_request, bridge, "clip")


@clip_router.post(
    "/clip/compare",
    response_model=ClipCompareResponse,
    summary="CLIP Compare",
    description="Run the Open AI CLIP model to compute similarity scores.",
)
@with_legacy_errors
@report_request_usage
async def clip_compare(
    request: Request,
    inference_request: ClipCompareRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(request, inference_request, bridge, "clip")


@perception_encoder_router.post(
    "/perception_encoder/embed_image",
    response_model=PerceptionEncoderEmbeddingResponse,
    summary="PE Image Embeddings",
    description="Run the Meta Perception Encoder model to embed image data.",
)
@with_legacy_errors
@report_request_usage
async def perception_encoder_embed_image(
    request: Request,
    inference_request: PerceptionEncoderImageEmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(
        request, inference_request, bridge, "perception_encoder"
    )


@perception_encoder_router.post(
    "/perception_encoder/embed_text",
    response_model=PerceptionEncoderEmbeddingResponse,
    summary="PE Text Embeddings",
    description="Run the Meta Perception Encoder model to embed text data.",
)
@with_legacy_errors
@report_request_usage
async def perception_encoder_embed_text(
    request: Request,
    inference_request: PerceptionEncoderTextEmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(
        request, inference_request, bridge, "perception_encoder"
    )


@perception_encoder_router.post(
    "/perception_encoder/compare",
    response_model=PerceptionEncoderCompareResponse,
    summary="PE Compare",
    description="Run the Meta Perception Encoder model to compute similarity scores.",
)
@with_legacy_errors
@report_request_usage
async def perception_encoder_compare(
    request: Request,
    inference_request: PerceptionEncoderCompareRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_embedding(
        request, inference_request, bridge, "perception_encoder"
    )


@doctr_router.post(
    "/doctr/ocr",
    response_model=Union[OCRInferenceResponse, List[OCRInferenceResponse]],
    summary="DocTR OCR response",
    description="Run the DocTR OCR model to retrieve text in an image.",
)
@with_legacy_errors
@report_request_usage
async def doctr_retrieve_text(
    request: Request,
    inference_request: DoctrOCRInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_ocr(
        request,
        inference_request,
        bridge,
        "doctr",
        structured=True,
        constant_confidence=1.0,
    )


@easy_ocr_router.post(
    "/easy_ocr/ocr",
    response_model=Union[OCRInferenceResponse, List[OCRInferenceResponse]],
    summary="EasyOCR OCR response",
    description="Run the EasyOCR model to retrieve text in an image.",
)
@with_legacy_errors
@report_request_usage
async def easy_ocr_retrieve_text(
    request: Request,
    inference_request: EasyOCRInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_ocr(
        request,
        inference_request,
        bridge,
        "easy_ocr",
        **_OCR_ROUTE_OPTIONS["easy_ocr"],
    )


@fast_plate_ocr_router.post("/ocr/fast-plate-ocr", summary="Read license plate crops")
@with_legacy_errors
@report_request_usage
async def fast_plate_ocr(
    request: Request,
    inference_request: FastPlateOCRInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> List[dict]:
    images, _ = as_image_list(inference_request.image)
    if not images:
        return []
    route, _, api_key = await _resolve_core_model(
        request, inference_request, bridge, "fast-plate-ocr"
    )
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(images, ndarray_ok=bridge.accepts_ndarray)
    return await bridge.infer(
        route,
        api_key,
        FAST_PLATE_OCR_ACTION,
        payloads,
        {
            "input_color_format": "bgr",
            "return_region": inference_request.return_region,
            "return_confidence": inference_request.return_confidence,
            "remove_pad_char": inference_request.remove_pad_char,
        },
        model_monitoring=_model_monitoring_enabled(inference_request),
    )


@trocr_router.post(
    "/ocr/trocr",
    response_model=Union[OCRInferenceResponse, List[OCRInferenceResponse]],
    summary="TrOCR OCR response",
    description="Run the TrOCR model to retrieve text in an image.",
)
@with_legacy_errors
@report_request_usage
async def trocr_retrieve_text(
    request: Request,
    inference_request: TrOCRInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_ocr(
        request, inference_request, bridge, "trocr", **_OCR_ROUTE_OPTIONS["trocr"]
    )


@pp_ocr_router.post(
    "/ocr/pp-ocr",
    response_model=Union[OCRInferenceResponse, List[OCRInferenceResponse]],
    summary="PP-OCRv6 OCR response",
    description="Run PP-OCRv6 two-stage OCR to retrieve text in an image.",
)
@with_legacy_errors
@report_request_usage
async def pp_ocr_retrieve_text(
    request: Request,
    inference_request: PPOCRInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Response:
    return await _run_ocr(
        request,
        inference_request,
        bridge,
        "pp_ocr",
        **_OCR_ROUTE_OPTIONS["pp_ocr"],
    )


@yolo_world_router.post(
    "/yolo_world/infer",
    response_model=Union[
        ObjectDetectionInferenceResponse, List[ObjectDetectionInferenceResponse]
    ],
    summary="YOLO-World inference.",
    description="Run the YOLO-World zero-shot object detection model.",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def yolo_world_infer(
    request: Request,
    inference_request: YOLOWorldInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    _core_model_api_key(request, inference_request.api_key)
    raise LegacyHTTPError(404, _YOLO_WORLD_UNSUPPORTED_MESSAGE)


@grounding_dino_router.post(
    "/grounding_dino/infer",
    response_model=Union[
        ObjectDetectionInferenceResponse, List[ObjectDetectionInferenceResponse]
    ],
    summary="Grounding DINO inference.",
    description="Run the Grounding DINO zero-shot object detection model.",
)
@with_legacy_errors
@report_request_usage
async def grounding_dino_infer(
    request: Request,
    inference_request: GroundingDINOInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_open_vocabulary_detection(
        request, inference_request, bridge, "grounding_dino"
    )


@gaze_router.post(
    "/gaze/gaze_detection",
    summary="Gaze Detection (deprecated)",
    description=(
        "Deprecated. Always returns HTTP 410 Gone. The endpoint stub will be "
        "removed end of Q2 2026."
    ),
    deprecated=True,
)
async def gaze_detection_deprecated() -> Response:
    return JSONResponse(status_code=410, content=_GAZE_DEPRECATION_BODY)


def _lmm_model_defaults(route: Route) -> dict:
    if route.model_class_name != _ROBOFLOW_INSTANT_MODEL_CLASS:
        return {}

    defaults = {
        "confidence": 0.95,
        "iou_threshold": 0.3,
        "max_detections": configuration.MAX_DETECTIONS,
    }

    return defaults


async def _run_lmm(
    request: Request,
    inference_request: LMMInferenceRequest,
    bridge: LegacyModelBridge,
    model_id: Optional[str] = None,
) -> Any:
    if model_id is not None:
        if (
            inference_request.model_id is not None
            and inference_request.model_id != model_id
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model ID mismatch: path specifies '{model_id}' but request "
                    f"body specifies '{inference_request.model_id}'"
                ),
            )
        inference_request.model_id = model_id
    api_key = resolve_api_key(
        request, request.query_params.get("api_key"), inference_request.api_key
    )
    inference_request.api_key = api_key
    alias = request_alias_for(inference_request.model_id)
    route = await bridge.resolve(
        inference_request.model_id,
        api_key,
        row_key=inference_request.model_id,
        path=request.scope["path"],
        alias=alias,
    )
    bridge.record_request(
        route,
        inference_request.model_id,
        request.scope["path"],
        alias=alias,
    )
    if route.task_type in _LMM_NATIVE_BODY_TASK_TYPES and not route.is_stub:
        return await _infer_and_repack(
            inference_request,
            bridge,
            route,
            api_key,
            default_params=_lmm_model_defaults(route),
        )

    _, responses, is_batch = await _infer_vlm(inference_request, bridge, route, api_key)

    return responses if is_batch else responses[0]


async def _infer_vlm(
    inference_request,
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    *,
    default_prompt: Optional[str] = None,
) -> Tuple[list, list, bool]:
    ensure_request_supported(inference_request.model_id, inference_request, route)
    action = resolve_request_action(route, inference_request)
    if action == "detect":
        prompt = getattr(inference_request, "prompt", None)
        params = {"classes": [default_prompt if prompt is None else prompt]}
    else:
        params = build_vlm_params(
            inference_request,
            model_class_name=route.model_class_name,
            default_prompt=default_prompt,
        )
    payloads, is_batch = await _load_images(inference_request, bridge, route, api_key)
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        action,
        payloads,
        params,
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    elapsed = time.perf_counter() - started
    responses = []
    for prediction, payload in zip(predictions, payloads):
        dims = (payload.width, payload.height)
        if action == "detect":
            response = repack_moondream_detection(prediction, inference_request, dims)
        else:
            response = repack_vlm_response(prediction, dims)
        response.time = elapsed
        response.inference_id = inference_request.id
        response.resolved_model = resolved_model_for(route)
        responses.append(response)
    pingback.record_inference(route.registry_id, inference_request, responses)

    return payloads, responses, is_batch


@lmm_router.post(
    "/infer/lmm",
    response_model=Union[
        LMMInferenceResponse,
        List[LMMInferenceResponse],
        ObjectDetectionInferenceResponse,
        List[ObjectDetectionInferenceResponse],
    ],
    summary="Large multi-modal model infer",
    description="Run inference with the specified large multi-modal model",
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_lmm(
    request: Request,
    inference_request: LMMInferenceRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_lmm(request, inference_request, bridge)


@lmm_router.post(
    "/infer/lmm/{model_id:path}",
    response_model=Union[
        LMMInferenceResponse,
        List[LMMInferenceResponse],
        ObjectDetectionInferenceResponse,
        List[ObjectDetectionInferenceResponse],
    ],
    summary="Large multi-modal model infer with model ID in path",
    description=(
        "Run inference with the specified large multi-modal model. Model ID is "
        "specified in the URL path (can contain slashes)."
    ),
    response_model_exclude_none=True,
)
@with_legacy_errors
@report_request_usage
async def infer_lmm_with_model_id(
    request: Request,
    inference_request: LMMInferenceRequest,
    model_id: str = Path(description="Identifier of the model to run"),
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_lmm(request, inference_request, bridge, model_id=model_id)


async def _run_depth_estimation(
    request: Request,
    inference_request: DepthEstimationRequest,
    bridge: LegacyModelBridge,
    model_id: Optional[str] = None,
) -> Any:
    images, is_batch = as_image_list(inference_request.image)
    if is_batch:
        raise LegacyHTTPError(400, _DEPTH_SINGLE_IMAGE_MESSAGE)
    if model_id is not None:
        fields_set = getattr(inference_request, "model_fields_set", set())
        if (
            "model_id" in fields_set
            and inference_request.model_id is not None
            and inference_request.model_id != model_id
        ):
            raise LegacyHTTPError(
                400,
                f"Model ID mismatch: path specifies '{model_id}' but request body "
                f"specifies '{inference_request.model_id}'",
            )
        inference_request.model_id = model_id
    if inference_request.model_id is None:
        inference_request.model_id = (
            f"depth-anything-v2/{inference_request.depth_version_id}"
        )
    api_key = resolve_api_key(
        request, request.query_params.get("api_key"), inference_request.api_key
    )
    inference_request.api_key = api_key
    route = await bridge.resolve(
        inference_request.model_id,
        api_key,
        row_key=inference_request.model_id,
        path=request.scope["path"],
    )
    bridge.record_request(route, inference_request.model_id, request.scope["path"])
    with bridge.image_load_usage(route, api_key, len(images)):
        payloads = await load_request_images(images, ndarray_ok=bridge.accepts_ndarray)
    started = time.perf_counter()
    predictions = await bridge.infer(
        route,
        api_key,
        route.action,
        payloads,
        {},
        model_monitoring=_model_monitoring_enabled(inference_request),
    )
    elapsed = time.perf_counter() - started
    depth = repack_depth_estimation(
        predictions[0], invert=is_metric_depth_model_class(route.model_class_name)
    )
    normalized_depth = depth["normalized_depth"]
    if inference_request.depth_map_format == "png8":
        serialized_depth = encode_normalized_depth_to_png8(normalized_depth)
    elif inference_request.depth_map_format == "png16":
        serialized_depth = encode_normalized_depth_to_png16(normalized_depth)
    else:
        serialized_depth = normalized_depth.tolist()
    response = DepthEstimationResponse(
        normalized_depth=serialized_depth,
        depth_map_format=inference_request.depth_map_format,
        image=depth["image"]["base64_image"],
    )
    response.time = elapsed
    response.inference_id = inference_request.id
    response.resolved_model = resolved_model_for(route)
    pingback.record_inference(route.registry_id, inference_request, response)
    response.time = None
    response.inference_id = None
    return response


@depth_router.post(
    "/infer/depth-estimation",
    response_model=DepthEstimationResponse,
    summary="Depth Estimation",
    description="Run the depth estimation model to generate a depth map.",
)
@with_legacy_errors
@report_request_usage
async def depth_estimation(
    request: Request,
    inference_request: DepthEstimationRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_depth_estimation(request, inference_request, bridge)


@depth_router.post(
    "/infer/depth-estimation/{model_id:path}",
    response_model=DepthEstimationResponse,
    summary="Depth Estimation with model ID in path",
    description=(
        "Run depth estimation. Model ID is specified in the URL path and can "
        "contain slashes."
    ),
)
@with_legacy_errors
@report_request_usage
async def depth_estimation_with_model_id(
    request: Request,
    inference_request: DepthEstimationRequest,
    model_id: str = Path(description="Identifier of the model to run"),
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_depth_estimation(
        request, inference_request, bridge, model_id=model_id
    )


def _sam3_remote_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if configuration.ROBOFLOW_INTERNAL_SERVICE_NAME:
        headers["X-Roboflow-Internal-Service-Name"] = (
            configuration.ROBOFLOW_INTERNAL_SERVICE_NAME
        )
    if configuration.ROBOFLOW_INTERNAL_SERVICE_SECRET:
        headers["X-Roboflow-Internal-Service-Secret"] = (
            configuration.ROBOFLOW_INTERNAL_SERVICE_SECRET
        )
    all_headers = platform_http.build_api_headers(explicit_headers=headers)

    return all_headers


def _post_sam3_remote(
    proxy_path: str, payload: dict, api_key: Optional[str], response_model: type
) -> Any:
    url = platform_http.wrap_url(
        f"{configuration.API_BASE_URL}/inferenceproxy/{proxy_path}?api_key={api_key}"
    )
    response = platform_http._platform_request(
        "post",
        url,
        headers=_sam3_remote_headers(),
        json=payload,
        timeout=60,
        verify=True,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"platform answered {response.status_code}")
    parsed = response_model(**response.json())

    return parsed


async def _sam3_remote(
    proxy_path: str,
    payload: dict,
    api_key: Optional[str],
    response_model: type,
    failure_message: str,
) -> Any:
    try:
        parsed = await asyncio.to_thread(
            _post_sam3_remote, proxy_path, payload, api_key, response_model
        )
    except Exception as error:
        logger.error("%s %s", failure_message, redact_text(str(error), (api_key,)))
        raise HTTPException(status_code=500, detail=failure_message) from None

    return parsed


def _sam3_concept_remote_payload(inference_request: Sam3SegmentationRequest) -> dict:
    # The proxy answers JSON, which cannot carry binary masks.
    if inference_request.format == "binary":
        raise HTTPException(
            status_code=501, detail=SAM3_BINARY_REMOTE_UNSUPPORTED_MESSAGE
        )

    prompts = []
    for prompt in inference_request.prompts:
        prompt_data = prompt.model_dump(exclude_none=True)
        if "type" not in prompt_data and "text" in prompt_data:
            prompt_data["type"] = "text"
        prompts.append(prompt_data)
    payload = {
        "image": {
            "type": inference_request.image.type,
            "value": inference_request.image.value,
        },
        "prompts": prompts,
        "output_prob_thresh": inference_request.output_prob_thresh,
        "nms_iou_threshold": inference_request.nms_iou_threshold,
        "format": inference_request.format,
        "source": inference_request.source,
        "source_info": inference_request.source_info,
    }

    return payload


def _sam3_visual_remote_payload(inference_request: Sam2SegmentationRequest) -> dict:
    # The proxy answers JSON, which cannot carry binary masks.
    if inference_request.format == "binary":
        raise HTTPException(
            status_code=501, detail=SAM3_BINARY_REMOTE_UNSUPPORTED_MESSAGE
        )

    prompts = (
        inference_request.prompts.model_dump(exclude_none=True)
        if inference_request.prompts
        else None
    )
    payload = {
        "image": {
            "type": inference_request.image.type,
            "value": inference_request.image.value,
        },
        "prompts": prompts,
        "multimask_output": inference_request.multimask_output,
        "format": inference_request.format,
        "source": inference_request.source,
        "source_info": inference_request.source_info,
    }

    return payload


def _sam3_model_api_keys(
    request: Request,
    model_id: str,
    *,
    body_api_key: Optional[str],
    bridge: LegacyModelBridge,
) -> tuple[Optional[str], str]:
    query_key = request.query_params.get("api_key")
    load_api_key = resolve_api_key(request, query_key, None) or ""
    access_api_key = query_key
    if access_api_key is None and configuration.ALLOW_API_KEY_FROM_HEADERS:
        access_api_key = extract_bearer(request.headers.get("authorization", ""))
    if not _cache_auth_applies():
        if model_id in bridge:
            access_api_key = resolve_core_model_api_key(request, body_api_key)
        elif model_id.partition("/")[0] == "sam3":
            access_api_key = load_api_key

    return access_api_key or None, load_api_key


async def _segment_with_cached_embeddings(
    bridge: LegacyModelBridge,
    route: Route,
    api_key: Optional[str],
    action: str,
    params: dict,
    image: Any,
    *,
    model_monitoring: bool,
    load_api_key: Optional[str],
) -> Any:
    started = time.perf_counter()
    with measure_inference(
        route.registry_id,
        responses=1,
        monitoring=model_monitoring,
    ), bridge.usage_call(route, api_key):
        try:
            prediction = await bridge.infer_params_only(
                route,
                api_key,
                action,
                params,
                model_monitoring=model_monitoring,
                record=False,
                load_api_key=load_api_key,
            )
        except ModelInputError as error:
            if _EMBEDDINGS_CACHE_MISS_MESSAGE not in str(error):
                raise

            payloads = await load_request_images(
                [image], ndarray_ok=bridge.accepts_ndarray
            )
            prediction = (
                await bridge.infer(
                    route,
                    api_key,
                    action,
                    payloads,
                    params,
                    model_monitoring=model_monitoring,
                    record=False,
                    load_api_key=load_api_key,
                )
            )[0]
    record_telemetry(
        telemetry.record_inference,
        requested_model_id_for(route.registry_id),
        time.perf_counter() - started,
    )

    return prediction


async def _run_interactive_segmentation(
    request: Request,
    inference_request,
    bridge: LegacyModelBridge,
    model_id: str,
    *,
    model_api_keys: Optional[tuple[Optional[str], str]] = None,
) -> Any:
    api_key = _core_model_api_key(request, inference_request.api_key)
    inference_request.api_key = api_key
    access_api_key, load_api_key = model_api_keys or (api_key, None)
    route = await bridge.resolve(
        model_id,
        access_api_key,
        row_key=model_id,
        path=request.scope["path"],
        load_api_key=load_api_key,
    )
    bridge.record_request(route, model_id, request.scope["path"])
    action = resolve_request_action(route, inference_request)
    params = build_interactive_segmentation_params(
        action, inference_request, api_key, model_id=model_id
    )
    image = getattr(inference_request, "image", None)
    model_monitoring = _model_monitoring_enabled(inference_request)
    started = time.perf_counter()
    if image is None:
        prediction = await bridge.infer_params_only(
            route,
            api_key,
            action,
            params,
            model_monitoring=model_monitoring,
            load_api_key=load_api_key,
        )
    elif (
        isinstance(inference_request, Sam2SegmentationRequest)
        and inference_request.image_id is not None
    ):
        prediction = await _segment_with_cached_embeddings(
            bridge,
            route,
            api_key,
            action,
            params,
            image,
            model_monitoring=model_monitoring,
            load_api_key=load_api_key,
        )
    else:
        images, _ = as_image_list(image)
        with bridge.image_load_usage(route, api_key, len(images)):
            payloads = await load_request_images(
                images, ndarray_ok=bridge.accepts_ndarray
            )
        prediction = (
            await bridge.infer(
                route,
                api_key,
                action,
                payloads,
                params,
                model_monitoring=model_monitoring,
                load_api_key=load_api_key,
            )
        )[0]
    elapsed = time.perf_counter() - started
    response = repack_interactive_segmentation_response(
        action, prediction, inference_request, api_key
    )
    if isinstance(response, bytes):
        return Response(
            content=response, headers={"Content-Type": "application/octet-stream"}
        )
    response.time = elapsed
    response.inference_id = inference_request.id
    response.resolved_model = resolved_model_for(route)
    pingback.record_inference(route.registry_id, inference_request, response)
    return response


@sam_router.post(
    "/sam/embed_image",
    response_model=SamEmbeddingResponse,
    summary="SAM Image Embeddings",
    description="Run the Meta AI Segment Anything Model to embed image data.",
)
@with_legacy_errors
@report_request_usage
async def sam_embed_image(
    request: Request,
    inference_request: SamEmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    response = await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        f"sam/{inference_request.sam_version_id}",
    )
    if inference_request.format == "binary":
        return Response(
            content=response.embeddings,
            headers={"Content-Type": "application/octet-stream"},
        )
    return response


@sam_router.post(
    "/sam/segment_image",
    response_model=SamSegmentationResponse,
    summary="SAM Image Segmentation",
    description=(
        "Run the Meta AI Segment Anything Model to generate segmentations for "
        "image data."
    ),
)
@with_legacy_errors
@report_request_usage
async def sam_segment_image(
    request: Request,
    inference_request: SamSegmentationRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        f"sam/{inference_request.sam_version_id}",
    )


@sam2_router.post(
    "/sam2/embed_image",
    response_model=Sam2EmbeddingResponse,
    summary="SAM2 Image Embeddings",
    description="Run the Meta AI Segment Anything 2 Model to embed image data.",
)
@with_legacy_errors
@report_request_usage
async def sam2_embed_image(
    request: Request,
    inference_request: Sam2EmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        f"sam2/{inference_request.sam2_version_id}",
    )


@sam2_router.post(
    "/sam2/segment_image",
    response_model=Sam2SegmentationResponse,
    summary="SAM2 Image Segmentation",
    description=(
        "Run the Meta AI Segment Anything 2 Model to generate segmentations for "
        "image data."
    ),
)
@with_legacy_errors
@report_request_usage
async def sam2_segment_image(
    request: Request,
    inference_request: Sam2SegmentationRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        f"sam2/{inference_request.sam2_version_id}",
    )


@sam3_router.post(
    "/sam3/embed_image",
    response_model=Sam3EmbeddingResponse,
    summary="SAM3 Image Embeddings",
    description="Run the SAM3 interactive model to embed image data.",
)
@with_legacy_errors
@report_request_usage
async def sam3_embed_image(
    request: Request,
    inference_request: Sam2EmbeddingRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    if configuration.SAM3_EXEC_MODE == "remote":
        _core_model_api_key(request, inference_request.api_key)
        raise HTTPException(
            status_code=501, detail=SAM3_EMBEDDING_REMOTE_UNSUPPORTED_MESSAGE
        )
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        SAM3_INTERACTIVE_MODEL_ID,
        model_api_keys=_sam3_model_api_keys(
            request,
            SAM3_INTERACTIVE_MODEL_ID,
            body_api_key=inference_request.api_key,
            bridge=bridge,
        ),
    )


@sam3_router.post(
    "/sam3/concept_segment",
    response_model=Sam3SegmentationResponse,
    summary="SAM3 PCS (promptable concept segmentation)",
    description=(
        "Run the SAM3 PCS (promptable concept segmentation) to generate "
        "segmentations for image data."
    ),
)
@with_legacy_errors
@report_request_usage
async def sam3_concept_segment(
    request: Request,
    inference_request: Sam3SegmentationRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    request_source: Optional[str] = Query(
        None, alias="source", description="The source of the inference request"
    ),
    request_source_info: Optional[str] = Query(
        None,
        alias="source_info",
        description="The detailed source information of the inference request",
    ),
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    if request_source is not None:
        inference_request.source = request_source
    if request_source_info is not None:
        inference_request.source_info = request_source_info
    if not configuration.SAM3_FINE_TUNED_MODELS_ENABLED:
        if not inference_request.model_id.startswith("sam3/"):
            _core_model_api_key(request, inference_request.api_key)
            raise LegacyHTTPError(501, FINE_TUNED_SAM3_DEPLOYMENT_ERROR)
    if configuration.SAM3_EXEC_MODE == "remote":
        api_key = _core_model_api_key(request, inference_request.api_key)
        inference_request.api_key = api_key
        return await _sam3_remote(
            "seg-preview",
            _sam3_concept_remote_payload(inference_request),
            api_key,
            Sam3SegmentationResponse,
            SAM3_CONCEPT_REMOTE_FAILURE_MESSAGE,
        )
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        inference_request.model_id,
        model_api_keys=_sam3_model_api_keys(
            request,
            inference_request.model_id,
            body_api_key=inference_request.api_key,
            bridge=bridge,
        ),
    )


@sam3_router.post(
    "/sam3/visual_segment",
    response_model=Sam2SegmentationResponse,
    summary="SAM3 PVS (promptable visual segmentation)",
    description=(
        "Run the SAM3 PVS (promptable visual segmentation) to generate "
        "segmentations for image data."
    ),
)
@with_legacy_errors
@report_request_usage
async def sam3_visual_segment(
    request: Request,
    inference_request: Sam2SegmentationRequest,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
    request_source: Optional[str] = Query(
        None, alias="source", description="The source of the inference request"
    ),
    request_source_info: Optional[str] = Query(
        None,
        alias="source_info",
        description="The detailed source information of the inference request",
    ),
    bridge: LegacyModelBridge = Depends(get_bridge),
) -> Any:
    if request_source is not None:
        inference_request.source = request_source
    if request_source_info is not None:
        inference_request.source_info = request_source_info
    if configuration.SAM3_EXEC_MODE == "remote":
        api_key = _core_model_api_key(request, inference_request.api_key)
        inference_request.api_key = api_key
        return await _sam3_remote(
            "sam3-pvs",
            _sam3_visual_remote_payload(inference_request),
            api_key,
            Sam2SegmentationResponse,
            SAM3_VISUAL_REMOTE_FAILURE_MESSAGE,
        )
    return await _run_interactive_segmentation(
        request,
        inference_request,
        bridge,
        SAM3_INTERACTIVE_MODEL_ID,
        model_api_keys=_sam3_model_api_keys(
            request,
            SAM3_INTERACTIVE_MODEL_ID,
            body_api_key=inference_request.api_key,
            bridge=bridge,
        ),
    )
