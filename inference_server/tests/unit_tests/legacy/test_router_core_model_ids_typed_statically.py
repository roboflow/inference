import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_model_manager.pipelines import resolve_pipeline_request
from inference_server import configuration
from inference_server.legacy import bridge as bridge_mod
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_embeddings import (
    CLIP_PREPROCESSING,
    PRETRAINED_INSTANCE,
    _described_envelope,
    _pretrained_gateway,
)

LEGACY_GENERIC_MODEL_KEYS = [
    "clip",
    "sam",
    "sam2",
    "sam3",
    "sam3/sam3_interactive",
    "nvidia/cosmos-3-edge-action-recognition",
    "sam3-3d-objects",
    "gaze",
    "doctr",
    "easy_ocr",
    "trocr",
    "grounding_dino",
    "paligemma",
    "yolo_world",
    "owlv2",
    "smolvlm2",
    "depth-anything-v2",
    "depth-anything-v3",
    "moondream2",
    "perception_encoder",
    "dinov2/small",
    "dinov3/vits16",
    "siglip2/base-patch16-224",
    "qwen3_5-0.8b",
    "qwen3_5-2b",
    "qwen3_5-4b",
    "qwen3_8-27b",
]
LEGACY_PP_OCR_STAGE_VARIANTS = ("none", "tiny", "small", "medium")
LEGACY_PIPELINE_IDS = [
    "pp_ocr",
    *(f"pp_ocr/{variant}" for variant in LEGACY_PP_OCR_STAGE_VARIANTS[1:]),
    *(
        f"pp_ocr/{detection}-{recognition}"
        for detection in LEGACY_PP_OCR_STAGE_VARIANTS
        for recognition in LEGACY_PP_OCR_STAGE_VARIANTS
        if (detection, recognition) != ("none", "none")
    ),
]
NOT_TYPED_HERE = {
    "sam3-3d-objects": "the new stack does not serve it",
    "gaze": "gaze ids are answered before the table is consulted",
    "paligemma": "legacy has no model class for its static type",
    "nvidia/cosmos-3-edge-action-recognition": "no action-recognition wrapper",
}

EMBEDDING = ("embedding", "embed_images")
INTERACTIVE_SEGMENTATION = ("interactive-instance-segmentation", "embed")
STRUCTURED_OCR = ("structured-ocr", "infer")
OPEN_VOCABULARY_DETECTION = ("open-vocabulary-object-detection", "infer")
VLM = ("vlm", "prompt")
DEPTH = ("depth-estimation", "infer")
STATIC_TYPING_BY_MODEL_ID = {
    "clip/ViT-B-16": EMBEDDING,
    "sam/vit_h": INTERACTIVE_SEGMENTATION,
    "sam2/hiera_large": INTERACTIVE_SEGMENTATION,
    "sam3/sam3_final": INTERACTIVE_SEGMENTATION,
    "sam3/sam3_interactive": INTERACTIVE_SEGMENTATION,
    "doctr/default": STRUCTURED_OCR,
    "easy_ocr/english_g2": STRUCTURED_OCR,
    "trocr/trocr-base-printed": ("text-only-ocr", "infer"),
    "grounding_dino/default": OPEN_VOCABULARY_DETECTION,
    "yolo_world/l": OPEN_VOCABULARY_DETECTION,
    "owlv2/owlv2-base-patch16-ensemble": ("object-detection", "infer"),
    "smolvlm2/smolvlm-2.2b-instruct": VLM,
    "depth-anything-v2/small": DEPTH,
    "depth-anything-v3/large": DEPTH,
    "moondream2/moondream2_2b_jul24": VLM,
    "perception_encoder/PE-Core-L14-336": EMBEDDING,
    "dinov2/small": EMBEDDING,
    "dinov3/vits16": EMBEDDING,
    "siglip2/base-patch16-224": EMBEDDING,
    "qwen3_5-0.8b": VLM,
    "qwen3_5-2b": VLM,
    "qwen3_5-4b": VLM,
    "qwen3_8-27b": VLM,
}
DETECTION_PROJECT = ("object-detection", "infer", "rfdetr-base", "rfdetr-base")
FORM_HEADERS = {"Content-Type": "application/x-www-form-urlencoded"}


def _jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _detections():
    return SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )


def _route_typing(client, model_id):
    route = client.app.state.legacy_bridge._routes[bridge_mod.registry_id_for(model_id)]

    return route.task_type, route.action


def _infer_calls(gateway):
    return [call for call in gateway.calls if call[0] == "infer"]


def test_every_legacy_static_model_id_is_typed_statically_or_listed_as_not_typed():
    untyped = [
        key
        for key in LEGACY_GENERIC_MODEL_KEYS
        if key not in bridge_mod._CORE_MODEL_TASK_TYPES and key not in NOT_TYPED_HERE
    ]
    unresolved_pipelines = [
        model_id
        for model_id in LEGACY_PIPELINE_IDS
        if resolve_pipeline_request(model_id) is None
    ]

    assert untyped == []
    assert unresolved_pipelines == []
    assert set(NOT_TYPED_HERE).isdisjoint(bridge_mod._CORE_MODEL_TASK_TYPES)


@pytest.mark.parametrize("model_id, typing", sorted(STATIC_TYPING_BY_MODEL_ID.items()))
def test_core_model_id_unknown_to_the_platform_is_served_by_its_family(
    legacy_client, model_id, typing
):
    client = legacy_client(FakeGateway())

    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, model_id) == typing


@pytest.mark.parametrize("model_id, typing", sorted(STATIC_TYPING_BY_MODEL_ID.items()))
def test_core_model_id_named_like_a_project_keeps_its_family_typing(
    legacy_client, fake_stat, model_id, typing
):
    fake_stat[bridge_mod.registry_id_for(model_id)] = DETECTION_PROJECT
    client = legacy_client(FakeGateway())

    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, model_id) == typing


@pytest.mark.parametrize("model_id", ["pp_ocr", "pp_ocr/small", "pp_ocr/tiny-none"])
def test_pipeline_id_is_typed_without_asking_the_platform_for_it(
    legacy_client, fake_stat, model_id
):
    for stage in ("det", "rec"):
        for variant in ("tiny", "small", "medium"):
            fake_stat[f"pp-ocrv6-{stage}/{variant}"] = DETECTION_PROJECT
    client = legacy_client(FakeGateway())

    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, model_id) == STRUCTURED_OCR


def test_not_served_static_model_id_unknown_to_the_platform_stays_not_found(
    legacy_client,
):
    gateway = FakeGateway()

    response = legacy_client(gateway).post(
        "/model/add", json={"model_id": "sam3-3d-objects", "api_key": "k"}
    )

    assert response.status_code == 404, response.text
    assert gateway.calls == []


@pytest.mark.parametrize("model_id", ["qwen3_5-0.8b", "qwen3_8-27b"])
def test_lmm_route_serves_core_vlm_unknown_to_the_platform(legacy_client, model_id):
    gateway = FakeGateway(
        predictions={(model_id, "prompt"): ["a cat"]},
        model_info={model_id: {"actions": {"prompt": {}}}},
    )

    response = legacy_client(gateway).post(
        "/infer/lmm",
        json={"model_id": model_id, "image": _image(), "prompt": "what is it?"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["response"] == "a cat"
    assert [call[1:3] for call in _infer_calls(gateway)] == [(model_id, "prompt")]


@pytest.mark.parametrize(
    "model_id", ["dinov2/small", "dinov3/vits16", "siglip2/base-patch16-224"]
)
def test_embeddings_route_serves_pretrained_model_unknown_to_the_platform(
    legacy_client, model_id
):
    key = f"{model_id}:{PRETRAINED_INSTANCE}"
    gateway = _pretrained_gateway(model_id)

    response = legacy_client(gateway).post(
        "/infer/embeddings",
        json={"model_id": model_id, "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert [call[1:3] for call in _infer_calls(gateway)] == [(key, "embed_images")]


def _clip_project_gateway():
    gateway = FakeGateway(
        predictions={
            ("clip/3", "infer"): _detections(),
            ("clip/3", "embed_images"): np.array([[0.5, 0.5]]),
        },
        model_info={
            "clip/3": {
                "class_names": ["cat"],
                "actions": {"infer": {}, "embed_images": {}},
            }
        },
    )

    return gateway


def test_catch_all_does_not_serve_a_project_slugged_like_a_core_family(
    legacy_client, fake_stat
):
    fake_stat["clip/3"] = DETECTION_PROJECT
    gateway = _clip_project_gateway()

    response = legacy_client(gateway).post(
        "/clip/3?api_key=k", content=base64.b64encode(_jpeg()), headers=FORM_HEADERS
    )

    assert response.status_code == 501, response.text
    assert response.json() == {
        "message": "No response translation for task type 'embedding'."
    }
    assert [call[2] for call in _infer_calls(gateway)] == ["embed_images"]


def test_typed_detection_route_refuses_a_project_slugged_like_a_core_family(
    legacy_client, fake_stat
):
    fake_stat["clip/3"] = DETECTION_PROJECT
    gateway = _clip_project_gateway()

    response = legacy_client(gateway).post(
        "/infer/object_detection",
        json={"model_id": "clip/3", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 400, response.text
    assert response.json() == {"message": "Model 'clip/3' is a embedding model."}
    assert _infer_calls(gateway) == []


def test_core_family_route_serves_the_core_model_for_a_project_slugged_id(
    legacy_client, fake_stat
):
    fake_stat["clip/3"] = DETECTION_PROJECT
    gateway = _clip_project_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_image",
        json={"image": _image(), "clip_version_id": "3", "api_key": "k"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["embeddings"] == [[0.5, 0.5]]
    assert [call[1:3] for call in _infer_calls(gateway)] == [("clip/3", "embed_images")]


def test_catch_all_core_family_with_its_flag_off_stays_a_misconfiguration(
    legacy_client, fake_stat, monkeypatch
):
    monkeypatch.setattr(configuration, "CORE_MODEL_EASYOCR_ENABLED", False)
    fake_stat["easy_ocr/english_g2"] = DETECTION_PROJECT
    gateway = FakeGateway()

    response = legacy_client(gateway).post(
        "/easy_ocr/english_g2?api_key=k",
        content=base64.b64encode(_jpeg()),
        headers=FORM_HEADERS,
    )

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Service misconfiguration."}
    assert gateway.calls == []


def test_pretrained_embedding_with_its_flag_off_stays_a_misconfiguration(
    legacy_client, fake_stat, monkeypatch
):
    monkeypatch.setattr(
        bridge_mod, "CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED", False
    )
    fake_stat["dinov2/small"] = DETECTION_PROJECT
    gateway = FakeGateway()

    response = legacy_client(gateway).post(
        "/model/add", json={"model_id": "dinov2/small", "api_key": "k"}
    )

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Service misconfiguration."}
    assert gateway.calls == []


@pytest.mark.parametrize("cache_auth", [True, False])
def test_core_model_id_is_still_refused_to_a_key_the_platform_refuses(
    legacy_client, key_gated_stat, monkeypatch, cache_auth
):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", cache_auth)
    key_gated_stat.denied_keys = {"refused"}
    gateway = FakeGateway(
        predictions={("clip/ViT-B-16", "embed_images"): np.array([[0.5, 0.5]])},
        model_info={"clip/ViT-B-16": {"actions": {"embed_images": {}}}},
    )

    response = legacy_client(gateway).post(
        "/clip/embed_image", json={"image": _image(), "api_key": "refused"}
    )

    assert response.status_code == 401, response.text
    assert ("clip/ViT-B-16", "refused") in key_gated_stat.calls
    assert gateway.calls == []


@pytest.mark.parametrize("model_id", ["qwen3_5-2b/custom", "qwen3_8-27b/lora"])
def test_unlisted_family_with_a_named_version_is_typed_by_the_platform(
    legacy_client, fake_stat, model_id
):
    fake_stat[model_id] = DETECTION_PROJECT
    client = legacy_client(FakeGateway())

    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, model_id) == ("object-detection", "infer")


@pytest.mark.parametrize(
    "model_id, typing",
    [
        ("clip/any_name-v2", EMBEDDING),
        ("yolo_world/v2-s", OPEN_VOCABULARY_DETECTION),
        ("qwen3_5-2b/3", VLM),
    ],
)
def test_listed_family_or_numbered_version_is_typed_statically(
    legacy_client, fake_stat, model_id, typing
):
    fake_stat[model_id] = DETECTION_PROJECT
    client = legacy_client(FakeGateway())

    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, model_id) == typing


@pytest.fixture
def project_lookups(monkeypatch):
    lookups = []

    def _fetch(dataset_id, api_key):
        lookups.append(dataset_id)
        return "object-detection"

    monkeypatch.setattr(bridge_mod, "_fetch_project_task_type", _fetch)

    return lookups


def _clip_zero_gateway():
    envelope = _described_envelope(
        "clip-image-embeds@v1", 512, CLIP_PREPROCESSING, "ClipOnnx"
    )
    gateway = FakeGateway(
        predictions={
            ("clip/0", "embed_images"): np.array([[0.5, 0.5]]),
            ("clip/0", "embed_images_with_info"): envelope,
        },
        model_info={
            "clip/0": {
                "actions": {"embed_images": {}, "embed_images_with_info": {}},
                "model_class_name": "ClipOnnx",
            }
        },
    )

    return gateway


def test_model_add_loads_core_family_version_zero_instead_of_a_stub(
    legacy_client, project_lookups
):
    gateway = _clip_zero_gateway()
    client = legacy_client(gateway)

    response = client.post("/model/add", json={"model_id": "clip/0", "api_key": "k"})

    assert response.status_code == 200, response.text
    assert _route_typing(client, "clip/0") == EMBEDDING
    assert ("load", "clip/0", "k") in gateway.calls
    assert project_lookups == []


def test_catch_all_types_core_family_version_zero_as_the_family(
    legacy_client, project_lookups
):
    gateway = _clip_zero_gateway()

    response = legacy_client(gateway).post(
        "/clip/0?api_key=k", content=base64.b64encode(_jpeg()), headers=FORM_HEADERS
    )

    assert response.status_code == 501, response.text
    assert response.json() == {
        "message": "No response translation for task type 'embedding'."
    }
    assert project_lookups == []


def test_core_family_route_serves_version_zero(legacy_client, project_lookups):
    gateway = _clip_zero_gateway()

    response = legacy_client(gateway).post(
        "/clip/embed_image",
        json={"image": _image(), "clip_version_id": "0", "api_key": "k"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["embeddings"] == [[0.5, 0.5]]
    assert project_lookups == []


def test_embeddings_route_serves_core_family_version_zero(
    legacy_client, project_lookups
):
    gateway = _clip_zero_gateway()

    response = legacy_client(gateway).post(
        "/infer/embeddings",
        json={"model_id": "clip/0", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert response.json()["embedding_info"]["model_id"] == "clip/0"
    assert [call[1:3] for call in _infer_calls(gateway)] == [
        ("clip/0", "embed_images_with_info")
    ]
    assert project_lookups == []


@pytest.mark.parametrize("cache_auth, status", [(True, 404), (False, 200)])
def test_core_model_id_unknown_to_the_platform_is_refused_under_cache_auth(
    legacy_client, monkeypatch, cache_auth, status
):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", cache_auth)
    gateway = FakeGateway(
        predictions={("clip/ViT-B-16", "embed_images"): np.array([[0.5, 0.5]])},
        model_info={"clip/ViT-B-16": {"actions": {"embed_images": {}}}},
    )

    response = legacy_client(gateway).post(
        "/clip/embed_image", json={"image": _image(), "api_key": "k"}
    )

    assert response.status_code == status, response.text
    assert bool(_infer_calls(gateway)) is not cache_auth
