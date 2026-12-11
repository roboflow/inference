import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_model_manager.hash_namespacing import namespace_client_hash_id
from inference_models.errors import ModelInputError
from inference_server import configuration
from inference_server.errors import error_response
from tests.unit_tests.legacy.conftest import FakeGateway

API_KEY = "k"
IMAGE_ID = "a"
EXPIRED_URL = "https://images.example.com/expired.jpg"
HELP_URL = "https://inference-models.roboflow.com/errors/input-validation/"
SAM2_MISS_MESSAGE = (
    "Attempted to use SAM model segment_images(...) method providing `image_hashes` "
    "for which no embeddings were found in the cache. This may be an effect of cache "
    "expiry or invalid integration."
)
SAM3_MISS_MESSAGE = (
    "Attempted to use SAM3 model segment_with_visual_prompts(...) method providing "
    "`image_hashes` for which no embeddings were found in the cache. This may be an "
    "effect of cache expiry or invalid integration."
)
OTHER_INPUT_ERROR = "mask_input batch size mismatch"
PROBE_S = 0.5
IMAGE_LOAD_S = 0.25
MODEL_S = 2.0
EMPTY_IMAGE = {"type": "base64", "value": ""}
EXPIRED_IMAGE = {"type": "url", "value": EXPIRED_URL}
EMPTY_IMAGE_ERROR = "Could not load input image. Cause: Empty image payload."
URL_IMAGE_ERROR = (
    "Could not load input image. Cause: Data pointed by URL could not be decoded "
    "into image."
)
ROUTES = {
    "sam2": ("/sam2/segment_image", "sam2/hiera_large", "segment", SAM2_MISS_MESSAGE),
    "sam3": (
        "/sam3/visual_segment",
        "sam3/sam3_interactive",
        "segment_with_visual_prompts",
        SAM3_MISS_MESSAGE,
    ),
}


def _image():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return {"type": "base64", "value": base64.b64encode(buffer.getvalue()).decode()}


def _prediction():
    masks = np.full((1, 3, 6, 8), -1.0, dtype=np.float32)
    masks[0, 1, 1:4, 1:5] = 1.0
    logits = np.zeros((1, 3, 256, 256), dtype=np.float32)
    scores = np.array([[0.2, 0.9, 0.1]])

    return SimpleNamespace(masks=masks, scores=scores, logits=logits)


def _input_error(message, *, wire):
    error = ModelInputError(message=message, help_url=HELP_URL)
    if wire == "worker":
        return ValueError(str(error))

    try:
        raise ValueError(str(error)) from error
    except ValueError as raised:
        return raised


class CachingGateway(FakeGateway):
    def __init__(self, model_id, action, miss_message, *, wire="in_process"):
        super().__init__(model_info={model_id: {"actions": {action: {}}}})
        self.miss_message = miss_message
        self.wire = wire
        self.cached_hashes: set = set()
        self.probe_error = None
        self.clock = FakeClock()

    async def infer(
        self,
        *,
        model_id,
        image=None,
        action=None,
        instance="",
        params=None,
        request=None,
    ):
        self.calls.append(("infer", model_id, action, params, image))
        self.clock.advance(PROBE_S if image is None else MODEL_S)
        if self.probe_error is not None:
            raise _input_error(self.probe_error, wire=self.wire)

        image_hashes = params.get("image_hashes") or []
        if image is None and not set(image_hashes) <= self.cached_hashes:
            raise _input_error(self.miss_message, wire=self.wire)

        self.cached_hashes.update(image_hashes)

        return [_prediction()]


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture(autouse=True)
def _local_sam3(monkeypatch):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    monkeypatch.setattr(configuration, "OFFLINE_MODE", False)
    monkeypatch.setattr(configuration, "DISABLE_INFERENCE_CACHE", False)


@pytest.fixture
def image_loads(monkeypatch):
    from inference_server.legacy import router

    calls = []
    load_request_images = router.load_request_images

    async def _load(images, **kwargs):
        calls.append(images)
        payloads = await load_request_images(images, **kwargs)

        return payloads

    monkeypatch.setattr(router, "load_request_images", _load)

    return calls


@pytest.fixture
def url_fetches(monkeypatch):
    calls = []

    async def _fetch(urls, destination_policy=None):
        calls.append(urls)
        failure = error_response(502, "URL_FETCH_FAILED", "fetching image URL failed")

        return None, failure

    monkeypatch.setattr("inference_server.legacy.common.fetch_images_from_urls", _fetch)

    return calls


@pytest.fixture
def inference_samples(monkeypatch):
    from inference_server import prometheus

    samples = []

    def _record(model_id, response_times, error):
        samples.append((model_id, len(response_times), error))

    monkeypatch.setattr(prometheus, "record_inference", _record)

    return samples


def _gateway(route_name, *, wire="in_process", cached=False):
    _, model_id, action, miss_message = ROUTES[route_name]
    gateway = CachingGateway(model_id, action, miss_message, wire=wire)
    if cached:
        gateway.cached_hashes.add(namespace_client_hash_id(IMAGE_ID, API_KEY))

    return gateway


def _post(usage_client, gateway, route_name, image, **extra):
    path = ROUTES[route_name][0]
    body = {
        "image": image,
        "image_id": IMAGE_ID,
        "api_key": API_KEY,
        "prompts": {"prompts": [{"points": [{"x": 1, "y": 1, "positive": True}]}]},
        **extra,
    }

    response = usage_client(gateway).post(path, json=body)

    return response


def _infer_images(gateway):
    images = [call[4] for call in gateway.calls if call[0] == "infer"]

    return images


def _model_rows(usage_collector):
    rows = [row for row in usage_collector.rows if row["category"] == "model"]

    return rows


def _bucket_frames(row):
    frames = {
        bucket: values["processed_frames"]
        for bucket, values in row["megapixel_buckets"].items()
    }

    return frames


@pytest.mark.parametrize("route_name", list(ROUTES))
@pytest.mark.parametrize("image", [EMPTY_IMAGE, EXPIRED_IMAGE])
def test_cache_hit_answers_from_the_cache_without_loading_the_image(
    usage_client,
    usage_collector,
    fake_stat,
    image_loads,
    url_fetches,
    inference_samples,
    route_name,
    image,
):
    gateway = _gateway(route_name, cached=True)

    response = _post(usage_client, gateway, route_name, image)

    assert response.status_code == 200, response.text
    assert response.json()["predictions"]
    assert image_loads == []
    assert url_fetches == []
    assert _infer_images(gateway) == [None]
    (row,) = _model_rows(usage_collector)
    assert row["frames"] == 1
    assert row["api_key"] == API_KEY
    assert row.get("error_type") is None
    assert _bucket_frames(row) == {"unknown": 1}
    assert [sample[2] for sample in inference_samples] == [False]


@pytest.mark.parametrize("route_name", list(ROUTES))
@pytest.mark.parametrize("wire", ["in_process", "worker"])
def test_cache_miss_loads_the_image_and_serves_it(
    usage_client,
    usage_collector,
    fake_stat,
    image_loads,
    inference_samples,
    route_name,
    wire,
):
    gateway = _gateway(route_name, wire=wire)

    response = _post(usage_client, gateway, route_name, _image())

    assert response.status_code == 200, response.text
    assert len(image_loads) == 1
    images = _infer_images(gateway)
    assert images[0] is None
    assert images[1] is not None
    assert gateway.cached_hashes == {namespace_client_hash_id(IMAGE_ID, API_KEY)}
    (row,) = _model_rows(usage_collector)
    assert row["frames"] == 1
    assert row.get("error_type") is None
    assert _bucket_frames(row) == {"0-0.25": 1}
    assert [sample[2] for sample in inference_samples] == [False]


@pytest.mark.parametrize("route_name", list(ROUTES))
@pytest.mark.parametrize(
    "image,message",
    [(EMPTY_IMAGE, EMPTY_IMAGE_ERROR), (EXPIRED_IMAGE, URL_IMAGE_ERROR)],
)
def test_cache_miss_with_an_unloadable_image_answers_the_image_error(
    usage_client,
    usage_collector,
    fake_stat,
    url_fetches,
    route_name,
    image,
    message,
):
    gateway = _gateway(route_name)

    response = _post(usage_client, gateway, route_name, image)

    assert response.status_code == 400, response.text
    assert response.json() == {"message": message}
    assert _infer_images(gateway) == [None]
    (row,) = _model_rows(usage_collector)
    assert row["frames"] == 1
    assert row["error_type"] == "InputImageLoadError"


@pytest.mark.parametrize("route_name", list(ROUTES))
@pytest.mark.parametrize("wire", ["in_process", "worker"])
def test_other_model_input_error_on_the_probe_is_not_a_cache_miss(
    usage_client,
    usage_collector,
    fake_stat,
    image_loads,
    route_name,
    wire,
):
    gateway = _gateway(route_name, wire=wire)
    gateway.probe_error = OTHER_INPUT_ERROR

    response = _post(usage_client, gateway, route_name, EMPTY_IMAGE)

    assert response.status_code == 400, response.text
    assert OTHER_INPUT_ERROR in response.json()["message"]
    assert image_loads == []
    assert _infer_images(gateway) == [None]
    (row,) = _model_rows(usage_collector)
    assert row["frames"] == 1
    assert row["error_type"] == "ModelInputError"


@pytest.mark.parametrize("route_name", list(ROUTES))
def test_segment_without_image_id_still_loads_the_image_first(
    usage_client, usage_collector, fake_stat, image_loads, route_name
):
    gateway = _gateway(route_name)
    path = ROUTES[route_name][0]

    response = usage_client(gateway).post(
        path, json={"image": EMPTY_IMAGE, "api_key": API_KEY}
    )

    assert response.status_code == 400, response.text
    assert response.json() == {"message": EMPTY_IMAGE_ERROR}
    assert len(image_loads) == 1
    assert _infer_images(gateway) == []
    (row,) = _model_rows(usage_collector)
    assert row["error_type"] == "InputImageLoadError"


@pytest.mark.parametrize("route_name", list(ROUTES))
@pytest.mark.parametrize(
    "cached,image_id,duration",
    [
        (True, IMAGE_ID, PROBE_S),
        (False, IMAGE_ID, PROBE_S + IMAGE_LOAD_S + MODEL_S),
        (False, None, MODEL_S),
    ],
)
def test_model_row_duration_covers_the_cache_probe_and_the_image_load(
    usage_client,
    usage_collector,
    fake_stat,
    monkeypatch,
    route_name,
    cached,
    image_id,
    duration,
):
    from inference_server.legacy import router

    gateway = _gateway(route_name, cached=cached)
    monkeypatch.setattr("time.perf_counter", gateway.clock)
    load_request_images = router.load_request_images

    async def _load(images, **kwargs):
        gateway.clock.advance(IMAGE_LOAD_S)
        payloads = await load_request_images(images, **kwargs)

        return payloads

    monkeypatch.setattr(router, "load_request_images", _load)

    response = _post(usage_client, gateway, route_name, _image(), image_id=image_id)

    assert response.status_code == 200, response.text
    (row,) = _model_rows(usage_collector)
    assert row["execution_duration"] == pytest.approx(duration)
    durations = [
        values["execution_duration"] for values in row["megapixel_buckets"].values()
    ]
    assert durations == [pytest.approx(duration)]


@pytest.fixture
def sam3_keys(usage_client, key_gated_stat, monkeypatch):
    key_gated_stat.task_type = "instance-segmentation"
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", True
    )
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")

    return key_gated_stat


@pytest.mark.parametrize("cached", [True, False])
def test_sam3_probe_and_fallback_use_the_route_keys(
    usage_client, usage_collector, sam3_keys, cached
):
    gateway = _gateway("sam3")
    if cached:
        gateway.cached_hashes.add(namespace_client_hash_id(IMAGE_ID, "body-key"))

    response = _post(usage_client, gateway, "sam3", _image(), api_key="body-key")

    assert response.status_code == 200, response.text
    infers = [call for call in gateway.calls if call[0] == "infer"]
    assert len(infers) == (1 if cached else 2)
    assert {tuple(call[3]["image_hashes"]) for call in infers} == {
        (namespace_client_hash_id(IMAGE_ID, "body-key"),)
    }
    loads = [call for call in gateway.calls if call[0] == "ensure_loaded"]
    assert {call[2] for call in loads} == {"env-key"}
    assert [model_id for model_id, _ in sam3_keys.calls] == ["sam3/sam3_interactive"]
    assert [api_key for _, api_key in sam3_keys.calls] == [None]
    rows = {
        category: [
            row["api_key"]
            for row in usage_collector.rows
            if row["category"] == category
        ]
        for category in ("request", "model")
    }
    assert rows == {"request": ["body-key"], "model": ["body-key"]}
