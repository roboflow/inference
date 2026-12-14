import asyncio
import base64
import io
import threading

import numpy as np
import pytest
from PIL import Image

from inference_server.legacy import common
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import (
    _OWLV2_MODEL_ID,
    _SAM3_3D_BODY,
    _det,
    _owlv2_body,
    _owlv2_client,
    _sam3_3d_client,
)


def _noise_png_b64(side):
    pixels = np.random.default_rng(0).integers(0, 255, (side, side, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _record_threads(monkeypatch, module, name, sink):
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        sink.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)


def test_few_shot_repack_and_render_run_off_the_event_loop(monkeypatch, fake_stat):
    from inference_server.legacy import router

    loop_threads = []
    repack_threads = []
    render_threads = []
    detections = _det()
    detections.image_metadata = {"class_names": ["cat"]}

    def prediction(image, params):
        loop_threads.append(threading.get_ident())
        return detections

    gw = FakeGateway(
        predictions={(_OWLV2_MODEL_ID, "infer_with_reference_examples"): prediction},
        model_info={
            _OWLV2_MODEL_ID: {"actions": {"infer_with_reference_examples": {}}}
        },
    )
    _record_threads(
        monkeypatch, router, "repack_object_detection_response", repack_threads
    )
    _record_threads(monkeypatch, router, "render_visualization", render_threads)
    client = _owlv2_client(monkeypatch, fake_stat, gw)

    response = client.post("/owlv2/infer", json=_owlv2_body(visualize_predictions=True))

    assert response.status_code == 200, response.text
    assert repack_threads and render_threads
    assert set(repack_threads + render_threads).isdisjoint(loop_threads)


def _loop_thread_of_load(images):
    seen = {}

    async def run():
        seen["loop"] = threading.get_ident()
        return await common.load_request_images(images, ndarray_ok=False)

    asyncio.run(run())
    return seen["loop"]


def test_large_base64_image_is_decoded_off_the_event_loop(monkeypatch):
    threads = []
    _record_threads(monkeypatch, common, "_decode_base64", threads)
    value = _noise_png_b64(400)
    assert len(value) > 400_000

    loop_thread = _loop_thread_of_load([{"type": "base64", "value": value}])

    assert threads and loop_thread not in threads


def test_small_base64_image_is_decoded_inline(monkeypatch):
    threads = []
    _record_threads(monkeypatch, common, "_decode_base64", threads)
    value = _noise_png_b64(8)

    loop_thread = _loop_thread_of_load([{"type": "base64", "value": value}])

    assert threads == [loop_thread]


@pytest.mark.parametrize("where", ["query", "header", "body"])
def test_sam3_3d_stub_resolves_the_key_like_other_routes(monkeypatch, where):
    from inference_server.legacy.bridge import LegacyModelBridge

    seen = []

    async def record(self, model_id, api_key):
        seen.append(api_key)

    monkeypatch.setattr(LegacyModelBridge, "record_model_access", record)
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_API_KEY_FROM_HEADERS", True
    )
    client = _sam3_3d_client(monkeypatch)
    headers = {"Authorization": "Bearer header-key"}
    body = dict(_SAM3_3D_BODY, api_key="body-key")

    if where == "query":
        client.post("/sam3_3d/infer?api_key=query-key", json=body, headers=headers)
        expected = "query-key"
    elif where == "header":
        client.post("/sam3_3d/infer", json=body, headers=headers)
        expected = "header-key"
    else:
        client.post("/sam3_3d/infer", json=body)
        expected = "body-key"

    assert seen == [expected]
