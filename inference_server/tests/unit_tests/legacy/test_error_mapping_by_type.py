import asyncio
import base64
import concurrent.futures
import io
import json
import threading
from unittest.mock import AsyncMock

import pytest
from PIL import Image

import inference_server.app as app_mod
from inference_server.errors import ServerBusyError
from inference_server.legacy.bridge import LoopBridge
from inference_server.legacy.errors import legacy_error_response, server_error_status
from tests.unit_tests.legacy.conftest import FakeGateway

INTERNAL_ERROR = {"message": "Internal error."}
INFERENCE_TIMEOUT = {"message": "Timed out waiting for inference result."}
SERVER_BUSY = {"message": "Server is at its concurrent request limit - retry request."}
MALFORMED_BASE64 = {
    "message": "Could not load input image. Cause: Malformed base64 input image."
}


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (7, 5)).save(buffer, format="PNG")

    return buffer.getvalue()


def _post_image(client, data: bytes):
    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": base64.b64encode(data).decode()},
        },
    )

    return response


def _raising(error):
    def _raise(image, params):
        raise error

    return _raise


async def _expired_wait():
    await asyncio.wait_for(asyncio.sleep(1), 0.01)


def _deadline_error() -> TimeoutError:
    with pytest.raises(TimeoutError) as raised:
        asyncio.run(_expired_wait())

    return raised.value


@pytest.mark.parametrize(
    "data",
    [
        b"\x93NUMPY",
        b"\x93NUMPY\x01\x00\x10\x00not a header...\n",
        b"\x93NUMPY\x01\x00\x17\x00{'descr': '<u1'}      \n",
        b"\x93NUMPY\x01\x00\x02\x00{\n",
        b"\x93NUMPY\x01\x00\x17\x00{1: 0, 'descr': '<u1'}\n",
    ],
    ids=[
        "truncated-magic",
        "unparsable-header",
        "header-without-shape",
        "unclosed-header",
        "mixed-key-types",
    ],
)
def test_malformed_npy_header_answers_the_image_load_error(
    legacy_client, fake_stat, data
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway()

    response = _post_image(legacy_client(gateway), data)

    assert response.status_code == 400
    assert response.json() == MALFORMED_BASE64
    assert [call for call in gateway.calls if call[0] == "infer"] == []


def test_server_busy_answer_does_not_echo_the_error_text():
    response = legacy_error_response(
        ServerBusyError("No free SHM slots (pool size=8) on /dev/shm/pool-3")
    )

    assert response.status_code == 503
    assert json.loads(response.body) == SERVER_BUSY
    assert response.headers["retry-after"] == "1"


def test_builtin_timeout_error_is_an_internal_error():
    error = TimeoutError("timed out")

    response = legacy_error_response(error)

    assert response.status_code == 500
    assert json.loads(response.body) == INTERNAL_ERROR
    assert server_error_status(error) == 500


def test_asyncio_deadline_is_an_inference_timeout():
    error = _deadline_error()

    response = legacy_error_response(error)

    assert response.status_code == 504
    assert json.loads(response.body) == INFERENCE_TIMEOUT
    assert server_error_status(error) == 504


@pytest.mark.parametrize(
    "error,status_code,body",
    [
        (TimeoutError("timed out"), 500, INTERNAL_ERROR),
        (_deadline_error(), 504, INFERENCE_TIMEOUT),
    ],
    ids=["model-socket-timeout", "inference-deadline"],
)
def test_infer_route_maps_timeouts_by_origin(
    legacy_client, fake_stat, error, status_code, body
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway(predictions={("ds/1", "infer"): _raising(error)})

    response = _post_image(legacy_client(gateway), _png())

    assert response.status_code == status_code
    assert response.json() == body


@pytest.fixture
def background_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def test_loop_bridge_passes_a_timeout_raised_by_the_coroutine_as_an_internal_error(
    background_loop,
):
    async def _socket_timeout():
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError) as raised:
        LoopBridge(background_loop).run(_socket_timeout(), 5)

    assert legacy_error_response(raised.value).status_code == 500


def test_loop_bridge_wait_expiry_is_an_inference_timeout(background_loop):
    async def _never_finishes():
        await asyncio.sleep(60)

    with pytest.raises(TimeoutError) as raised:
        LoopBridge(background_loop).run(_never_finishes(), 0.05)

    assert legacy_error_response(raised.value).status_code == 504
    assert server_error_status(raised.value) == 504


class _CompletesAfterExpiry(concurrent.futures.Future):
    def result(self, timeout=None):
        if timeout is not None and not self.done():
            self.set_result("late")
            raise TimeoutError()
        return super().result(timeout)


def test_loop_bridge_wait_expiry_stays_an_inference_timeout_when_the_call_completes_right_after(
    monkeypatch,
):
    future = _CompletesAfterExpiry()
    real_wait = concurrent.futures.wait

    def _submit(coro, loop):
        coro.close()
        return future

    def _wait_then_complete(futures, timeout=None, **kwargs):
        outcome = real_wait(futures, timeout, **kwargs)
        if not future.done():
            future.set_result("late")
        return outcome

    async def _never_finishes():
        await asyncio.sleep(60)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", _submit)
    monkeypatch.setattr(concurrent.futures, "wait", _wait_then_complete)

    with pytest.raises(TimeoutError) as raised:
        LoopBridge(object()).run(_never_finishes(), 0.01)

    assert legacy_error_response(raised.value).status_code == 504


def test_v2_multipart_without_boundary_answers_400(
    legacy_client, fake_stat, monkeypatch
):
    monkeypatch.setattr(
        app_mod, "validate_api_key", AsyncMock(return_value=(True, "ws-1"))
    )
    fake_stat["ds/1"] = ("object-detection", "infer")

    response = legacy_client(FakeGateway()).post(
        "/v2/models/infer?model_id=ds/1",
        headers={"Authorization": "Bearer k", "Content-Type": "multipart/form-data"},
        content=b"image=x",
    )

    assert response.status_code == 400, response.text
