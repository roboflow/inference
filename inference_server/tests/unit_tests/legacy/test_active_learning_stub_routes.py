import pytest

from inference_server import configuration
from tests.unit_tests.legacy.test_active_learning_registration import (  # noqa: F401
    FORM_HEADERS,
    _gateway,
    _image,
    _png_b64,
    _settle,
    active_learning,
)
from tests.unit_tests.legacy.test_router_stub_models import (  # noqa: F401
    _reset_stub_cache,
    fake_platform,
)


@pytest.mark.parametrize(
    "path",
    [
        "/infer/object_detection",
        "/infer/instance_segmentation",
        "/infer/classification",
    ],
)
def test_stub_model_on_a_dedicated_route_registers_the_request(
    legacy_client, fake_stat, fake_platform, active_learning, path
):
    client = legacy_client(_gateway())

    response = client.post(
        path, json={"model_id": "ds/0", "api_key": "k", "image": _image()}
    )
    _settle()

    assert response.status_code == 200, response.text
    assert response.json()["is_stub"] is True
    assert len(active_learning.calls) == 1
    call = active_learning.calls[0]
    assert len(call.images) == 1
    assert call.prediction_type == "object-detection"
    assert call.predictions[0]["is_stub"] is True
    assert call.middleware.model_id == "ds/0"
    assert call.middleware.target_dataset == "ds"


def test_stub_model_on_the_catch_all_route_registers_the_request(
    legacy_client, fake_stat, fake_platform, active_learning
):
    client = legacy_client(_gateway())

    response = client.post("/ds/0?api_key=k", content=_png_b64(), headers=FORM_HEADERS)
    _settle()

    assert response.status_code == 200, response.text
    assert response.json()["is_stub"] is True
    assert len(active_learning.calls) == 1
    assert active_learning.calls[0].middleware.model_id == "ds/0"


def test_stub_model_respects_disabled_active_learning(
    legacy_client, fake_stat, fake_platform, active_learning
):
    client = legacy_client(_gateway())

    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": "ds/0",
            "api_key": "k",
            "image": _image(),
            "disable_active_learning": True,
        },
    )

    assert response.status_code == 200, response.text
    assert active_learning.submitted == []


def test_stub_model_with_an_unloadable_image_still_answers(
    legacy_client, fake_stat, fake_platform, active_learning
):
    client = legacy_client(_gateway())

    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": "ds/0",
            "api_key": "k",
            "image": {"type": "base64", "value": "AAAA"},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["is_stub"] is True
    assert active_learning.submitted == []


def _count_image_loads(monkeypatch):
    from inference_server.legacy import router as router_module

    loads = []
    real = router_module.load_request_images

    async def counting(*args, **kwargs):
        loads.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(router_module, "load_request_images", counting)

    return loads


def _post_stub(client):
    return client.post(
        "/infer/object_detection",
        json={"model_id": "ds/0", "api_key": "k", "image": _image()},
    )


def test_stub_request_of_a_known_inactive_project_loads_no_image(
    legacy_client, fake_stat, fake_platform, active_learning, monkeypatch
):
    active_learning.inactive_keys.add("k")
    client = legacy_client(_gateway())
    loads = _count_image_loads(monkeypatch)

    first = _post_stub(client)
    _settle()
    loaded_for_the_first = len(loads)
    second = _post_stub(client)

    assert first.status_code == second.status_code == 200
    assert loaded_for_the_first == 1
    assert len(loads) == 1
    assert active_learning.calls == []


def test_stub_request_loads_no_image_without_a_registrar(
    legacy_client, fake_stat, fake_platform, active_learning, monkeypatch
):
    monkeypatch.setattr(configuration, "ACTIVE_LEARNING_ENABLED", False)
    client = legacy_client(_gateway())
    loads = _count_image_loads(monkeypatch)

    response = _post_stub(client)

    assert response.status_code == 200
    assert loads == []
