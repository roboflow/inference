from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import _det, _image


def test_grounding_dino_rejects_image_list_after_resolving_the_model(
    legacy_client, fake_stat
):
    gw = FakeGateway(
        predictions={("grounding_dino/default", "infer"): _det()},
        model_info={"grounding_dino/default": {"actions": {"infer": {}}}},
    )
    r = legacy_client(gw).post(
        "/grounding_dino/infer",
        json={"image": [_image(), _image()], "text": ["cat"]},
    )
    assert r.status_code == 400, r.text
    assert r.json() == {
        "message": "Could not load input image. Cause: NumPy image type is not "
        "supported in this configuration of `inference`."
    }
    assert not [c for c in gw.calls if c[0] == "infer"]


def test_grounding_dino_image_list_is_rejected_after_the_model_is_ensured(
    legacy_client, fake_stat
):
    fake_stat["grounding_dino/default"] = ("object-detection", "infer")
    gw = FakeGateway(
        predictions={("grounding_dino/default", "infer"): _det()},
        model_info={"grounding_dino/default": {"actions": {"infer": {}}}},
    )
    r = legacy_client(gw).post(
        "/grounding_dino/infer",
        json={"image": [_image(), _image()], "text": ["cat"]},
    )
    assert r.status_code == 400, r.text
    assert "grounding_dino/default" in [
        c[1] for c in gw.calls if c[0] in ("ensure_loaded", "load")
    ]


def test_grounding_dino_unresolvable_model_wins_over_the_image_list(
    legacy_client, fake_stat
):
    from inference_models.errors import UnauthorizedModelAccessError

    fake_stat["grounding_dino/default"] = UnauthorizedModelAccessError(
        message="grounding_dino/default", help_url=""
    )
    gw = FakeGateway()
    r = legacy_client(gw).post(
        "/grounding_dino/infer",
        json={"image": [_image(), _image()], "text": ["cat"]},
    )
    assert r.status_code == 401, r.text
    assert "NumPy" not in r.text


def test_grounding_dino_empty_image_list_is_rejected_like_a_list(
    legacy_client, fake_stat
):
    gw = FakeGateway(
        predictions={("grounding_dino/default", "infer"): _det()},
        model_info={"grounding_dino/default": {"actions": {"infer": {}}}},
    )
    r = legacy_client(gw).post(
        "/grounding_dino/infer", json={"image": [], "text": ["cat"]}
    )
    assert r.status_code == 400, r.text
    assert r.json()["message"].startswith("Could not load input image. Cause: NumPy")
