from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.usage.test_request_hook import (
    _det,
    _image,
    _model_row,
    _request_row,
)


def test_grounding_dino_image_list_is_recorded_as_a_failed_model_call(
    usage_client, usage_collector, fake_stat
):
    fake_stat["grounding_dino/default"] = ("object-detection", "infer")
    gateway = FakeGateway(
        predictions={("grounding_dino/default", "infer"): _det()},
        model_info={"grounding_dino/default": {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/grounding_dino/infer",
        json={"image": [_image(), _image()], "text": ["cat"], "api_key": "k"},
    )

    assert response.status_code == 400, response.text
    request = _request_row(usage_collector)
    assert request["error_type"] == "InvalidImageTypeDeclared"
    model = _model_row(usage_collector)
    assert model["resource_id"] == "grounding_dino/default"
    assert model["frames"] == 2
    assert model["error_type"] == "InvalidImageTypeDeclared"
    assert model["resource_details"]["error"].startswith("InvalidImageTypeDeclared: ")
