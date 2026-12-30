from unittest import mock
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
import requests_mock

from inference_server import configuration as server_configuration
from inference_server.active_learning import core
from inference_server.active_learning.core import execute_datapoint_registration
from inference_server.workflows import host
from inference_server.workflows.host import RoboflowAPIImageUploadUncertainError

DUPLICATE = {"json": {"duplicate": True, "id": "xxx"}}
READ_TIMEOUT = {"exc": requests.exceptions.ReadTimeout}
PREDICTION = {
    "image": {"width": 8, "height": 6},
    "predictions": [{"x": 4.0, "y": 3.0, "width": 2.0, "height": 2.0}],
}


@pytest.fixture(autouse=True)
def _platform(monkeypatch):
    monkeypatch.setattr(host, "_sleep", lambda _: None)
    monkeypatch.setattr(server_configuration, "LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        server_configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True
    )
    monkeypatch.setattr(
        server_configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 3
    )


def _register(prediction, persist_predictions, prediction_type="object-detection"):
    configuration = MagicMock()
    configuration.max_image_size = None
    configuration.jpeg_compression_level = 75
    configuration.dataset_id = "ds"
    configuration.persist_predictions = persist_predictions
    configuration.tags = []
    configuration.strategies_tags = {"s": []}
    configuration.strategies_limits = {"s": []}
    configuration.model_id = "ds/1"
    execute_datapoint_registration(
        cache=MagicMock(),
        matching_strategies=["s"],
        image=np.zeros((6, 8, 3), dtype=np.uint8),
        prediction=prediction,
        prediction_type=prediction_type,
        configuration=configuration,
        api_key="k",
        batch_name="b",
        platform_client=host.PLATFORM_CLIENT,
    )


@mock.patch.object(core, "return_strategy_credit")
@mock.patch.object(core, "use_credit_of_matching_strategy", return_value="s")
def test_retried_upload_that_comes_back_duplicate_is_uncertain_when_an_annotation_follows(
    _credit, return_credit_mock
):
    with requests_mock.Mocker() as mocker:
        mocker.post(requests_mock.ANY, [READ_TIMEOUT, DUPLICATE])

        with pytest.raises(RoboflowAPIImageUploadUncertainError):
            _register(dict(PREDICTION), persist_predictions=True)

    assert mocker.call_count == 2
    return_credit_mock.assert_called_once()


@mock.patch.object(core, "return_strategy_credit")
@mock.patch.object(core, "use_credit_of_matching_strategy", return_value="s")
def test_retried_duplicate_without_an_annotation_only_returns_the_credit(
    _credit, return_credit_mock
):
    with requests_mock.Mocker() as mocker:
        mocker.post(requests_mock.ANY, [READ_TIMEOUT, DUPLICATE])

        _register(dict(PREDICTION), persist_predictions=False)

    assert mocker.call_count == 2
    return_credit_mock.assert_called_once()


@mock.patch.object(core, "return_strategy_credit")
@mock.patch.object(core, "use_credit_of_matching_strategy", return_value="s")
def test_multi_label_timeout_then_duplicate_does_not_stop_the_next_image(
    _credit, return_credit_mock
):
    multi_label = {
        "image": {"width": 8, "height": 6},
        "predictions": {"cat": {"confidence": 0.5}},
        "predicted_classes": ["cat"],
    }
    uploaded = {"json": {"success": True, "id": "next"}}
    with requests_mock.Mocker() as mocker:
        mocker.post(requests_mock.ANY, [READ_TIMEOUT, DUPLICATE, uploaded])

        _register(multi_label, True, prediction_type="classification")
        _register(dict(PREDICTION), True)

    assert mocker.call_count == 4
    return_credit_mock.assert_called_once()
