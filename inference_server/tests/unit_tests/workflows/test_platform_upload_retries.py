import re

import pytest
import requests
import requests_mock
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
)

from inference_server import configuration
from inference_server.workflows import host as workflows_host
from inference_server.workflows.host import RoboflowAPIImageUploadUncertainError

UPLOAD_URL = re.compile(r"/dataset/ds/upload")
ANNOTATE_URL = re.compile(r"/dataset/ds/annotate/rf")
DUPLICATE = {"json": {"duplicate": True, "id": "xxx"}}
UPLOADED = {"json": {"success": True, "id": "xxx"}}
READ_TIMEOUT = {"exc": requests.exceptions.ReadTimeout}


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(workflows_host, "_sleep", recorded.append)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 3)
    monkeypatch.setattr(
        configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL", 1
    )
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)

    return recorded


def _register(annotation_follows=False):
    return workflows_host.PLATFORM_CLIENT.register_image_at_roboflow(
        api_key="k",
        dataset_id="ds",
        local_image_id="img",
        image_bytes=b"x",
        batch_name="b",
        annotation_follows=annotation_follows,
    )


def _annotate():
    return workflows_host.PLATFORM_CLIENT.annotate_image_at_roboflow(
        api_key="k",
        dataset_id="ds",
        local_image_id="img",
        roboflow_image_id="rf",
        annotation_content="{}",
        annotation_file_type="json",
    )


def test_image_upload_is_retried_on_a_listed_status(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(UPLOAD_URL, [{"status_code": 503}, UPLOADED])

        response = _register()

    assert response == {"success": True, "id": "xxx"}
    assert mocker.call_count == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 1


def test_image_upload_is_not_retried_on_an_unlisted_status(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(UPLOAD_URL, [{"status_code": 500}, UPLOADED])

        with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
            _register()

    assert mocker.call_count == 1
    assert sleeps == []


def test_image_upload_gives_up_after_the_configured_number_of_tries(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(UPLOAD_URL, status_code=503)

        with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
            _register()

    assert mocker.call_count == 3
    assert len(sleeps) == 2


@pytest.mark.parametrize("retry_connection_errors, calls", [(False, 1), (True, 2)])
def test_image_upload_retries_a_timeout_only_when_the_setting_is_on(
    sleeps, monkeypatch, retry_connection_errors, calls
):
    monkeypatch.setattr(
        configuration,
        "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API",
        retry_connection_errors,
    )
    with requests_mock.Mocker() as mocker:
        mocker.post(UPLOAD_URL, [READ_TIMEOUT, UPLOADED])

        if retry_connection_errors:
            _register()
        else:
            with pytest.raises(RoboflowAPITimeoutError):
                _register()

    assert mocker.call_count == calls


def test_image_upload_cut_short_is_not_retried(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(
            UPLOAD_URL, [{"exc": requests.exceptions.ChunkedEncodingError}, UPLOADED]
        )

        with pytest.raises(requests.exceptions.ChunkedEncodingError):
            _register()

    assert mocker.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "first_attempt_fails, annotation_follows, expect_error",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_duplicate_after_a_failed_try_is_uncertain_when_an_annotation_follows(
    sleeps, monkeypatch, first_attempt_fails, annotation_follows, expect_error
):
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)
    answers = [READ_TIMEOUT, DUPLICATE] if first_attempt_fails else [DUPLICATE]
    with requests_mock.Mocker() as mocker:
        mocker.post(UPLOAD_URL, answers)

        if expect_error:
            with pytest.raises(
                RoboflowAPIImageUploadUncertainError,
                match="may already have been uploaded .* ReadTimeout",
            ):
                _register(annotation_follows=annotation_follows)
        else:
            response = _register(annotation_follows=annotation_follows)
            assert response == {"duplicate": True, "id": "xxx"}


def test_annotation_upload_is_retried_on_a_listed_status(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(ANNOTATE_URL, [{"status_code": 503}, {"json": {"success": True}}])

        response = _annotate()

    assert response == {"success": True}
    assert mocker.call_count == 2
    assert len(sleeps) == 1


def test_annotation_upload_is_not_retried_on_an_unlisted_status(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(ANNOTATE_URL, [{"status_code": 500}, {"json": {"success": True}}])

        with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
            _annotate()

    assert mocker.call_count == 1


def test_annotation_upload_timeout_without_the_setting_is_one_try(sleeps):
    with requests_mock.Mocker() as mocker:
        mocker.post(ANNOTATE_URL, [READ_TIMEOUT, {"json": {"success": True}}])

        with pytest.raises(RoboflowAPITimeoutError):
            _annotate()

    assert mocker.call_count == 1
