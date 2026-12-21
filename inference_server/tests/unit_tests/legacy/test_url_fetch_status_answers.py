import pytest

from inference_server.framework.input_parsers.url_fetch import (
    DestinationPolicy,
    fetch_images_from_urls,
    fetch_to_sink,
)
from tests.unit_tests.legacy.test_url_fetch_translation import (
    PREFIX,
    URL_FETCH,
    A,
    _configure,
    _jpeg,
    _post_urls,
    _Session,
)
from tests.unit_tests.test_v2_infer_input import _FakeResp


@pytest.mark.parametrize("status", [201, 202, 203, 206, 300, 305])
def test_non_200_success_status_with_an_image_body_is_decoded(
    legacy_client, fake_stat, monkeypatch, status
):
    session = _Session(responses={A: _FakeResp([_jpeg()], status=status)})
    _configure(monkeypatch, session=session)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 200, response.text


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_status_without_location_and_an_image_body_is_decoded(
    legacy_client, fake_stat, monkeypatch, status
):
    session = _Session(responses={A: _FakeResp([_jpeg()], status=status)})
    _configure(monkeypatch, session=session)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 200, response.text


@pytest.mark.parametrize("status", [203, 206, 302])
def test_non_200_status_with_a_non_image_body_is_not_an_image(
    legacy_client, fake_stat, monkeypatch, status
):
    session = _Session(responses={A: _FakeResp([b"<html></html>"], status=status)})
    _configure(monkeypatch, session=session)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 400, response.text
    assert response.json() == {"message": f"{PREFIX}Data is not image."}


@pytest.mark.parametrize("status", [400, 404, 500])
def test_error_status_is_still_refused_on_the_route(
    legacy_client, fake_stat, monkeypatch, status
):
    session = _Session(responses={A: _FakeResp([_jpeg()], status=status)})
    _configure(monkeypatch, session=session)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 400, response.text
    assert response.json() == {"message": f"{PREFIX}{URL_FETCH}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [203, 206, 302])
async def test_v2_fetch_still_requires_status_200(monkeypatch, status):
    session = _Session(responses={A: _FakeResp([_jpeg()], status=status)})
    _configure(monkeypatch, session=session)

    images, error = await fetch_images_from_urls([A])

    assert images is None
    assert error.status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [203, 206, 302])
async def test_clip_with_a_non_200_status_is_streamed_under_a_policy(
    monkeypatch, status
):
    session = _Session(responses={A: _FakeResp([b"clip"], status=status)})
    _configure(monkeypatch, session=session)
    received = []

    error = await fetch_to_sink(
        A,
        sink=received.append,
        max_bytes=None,
        timeout_s=None,
        destination_policy=DestinationPolicy(validate_redirect=None),
    )

    assert error is None
    assert b"".join(received) == b"clip"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [203, 206, 302])
async def test_v2_clip_fetch_still_requires_status_200(monkeypatch, status):
    session = _Session(responses={A: _FakeResp([b"clip"], status=status)})
    _configure(monkeypatch, session=session)
    received = []

    error = await fetch_to_sink(A, sink=received.append, max_bytes=None, timeout_s=None)

    assert error.status_code == 502
    assert received == []


LOCATION_CELLS = {
    "absent-validation-off": ({}, {}, True),
    "empty-validation-off": ({"location": ""}, {}, True),
    "absent-validation-on": ({}, {"validate_redirects": True}, True),
    "empty-validation-on": ({"location": ""}, {"validate_redirects": True}, False),
}


@pytest.mark.parametrize("cell", sorted(LOCATION_CELLS))
def test_redirect_status_location_header_cells_answer_like_legacy_on_the_route(
    legacy_client, fake_stat, monkeypatch, cell
):
    headers, settings, decoded = LOCATION_CELLS[cell]
    session = _Session(responses={A: _FakeResp([_jpeg()], status=302, headers=headers)})
    _configure(monkeypatch, session=session, **settings)

    response = _post_urls(legacy_client, fake_stat, [A])

    if decoded:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 400, response.text
        assert response.json() == {"message": f"{PREFIX}{URL_FETCH}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("cell", sorted(LOCATION_CELLS))
async def test_redirect_status_location_header_cells_stream_like_legacy(
    monkeypatch, cell
):
    headers, settings, decoded = LOCATION_CELLS[cell]
    session = _Session(responses={A: _FakeResp([b"clip"], status=302, headers=headers)})
    _configure(monkeypatch, session=session)
    validate = (lambda url: (url, None)) if settings else None
    received = []

    error = await fetch_to_sink(
        A,
        sink=received.append,
        max_bytes=None,
        timeout_s=None,
        destination_policy=DestinationPolicy(validate_redirect=validate),
    )

    if decoded:
        assert error is None
        assert b"".join(received) == b"clip"
    else:
        assert error.status_code == 502
        assert received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"location": ""}])
async def test_v2_redirect_without_a_usable_location_is_still_refused(
    monkeypatch, headers
):
    session = _Session(responses={A: _FakeResp([b"clip"], status=302, headers=headers)})
    _configure(monkeypatch, session=session)
    received = []

    error = await fetch_to_sink(A, sink=received.append, max_bytes=None, timeout_s=None)

    assert error.status_code == 502
    assert received == []
