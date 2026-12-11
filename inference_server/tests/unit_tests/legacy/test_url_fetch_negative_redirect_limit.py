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
    B,
    _configure,
    _jpeg,
    _post_urls,
    _Session,
)
from tests.unit_tests.test_v2_infer_input import _FakeResp


def test_url_without_redirect_is_served_with_a_negative_redirect_limit(
    legacy_client, fake_stat, monkeypatch
):
    session = _Session(responses={A: _FakeResp([_jpeg()])})
    _configure(monkeypatch, session=session, max_redirects=-1)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 200, response.text
    assert session.requested == [A]


def test_first_redirect_is_refused_with_a_negative_redirect_limit(
    legacy_client, fake_stat, monkeypatch
):
    session = _Session(redirects={A: B})
    _configure(monkeypatch, session=session, max_redirects=-1)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 400, response.text
    assert response.json() == {"message": f"{PREFIX}{URL_FETCH}"}
    assert session.requested == [A]


def test_every_url_is_refused_with_a_negative_limit_when_validating_redirects(
    legacy_client, fake_stat, monkeypatch
):
    session = _Session(responses={A: _FakeResp([_jpeg()])})
    _configure(monkeypatch, session=session, max_redirects=-1, validate_redirects=True)

    response = _post_urls(legacy_client, fake_stat, [A])

    assert response.status_code == 400, response.text
    assert response.json() == {"message": f"{PREFIX}{URL_FETCH}"}
    assert session.requested == []


@pytest.mark.asyncio
async def test_clip_without_redirect_is_streamed_with_a_negative_redirect_limit(
    monkeypatch,
):
    session = _Session(responses={A: _FakeResp([b"clip"])})
    _configure(monkeypatch, session=session, max_redirects=-1)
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
async def test_clip_redirect_is_refused_with_a_negative_redirect_limit(monkeypatch):
    session = _Session(redirects={A: B})
    _configure(monkeypatch, session=session, max_redirects=-1)

    error = await fetch_to_sink(
        A,
        sink=lambda chunk: None,
        max_bytes=None,
        timeout_s=None,
        destination_policy=DestinationPolicy(validate_redirect=None),
    )

    assert error.status_code == 502
    assert session.requested == [A]


@pytest.mark.asyncio
async def test_v2_fetches_still_refuse_every_url_with_a_negative_redirect_limit(
    monkeypatch,
):
    session = _Session(responses={A: _FakeResp([_jpeg()])})
    _configure(monkeypatch, session=session, max_redirects=-1)

    images, error = await fetch_images_from_urls([A])
    clip_error = await fetch_to_sink(
        A, sink=lambda chunk: None, max_bytes=None, timeout_s=None
    )

    assert images is None
    assert error.status_code == 502
    assert clip_error.status_code == 502
    assert session.requested == []
