"""Outbound HTTP calls to the Roboflow platform shared by server modules."""

import functools
import json
import logging
import os
import random
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import requests

from inference_models.utils.environment import get_float_from_env
from inference_models.weights_providers.roboflow import (
    roboflow_secure_gateway_proxy_url_builder,
)
from inference_server import configuration
from inference_server.hosted.assume_identity import (
    ASSUME_IDENTITY_ACCESS_TOKEN_HEADER,
    ASSUME_IDENTITY_AUTHORISED_WORKSPACE_HEADER,
    add_assume_identity_headers,
)
from inference_server.legacy.errors import (
    INTERNAL_ERROR_MESSAGE,
    REGISTRY_UNREACHABLE_MESSAGE,
    LegacyHTTPError,
    redact_text,
)
from inference_server.workflow_credentials import is_workflow_grant

logger = logging.getLogger(__name__)

API_REQUEST_TIMEOUT_S = get_float_from_env(
    "ROBOFLOW_API_REQUEST_TIMEOUT", default=120.0
)
# A POST to the API proxy waits on a third-party model's answer; a deployment
# that runs batch jobs on large models can wait longer for it than for the rest
# of the platform.
# Empty or blank, it is unset, as in the legacy server (inference/core/env.py).
API_PROXY_REQUEST_TIMEOUT_S = (
    get_float_from_env("ROBOFLOW_API_PROXY_REQUEST_TIMEOUT")
    if os.environ.get("ROBOFLOW_API_PROXY_REQUEST_TIMEOUT", "").strip()
    else API_REQUEST_TIMEOUT_S
)
# Seconds this client waits for an API proxy call. The proxy keeps waiting on the
# model provider for up to a little less than that, so a deployment that waits
# longer (ROBOFLOW_API_PROXY_REQUEST_TIMEOUT) gets answers that take longer.
CLIENT_TIMEOUT_HEADER = "X-Roboflow-Client-Timeout"
ENFORCE_INTERNAL_ARTEFACTS_URLS_HEADER = "x-enforce-internal-artefacts-urls"
INTERNAL_SERVICE_SECRET_HEADER = "X-Roboflow-Internal-Service-Secret"
_UNREACHABLE_FAILURES = (
    requests.exceptions.ConnectionError,
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidSchema,
    requests.exceptions.InvalidURL,
)
PLATFORM_UNREACHABLE_CAUSES = (
    requests.exceptions.ConnectionError,
    ConnectionError,
    requests.exceptions.Timeout,
)
_sleep = time.sleep


def _add_params_to_url(url: str, params: List[Tuple[str, str]]) -> str:
    if any(name == "api_key" and is_workflow_grant(value) for name, value in params):
        raise LegacyHTTPError(403, "Workflow credential cannot be sent in a URL")
    if not params:
        return url

    query = "&".join(
        f"{name}={urllib.parse.quote_plus(value)}" for name, value in params
    )
    return f"{url}?{query}"


def build_api_headers(
    explicit_headers: Optional[Dict[str, Union[str, List[str]]]] = None,
) -> Dict[str, Union[str, List[str]]]:
    """Build the headers every platform request carries.

    Args:
        explicit_headers: Headers that override ``ROBOFLOW_API_EXTRA_HEADERS``;
            the server version and chunked-response markers override both.

    Returns:
        Header mapping with the server version and chunked-response markers.
    """
    headers: Dict[str, Union[str, List[str]]] = {}
    if configuration.ROBOFLOW_API_EXTRA_HEADERS:
        try:
            headers.update(json.loads(configuration.ROBOFLOW_API_EXTRA_HEADERS))
        except ValueError:
            logger.warning("Could not decode ROBOFLOW_API_EXTRA_HEADERS")
    for name, value in (explicit_headers or {}).items():
        _set_header(headers, name=name, value=value)
    _set_header(
        headers, name="x-roboflow-inference-version", value=configuration.SERVER_VERSION
    )
    _set_header(headers, name="X-Allow-Chunked", value="true")

    return headers


@functools.lru_cache(maxsize=1)
def _sendable_secret(raw_secret: str) -> Optional[str]:
    secret = raw_secret.strip()
    if not secret:
        return None
    try:
        requests.utils.check_header_validity((INTERNAL_SERVICE_SECRET_HEADER, secret))
        secret.encode("latin-1")
    except (requests.exceptions.InvalidHeader, UnicodeEncodeError):
        # The text of these errors can hold the secret: it must not be logged.
        logger.warning(
            "ROBOFLOW_INTERNAL_SERVICE_SECRET is not a valid header value and is "
            "not sent to the Roboflow API"
        )
        return None

    return secret


def sendable_internal_service_secret() -> Optional[str]:
    """Return the internal service secret as it can be sent in a header.

    ``requests`` puts a header value it rejects in the text of its error, which
    then reaches the logs. Whitespace around the configured secret is therefore
    dropped, and a secret that is still not a valid header value is not sent; a
    warning without the value is logged once.

    Returns:
        The secret, or None when it is unset, blank or not a valid header value.
    """
    secret = _sendable_secret(configuration.ROBOFLOW_INTERNAL_SERVICE_SECRET or "")

    return secret


def build_platform_service_headers(
    explicit_headers: Optional[Dict[str, Union[str, List[str]]]] = None,
) -> Dict[str, Union[str, List[str]]]:
    """Build the headers of weight downloads and model registry lookups.

    Adds ``x-enforce-internal-artefacts-urls: true`` under ``GCP_SERVERLESS``
    and the internal service secret when ``ROBOFLOW_INTERNAL_SERVICE_SECRET``
    holds a sendable one, then the headers of ``build_api_headers``.

    Args:
        explicit_headers: Request-specific headers to send along.

    Returns:
        Header mapping for the weights provider or the registry lookup.
    """
    headers = dict(explicit_headers or {})
    if configuration.GCP_SERVERLESS:
        headers[ENFORCE_INTERNAL_ARTEFACTS_URLS_HEADER] = "true"
    secret = sendable_internal_service_secret()
    if secret:
        headers[INTERNAL_SERVICE_SECRET_HEADER] = secret
    service_headers = build_api_headers(explicit_headers=headers)

    return service_headers


def internal_service_secret_headers(direct_to_api: bool) -> Dict[str, str]:
    """Return the internal service secret header, when it may be sent.

    The header is returned only when a sendable secret is configured and the request
    goes straight to ``API_BASE_URL``. The secret is never sent through
    ``SECURE_GATEWAY``.

    Args:
        direct_to_api: Whether the request goes straight to ``API_BASE_URL``.

    Returns:
        The secret header, or no header when the secret is unset or not
        sendable, or the request is proxied.
    """
    secret = sendable_internal_service_secret()
    if not (secret and direct_to_api):
        return {}

    return {INTERNAL_SERVICE_SECRET_HEADER: secret}


def _set_header(
    headers: Dict[str, Union[str, List[str]]],
    *,
    name: str,
    value: Union[str, List[str]],
) -> None:
    """Set ``name``, dropping its other spellings: header names are case-insensitive."""
    other_spellings = [key for key in headers if key.lower() == name.lower()]
    for existing_name in other_spellings:
        del headers[existing_name]
    headers[name] = value


def wrap_url(url: str) -> str:
    """Route a platform URL through ``SECURE_GATEWAY`` when one is configured.

    Args:
        url: Fully built platform URL.

    Returns:
        The URL to request, proxied when a secure gateway is set.
    """
    wrapped_url = roboflow_secure_gateway_proxy_url_builder(url, None)

    return wrapped_url


class _ServiceSecretStrippingSession(requests.Session):
    def rebuild_auth(
        self, prepared_request: requests.PreparedRequest, response: requests.Response
    ) -> None:
        super().rebuild_auth(prepared_request, response)
        if self.should_strip_auth(response.request.url, prepared_request.url):
            for name in (
                INTERNAL_SERVICE_SECRET_HEADER,
                ASSUME_IDENTITY_ACCESS_TOKEN_HEADER,
                ASSUME_IDENTITY_AUTHORISED_WORKSPACE_HEADER,
            ):
                prepared_request.headers.pop(name, None)


def get_keeping_secrets_on_origin(
    url: str, *, headers: Dict[str, Union[str, List[str]]], timeout: float
) -> requests.Response:
    """Send a platform GET whose redirects to another host drop the secrets.

    ``requests`` drops ``Authorization`` on such a redirect; this also drops the
    internal service secret and the assume-identity headers. TLS verification
    follows ``ROBOFLOW_API_VERIFY_SSL``.

    Args:
        url: Fully built and gateway-wrapped URL.
        headers: Request headers.
        timeout: Seconds to wait for the platform.

    Returns:
        The platform response.
    """
    with _ServiceSecretStrippingSession() as session:
        response = session.get(
            url, headers=headers, timeout=timeout, **tls_verification_options()
        )

    return response


def _is_retried_transport_failure(
    failure: BaseException, retry_cut_short_bodies: bool
) -> bool:
    cause = failure.__cause__ if isinstance(failure, LegacyHTTPError) else failure
    if isinstance(cause, requests.exceptions.ChunkedEncodingError):
        return retry_cut_short_bodies

    return configuration.RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API and isinstance(
        cause, PLATFORM_UNREACHABLE_CAUSES
    )


def retry_transient_platform_failures(
    send: Callable[[], requests.Response],
    *,
    sleep: Optional[Callable[[float], Any]] = None,
    retry_cut_short_bodies: bool = True,
) -> requests.Response:
    """Repeat a platform request on the failures the legacy server retries.

    A try is repeated, up to ``TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES`` tries,
    when it answers a status listed in ``TRANSIENT_ROBOFLOW_API_ERRORS``, when
    its body is cut short and ``retry_cut_short_bodies`` is set, and on
    connection failures and timeouts when
    ``RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API`` is set. Tries are separated by
    a random pause of up to ``TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL``
    seconds.

    Args:
        send: Makes one try; it raises a ``requests`` failure, or a
            ``LegacyHTTPError`` caused by one.
        sleep: Pause function; the module's own when None.
        retry_cut_short_bodies: Whether a try whose body is cut short is
            repeated.

    Returns:
        The answer of the last try.

    Raises:
        Exception: The failure of the last try, or a failure that is not retried.
    """
    pause = sleep if sleep is not None else _sleep
    attempts = max(configuration.TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES, 1)
    for attempt in range(1, attempts + 1):
        try:
            response = send()
        except Exception as error:
            if attempt == attempts or not _is_retried_transport_failure(
                error, retry_cut_short_bodies
            ):
                raise
        else:
            if (
                attempt == attempts
                or not 400 <= response.status_code < 600
                or response.status_code
                not in configuration.TRANSIENT_ROBOFLOW_API_ERRORS
            ):
                return response
        pause(
            random.uniform(
                0, configuration.TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL
            )
        )

    return response


def tls_verification_options() -> Dict[str, bool]:
    if configuration.ROBOFLOW_API_VERIFY_SSL:
        return {}

    return {"verify": False}


def _without_credentials(
    error: requests.exceptions.RequestException,
) -> requests.exceptions.RequestException:
    masked = redact_text(str(error))
    message = redact_text(urllib.parse.unquote(masked))
    redacted_error = type(error)(message)

    return redacted_error


def _platform_request(
    method: str,
    url: str,
    *,
    assume_identity: bool = False,
    unreachable_on_any_failure: bool = False,
    **kwargs: Any,
) -> requests.Response:
    """Send one request to the Roboflow platform, mapping transport failures.

    ``assume_identity`` attaches the assume-identity headers of the current
    request. Legacy sends them at two outbound sites only, the model stat lookup
    and the workflows model-metadata registry lookup, never on the usage check
    or on workflow-definition fetches, so it defaults to False.

    Args:
        method: ``requests`` function name, e.g. ``"get"``.
        url: Fully built and gateway-wrapped URL.
        assume_identity: Whether to add the assume-identity headers.
        unreachable_on_any_failure: Whether every non-timeout transport failure
            answers 503, not only connection and URL failures.
        **kwargs: Passed through to ``requests``; a caller-supplied ``verify``
            wins over ``ROBOFLOW_API_VERIFY_SSL``.

    Returns:
        The platform response.

    Raises:
        LegacyHTTPError: 504 on timeout, 503 on a connection or URL failure,
            500 on any other transport failure.
    """
    headers = dict(kwargs.pop("headers", None) or {})
    kwargs = {**tls_verification_options(), **kwargs}
    if assume_identity:
        add_assume_identity_headers(headers)
    try:
        return getattr(requests, method)(url=url, headers=headers, **kwargs)
    except requests.exceptions.Timeout as error:
        raise LegacyHTTPError(
            504, "Timeout when attempting to connect to Roboflow API."
        ) from _without_credentials(error)
    except requests.exceptions.RequestException as error:
        if unreachable_on_any_failure or isinstance(error, _UNREACHABLE_FAILURES):
            raise LegacyHTTPError(
                503, REGISTRY_UNREACHABLE_MESSAGE
            ) from _without_credentials(error)
        raise LegacyHTTPError(500, INTERNAL_ERROR_MESSAGE) from _without_credentials(
            error
        )
