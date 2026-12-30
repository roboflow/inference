import hashlib
import logging
import os
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Set, Union

import requests

# NOTE: This module is used in isolation, no imports from inference are allowed
# NOTE: Any change made to this file should be matched to changes in redis offloader,
#       except the drop on 401 in send_usage_payload (see the note there)

_OFFLINE_MODE_PROCESS_LATCH_ENV = "_ROBOFLOW_INFERENCE_OFFLINE_MODE_AT_PROCESS_START"
# This module is also reused by an isolated offloader and must not import
# inference or inference_models. The private marker published by
# inference_models._offline is the process-wide latched decision; fall back
# to the public variable when running fully standalone. Re-publishing the
# marker makes the snapshot survive module re-execution and propagate to
# descendant processes.
_offline_mode_value = os.getenv(
    _OFFLINE_MODE_PROCESS_LATCH_ENV, os.getenv("OFFLINE_MODE", "False")
)
_normalized_offline_mode_value = _offline_mode_value.lower()
if _normalized_offline_mode_value == "true":
    OFFLINE_MODE = True
elif _normalized_offline_mode_value == "false":
    OFFLINE_MODE = False
else:
    raise ValueError(
        "Expected OFFLINE_MODE to be a boolean (true or false), "
        f"got {_offline_mode_value!r}"
    )
os.environ[_OFFLINE_MODE_PROCESS_LATCH_ENV] = str(OFFLINE_MODE)

INTERNAL_SERVICE_SECRET_HEADER = "X-Roboflow-Internal-Service-Secret"
logger = logging.getLogger(__name__)

# Service credentials a deployment may add through ROBOFLOW_API_EXTRA_HEADERS
# that can themselves trigger HTTP 401 OAuthException on /usage/inference (e.g.
# mid-rotation), so a 401 is only read as a verdict on the API key when none of
# them was sent. X-Roboflow-Internal-Service-Secret is intentionally not listed:
# /usage/inference never returns 401 for it, and hosted fleets send it on every
# direct usage POST.
SERVICE_CREDENTIAL_HEADERS = frozenset(
    {"x-assume-identity-access-token", "x-external-usage-reporter-access-token"}
)
# The error type the platform's validateToken / validateApiKey give a 401 for a
# missing, unknown, revoked or disabled API key, or an invalid OAuth token.
REFUSED_CREDENTIAL_ERROR_TYPE = "OAuthException"


ResourceID = str
Usage = Union[DefaultDict[str, Any], Dict[str, Any]]
ResourceUsage = Union[DefaultDict[ResourceID, Usage], Dict[ResourceID, Usage]]
APIKey = str
APIKeyHash = str
APIKeyUsage = Union[DefaultDict[APIKey, ResourceUsage], Dict[APIKey, ResourceUsage]]
ResourceCategory = str
ResourceDetails = Dict[str, Any]
SystemDetails = Dict[str, Any]
UsagePayload = Union[APIKeyUsage, ResourceDetails, SystemDetails]


def merge_megapixel_buckets(
    left: Optional[Dict[str, Any]],
    right: Optional[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Sum per-bucket frame and duration counters.

    Kept local to this module so the redis usage offloader can mirror it without
    importing the rest of inference.
    """
    if not left:
        return {key: dict(value) for key, value in (right or {}).items()}
    if not right:
        return {key: dict(value) for key, value in left.items()}

    merged: Dict[str, Dict[str, Any]] = {
        key: {
            "processed_frames": int(value.get("processed_frames", 0) or 0),
            "execution_duration": float(value.get("execution_duration", 0) or 0),
        }
        for key, value in left.items()
    }
    for key, value in right.items():
        frames = int(value.get("processed_frames", 0) or 0)
        duration = float(value.get("execution_duration", 0) or 0)
        existing = merged.get(key)
        if existing is None:
            merged[key] = {
                "processed_frames": frames,
                "execution_duration": duration,
            }
            continue
        existing["processed_frames"] = int(existing["processed_frames"]) + frames
        existing["execution_duration"] = (
            float(existing["execution_duration"]) + duration
        )
    return merged


def merge_usage_dicts(d1: UsagePayload, d2: UsagePayload):
    merged = {}
    if d1 and d2 and d1.get("resource_id") != d2.get("resource_id"):
        raise ValueError("Cannot merge usage for different resource IDs")
    if "timestamp_start" in d1 and "timestamp_start" in d2:
        merged["timestamp_start"] = min(d1["timestamp_start"], d2["timestamp_start"])
    if "timestamp_stop" in d1 and "timestamp_stop" in d2:
        merged["timestamp_stop"] = max(d1["timestamp_stop"], d2["timestamp_stop"])
    if "processed_frames" in d1 and "processed_frames" in d2:
        merged["processed_frames"] = d1["processed_frames"] + d2["processed_frames"]
    if "source_duration" in d1 and "source_duration" in d2:
        merged["source_duration"] = d1["source_duration"] + d2["source_duration"]
    merged["execution_duration"] = d1.get("execution_duration", 0) + d2.get(
        "execution_duration", 0
    )
    if "megapixel_buckets" in d1 or "megapixel_buckets" in d2:
        merged["megapixel_buckets"] = merge_megapixel_buckets(
            d1.get("megapixel_buckets"),
            d2.get("megapixel_buckets"),
        )
    return {**d1, **d2, **merged}


def get_api_key_usage_containing_resource(
    api_key_hash: APIKey, usage_payloads: List[APIKeyUsage]
) -> Optional[ResourceUsage]:
    for usage_payload in usage_payloads:
        for other_api_key_hash, resource_payloads in usage_payload.items():
            if api_key_hash and other_api_key_hash != api_key_hash:
                continue
            if other_api_key_hash == "":
                continue
            for resource_id, resource_usage in resource_payloads.items():
                if not resource_id:
                    continue
                if not resource_usage or "resource_id" not in resource_usage:
                    continue
                return resource_usage
    return


def zip_usage_payloads(usage_payloads: List[APIKeyUsage]) -> List[APIKeyUsage]:
    system_info_payload = None
    usage_by_exec_session_id: Dict[
        APIKeyHash, Dict[ResourceID, Dict[str, List[ResourceUsage]]]
    ] = {}
    for usage_payload in usage_payloads:
        for api_key_hash, resource_payloads in usage_payload.items():
            if api_key_hash == "":
                continue
            api_key_usage_by_exec_session_id = usage_by_exec_session_id.setdefault(
                api_key_hash, {}
            )
            for (
                resource_usage_key,
                resource_usage_payload,
            ) in resource_payloads.items():
                if resource_usage_key == "":
                    api_key_usage_with_resource = get_api_key_usage_containing_resource(
                        api_key_hash=api_key_hash,
                        usage_payloads=usage_payloads,
                    )
                    if not api_key_usage_with_resource:
                        system_info_payload = {"": resource_usage_payload}
                        continue
                    resource_id = api_key_usage_with_resource["resource_id"]
                    category = api_key_usage_with_resource.get("category")
                    resource_usage_key = f"{category}:{resource_id}"
                    resource_usage_payload["api_key_hash"] = api_key_hash
                    resource_usage_payload["resource_id"] = resource_id
                    resource_usage_payload["category"] = category
                    resource_usage_payload["execution_duration"] = (
                        api_key_usage_with_resource.get("execution_duration", 0)
                    )

                resource_usage_exec_session_id = (
                    api_key_usage_by_exec_session_id.setdefault(resource_usage_key, {})
                )
                exec_session_id = resource_usage_payload.get("exec_session_id", "")
                resource_usage_exec_session_id.setdefault(exec_session_id, []).append(
                    resource_usage_payload
                )

    merged_exec_session_id_streams_usage_payloads: Dict[str, APIKeyUsage] = {}
    merged_exec_session_id_photos_usage_payloads: Dict[str, APIKeyUsage] = {}
    for (
        api_key_hash,
        api_key_usage_by_exec_session_id,
    ) in usage_by_exec_session_id.items():
        for (
            resource_usage_key,
            resource_usage_exec_session_id,
        ) in api_key_usage_by_exec_session_id.items():
            for (
                exec_session_id,
                usage_payloads,
            ) in resource_usage_exec_session_id.items():
                for resource_usage_payload in usage_payloads:
                    if resource_usage_payload.get("fps"):
                        merged_api_key_usage_payloads = (
                            merged_exec_session_id_streams_usage_payloads.setdefault(
                                exec_session_id, {}
                            )
                        )
                    else:
                        merged_api_key_usage_payloads = (
                            merged_exec_session_id_photos_usage_payloads.setdefault(
                                exec_session_id, {}
                            )
                        )
                    merged_api_key_payload = merged_api_key_usage_payloads.setdefault(
                        api_key_hash, {}
                    )
                    merged_resource_payload = merged_api_key_payload.setdefault(
                        resource_usage_key, {}
                    )
                    merged_api_key_payload[resource_usage_key] = merge_usage_dicts(
                        merged_resource_payload,
                        resource_usage_payload,
                    )

    zipped_payloads = list(
        merged_exec_session_id_streams_usage_payloads.values()
    ) + list(merged_exec_session_id_photos_usage_payloads.values())
    if system_info_payload:
        system_info_api_key_hash = next(iter(system_info_payload.values()))[
            "api_key_hash"
        ]
        zipped_payloads.append({system_info_api_key_hash: system_info_payload})
    return zipped_payloads


def _outbound_row(row: Usage, api_key: APIKey) -> Dict[str, Any]:
    """Return a copy of a usage row to post, with the API key instead of its hash."""
    outbound_row = {key: value for key, value in row.items() if key != "api_key_hash"}
    stream_session_id = outbound_row.pop("stream_session_id", None)
    if stream_session_id:
        outbound_row["exec_session_id"] = stream_session_id
    outbound_row["api_key"] = api_key
    return outbound_row


def send_usage_payload(
    payload: UsagePayload,
    api_usage_endpoint_url: str,
    hashes_to_api_keys: Optional[Dict[APIKeyHash, APIKey]] = None,
    ssl_verify: bool = False,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Set[APIKeyHash]:
    """Post the usage rows of one payload, one request per API key.

    As in the API key checks of ``roboflow_api.py``, redirects are not followed
    when the internal service secret header is sent.

    ``payload`` is left untouched: callers queue rows that were not accepted, and
    the API key must not be written to that queue.

    Args:
        payload: Usage rows keyed by API key hash, then by usage key.
        api_usage_endpoint_url: URL the rows are posted to.
        hashes_to_api_keys: API keys by their hash. A hash missing from the map
            is not sent, also when the map is empty. Pass None only when the
            payload is keyed by the API keys themselves.
        ssl_verify: Whether TLS certificates are verified.
        extra_headers: Headers added to the request; they take precedence over
            the authorization header built from the API key.

    Returns:
        API key hashes whose rows must be kept and sent again later.
    """
    if OFFLINE_MODE:
        # Report every hash as failed so callers that delete on "no failures"
        # (including the Redis usage offloader) retain the payload instead of
        # treating the offline no-op as a successful delivery.
        return set(payload.keys())
    api_keys_hashes_failed = set()
    for api_key_hash, workflow_payloads in payload.items():
        if hashes_to_api_keys is None:
            api_key = api_key_hash
        else:
            # Rows persisted by an earlier process stay unresolved until their
            # key is seen again. Never post the hash in place of the key: the
            # endpoint would refuse it as an unknown key.
            api_key = hashes_to_api_keys.get(api_key_hash)
        if not api_key:
            api_keys_hashes_failed.add(api_key_hash)
            continue
        try:
            # This module also runs standalone in the Redis offloader.
            # The grant appears in the JSON body as well as the header.
            grant = api_key.startswith("wfgr_")
            complete_workflow_payloads = [
                _outbound_row(w, api_key=api_key)
                for w in workflow_payloads.values()
                if "processed_frames" in w
            ]
            if not extra_headers:
                extra_headers = {}
            response = requests.post(
                api_usage_endpoint_url,
                json=complete_workflow_payloads,
                verify=grant or ssl_verify,
                headers={"Authorization": f"Bearer {api_key}", **extra_headers},
                timeout=1,
                allow_redirects=not grant
                and INTERNAL_SERVICE_SECRET_HEADER not in extra_headers,
            )
        except Exception:
            api_keys_hashes_failed.add(api_key_hash)
            continue
        sent_headers = getattr(getattr(response, "request", None), "headers", None)
        if (
            response.status_code == 401
            and sent_headers is not None
            and _api_key_is_only_credential(sent_headers, api_key=api_key)
            and response_names_refused_credential(response)
        ):
            # The key itself is unknown, revoked or disabled. Re-sending these
            # rows under it can never succeed, so settle them instead of
            # re-enqueuing them on every flush for the life of the process.
            # NOTE: This holds only for /usage/inference, which authenticates
            # with the API key of the rows. Do not copy it to the redis
            # offloader: /usage/inference_batched authenticates with a shared
            # secret, so a 401 there says nothing about any API key and its
            # rows must be retried.
            logger.warning(
                "Usage endpoint %s rejected the API key with HTTP 401; dropping "
                "%s usage rows instead of retrying them",
                api_usage_endpoint_url,
                len(complete_workflow_payloads),
            )
            continue
        if response.status_code != 200:
            api_keys_hashes_failed.add(api_key_hash)
            continue
    return api_keys_hashes_failed


def _api_key_is_only_credential(
    sent_headers: Mapping[str, str], *, api_key: str
) -> bool:
    # Reads the headers of the request as it was sent: an Authorization header
    # from ROBOFLOW_API_EXTRA_HEADERS replaces the one built from the API key,
    # and a 401 is then about that credential.
    if sent_headers.get("Authorization") != f"Bearer {api_key}":
        return False

    has_service_credential = any(
        name.lower() in SERVICE_CREDENTIAL_HEADERS for name in sent_headers
    )

    return not has_service_credential


def response_names_refused_credential(response: requests.Response) -> bool:
    """Check whether an error body says the platform refused the credential.

    The status alone does not say so: a 401 can also come from a proxy in front
    of a configured endpoint, or be about the workspace of an accepted key.

    Args:
        response: Error response to inspect.

    Returns:
        True only when the body carries the platform's refused-credential error
        type; False for any other or unreadable body.
    """
    try:
        body = response.json()
    except Exception:
        return False

    details = body.get("error") if isinstance(body, dict) else None

    return (
        isinstance(details, dict)
        and details.get("type") == REFUSED_CREDENTIAL_ERROR_TYPE
    )


def sha256_hash(payload: str, length=5):
    payload_hash = hashlib.sha256(payload.encode())
    return payload_hash.hexdigest()[:length]
