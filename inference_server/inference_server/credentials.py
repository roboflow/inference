"""Matching of presented service credentials against configured values.

A service credential may be configured with a primary and an optional
secondary value. A presented value is accepted when it equals either one.
"""

import hmac
import logging
import threading
import time
from typing import Dict, Optional, Sequence

logger = logging.getLogger(__name__)

SECONDARY_MATCH_LOG_INTERVAL_S = 60.0

_last_secondary_match_log: Dict[str, float] = {}
_secondary_match_log_lock = threading.Lock()


def secret_matches_any(
    presented: object, candidates: Sequence[object]
) -> Optional[int]:
    """Return the index of the configured candidate equal to the presented value.

    Every usable candidate is compared in constant time. Candidates that are not
    non-empty strings are skipped, and an empty or non-string presented value
    never matches.

    Args:
        presented: Value taken from the request.
        candidates: Configured values, in order of preference.

    Returns:
        Index of the first matching candidate, or None when none matches.
    """
    if not isinstance(presented, str) or not presented:
        return None
    try:
        presented_bytes = presented.encode("utf-8")
    except UnicodeEncodeError:
        return None
    matched_index = None
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, str) or not candidate:
            continue
        try:
            candidate_bytes = candidate.encode("utf-8")
        except UnicodeEncodeError:
            continue
        if hmac.compare_digest(presented_bytes, candidate_bytes):
            if matched_index is None:
                matched_index = index
    return matched_index


def any_secret_configured(*values: object) -> bool:
    """Return whether at least one of the values is a non-empty string."""
    return any(isinstance(value, str) and value for value in values)


def primary_or_secondary_secret_matches(
    presented: object,
    primary: object,
    secondary: object,
    credential_name: str,
) -> bool:
    """Return whether the presented value equals the primary or secondary value.

    An unset or empty secondary value leaves only the primary one in effect.
    A match on the secondary value is logged by credential name, at most once
    per ``SECONDARY_MATCH_LOG_INTERVAL_S`` per process; values are never logged.

    Args:
        presented: Value taken from the request.
        primary: Configured primary value.
        secondary: Configured optional secondary value.
        credential_name: Name of the credential, used in the log line.

    Returns:
        True when the presented value matches one of the configured values.
    """
    matched_index = secret_matches_any(presented, (primary, secondary))
    if matched_index == 1:
        _log_secondary_match(credential_name)
    return matched_index is not None


def _log_secondary_match(credential_name: str) -> None:
    now = time.monotonic()
    with _secondary_match_log_lock:
        last_logged = _last_secondary_match_log.get(credential_name)
        if (
            last_logged is not None
            and now - last_logged < SECONDARY_MATCH_LOG_INTERVAL_S
        ):
            return
        _last_secondary_match_log[credential_name] = now
    logger.info("Request matched the secondary value of %s.", credential_name)
