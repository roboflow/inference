"""Report whether a Docker Hub tag exists, failing closed on any doubt.

Used before a push that must not overwrite an existing tag. The registry
answers 404 both for a missing tag and for a repository the token cannot see,
so a 404 counts as "absent" only after a control tag that is known to exist
answered 200 with the same token. Any other answer (401, 403, 429, 5xx, network
errors, an unreadable token) means the state is unknown.

Usage:
  DOCKERHUB_USERNAME=... DOCKERHUB_TOKEN=... \\
    python3 .github/scripts/docker_hub_tag_state.py REPOSITORY TAG CONTROL_TAG

Exit codes: 0 the tag is absent, 1 the tag exists, 2 the state is unknown.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Sequence

AUTH_URL = "https://auth.docker.io/token"
REGISTRY_URL = "https://registry-1.docker.io/v2"
MANIFEST_TYPES = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
RETRYABLE = {429, 500, 502, 503, 504}
ATTEMPTS = 3
EXIT_ABSENT, EXIT_PRESENT, EXIT_UNKNOWN = 0, 1, 2

# Returns the HTTP status of a HEAD request for one tag, or None on a network error.
HeadStatus = Callable[[str], Optional[int]]


class TagStateUnknown(Exception):
    """The registry did not give an answer that proves the tag's state."""


def tag_state(head_status: HeadStatus, tag: str, control_tag: str) -> str:
    """Return "absent" or "present", or raise TagStateUnknown."""
    control = head_status(control_tag)
    if control != 200:
        raise TagStateUnknown(
            f"control tag {control_tag} answered {control}, expected 200; the token may not see the repository"
        )
    status = head_status(tag)
    if status == 200:
        return "present"
    if status == 404:
        return "absent"
    raise TagStateUnknown(f"tag {tag} answered {status}")


def with_retries(head_status: HeadStatus, sleep: Callable[[float], None] = time.sleep) -> HeadStatus:
    def retrying(tag: str) -> Optional[int]:
        status: Optional[int] = None
        for attempt in range(ATTEMPTS):
            status = head_status(tag)
            if status is not None and status not in RETRYABLE:
                return status
            if attempt + 1 < ATTEMPTS:
                sleep(2 ** (attempt + 1))
        return status

    return retrying


def registry_token(repository: str, username: str, password: str) -> str:
    query = urllib.parse.urlencode({"service": "registry.docker.io", "scope": f"repository:{repository}:pull"})
    request = urllib.request.Request(f"{AUTH_URL}?{query}")
    credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
    request.add_header("Authorization", f"Basic {credentials}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            token = json.load(response).get("token")
    except (urllib.error.URLError, ValueError) as error:
        raise TagStateUnknown(f"could not get a registry token: {error}") from None
    if not isinstance(token, str) or not token:
        raise TagStateUnknown("the token response has no token")
    return token


def registry_head(repository: str, token: str) -> HeadStatus:
    def head(tag: str) -> Optional[int]:
        url = f"{REGISTRY_URL}/{repository}/manifests/{urllib.parse.quote(tag, safe='')}"
        request = urllib.request.Request(url, method="HEAD")
        request.add_header("Authorization", f"Bearer {token}")
        request.add_header("Accept", MANIFEST_TYPES)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code
        except urllib.error.URLError:
            return None

    return head


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print(__doc__, file=sys.stderr)
        return EXIT_UNKNOWN
    repository, tag, control_tag = args
    username = os.environ.get("DOCKERHUB_USERNAME", "")
    password = os.environ.get("DOCKERHUB_TOKEN", "")
    if not username or not password:
        print("DOCKERHUB_USERNAME and DOCKERHUB_TOKEN must be set", file=sys.stderr)
        return EXIT_UNKNOWN
    try:
        token = registry_token(repository, username, password)
        state = tag_state(with_retries(registry_head(repository, token)), tag, control_tag)
    except TagStateUnknown as error:
        print(f"{repository}:{tag}: state unknown: {error}", file=sys.stderr)
        return EXIT_UNKNOWN
    print(f"{repository}:{tag}: {state}")
    return EXIT_ABSENT if state == "absent" else EXIT_PRESENT


if __name__ == "__main__":
    sys.exit(main())
