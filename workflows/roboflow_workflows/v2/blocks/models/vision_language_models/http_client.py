"""Per-block HTTP client ownership for direct VLM requests."""

from threading import Lock
from typing import Callable, Optional

import httpx


class LazyHttpClient:
    """Borrow a host client or create one on the first direct request."""

    def __init__(
        self,
        *,
        client: Optional[httpx.Client],
        factory: Callable[[], httpx.Client],
    ) -> None:
        self._lock = Lock()
        self._client = client
        self._factory = factory
        self._owned = client is None
        self._closed = False

    def get(self) -> httpx.Client:
        """Share one client across concurrent requests from the same block."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The VLM block has already been closed.")
            if self._client is None:
                self._client = self._factory()
            client = self._client
        return client

    def close(self) -> None:
        """Release an initialized, block-owned client once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            client = self._client
            self._client = None
        if self._owned and client is not None:
            client.close()
