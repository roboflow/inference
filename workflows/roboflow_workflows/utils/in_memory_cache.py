"""Process-local `WorkflowsCache`: standalone default and server fallback without Redis.

Deliberately small: no background thread, no sorted sets, no size bound. Expired
entries are dropped on read and by a periodic sweep on writes.

`if expire:` matches `MemoryCache._set_unlocked` exactly - a falsy expire
(None, 0, 0.0) means "no expiry", not "expire immediately".
"""

import time
from threading import Lock
from typing import Any, Dict, Optional

_SWEEP_EVERY_WRITES = 1024


class InMemoryWorkflowsCache:
    """Process-local, thread-safe `WorkflowsCache` without a size bound.

    Entries with a TTL are removed once expired: on read, and by a sweep every
    ``_SWEEP_EVERY_WRITES`` writes. Entries without a TTL are never removed.
    """

    def __init__(self) -> None:
        self._values: Dict[str, Any] = {}
        self._deadlines: Dict[str, float] = {}
        self._writes_since_sweep = 0
        self._guard = Lock()

    def get(self, key: str) -> Any:
        """Return the cached value, or ``None`` if missing or expired.

        Args:
            key (str): Cache key.

        Returns:
            The stored value, or ``None``.
        """
        with self._guard:
            deadline = self._deadlines.get(key)
            if deadline is not None and deadline < time.time():
                self._values.pop(key, None)
                self._deadlines.pop(key, None)
                return None
            return self._values.get(key)

    def set(self, key: str, value: Any, expire: Optional[float] = None) -> None:
        """Store a value.

        Args:
            key (str): Cache key.
            value (Any): Value to store.
            expire (Optional[float]): Time to live in seconds; a falsy value means
                the entry never expires.
        """
        with self._guard:
            self._values[key] = value
            if expire:
                self._deadlines[key] = time.time() + expire
            else:
                self._deadlines.pop(key, None)
            self._writes_since_sweep += 1
            if self._writes_since_sweep >= _SWEEP_EVERY_WRITES:
                self._drop_expired()

    def _drop_expired(self) -> None:
        self._writes_since_sweep = 0
        now = time.time()
        for key in [k for k, d in self._deadlines.items() if d < now]:
            del self._deadlines[key]
            self._values.pop(key, None)
