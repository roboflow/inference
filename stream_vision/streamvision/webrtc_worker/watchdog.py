import datetime
import logging
import threading
import time
from typing import Callable, Optional

import requests
from streamvision.stream.environment import (
    OFFLINE_MODE,
    WEBRTC_MODAL_USAGE_QUOTA_ENABLED,
    WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS,
)
from streamvision.webrtc_worker.host import get_webrtc_worker_host

logger = logging.getLogger(__name__)


class Watchdog:
    def __init__(
        self,
        api_key: str,
        timeout_seconds: int,
        on_timeout: Optional[Callable[[], None]] = None,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
        heartbeat_url: Optional[str] = None,
    ):
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.last_heartbeat = datetime.datetime.now()
        self.on_timeout: Optional[Callable[[], None]] = on_timeout
        self._thread = threading.Thread(target=self._watchdog_thread)
        self._stopping = False
        self._last_log_ts = datetime.datetime.now()
        self._log_interval_seconds = 10
        self._heartbeats = 0
        self._total_heartbeats = 0
        self._connection_established = False
        self._workspace_id = workspace_id
        self._session_id = session_id
        self._heartbeat_url = heartbeat_url
        self._last_session_heartbeat_ts = datetime.datetime.now()

    @property
    def total_heartbeats(self) -> int:
        return self._total_heartbeats

    @property
    def connection_established(self) -> bool:
        return self._connection_established

    def mark_connection_established(self):
        self._connection_established = True

    def start(self):
        logger.info("Starting watchdog with timeout %s", self.timeout_seconds)
        if not self.on_timeout:
            raise ValueError(
                "on_timeout callback must be provided before starting the watchdog"
            )
        self._thread.start()

    def stop(self):
        self._stopping = True
        if self._thread.is_alive():
            self._thread.join()
        self._send_session_heartbeat_stop()

    def _send_session_heartbeat(self):
        """Send heartbeat to keep the session alive in the quota system.

        This is used to sign that the session is alive so the system
        doesnt allow more than N concurrent sessions from a single workspace.
        """
        if OFFLINE_MODE:
            return
        if not all(
            [
                self._heartbeat_url,
                self._workspace_id,
                self._session_id,
            ]
        ):
            logger.debug(
                "Skipping session heartbeat: url=%s, workspace=%s, session=%s",
                bool(self._heartbeat_url),
                bool(self._workspace_id),
                bool(self._session_id),
            )
            return

        try:
            response = requests.post(
                get_webrtc_worker_host().wrap_url(self._heartbeat_url),
                json={
                    "session_id": self._session_id,
                    "api_key": self._api_key,
                },
                headers={"Content-Type": "application/json"},
                timeout=5,
            )
            if response.status_code == 200:
                logger.info(
                    "Session heartbeat sent for workspace=%s session=%s",
                    self._workspace_id,
                    self._session_id,
                )
            else:
                logger.warning(
                    "Failed to send session heartbeat: %s", response.status_code
                )
        except Exception as e:
            logger.warning("Error sending session heartbeat: %s", e)

    def _send_session_heartbeat_stop(self):
        """Send session end to immediately free the quota slot."""
        if OFFLINE_MODE:
            return
        if not all([self._heartbeat_url, self._session_id]):
            return

        url = self._heartbeat_url + "/end"
        try:
            response = requests.post(
                get_webrtc_worker_host().wrap_url(url),
                json={
                    "session_id": self._session_id,
                    "api_key": self._api_key,
                },
                headers={"Content-Type": "application/json"},
                timeout=5,
            )
            if response.status_code == 200:
                logger.info(
                    "Session ended for workspace=%s session=%s",
                    self._workspace_id,
                    self._session_id,
                )
            else:
                logger.warning("Failed to send session end: %s", response.status_code)
        except Exception as e:
            logger.warning("Error sending session end: %s", e)

    def _watchdog_thread(self):
        logger.info("Watchdog thread started")

        # Send first heartbeat immediately to prevent session expiry if we have a cold start
        self._send_session_heartbeat()
        self._last_session_heartbeat_ts = datetime.datetime.now()

        while not self._stopping:
            if not self.is_alive():
                logger.error(
                    "Watchdog timeout reached, heartbeats: %s", self._total_heartbeats
                )
                self.on_timeout(
                    message=f"Timeout reached, heartbeats: {self._total_heartbeats}"
                )
                break
            if (
                WEBRTC_MODAL_USAGE_QUOTA_ENABLED
                and get_webrtc_worker_host().is_over_quota(self._api_key)
            ):
                logger.error(
                    "Stopped by usage quota check, heartbeats: %s",
                    self._total_heartbeats,
                )
                self.on_timeout(
                    message=f"Stopped by usage quota check, heartbeats: {self._total_heartbeats}"
                )
                break

            if (
                datetime.datetime.now() - self._last_session_heartbeat_ts
            ).total_seconds() > WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS:
                self._send_session_heartbeat()
                self._last_session_heartbeat_ts = datetime.datetime.now()
            time.sleep(1)
        logger.info("Watchdog thread stopped, heartbeats: %s", self._total_heartbeats)

    def heartbeat(self):
        self.last_heartbeat = datetime.datetime.now()
        self._heartbeats += 1
        self._total_heartbeats += 1
        if (
            datetime.datetime.now() - self._last_log_ts
        ).total_seconds() > self._log_interval_seconds:
            logger.info("Watchdog heartbeat (%s since last)", self._heartbeats)
            self._last_log_ts = datetime.datetime.now()
            self._heartbeats = 0

    def is_alive(self) -> bool:
        return (
            datetime.datetime.now() - self.last_heartbeat
        ).total_seconds() < self.timeout_seconds
