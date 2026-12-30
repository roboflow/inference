import datetime
import os
import sqlite3
from collections import OrderedDict
from threading import Lock
from time import monotonic
from typing import Dict, NamedTuple, Optional, Union
from weakref import WeakValueDictionary

import requests
from pydantic import BaseModel

from inference.core.env import API_BASE_URL, MODEL_CACHE_DIR, OFFLINE_MODE
from inference.core.logger import logger
from inference.core.utils.sqlite_wrapper import SQLiteWrapper
from inference.core.workflow_credentials import (
    direct_workflow_endpoint,
    is_workflow_grant,
)
from inference.usage_tracking.payload_helpers import APIKey, APIKeyHash, sha256_hash
from inference.usage_tracking.utils import (
    internal_service_secret_headers,
    ssl_verify_for_endpoint,
)


class WebRTCPlan(BaseModel):
    gpu: Optional[str] = None
    cpu_cores: Optional[int] = None
    ram_mb: Optional[int] = None


class _GrantPlan(NamedTuple):
    fetched_at: datetime.datetime
    valid_until: datetime.datetime
    flags: Dict[str, Union[str, bool]]


class PlanDetails(SQLiteWrapper):
    _MAX_GRANT_PLANS = 64

    def __init__(
        self,
        api_plan_endpoint_url: str,
        webrtc_plans_endpoint_url: str,
        db_file_path: str = os.path.join(MODEL_CACHE_DIR, "usage.db"),
        table_name: str = "api_keys_plans",
        sqlite_connection: Optional[sqlite3.Connection] = None,
        sqlite_cache_enabled: bool = True,
        api_plan_cache_ttl_seconds: int = 86400,
    ):
        self._api_plan_endpoint_url = api_plan_endpoint_url
        self._webrtc_plans_endpoint_url = webrtc_plans_endpoint_url
        self._webrtc_plans: Dict[str, WebRTCPlan] = {}
        self._cache_ttl_seconds = api_plan_cache_ttl_seconds

        self._columns = {}

        # "YYYY-MM-DD HH:MM:SS" UTC / https://www.sqlite.org/lang_createtable.html#the_default_clause
        self._ts_format = "%Y-%m-%d %H:%M:%S %Z"
        self._ts_col_name = "ts"
        self._ts_default = "1970-01-01 00:00:00 UTC"
        self._columns[self._ts_col_name] = "TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP"

        self._api_key_hash_col_name = "api_key_hash"
        self._columns[self._api_key_hash_col_name] = "TEXT NOT NULL"

        self._is_enterprise_default = True
        self._is_enterprise_col_name = "is_enterprise"
        self._columns[self._is_enterprise_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._is_enterprise_default else 0}"
        )

        self._is_pro_default = True
        self._is_pro_col_name = "is_pro"
        self._columns[self._is_pro_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._is_pro_default else 0}"
        )

        self._is_trial_default = False
        self._is_trial_col_name = "is_trial"
        self._columns[self._is_trial_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._is_trial_default else 0}"
        )

        self._is_billed_default = True
        self._is_billed_col_name = "is_billed"
        self._columns[self._is_billed_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._is_billed_default else 0}"
        )

        self._offline_enabled_default = True
        self._offline_enabled_col_name = "offline_enabled"
        self._columns[self._offline_enabled_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._offline_enabled_default else 0}"
        )

        self._over_quota_default = False
        self._over_quota_col_name = "over_quota"
        self._columns[self._over_quota_col_name] = (
            f"INTEGER NOT NULL DEFAULT {1 if self._over_quota_default else 0}"
        )

        self.api_keys_plans: Dict[APIKeyHash, Dict[str, Union[str, bool]]] = {}
        # The WebRTC watchdog polls every second. Keep only a bounded set of
        # plan snapshots by full grant digest, separate from persisted API keys.
        self._grant_plans: OrderedDict[str, _GrantPlan] = OrderedDict()
        self._grant_plans_lock = Lock()
        self._grant_refresh_locks = WeakValueDictionary()
        self._grant_ttl = datetime.timedelta(
            seconds=min(api_plan_cache_ttl_seconds, 60)
        )
        self._sqlite_cache_enabled = sqlite_cache_enabled
        if sqlite_cache_enabled:
            super().__init__(
                db_file_path=db_file_path,
                table_name=table_name,
                columns=self._columns,
                connection=sqlite_connection,
            )
            self.api_keys_plans = self.load_from_cache(
                sqlite_connection=sqlite_connection
            )

    def load_from_cache(
        self, sqlite_connection: Optional[sqlite3.Connection] = None
    ) -> Dict[APIKeyHash, Dict[str, Union[str, bool]]]:
        if not self._sqlite_cache_enabled:
            return []

        try:
            cached_api_keys_plans = self.select(
                connection=sqlite_connection, with_exclusive=True
            )
        except Exception as exc:
            logger.debug("Could not obtain cached api key plans - %s", exc)
            return

        api_keys_plans = {}
        for cached_api_key_plan in cached_api_keys_plans:
            api_key_hash = cached_api_key_plan[self._api_key_hash_col_name]
            if api_key_hash in api_keys_plans:
                continue
            api_keys_plans[api_key_hash] = cached_api_key_plan
        return api_keys_plans

    def refresh_api_key_plan_cache(
        self,
        api_key: APIKey,
        sqlite_connection: Optional[sqlite3.Connection] = None,
        *,
        date_time_now: Optional[datetime.datetime] = None,
    ) -> Dict[str, Union[str, bool]]:
        """Fetch the current plan and update the appropriate cache.

        Args:
            api_key: API key or per-run workflow grant.
            sqlite_connection: Optional connection for ordinary API key plans.
            date_time_now: UTC time of the grant lookup.

        Returns:
            The fetched plan or cached flags. A grant without a usable quota
            decision reports over_quota and a quota_error to block streaming.
        """
        if is_workflow_grant(api_key):
            plan = self._grant_plan(api_key, now=date_time_now, force=True)
        else:
            plan = self._refresh_plan(api_key, sqlite_connection=sqlite_connection)
        return plan

    def _grant_plan(self, api_key, *, now, force):
        digest = sha256_hash(api_key, length=64)
        # The watchdog and usage sender can refresh the same grant. Serialize
        # only these callers. The lock disappears when its last waiter exits.
        with self._grant_plans_lock:
            lock = self._grant_refresh_locks.setdefault(digest, Lock())
        with lock:
            checked_at = now or datetime.datetime.now(tz=datetime.timezone.utc)
            with self._grant_plans_lock:
                cached = self._grant_plans.get(digest)
                # Touch a usable decision before releasing the cache lock. The
                # usage sender can insert another grant during the HTTP refresh.
                if cached and checked_at <= cached.fetched_at + 2 * self._grant_ttl:
                    self._grant_plans.move_to_end(digest)
                    if not force and checked_at <= cached.valid_until:
                        plan = cached.flags.copy()
                        return plan

            plan = self._refresh_plan(
                api_key, sqlite_connection=None, checked_at=checked_at
            )
            return plan

    def _refresh_plan(self, api_key, *, sqlite_connection, checked_at=None):
        ssl_verify = ssl_verify_for_endpoint(self._api_plan_endpoint_url)

        grant = checked_at is not None
        api_key_hash = sha256_hash(api_key, length=64 if grant else -1)
        if not grant and api_key_hash in self.api_keys_plans:
            api_key_plan = self.api_keys_plans[api_key_hash]
        else:
            api_key_plan = {
                self._ts_col_name: self._ts_default,
                self._api_key_hash_col_name: api_key_hash,
                self._is_enterprise_col_name: self._is_enterprise_default,
                self._is_pro_col_name: self._is_pro_default,
                self._is_trial_col_name: self._is_trial_default,
                self._is_billed_col_name: self._is_billed_default,
                self._over_quota_col_name: self._over_quota_default,
            }

        rate_limited = False
        started = monotonic()
        try:
            if OFFLINE_MODE:
                raise ConnectionError("OFFLINE_MODE is enabled")
            if grant and not direct_workflow_endpoint(
                API_BASE_URL, self._api_plan_endpoint_url, "usage/plan"
            ):
                raise ConnectionError("Delegated plan endpoint unavailable")
            secret_headers = internal_service_secret_headers(
                self._api_plan_endpoint_url
            )
            response = requests.get(
                self._api_plan_endpoint_url,
                verify=grant or ssl_verify,
                headers={"Authorization": f"Bearer {api_key}", **secret_headers},
                timeout=1,
                allow_redirects=not grant and not secret_headers,
            )
            if response.status_code != 200:
                rate_limited = response.status_code == 429
                logger.debug(
                    "Got %s from %s", response.status_code, self._api_plan_endpoint_url
                )
                if (
                    400 <= response.status_code < 500
                    and api_key_hash not in self.api_keys_plans
                ):
                    api_key_plan[self._is_enterprise_col_name] = False
                    api_key_plan[self._is_pro_col_name] = False
                    api_key_plan[self._is_billed_col_name] = False
                    api_key_plan[self._over_quota_col_name] = True
                    if grant and not rate_limited:
                        if response.status_code in (401, 403):
                            api_key_plan["quota_error"] = "denied"
                        elif response.status_code == 423:
                            api_key_plan["quota_error"] = "paused"
                        elif response.status_code != 402:
                            api_key_plan["quota_error"] = "unavailable"
                        with self._grant_plans_lock:
                            self._grant_plans.pop(api_key_hash, None)
                        return api_key_plan
            else:
                api_key_plan_from_api: Dict[str, bool] = response.json()
                api_key_plan[self._is_enterprise_col_name] = api_key_plan_from_api.get(
                    self._is_enterprise_col_name, self._is_enterprise_default
                )
                # A partial response can classify usage without granting a stream.
                if grant and not isinstance(
                    api_key_plan_from_api.get(self._over_quota_col_name), bool
                ):
                    raise ValueError("Missing or invalid workflow quota decision")
                api_key_plan[self._is_pro_col_name] = api_key_plan_from_api.get(
                    self._is_pro_col_name, self._is_pro_default
                )
                api_key_plan[self._is_billed_col_name] = api_key_plan_from_api.get(
                    self._is_billed_col_name, self._is_billed_default
                )
                api_key_plan[self._over_quota_col_name] = api_key_plan_from_api.get(
                    self._over_quota_col_name, self._over_quota_default
                )
                api_key_plan[self._is_trial_col_name] = api_key_plan_from_api.get(
                    self._is_trial_col_name, self._is_trial_default
                )
                api_key_plan[self._ts_col_name] = datetime.datetime.now(
                    tz=datetime.timezone.utc
                ).strftime(format=self._ts_format)
        except requests.exceptions.JSONDecodeError:
            logger.debug("Could not parse api key plan")
        except Exception as exc:
            # The text of a rejected header error holds the header value.
            logger.debug(
                "Could not obtain api key plan from %s - %s",
                self._api_plan_endpoint_url,
                type(exc).__name__,
            )

        if grant:
            with self._grant_plans_lock:
                if api_key_plan[self._ts_col_name] != self._ts_default:
                    self._grant_plans[api_key_hash] = _GrantPlan(
                        checked_at, checked_at + self._grant_ttl, api_key_plan.copy()
                    )
                    self._grant_plans.move_to_end(api_key_hash)
                    if len(self._grant_plans) > self._MAX_GRANT_PLANS:
                        self._grant_plans.popitem(last=False)
                    return api_key_plan

                cached = self._grant_plans.get(api_key_hash)
                # At most one extra interval from the successful lookup, even
                # if every subsequent refresh is rate limited. The network wait
                # counts against this deadline too.
                finished_at = checked_at + datetime.timedelta(
                    seconds=monotonic() - started
                )
                if cached and finished_at <= cached.fetched_at + 2 * self._grant_ttl:
                    self._grant_plans.move_to_end(api_key_hash)
                    if rate_limited:
                        self._grant_plans[api_key_hash] = cached._replace(
                            valid_until=cached.fetched_at + 2 * self._grant_ttl
                        )
                    plan = cached.flags.copy()
                    return plan

                # Keep the last plan classification for usage reports. An expired
                # decision cannot authorize a stream or delay the next refresh.
                if cached:
                    # Evict stale metadata before an active stream's decision.
                    self._grant_plans.move_to_end(api_key_hash, last=False)
                    api_key_plan = cached.flags.copy()

                api_key_plan[self._over_quota_col_name] = True
                api_key_plan["quota_error"] = "unavailable"
                return api_key_plan

        api_key_hash = api_key_plan[self._api_key_hash_col_name]
        self.api_keys_plans[api_key_hash] = api_key_plan

        if self._sqlite_cache_enabled:
            try:
                refreshed_api_key_plan = self.refresh(
                    rows=[api_key_plan], connection=sqlite_connection
                )
                if refreshed_api_key_plan:
                    self.api_keys_plans[api_key_hash] = refreshed_api_key_plan[0]
            except Exception as exc:
                logger.debug("Failed to refresh api key plan cache - %s", exc)

        return self.api_keys_plans[api_key_hash]

    def get_api_key_plan(
        self,
        api_key: APIKey,
        sqlite_connection: Optional[sqlite3.Connection] = None,
        date_time_now: Optional[datetime.datetime] = None,
    ) -> Dict[str, Union[str, bool]]:
        """Read a plan, refreshing it when the configured TTL has elapsed.

        Args:
            api_key: API key or per-run workflow grant.
            sqlite_connection: Optional connection for ordinary API key plans.
            date_time_now: UTC time used to check freshness.

        Returns:
            Plan flags and metadata. A grant quota_error distinguishes a failed
            check from an explicit over-quota decision.
        """
        if not api_key:
            return {
                self._ts_col_name: self._ts_default,
                self._api_key_hash_col_name: "",
                self._is_enterprise_col_name: self._is_enterprise_default,
                self._is_pro_col_name: self._is_pro_default,
                self._is_trial_col_name: self._is_trial_default,
                self._is_billed_col_name: self._is_billed_default,
                self._over_quota_col_name: self._over_quota_default,
            }

        if is_workflow_grant(api_key):
            plan = self._grant_plan(api_key, now=date_time_now, force=False)
            return plan

        if date_time_now is None:
            date_time_now = datetime.datetime.now(tz=datetime.timezone.utc)
        api_key_hash = sha256_hash(api_key, length=-1)
        if api_key_hash not in self.api_keys_plans:
            api_key_plan = self.refresh_api_key_plan_cache(
                api_key=api_key, sqlite_connection=sqlite_connection
            )
        else:
            api_key_plan = self.api_keys_plans[api_key_hash]

        cache_ts_str = self._ts_default
        if self._ts_col_name in api_key_plan:
            cache_ts_str = api_key_plan[self._ts_col_name]
        try:
            cache_ts = datetime.datetime.strptime(
                cache_ts_str, self._ts_format
            ).replace(tzinfo=datetime.timezone.utc)
        except Exception as exc:
            logger.debug("Failed to parse api key plan cache timestamp - %s", exc)
            cache_ts = datetime.datetime.strptime(
                self._ts_default, self._ts_format
            ).replace(tzinfo=datetime.timezone.utc)

        cache_age = date_time_now - cache_ts
        if cache_age.seconds + cache_age.days * 86400 > self._cache_ttl_seconds:
            api_key_plan = self.refresh_api_key_plan_cache(
                api_key=api_key, sqlite_connection=sqlite_connection
            )

        return api_key_plan

    def get_webrtc_plans(
        self,
        api_key: APIKey,
    ) -> Dict[str, WebRTCPlan]:
        if self._webrtc_plans:
            return self._webrtc_plans

        # verification target is the webrtc endpoint actually requested below
        ssl_verify = ssl_verify_for_endpoint(self._webrtc_plans_endpoint_url)

        try:
            grant = is_workflow_grant(api_key)
            if OFFLINE_MODE or (
                grant
                and not direct_workflow_endpoint(
                    API_BASE_URL, self._webrtc_plans_endpoint_url, "webrtc_plans"
                )
            ):
                return {}
            response = requests.get(
                self._webrtc_plans_endpoint_url,
                verify=grant or ssl_verify,
                headers={"Authorization": f"Bearer {api_key}"},
                **({"allow_redirects": False} if grant else {}),
                timeout=1,
            )
            if response.status_code != 200:
                logger.debug(
                    "Got %s from %s",
                    response.status_code,
                    self._webrtc_plans_endpoint_url,
                )
                return {}

            webrtc_plans_from_api: Dict[str, Dict[str, Union[str, int]]] = (
                response.json()
            )
            if not isinstance(webrtc_plans_from_api, dict):
                logger.debug("Got non-dict from %s", self._webrtc_plans_endpoint_url)
                return {}

            for k, v in webrtc_plans_from_api.items():
                try:
                    self._webrtc_plans[k] = WebRTCPlan(**v)
                except Exception as exc:
                    logger.debug("Failed to parse webrtc plan '%s' - %s", k, exc)
            return self._webrtc_plans

        except requests.exceptions.JSONDecodeError:
            logger.debug("Could not parse webrtc plans '%s'", response.content)
        except Exception as exc:
            logger.debug(
                "Could not obtain webrtc plans from %s - %s",
                self._webrtc_plans_endpoint_url,
                exc,
            )
        return {}
