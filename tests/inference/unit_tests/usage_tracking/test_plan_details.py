import datetime
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from unittest import mock

import pytest
import requests
import requests_mock

from inference.core.env import API_BASE_URL
from inference.core.utils.sqlite_wrapper import SQLiteWrapper
from inference.usage_tracking.payload_helpers import sha256_hash
from inference.usage_tracking.plan_details import PlanDetails

PLAN_URL = f"{API_BASE_URL.rstrip('/')}/usage/plan"


@pytest.mark.parametrize(
    "failure",
    [
        {"status_code": 429},
        {"status_code": 503},
        {"exc": requests.Timeout},
        {"text": "invalid"},
        {"json": {}},
        {"json": {"over_quota": 0}},
        {"json": {"over_quota": "false"}},
    ],
)
def test_unknown_grant_quota_blocks_only_until_a_successful_lookup(failure):
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    with requests_mock.Mocker() as api:
        api.get(PLAN_URL, [failure, {"json": {"over_quota": False}}])
        plan = plans.get_api_key_plan("wfgr_stream")
        assert plan["over_quota"] is True
        assert plan["quota_error"] == "unavailable"
        fresh = plans.get_api_key_plan("wfgr_stream")
        assert fresh["over_quota"] is False
        assert "quota_error" not in fresh
        assert api.call_count == 2


def test_partial_plan_classifies_usage_without_authorizing_or_caching_quota():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    with requests_mock.Mocker() as api:
        api.get(
            PLAN_URL,
            [
                {"json": {"is_enterprise": False}},
                {"json": {"is_enterprise": True, "over_quota": False}},
            ],
        )
        plan = plans.get_api_key_plan("wfgr_stream")
        assert plan["is_enterprise"] is False
        assert plan["over_quota"] is True
        assert plan["quota_error"] == "unavailable"
        fresh = plans.get_api_key_plan("wfgr_stream")
        assert fresh["is_enterprise"] is True
        assert fresh["over_quota"] is False
        assert api.call_count == 2


@pytest.mark.parametrize("enterprise", [True, False])
def test_expired_decision_keeps_usage_metadata_without_extending_quota(enterprise):
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    with requests_mock.Mocker() as api:
        api.get(
            PLAN_URL,
            [
                {"json": {"over_quota": False, "is_enterprise": enterprise}},
                {"status_code": 429},
                {"status_code": 503},
                {"json": {"over_quota": False, "is_enterprise": not enterprise}},
            ],
        )
        assert (
            plans.get_api_key_plan("wfgr_stream", date_time_now=now)["over_quota"]
            is False
        )
        for second in [121, 122]:
            plan = plans.get_api_key_plan(
                "wfgr_stream", date_time_now=now + datetime.timedelta(seconds=second)
            )
            assert plan["is_enterprise"] is enterprise
            assert plan["over_quota"] is True
            assert plan["quota_error"] == "unavailable"
        fresh = plans.get_api_key_plan(
            "wfgr_stream", date_time_now=now + datetime.timedelta(seconds=123)
        )
        assert fresh["is_enterprise"] is not enterprise
        assert fresh["over_quota"] is False


class _ObservedLock:
    def __init__(self):
        self.lock = Lock()
        self.waiting = Event()

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.waiting.set()
            self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()


def test_grant_quota_check_reuses_the_last_plan_through_a_rate_limited_refresh():
    plans = PlanDetails(
        PLAN_URL, "", sqlite_cache_enabled=False, api_plan_cache_ttl_seconds=60
    )
    key = "wfgr_session"
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    with requests_mock.Mocker() as api:
        api.get(
            PLAN_URL,
            [
                {"json": {"is_enterprise": True, "over_quota": False}},
                {"status_code": 429},
                {"json": {"is_enterprise": False, "over_quota": True}},
            ],
        )
        for second in range(121):
            plan = plans.get_api_key_plan(
                key, date_time_now=now + datetime.timedelta(seconds=second)
            )
            assert plan["is_enterprise"] is True
            assert plan["over_quota"] is False
        assert api.call_count == 2
        plan = plans.get_api_key_plan(
            key, date_time_now=now + datetime.timedelta(seconds=123)
        )
        assert plan["over_quota"] is True
        assert plan["is_enterprise"] is False
        assert api.call_count == 3


def test_grant_in_grace_keeps_its_slot_during_an_overlapping_insertion():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    later = now + datetime.timedelta(seconds=61)
    allowed = mock.Mock(status_code=200)
    allowed.json.return_value = {"over_quota": False}
    with mock.patch("requests.get", return_value=allowed):
        for index in range(64):
            plans.get_api_key_plan(f"wfgr_{index}", date_time_now=now)

    def refresh(url, **kwargs):
        if kwargs["headers"]["Authorization"] == "Bearer wfgr_0":
            # Simulate the usage sender filling another slot before this reply.
            plans.get_api_key_plan("wfgr_new", date_time_now=later)
            return mock.Mock(status_code=429)
        return allowed

    with mock.patch("requests.get", side_effect=refresh) as get:
        plan = plans.get_api_key_plan("wfgr_0", date_time_now=later)
        assert plan["over_quota"] is False
        assert get.call_count == 2
        assert len(plans._grant_plans) == 64


def test_unavailable_expired_plan_yields_its_slot_to_a_current_grant():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    later = now + datetime.timedelta(seconds=121)
    with requests_mock.Mocker() as api:
        api.get(PLAN_URL, json={"over_quota": False, "is_enterprise": False})
        plans.get_api_key_plan("wfgr_expired", date_time_now=now)
        middle = now + datetime.timedelta(seconds=62)
        for index in range(63):
            plans.get_api_key_plan(f"wfgr_{index}", date_time_now=middle)
        api.get(
            PLAN_URL,
            [
                {"status_code": 429},
                {"status_code": 503},
                {"json": {"over_quota": False}},
                {"status_code": 503},
            ],
        )
        # Make it most recent while still in grace. At 121s it must yield its slot.
        recent = plans.get_api_key_plan("wfgr_expired", date_time_now=middle)
        assert recent["over_quota"] is False
        expired = plans.get_api_key_plan("wfgr_expired", date_time_now=later)
        assert expired["is_enterprise"] is False
        assert expired["over_quota"] is True
        plans.get_api_key_plan("wfgr_new", date_time_now=later)
        current = plans.get_api_key_plan("wfgr_0", date_time_now=later)
        assert current["over_quota"] is False
        assert api.call_count == 67


def test_grant_rejection_discards_the_previous_plan():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    key = "wfgr_session"
    with requests_mock.Mocker() as api:
        api.get(
            PLAN_URL,
            [
                {"json": {"over_quota": False}},
                {"status_code": 403},
                {"status_code": 429},
            ],
        )
        assert plans.get_api_key_plan(key)["over_quota"] is False
        assert plans.refresh_api_key_plan_cache(key)["over_quota"] is True
        assert plans.get_api_key_plan(key)["over_quota"] is True
        assert api.call_count == 3
    assert not plans._grant_plans


def test_grant_plans_are_bounded_by_digest_and_never_reach_sqlite():
    conn = sqlite3.connect(":memory:")
    plans = PlanDetails(PLAN_URL, "", sqlite_connection=conn)
    try:
        with requests_mock.Mocker() as api:
            api.get(PLAN_URL, json={"over_quota": False})
            plans.get_api_key_plan("ordinary", sqlite_connection=conn)
            for index in range(150):
                plans.get_api_key_plan(f"wfgr_{index}", sqlite_connection=conn)
        assert set(plans.api_keys_plans) == {sha256_hash("ordinary", length=-1)}
        assert plans.load_from_cache(conn) == plans.api_keys_plans
        assert 0 < len(plans._grant_plans) <= 64
        assert hashlib.sha256(b"wfgr_149").hexdigest() in plans._grant_plans
        assert hashlib.sha256(b"wfgr_0").hexdigest() not in plans._grant_plans
        assert "wfgr_" not in repr(plans._grant_plans)
    finally:
        conn.close()


def test_grant_quota_cannot_be_extended_by_consecutive_rate_limits():
    # The ordinary plan TTL may be a day. A stream needs a current decision.
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    key = "wfgr_session"
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    with requests_mock.Mocker() as api:
        api.get(
            PLAN_URL,
            [
                {"json": {"over_quota": False}},
                {"status_code": 429},
                {"status_code": 429},
                {"json": {"over_quota": False}},
            ],
        )
        for second, expected in [(0, False), (61, False), (122, True), (123, False)]:
            plan = plans.get_api_key_plan(
                key, date_time_now=now + datetime.timedelta(seconds=second)
            )
            assert plan["over_quota"] is expected
        assert api.call_count == 4


def test_concurrent_check_cannot_restore_an_old_grant_decision():
    plans = PlanDetails(
        PLAN_URL, "", sqlite_cache_enabled=False, api_plan_cache_ttl_seconds=60
    )
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    first = Event()
    release = Event()
    key = "wfgr_stream"
    lock = _ObservedLock()
    plans._grant_refresh_locks[sha256_hash(key, length=64)] = lock

    def lookup(url, **kwargs):
        if not first.is_set():
            first.set()
            release.wait(timeout=5)
            response = mock.Mock(status_code=200)
            response.json.return_value = {"over_quota": False}
            return response
        return mock.Mock(status_code=403)

    with mock.patch("requests.get", side_effect=lookup), ThreadPoolExecutor(2) as pool:
        initial = pool.submit(plans.get_api_key_plan, key, date_time_now=now)
        try:
            assert first.wait(timeout=5)
            newer = pool.submit(
                plans.refresh_api_key_plan_cache,
                key,
                date_time_now=now + datetime.timedelta(seconds=1),
            )
            assert lock.waiting.wait(timeout=5)
        finally:
            release.set()
        initial.result(timeout=2)
        assert newer.result(timeout=2)["over_quota"] is True
        assert (
            plans.get_api_key_plan(
                key, date_time_now=now + datetime.timedelta(seconds=2)
            )["over_quota"]
            is True
        )


def test_a_sender_poll_cannot_mask_a_quota_denial_with_a_rate_limit():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    key = "wfgr_stream"
    lock = _ObservedLock()
    plans._grant_refresh_locks[sha256_hash(key, length=64)] = lock
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    with requests_mock.Mocker() as api:
        api.get(PLAN_URL, json={"over_quota": False})
        plans.get_api_key_plan(key, date_time_now=now)

    started = Event()
    release = Event()

    def lookup(url, **kwargs):
        if started.is_set():
            return mock.Mock(status_code=429)
        started.set()
        release.wait(timeout=5)
        response = mock.Mock(status_code=200)
        response.json.return_value = {"over_quota": True}
        return response

    def poll(second):
        return plans.get_api_key_plan(
            key, date_time_now=now + datetime.timedelta(seconds=second)
        )

    with mock.patch("requests.get", side_effect=lookup) as get, ThreadPoolExecutor(
        2
    ) as pool:
        watchdog = pool.submit(poll, 61)
        try:
            assert started.wait(timeout=5)
            sender = pool.submit(poll, 62)
            assert lock.waiting.wait(timeout=5)
        finally:
            release.set()
        assert watchdog.result(timeout=2)["over_quota"] is True
        assert sender.result(timeout=2)["over_quota"] is True
        assert get.call_count == 1
        assert poll(63)["over_quota"] is True


def test_one_grant_lookup_does_not_block_another_or_mix_plans():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    started = Event()
    release = Event()

    def lookup(url, **kwargs):
        slow = kwargs["headers"]["Authorization"] == "Bearer wfgr_slow"
        if slow:
            started.set()
            release.wait(timeout=5)
        response = mock.Mock(status_code=200)
        response.json.return_value = {"over_quota": slow}
        return response

    with mock.patch("requests.get", side_effect=lookup) as get, ThreadPoolExecutor(
        2
    ) as pool:
        slow = pool.submit(plans.get_api_key_plan, "wfgr_slow")
        try:
            assert started.wait(timeout=5)
            fast = pool.submit(plans.get_api_key_plan, "wfgr_fast")
            assert fast.result(timeout=2)["over_quota"] is False
        finally:
            release.set()
        assert slow.result(timeout=2)["over_quota"] is True
        assert plans.get_api_key_plan("wfgr_slow")["over_quota"] is True
        assert plans.get_api_key_plan("wfgr_fast")["over_quota"] is False
        assert get.call_count == 2


def test_load_from_cache():
    # given
    conn = sqlite3.connect(":memory:")
    q = SQLiteWrapper(
        db_file_path="",
        table_name="api_keys_plans",
        connection=conn,
        columns={
            "ts": "TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP",
            "api_key_hash": "TEXT NOT NULL",
            "is_enterprise": "INTEGER NOT NULL DEFAULT 1",
            "is_pro": "INTEGER NOT NULL DEFAULT 1",
            "is_trial": "INTEGER NOT NULL DEFAULT 0",
            "is_billed": "INTEGER NOT NULL DEFAULT 1",
            "offline_enabled": "INTEGER NOT NULL DEFAULT 1",
            "over_quota": "INTEGER NOT NULL DEFAULT 0",
        },
    )

    row1 = {
        "ts": "1970-01-01 00:00:00 UTC",
        "api_key_hash": "fake1",
        "is_enterprise": False,
        "is_pro": False,
        "is_trial": False,
        "is_billed": False,
        "offline_enabled": False,
        "over_quota": False,
    }
    row2 = {
        "ts": "1970-01-01 00:00:00 UTC",
        "api_key_hash": "fake2",
        "is_enterprise": True,
        "is_pro": True,
        "is_trial": True,
        "is_billed": True,
        "offline_enabled": True,
        "over_quota": True,
    }

    q.insert(connection=conn, row=row1)
    q.insert(connection=conn, row=row2)
    conn.commit()
    row1["id"] = 1
    row2["id"] = 2

    # when
    plan_details = PlanDetails(
        api_plan_endpoint_url="",
        webrtc_plans_endpoint_url="",
        sqlite_connection=conn,
    )
    conn.close()

    # then
    assert plan_details.api_keys_plans == {"fake1": row1, "fake2": row2}


def test_failed_plan_refresh_cannot_outlast_grace():
    plans = PlanDetails(PLAN_URL, "", sqlite_cache_enabled=False)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    with requests_mock.Mocker() as api:
        api.get(PLAN_URL, [{"json": {"over_quota": False}}, {"status_code": 429}])
        assert not plans.get_api_key_plan("wfgr_test", date_time_now=now)["over_quota"]
        with mock.patch(
            "inference.usage_tracking.plan_details.monotonic", side_effect=[0, 0.5]
        ):
            late = plans.get_api_key_plan(
                "wfgr_test", date_time_now=now + datetime.timedelta(seconds=119.9)
            )
        assert late["over_quota"]
        assert late["quota_error"] == "unavailable"
