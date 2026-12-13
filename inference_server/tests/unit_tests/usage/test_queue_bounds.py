import json
import logging
import sqlite3

import pytest

from inference_server import configuration
from inference_server.usage.queues import SQLiteQueue

LOGGER_NAME = "inference_server.usage.queues"


def payload_of(api_key_hash):
    return {api_key_hash: {f"request:{api_key_hash}": {"processed_frames": 1}}}


def fill(db_file, count):
    connection = sqlite3.connect(str(db_file))
    connection.executemany(
        "INSERT INTO usage (payload) VALUES (?)",
        [(json.dumps(payload_of(f"h{index}")),) for index in range(count)],
    )
    connection.commit()
    connection.close()


def stored_ids(db_file):
    connection = sqlite3.connect(str(db_file))
    try:
        return [
            row[0] for row in connection.execute("SELECT id FROM usage ORDER BY id")
        ]
    finally:
        connection.close()


def traced_take(queue, db_file, **kwargs):
    statements = []
    connection = sqlite3.connect(str(db_file))
    connection.set_trace_callback(statements.append)
    try:
        taken = queue.take(sqlite_connection=connection, **kwargs)
        plans = []
        for statement in statements:
            if statement.lstrip().upper().startswith("SELECT"):
                plans.extend(
                    row[3]
                    for row in connection.execute(f"EXPLAIN QUERY PLAN {statement}")
                )
    finally:
        connection.close()

    return taken, plans


def test_take_reads_the_oldest_rows_through_the_primary_key_without_a_scan_or_sort(
    tmp_path,
):
    db_file = tmp_path / "usage.db"
    queue = SQLiteQueue(db_file_path=db_file)
    fill(db_file, 500)

    taken, plans = traced_take(queue, db_file, limit=10)

    assert taken == [payload_of(f"h{index}") for index in range(10)]
    assert plans
    assert all("SEARCH" in plan and "PRIMARY KEY" in plan for plan in plans)
    assert not any("SCAN" in plan or "TEMP B-TREE" in plan for plan in plans)


def test_take_deletes_what_it_returns_and_keeps_the_newer_rows_in_order(tmp_path):
    db_file = tmp_path / "usage.db"
    queue = SQLiteQueue(db_file_path=db_file)
    fill(db_file, 30)

    first = queue.take(limit=10)
    second = queue.take(limit=10)

    assert first == [payload_of(f"h{index}") for index in range(10)]
    assert second == [payload_of(f"h{index}") for index in range(10, 20)]
    assert stored_ids(db_file) == list(range(21, 31))


def closed_connection():
    connection = sqlite3.connect(":memory:")
    connection.close()

    return connection


def test_a_failing_take_is_logged_as_a_warning_without_details(tmp_path, caplog):
    queue = SQLiteQueue(db_file_path=tmp_path / "usage.db")

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        taken = queue.take(sqlite_connection=closed_connection())

    assert taken == []
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "ProgrammingError" in warnings[0].getMessage()


def test_a_failing_take_repeated_within_the_flush_interval_is_logged_once(
    tmp_path, caplog, monkeypatch
):
    monkeypatch.setattr(configuration, "TELEMETRY_FLUSH_INTERVAL", 3600)
    queue = SQLiteQueue(db_file_path=tmp_path / "usage.db")

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        for _ in range(5):
            queue.take(sqlite_connection=closed_connection())

    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1


def test_a_failing_count_is_logged_as_a_warning(tmp_path, caplog):
    queue = SQLiteQueue(db_file_path=tmp_path / "usage.db")

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        count = queue.qsize(sqlite_connection=closed_connection())

    assert count == 0
    assert any(record.levelno == logging.WARNING for record in caplog.records)
