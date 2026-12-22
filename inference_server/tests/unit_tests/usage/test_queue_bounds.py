import logging
import sqlite3

from inference_server.usage.queues import READ_FAILED_LOG_LINE, SQLiteQueue

LOGGER_NAME = "inference_server.usage.queues"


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
    assert warnings[0].getMessage() == READ_FAILED_LOG_LINE % "ProgrammingError"


def test_a_failing_count_is_logged_as_a_warning(tmp_path, caplog):
    queue = SQLiteQueue(db_file_path=tmp_path / "usage.db")

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        count = queue.qsize(sqlite_connection=closed_connection())

    assert count == 0
    assert any(record.levelno == logging.WARNING for record in caplog.records)
