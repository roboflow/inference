import logging

import pytest

from inference_server import configuration, logging_config
from inference_server.ops import memory_logs

MODEL_PACKAGE_LOGGERS = ("inference-models", "inference-models-verbose")


@pytest.fixture(autouse=True)
def _isolated_logging():
    names = (
        None,
        *MODEL_PACKAGE_LOGGERS,
        *memory_logs.NON_PROPAGATING_LOGGER_CANDIDATES,
        logging_config.UVICORN_ACCESS_LOGGER_NAME,
    )
    saved = {
        name: (
            list(logging.getLogger(name).handlers),
            logging.getLogger(name).level,
            logging.getLogger(name).propagate,
        )
        for name in names
    }
    memory_logs._log_entries.clear()
    yield
    memory_logs._log_entries.clear()
    for name, (handlers, level, propagate) in saved.items():
        target = logging.getLogger(name)
        target.handlers = handlers
        target.setLevel(level)
        target.propagate = propagate


def test_logs_route_omits_records_of_non_propagating_model_package_loggers(
    ops_client, monkeypatch
):
    monkeypatch.setattr(configuration, "ENABLE_IN_MEMORY_LOGS", True)
    for name in MODEL_PACKAGE_LOGGERS:
        logger = logging.getLogger(name)
        logger.propagate = False
        logger.setLevel(logging.DEBUG)
    memory_logs.setup_memory_logging()

    for name in MODEL_PACKAGE_LOGGERS:
        logging.getLogger(name).warning("package line from %s", name)
    logging.getLogger().warning("application line")
    body = ops_client(ENABLE_IN_MEMORY_LOGS=True).get("/logs?limit=1000").json()

    loggers = {entry["logger"] for entry in body["logs"]}
    assert "inference-models" not in loggers
    assert "inference-models-verbose" not in loggers
    assert "root" in loggers
