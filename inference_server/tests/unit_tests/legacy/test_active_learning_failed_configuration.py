from types import SimpleNamespace

import pytest

from inference_server.legacy import active_learning_registration as registration
from tests.unit_tests.legacy.test_active_learning_registration import _job


class _FailingFactory:
    def __init__(self):
        self.calls = 0

    def __call__(self, api_key, target_dataset, model_id):
        self.calls += 1
        raise ValueError("configuration cannot be decoded")


@pytest.fixture
def failing_registrar():
    factory = _FailingFactory()
    clock = SimpleNamespace(now=1000.0)
    registrar = registration.ActiveLearningRegistrar(
        create_middleware=factory, max_age_s=900, clock=lambda: clock.now
    )
    yield registrar, factory, clock
    registrar.shutdown()


def test_configuration_that_fails_to_parse_is_fetched_once_per_lifetime(
    failing_registrar,
):
    registrar, factory, _ = failing_registrar

    for _ in range(5):
        registrar.run(_job())

    assert factory.calls == 1


def test_failed_configuration_is_known_inactive_until_it_expires(failing_registrar):
    registrar, factory, clock = failing_registrar
    registrar.run(_job())

    assert registrar.is_known_inactive(_job()) is True

    clock.now += 901
    registrar.run(_job())

    assert factory.calls == 2


def test_failure_of_one_key_does_not_block_another(failing_registrar):
    registrar, factory, _ = failing_registrar

    registrar.run(_job(api_key="a"))
    registrar.run(_job(api_key="b"))

    assert factory.calls == 2
