from __future__ import annotations

import asyncio
import gc
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inference_model_manager.errors import ModelNotLoadedError
from inference_models.errors import (
    ModelNotFoundError,
    ModelPackageAlternativesExhaustedError,
    ModelPackageRestrictedError,
    NoModelPackagesAvailableError,
    PaymentRequiredModelAccessError,
    UnauthorizedModelAccessError,
)
from inference_server.gateway import ModelManagerGateway, routed_model_id, routing_key
from inference_server.routing import (
    capability_instance,
    capability_load_kwargs,
    parse_registration_key,
    registration_key,
)


def _fake_manager(process_return=None):
    mgr = MagicMock()
    mgr.process_async = AsyncMock(return_value=process_return)
    mgr.load = MagicMock()
    mgr.unload = MagicMock()
    mgr.stats = MagicMock(return_value={"models": []})
    mgr.n_slots = 32
    # No dedicated pool on the double — the gateway falls back to the loop's
    # default executor.
    mgr.executor = None
    return mgr


@pytest.mark.asyncio
async def test_infer_with_duration_returns_the_manager_reported_model_time():
    mgr = _fake_manager()

    async def _process(key, **kwargs):
        kwargs["timing"]["model_s"] = 0.25
        return {"detections": []}

    mgr.process_async = AsyncMock(side_effect=_process)
    wrapper = ModelManagerGateway(mgr)

    result, model_s = await wrapper.infer_with_duration(
        model_id="acme/1", image=b"\xff\xd8\xff", params={"confidence": 0.5}
    )

    assert result == {"detections": []}
    assert model_s == 0.25
    assert mgr.process_async.await_args.kwargs["confidence"] == 0.5


@pytest.mark.asyncio
async def test_infer_with_duration_attaches_the_model_time_to_a_failure():
    mgr = _fake_manager()

    async def _process(key, **kwargs):
        kwargs["timing"]["model_s"] = 0.5
        raise RuntimeError("boom")

    mgr.process_async = AsyncMock(side_effect=_process)

    with pytest.raises(RuntimeError) as raised:
        await ModelManagerGateway(mgr).infer_with_duration(model_id="acme/1")

    assert raised.value.model_duration_s == 0.5


@pytest.mark.asyncio
async def test_infer_with_duration_propagates_errors_that_reject_annotation():
    import dataclasses

    @dataclasses.dataclass(frozen=True, slots=True)
    class _Frozen(Exception):
        reason: str

    mgr = _fake_manager()

    async def _process(key, **kwargs):
        kwargs["timing"]["model_s"] = 0.5
        raise _Frozen("nope")

    mgr.process_async = AsyncMock(side_effect=_process)

    with pytest.raises(_Frozen):
        await ModelManagerGateway(mgr).infer_with_duration(model_id="acme/1")


@pytest.mark.asyncio
async def test_infer_with_duration_leaves_a_failure_without_model_time_untouched():
    mgr = _fake_manager()
    mgr.process_async = AsyncMock(side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError) as raised:
        await ModelManagerGateway(mgr).infer_with_duration(model_id="acme/1")

    assert not hasattr(raised.value, "model_duration_s")


@pytest.mark.asyncio
async def test_infer_with_duration_is_none_when_the_manager_reports_nothing():
    wrapper = ModelManagerGateway(_fake_manager(process_return={"ok": True}))

    result, model_s = await wrapper.infer_with_duration(model_id="acme/1")

    assert result == {"ok": True}
    assert model_s is None


@pytest.mark.asyncio
async def test_infer_does_not_pass_a_timing_sink_to_the_manager():
    mgr = _fake_manager(process_return={})

    await ModelManagerGateway(mgr).infer(model_id="acme/1", image=b"a")

    assert "timing" not in mgr.process_async.await_args.kwargs


@pytest.mark.asyncio
async def test_infer_with_duration_keeps_concurrent_calls_apart():
    mgr = _fake_manager()

    async def _process(key, **kwargs):
        await asyncio.sleep(0.01 if kwargs["images"] == b"slow" else 0)
        kwargs["timing"]["model_s"] = float(len(kwargs["images"]))
        return kwargs["images"]

    mgr.process_async = AsyncMock(side_effect=_process)
    wrapper = ModelManagerGateway(mgr)

    outcomes = await asyncio.gather(
        wrapper.infer_with_duration(model_id="acme/1", image=b"slow"),
        wrapper.infer_with_duration(model_id="acme/1", image=b"fast!"),
    )

    assert outcomes == [(b"slow", 4.0), (b"fast!", 5.0)]


@pytest.mark.asyncio
async def test_infer_forwards_action_image_and_params_to_manager():
    mgr = _fake_manager(process_return={"detections": []})
    wrapper = ModelManagerGateway(mgr)
    image = b"\xff\xd8\xff"
    result = await wrapper.infer(
        model_id="acme/1",
        image=image,
        action="prompt",
        instance="",
        params={"confidence": 0.5, "prompt": "hi"},
    )
    assert result == {"detections": []}
    mgr.process_async.assert_awaited_once()
    args, kwargs = mgr.process_async.await_args
    assert args == ("acme/1",)
    assert kwargs["action"] == "prompt"
    assert kwargs["images"] == image
    assert kwargs["confidence"] == 0.5
    assert kwargs["prompt"] == "hi"


@pytest.mark.asyncio
async def test_infer_with_no_params_still_includes_images_kwarg():
    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(model_id="m", image=b"x", action=None, params=None)
    kwargs = mgr.process_async.await_args.kwargs
    assert kwargs["images"] == b"x"
    assert kwargs["action"] is None


@pytest.mark.asyncio
async def test_infer_forwards_numpy_image_to_manager_without_copying():
    import numpy as np

    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    await wrapper.infer(model_id="m", image=image, action="infer")

    kwargs = mgr.process_async.await_args.kwargs
    assert kwargs["images"] is image


@pytest.mark.asyncio
async def test_ensure_loaded_returns_model_ready_when_loaded():
    mgr = _fake_manager()
    mgr.stats = MagicMock(return_value={"models": [{"model_id": "acme/1"}]})
    wrapper = ModelManagerGateway(mgr)
    status = await wrapper.ensure_loaded("acme/1")
    assert status[0] == "model_ready"


@pytest.mark.asyncio
async def test_stats_rekeys_models_list_into_dict():
    mgr = _fake_manager()
    mgr.stats = MagicMock(
        return_value={
            "a": 1,
            "models": [{"model_id": "acme/1", "actions": {"infer": {}}}],
        }
    )
    wrapper = ModelManagerGateway(mgr)
    out = await wrapper.stats()
    assert out["a"] == 1
    assert out["models"] == {"acme/1": {"model_id": "acme/1", "actions": {"infer": {}}}}


@pytest.mark.asyncio
async def test_stats_includes_n_slots_when_manager_reports_it():
    mgr = _fake_manager()
    mgr.n_slots = 32
    wrapper = ModelManagerGateway(mgr)
    out = await wrapper.stats()
    assert out["n_slots"] == 32


@pytest.mark.asyncio
async def test_stats_omits_n_slots_when_manager_has_none():
    class _PlainManager:
        def stats(self):
            return {"models": []}

    wrapper = ModelManagerGateway(_PlainManager())
    out = await wrapper.stats()
    assert "n_slots" not in out


@pytest.mark.asyncio
async def test_interface_raises_runtime_error_when_model_not_loaded():
    mgr = _fake_manager()
    wrapper = ModelManagerGateway(mgr)
    with pytest.raises(RuntimeError, match="not loaded"):
        await wrapper.interface("ghost")


@pytest.mark.asyncio
async def test_interface_returns_actions_for_loaded_model():
    mgr = _fake_manager()
    mgr.stats = MagicMock(
        return_value={"models": [{"model_id": "acme/1", "actions": {"infer": {}}}]}
    )
    wrapper = ModelManagerGateway(mgr)
    info = await wrapper.interface("acme/1")
    assert info["model_id"] == "acme/1"
    assert info["actions"] == {"infer": {}}


@pytest.mark.asyncio
async def test_infer_requests_raw_prediction_from_manager():
    """Direct gateway must hand L1 the RAW prediction (serialize=False) — the
    registry-typed dict broke L1 serializers that expect .xyxy etc."""
    mgr = _fake_manager(process_return={"raw": 1})
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(model_id="m", image=b"x")
    kwargs = mgr.process_async.await_args.kwargs
    assert kwargs["serialize"] is False


@pytest.mark.asyncio
async def test_concurrent_ensure_loaded_loads_once():
    import asyncio
    import threading
    import time

    class _SlowManager:
        def __init__(self):
            self.loaded = set()
            self.load_calls = 0
            self._lock = threading.Lock()

        def __contains__(self, model_id):
            return model_id in self.loaded

        def load(self, model_id, api_key, device=None):
            with self._lock:
                self.load_calls += 1
            time.sleep(0.05)
            self.loaded.add(model_id)

    mgr = _SlowManager()
    wrapper = ModelManagerGateway(mgr)
    results = await asyncio.gather(
        wrapper.ensure_loaded("m"), wrapper.ensure_loaded("m")
    )
    assert [r[0] for r in results] == ["model_ready", "model_ready"]
    assert mgr.load_calls == 1


@pytest.mark.asyncio
async def test_load_deadline_raises_timeout_like_mmp_client():
    import asyncio
    import threading

    release = threading.Event()

    class _BlockedManager:
        def __init__(self):
            self.loaded = set()

        def __contains__(self, model_id):
            return model_id in self.loaded

        def load(self, model_id, api_key, **kwargs):
            release.wait(timeout=5)
            self.loaded.add(model_id)

    mgr = _BlockedManager()
    wrapper = ModelManagerGateway(mgr)
    with pytest.raises(asyncio.TimeoutError):
        await wrapper.load("m", "key", timeout_s=0.05)
    release.set()
    for _ in range(100):
        if "m" in mgr.loaded:
            break
        await asyncio.sleep(0.02)
    assert await wrapper.load("m", "key", timeout_s=0.05) == ("ok",)


@pytest.mark.asyncio
async def test_load_already_loaded_returns_ok_without_manager_call():
    class _Manager:
        def __init__(self):
            self.load_calls = 0

        def __contains__(self, model_id):
            return True

        def load(self, model_id, api_key, **kwargs):
            self.load_calls += 1

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr)
    assert await wrapper.load("m", "key") == ("ok",)
    assert mgr.load_calls == 0


@pytest.mark.asyncio
async def test_load_failure_maps_to_load_failed_code():
    class _Manager:
        def __contains__(self, model_id):
            return False

        def load(self, model_id, api_key, **kwargs):
            raise RuntimeError("weights download failed")

    wrapper = ModelManagerGateway(_Manager())
    assert await wrapper.load("m", "key") == (
        "error",
        5,
        _detail("RuntimeError", "weights download failed"),
    )
    assert (await wrapper.ensure_loaded("m"))[:2] == ("error", 5)


HELP_URL = "https://help.example/errors"


def _detail(error_type, message, help_url=None, status_code=None, restricted=False):
    return {
        "error_type": error_type,
        "message": message,
        "help_url": help_url,
        "status_code": status_code,
        "restricted": restricted,
    }


class _FailingManager:
    def __init__(self, error):
        self.error = error
        self.load_calls = 0

    def __contains__(self, model_id):
        return False

    def load(self, model_id, api_key, **kwargs):
        self.load_calls += 1
        raise self.error


LOAD_FAILURES = [
    pytest.param(
        ModelPackageRestrictedError("too big", help_url=HELP_URL),
        _detail("ModelPackageRestrictedError", "too big", HELP_URL, restricted=True),
        id="restricted",
    ),
    pytest.param(
        ModelPackageAlternativesExhaustedError(
            "none loaded",
            help_url=HELP_URL,
            alternatives_errors=[ModelPackageRestrictedError("too big")],
        ),
        _detail(
            "ModelPackageAlternativesExhaustedError",
            "none loaded",
            HELP_URL,
            restricted=True,
        ),
        id="alternatives-exhausted-restricted",
    ),
    pytest.param(
        ModelPackageAlternativesExhaustedError(
            "none loaded",
            help_url=HELP_URL,
            alternatives_errors=[RuntimeError("no cuda")],
        ),
        _detail("ModelPackageAlternativesExhaustedError", "none loaded", HELP_URL),
        id="alternatives-exhausted",
    ),
    pytest.param(
        NoModelPackagesAvailableError("no package", help_url=HELP_URL),
        _detail("NoModelPackagesAvailableError", "no package", HELP_URL),
        id="negotiation",
    ),
    pytest.param(
        UnauthorizedModelAccessError("denied"),
        _detail("UnauthorizedModelAccessError", "denied"),
        id="unauthorized",
    ),
    pytest.param(
        PaymentRequiredModelAccessError("no credits"),
        _detail("PaymentRequiredModelAccessError", "no credits", status_code=402),
        id="payment-required",
    ),
    pytest.param(
        ModelNotFoundError("missing"),
        _detail("ModelNotFoundError", "missing"),
        id="not-found",
    ),
    pytest.param(RuntimeError("boom"), _detail("RuntimeError", "boom"), id="runtime"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("error,detail", LOAD_FAILURES)
async def test_ensure_loaded_failure_describes_the_error(error, detail):
    import json

    wrapper = ModelManagerGateway(_FailingManager(error))

    status = await wrapper.ensure_loaded("m")

    assert status == ("error", 5, detail)
    assert json.loads(json.dumps(status[2])) == detail


@pytest.mark.asyncio
async def test_ensure_loaded_answers_busy_when_capacity_is_exhausted():
    import asyncio

    from inference_model_manager.model_manager import ModelCapacityExhaustedError

    manager = _FailingManager(ModelCapacityExhaustedError("every model is busy"))
    wrapper = ModelManagerGateway(manager)

    status = await wrapper.ensure_loaded("m")
    await asyncio.sleep(0)

    assert status == ("server_full", 1)
    assert wrapper.last_load_failure("m") is None
    assert await wrapper.ensure_loaded("m") == ("server_full", 1)
    assert manager.load_calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False])
async def test_explicit_load_answers_busy_when_capacity_is_exhausted(pinned):
    import asyncio

    from inference_model_manager.model_manager import ModelCapacityExhaustedError

    manager = _FailingManager(ModelCapacityExhaustedError("every model is busy"))
    wrapper = ModelManagerGateway(manager)

    status = await wrapper.load("m", "key", pinned=pinned)
    await asyncio.sleep(0)

    assert status == ("server_full", 1)
    assert wrapper.last_load_failure("m") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error,detail", LOAD_FAILURES)
@pytest.mark.parametrize("pinned", [True, False])
async def test_explicit_load_failure_describes_the_error(error, detail, pinned):
    wrapper = ModelManagerGateway(_FailingManager(error))

    status = await wrapper.load("m", "key", pinned=pinned)

    assert status == ("error", 5, detail)


@pytest.mark.asyncio
async def test_last_load_failure_reports_a_load_that_failed_after_the_wait_ended():
    import asyncio
    import threading

    release = threading.Event()

    class _SlowFailingManager(_FailingManager):
        def load(self, model_id, api_key, **kwargs):
            self.load_calls += 1
            release.wait(timeout=5)
            raise self.error

    mgr = _SlowFailingManager(ModelNotFoundError("missing"))
    wrapper = ModelManagerGateway(mgr, load_wait_s=0.05)

    assert wrapper.last_load_failure("m") is None
    assert await wrapper.ensure_loaded("m") == ("load_timeout", 0)
    assert wrapper.last_load_failure("m") is None
    release.set()
    for _ in range(200):
        if wrapper.last_load_failure("m") is not None:
            break
        await asyncio.sleep(0.01)

    failure = ("error", 5, _detail("ModelNotFoundError", "missing"))
    assert wrapper.last_load_failure("m") == failure
    assert wrapper.last_load_failure("m") == failure
    assert wrapper.last_load_failure("other") is None
    assert mgr.load_calls == 1


async def _failed_load(wrapper, model_id):
    import asyncio

    assert (await wrapper.ensure_loaded(model_id))[:2] == ("error", 5)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_remembered_load_failures_are_bounded_dropping_the_oldest(monkeypatch):
    from inference_server import gateway as gateway_mod

    monkeypatch.setattr(gateway_mod, "_MAX_REMEMBERED_LOAD_FAILURES", 3)
    wrapper = ModelManagerGateway(_FailingManager(RuntimeError("boom")))

    for index in range(6):
        await _failed_load(wrapper, f"m{index}")
    await _failed_load(wrapper, "m3")

    assert list(wrapper._load_failures) == ["m4", "m5", "m3"]
    assert wrapper.last_load_failure("m0") is None
    assert wrapper.last_load_failure("m3") is not None


def test_remembered_load_failures_bound_is_256():
    from inference_server import gateway as gateway_mod

    assert gateway_mod._MAX_REMEMBERED_LOAD_FAILURES == 256


@pytest.mark.asyncio
async def test_unload_drops_the_remembered_load_failure():
    class _Manager(_FailingManager):
        def unload(self, model_id, **kwargs):
            raise KeyError(model_id)

    wrapper = ModelManagerGateway(_Manager(RuntimeError("boom")))
    await _failed_load(wrapper, "m")
    await _failed_load(wrapper, "other")

    assert await wrapper.unload("m") == ("error", 6)

    assert wrapper.last_load_failure("m") is None
    assert wrapper.last_load_failure("other") is not None


@pytest.mark.asyncio
async def test_shutdown_clears_the_remembered_load_failures():
    class _Manager(_FailingManager):
        def shutdown(self):
            pass

    wrapper = ModelManagerGateway(_Manager(RuntimeError("boom")))
    await _failed_load(wrapper, "m")

    await wrapper.shutdown()

    assert wrapper._load_failures == {}


@pytest.mark.asyncio
async def test_load_failing_while_shutdown_waits_is_not_remembered():
    import asyncio
    import threading

    release = threading.Event()

    class _Manager(_FailingManager):
        def load(self, model_id, api_key, **kwargs):
            release.wait(timeout=5)
            raise self.error

        def shutdown(self):
            pass

    wrapper = ModelManagerGateway(_Manager(RuntimeError("boom")), load_wait_s=0.05)

    assert await wrapper.ensure_loaded("m") == ("load_timeout", 0)
    await wrapper.shutdown()
    release.set()
    for _ in range(20):
        await asyncio.sleep(0.01)

    assert wrapper._load_failures == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,message",
    [
        (
            RuntimeError(
                "Connectivity error for URL: https://host/x?api_key=SECRET&y=1"
            ),
            "Connectivity error for URL: https://host/***",
        ),
        (
            NoModelPackagesAvailableError(
                "no package at https://host/x?y=1&api_key=SECRET#SECRET then",
                help_url=HELP_URL,
            ),
            "no package at https://host/*** then",
        ),
        (
            RuntimeError(
                "bad md5 for https://user:SECRET@host:8443/a/b.onnx"
                "?X-Goog-Signature=abc#f"
            ),
            "bad md5 for https://host/***",
        ),
        (
            RuntimeError(
                "first https://one.example/a?token=SECRET and "
                "second http://two.example/b.bin?sig=SECRET&x=1 failed"
            ),
            "first https://one.example/*** and second http://two.example/*** failed",
        ),
        (
            RuntimeError("request with api_key=SECRET&service_secret=SECRET failed"),
            "request with api_key=***&service_secret=*** failed",
        ),
        (
            RuntimeError("no query in https://host/x/y.onnx here"),
            "no query in https://host/*** here",
        ),
        (
            RuntimeError("Is the model ready? Try again."),
            "Is the model ready? Try again.",
        ),
    ],
)
async def test_load_failure_message_hides_urls_and_secret_values(error, message):
    wrapper = ModelManagerGateway(_FailingManager(error))

    ensured = await wrapper.ensure_loaded("m")
    loaded = await wrapper.load("m", "key")

    for result in (ensured, loaded, wrapper.last_load_failure("m")):
        assert result[2]["message"] == message


@pytest.mark.parametrize(
    "text,expected",
    [
        ("api_key=SECRET", "api_key=***"),
        ('api_key="SECRET"', 'api_key="***"'),
        ('{"api_key": "SECRET"}', '{"api_key": "***"}'),
        ("api_key%3DSECRET", "api_key%3D***"),
        ("Authorization: Bearer SECRET", "Authorization: ***"),
        ("service_secret=abc&x=1", "service_secret=***&x=1"),
        ("https://user:S%45CRET@host/x", "https://host/***"),
        ("https://host/x#token=SECRET", "https://host/***"),
        ("https://host/x?token=abc'SECRET", "https://host/***"),
        (
            "https://a.example/x?k=1 then https://b.example:81/y",
            "https://a.example/*** then https://b.example/***",
        ),
        ("Is the model ready? Try again.", "Is the model ready? Try again."),
        ("weights download failed", "weights download failed"),
        ("https://host", "https://host"),
        ("https://host/", "https://host/"),
    ],
)
def test_redact_secrets_rewrites_urls_and_secret_values(text, expected):
    from inference_server.gateway import _redact_secrets

    assert _redact_secrets(text) == expected


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://user:secretvalue@host/", "https://host/***"),
        ("https://user:secretvalue@host", "https://host/***"),
        ("https://user:secretvalue@host:8443/", "https://host/***"),
        ("rtsp://admin:secretvalue@10.0.0.5", "rtsp://10.0.0.5/***"),
        ("https://secretvalue@host/", "https://host/***"),
        ("https://user:secretvalue@host/path?x=1", "https://host/***"),
        ("https://host/", "https://host/"),
        ("https://host", "https://host"),
        ("https://host:8443", "https://host:8443"),
    ],
)
def test_redact_secrets_masks_a_url_carrying_user_info(url, expected):
    from inference_server.gateway import _redact_secrets

    assert _redact_secrets(f"failed for {url} now") == f"failed for {expected} now"


def test_redact_secrets_keeps_an_email_address_next_to_a_bare_url():
    from inference_server.gateway import _redact_secrets

    text = "mail admin@example.com about https://host"

    assert _redact_secrets(text) == text


@pytest.mark.asyncio
async def test_last_load_failure_is_dropped_when_a_new_load_starts():
    import asyncio

    class _FailingOnceManager:
        def __init__(self):
            self.loaded = set()
            self.load_calls = 0

        def __contains__(self, model_id):
            return model_id in self.loaded

        def load(self, model_id, api_key, **kwargs):
            self.load_calls += 1
            if self.load_calls == 1:
                raise RuntimeError("boom")
            self.loaded.add(model_id)

    wrapper = ModelManagerGateway(_FailingOnceManager())

    assert (await wrapper.ensure_loaded("m"))[:2] == ("error", 5)
    await asyncio.sleep(0)
    assert wrapper.last_load_failure("m") == (
        "error",
        5,
        _detail("RuntimeError", "boom"),
    )
    assert await wrapper.ensure_loaded("m") == ("model_ready",)
    assert wrapper.last_load_failure("m") is None


@pytest.mark.asyncio
async def test_unload_missing_model_maps_to_not_loaded_code():
    class _Manager:
        def unload(self, model_id, **kwargs):
            raise KeyError(model_id)

    wrapper = ModelManagerGateway(_Manager())
    assert await wrapper.unload("ghost") == ("error", 6)


@pytest.mark.asyncio
async def test_unload_drains_the_model():
    class _Manager:
        calls: list = []

        def unload(self, model_id, **kwargs):
            self.calls.append((model_id, kwargs))

    manager = _Manager()

    assert await ModelManagerGateway(manager).unload("m") == ("ok",)
    assert manager.calls == [("m", {"drain": True})]


@pytest.mark.asyncio
async def test_load_kwargs_forwarded_to_manager_load():
    class _Manager:
        def __init__(self):
            self.load_kwargs = None

        def __contains__(self, model_id):
            return False

        def load(self, model_id, api_key, **kwargs):
            self.load_kwargs = kwargs

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr, load_kwargs={"backend": "subprocess"})
    assert await wrapper.load("m", "key") == ("ok",)
    assert mgr.load_kwargs["backend"] == "subprocess"

    mgr_default = _Manager()
    wrapper_default = ModelManagerGateway(mgr_default)
    await wrapper_default.load("m", "key")
    assert mgr_default.load_kwargs == {"pinned": True}


def test_budget_attrs_default_and_override():
    from inference_server import configuration

    mgr = _fake_manager()
    wrapper = ModelManagerGateway(mgr)
    assert wrapper.load_wait_s == configuration.LOAD_WAIT_S
    assert wrapper.infer_timeout_s == configuration.INFER_TIMEOUT_S
    assert wrapper.n_slots == 32

    wrapper_override = ModelManagerGateway(
        mgr, load_wait_s=600.0, infer_timeout_s=300.0
    )
    assert wrapper_override.load_wait_s == 600.0
    assert wrapper_override.infer_timeout_s == 300.0


@pytest.mark.asyncio
async def test_timed_out_load_shares_future_with_next_call():
    import threading

    release = threading.Event()

    class _Manager:
        def __init__(self):
            self.load_calls = 0
            self.loaded = set()

        def __contains__(self, model_id):
            return model_id in self.loaded

        def load(self, model_id, api_key, **kwargs):
            self.load_calls += 1
            release.wait(timeout=5)
            self.loaded.add(model_id)

    import asyncio

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr)
    with pytest.raises(asyncio.TimeoutError):
        await wrapper.load("m", "key", timeout_s=0.05)
    release.set()
    assert await wrapper.load("m", "key") == ("ok",)
    assert mgr.load_calls == 1


@pytest.mark.asyncio
async def test_ensure_loaded_bounded_by_load_wait_s():
    import threading

    release = threading.Event()

    class _Manager:
        def __contains__(self, model_id):
            return False

        def load(self, model_id, api_key, **kwargs):
            release.wait(timeout=5)

    wrapper = ModelManagerGateway(_Manager(), load_wait_s=0.05)
    try:
        assert await wrapper.ensure_loaded("m") == ("load_timeout", 0)
    finally:
        release.set()


@pytest.mark.asyncio
async def test_inner_load_timeout_error_is_load_failure_not_deadline():
    class _Manager:
        def __contains__(self, model_id):
            return False

        def load(self, model_id, api_key, **kwargs):
            raise TimeoutError("worker start timed out")

    wrapper = ModelManagerGateway(_Manager())
    assert await wrapper.load("m", "key", timeout_s=5.0) == (
        "error",
        5,
        _detail("TimeoutError", "worker start timed out"),
    )


@pytest.mark.asyncio
async def test_dead_backend_is_unloaded_and_reloaded():
    class _Manager:
        def __init__(self):
            self.healthy = False
            self.unload_calls = 0
            self.load_calls = 0

        def __contains__(self, model_id):
            return True

        def is_healthy(self, model_id):
            return self.healthy

        def unload(self, model_id):
            self.unload_calls += 1

        def load(self, model_id, api_key, **kwargs):
            self.load_calls += 1
            self.healthy = True

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr)
    assert await wrapper.ensure_loaded("m") == ("model_ready",)
    assert mgr.unload_calls == 1
    assert mgr.load_calls == 1
    assert await wrapper.ensure_loaded("m") == ("model_ready",)
    assert mgr.unload_calls == 1
    assert mgr.load_calls == 1


@pytest.mark.asyncio
async def test_abandoned_initiator_leaves_no_state_in_the_gateway():
    import asyncio
    import threading
    import time

    from inference_server.middlewares.model_load import MODEL_LOAD_EVENTS

    class _Events(list):
        pass

    release = threading.Event()

    class _Manager:
        def __init__(self):
            self.loaded = set()

        def __contains__(self, model_id):
            return model_id in self.loaded

        def load(self, model_id, api_key, **kwargs):
            release.wait(timeout=5)
            self.loaded.add(model_id)

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr, load_wait_s=0.05)
    events = _Events()
    events_ref = weakref.ref(events)
    token = MODEL_LOAD_EVENTS.set(events)
    try:
        assert await wrapper.ensure_loaded("m") == ("load_timeout", 0)
    finally:
        MODEL_LOAD_EVENTS.reset(token)
    del events
    release.set()
    deadline = time.monotonic() + 5
    while wrapper._pending_loads and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    gc.collect()

    assert "m" in mgr.loaded
    assert wrapper._pending_loads == {}
    assert not hasattr(wrapper, "_load_owners")
    assert events_ref() is None


class _RaisingManager:
    def __init__(self, exc):
        self._exc = exc

    async def process_async(self, model_id, **kwargs):
        raise self._exc


@pytest.mark.asyncio
async def test_infer_translates_model_input_error_to_value_error():
    class ModelInputError(Exception):
        pass

    wrapper = ModelManagerGateway(_RaisingManager(ModelInputError("bad prompt shape")))
    with pytest.raises(ValueError, match="bad prompt shape"):
        await wrapper.infer(model_id="m", image=b"x")


@pytest.mark.asyncio
async def test_infer_translates_prefixed_worker_error_to_value_error():
    from inference_model_manager.errors import INPUT_ERROR_PREFIX

    wrapper = ModelManagerGateway(
        _RaisingManager(RuntimeError(INPUT_ERROR_PREFIX + "point_labels must nest"))
    )
    with pytest.raises(ValueError, match="point_labels must nest"):
        await wrapper.infer(model_id="m", image=b"x")


@pytest.mark.asyncio
async def test_infer_translates_slot_capacity_to_payload_too_large():
    from inference_server.errors import PayloadTooLargeError

    wrapper = ModelManagerGateway(
        _RaisingManager(
            ValueError("Input 999 B > slot capacity 10 B — increase input_mb")
        )
    )
    with pytest.raises(PayloadTooLargeError):
        await wrapper.infer(model_id="m", image=b"x")


@pytest.mark.asyncio
async def test_infer_translates_pool_exhaustion_to_server_busy():
    from inference_server.errors import ServerBusyError

    wrapper = ModelManagerGateway(
        _RaisingManager(TimeoutError("No free SHM slots (pool size=8)"))
    )
    with pytest.raises(ServerBusyError) as raised:
        await wrapper.infer(model_id="m", image=b"x")
    assert raised.value.refusal is None


@pytest.mark.asyncio
async def test_infer_deadline_raises_timeout():
    import asyncio

    class _SlowManager:
        async def process_async(self, model_id, **kwargs):
            await asyncio.sleep(5)

    wrapper = ModelManagerGateway(_SlowManager(), infer_timeout_s=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await wrapper.infer(model_id="m", image=b"x")


@pytest.mark.asyncio
async def test_load_kwargs_dict_merged_into_manager_load():
    class _Manager:
        def __init__(self):
            self.load_kwargs = None

        def __contains__(self, model_id):
            return False

        def load(self, model_id, api_key, **kwargs):
            self.load_kwargs = kwargs

    mgr = _Manager()
    wrapper = ModelManagerGateway(
        mgr,
        load_kwargs={
            "backend": "subprocess",
            "decoder": "test-decoder",
            "batch_max_size": 4,
            "batch_max_delay_ms": 2.5,
        },
    )
    await wrapper.load("m", "key")
    assert mgr.load_kwargs["backend"] == "subprocess"
    assert mgr.load_kwargs["decoder"] == "test-decoder"
    assert mgr.load_kwargs["batch_max_size"] == 4
    assert mgr.load_kwargs["batch_max_delay_ms"] == 2.5


def _make_wire_manager(model_result, supports_rle=True):
    from inference_model_manager.dispatch import _get_registry
    from inference_model_manager.model_manager import ModelManager

    class _WireModel:
        def __init__(self):
            self.calls = []

        def segment(self, **kwargs):
            self.calls.append(dict(kwargs))
            return model_result

    if supports_rle:
        _WireModel.supported_mask_formats = {"rle"}

    _get_registry().register(
        _WireModel,
        "segment",
        default=True,
        validator=lambda kwargs: kwargs,
        serializer=lambda out, model: {"raw": out},
        response_type="test-v1",
    )

    class _WireBackend:
        state = "loaded"
        is_accepting = True

        def __init__(self):
            self.model = _WireModel()
            self.decoded = []

        def _decode_input(self, raw):
            self.decoded.append(raw)
            return "DECODED"

        def record_inference(self, t0, error=False):
            pass

    manager = ModelManager()
    backend = _WireBackend()
    manager._backends["wire/1"] = backend
    return manager, backend


def test_wire_marshalling_decodes_injects_rle_and_unwraps():
    manager, backend = _make_wire_manager(model_result=[["prompt-result"]])
    try:
        result = manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=b"jpegbytes",
        )
        assert backend.decoded == [b"jpegbytes"]
        call = backend.model.calls[0]
        assert call["images"] == "DECODED"
        assert call["mask_format"] == "rle"
        assert result == ["prompt-result"]
    finally:
        manager._backends.clear()
        manager.shutdown()


def test_wire_marshalling_respects_explicit_mask_format_and_no_rle_support():
    manager, backend = _make_wire_manager(model_result=["r"], supports_rle=True)
    try:
        manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=b"x",
            mask_format="dense",
        )
        assert backend.model.calls[0]["mask_format"] == "dense"
    finally:
        manager._backends.clear()
        manager.shutdown()

    manager2, backend2 = _make_wire_manager(model_result=["r"], supports_rle=False)
    try:
        manager2.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=b"x",
        )
        assert "mask_format" not in backend2.model.calls[0]
    finally:
        manager2._backends.clear()
        manager2.shutdown()


def test_wire_marshalling_off_is_passthrough():
    manager, backend = _make_wire_manager(model_result=[["prompt-result"]])
    try:
        result = manager.process(
            "wire/1", action="segment", serialize=False, images=b"rawbytes"
        )
        assert backend.decoded == []
        call = backend.model.calls[0]
        assert call["images"] == b"rawbytes"
        assert "mask_format" not in call
        assert result == [["prompt-result"]]
    finally:
        manager._backends.clear()
        manager.shutdown()


def test_wire_marshalling_decodes_image_lists_and_maps_per_image():
    manager, backend = _make_wire_manager(model_result=["r1", "r2"])
    try:
        result = manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=[b"a", b"b"],
        )
        assert backend.decoded == [b"a", b"b"]
        assert backend.model.calls[0]["images"] == ["DECODED", "DECODED"]
        assert result == ["r1", "r2"]
    finally:
        manager._backends.clear()
        manager.shutdown()


def test_wire_marshalling_retries_per_image_on_mismatched_batch():
    manager, backend = _make_wire_manager(model_result=["only-one"])
    try:
        result = manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=[b"a", b"b", b"c"],
        )
        # Batched call returned 1 result for 3 images -> worker semantics
        # retry each image individually (3 extra single-image calls).
        assert len(backend.model.calls) == 4
        assert result == ["only-one", "only-one", "only-one"]
        single_calls = backend.model.calls[1:]
        assert all(call["images"] == "DECODED" for call in single_calls)
    finally:
        manager._backends.clear()
        manager.shutdown()


def test_wire_marshalling_params_only_omits_images_kwarg():
    manager, backend = _make_wire_manager(model_result=["r"])
    try:
        manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=None,
            image_hashes=["h1"],
        )
        call = backend.model.calls[0]
        assert "images" not in call
        assert call["image_hashes"] == ["h1"]
    finally:
        manager._backends.clear()
        manager.shutdown()


def test_wire_marshalling_converts_tensors_to_numpy():
    torch = pytest.importorskip("torch")
    import numpy as np

    manager, _backend = _make_wire_manager(model_result=[{"masks": torch.ones(2, 2)}])
    try:
        result = manager.process(
            "wire/1",
            action="segment",
            serialize=False,
            wire_marshalling=True,
            images=b"x",
        )
        assert isinstance(result["masks"], np.ndarray)
    finally:
        manager._backends.clear()
        manager.shutdown()


@pytest.mark.asyncio
async def test_infer_passes_wire_marshalling_to_manager():
    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(model_id="m", image=b"x")
    assert mgr.process_async.await_args.kwargs["wire_marshalling"] is True


@pytest.mark.asyncio
async def test_real_manager_stats_shape_for_route_resolution():
    """The adapter resolves routes from stats()['models'][id]: actions,
    model_class_name, model_mro_names, class_names, key_points_classes,
    backend_type. Pin the shape against a real ModelManager."""
    from inference_model_manager.model_manager import ModelManager
    from inference_model_manager.registry_defaults import lazy_register_by_names

    lazy_register_by_names(["SAM3Torch"])

    class _FakeBackend:
        _model_mro_names = ["SAM3Torch", "object"]
        state = "loaded"

        def stats(self):
            return {"backend_type": "subprocess", "model_class_name": "SAM3Torch"}

        @property
        def class_names(self):
            return None

        @property
        def key_points_classes(self):
            return None

    manager = ModelManager()
    try:
        manager._backends["sam3/sam3_interactive"] = _FakeBackend()
        wrapper = ModelManagerGateway(manager)
        stats = await wrapper.stats()
        entry = stats["models"]["sam3/sam3_interactive"]
        assert entry["backend_type"] == "subprocess"
        assert entry["model_class_name"] == "SAM3Torch"
        assert entry["model_mro_names"] == ["SAM3Torch", "object"]
        assert entry["class_names"] is None
        assert entry["key_points_classes"] is None
        assert "segment_with_text_prompts" in entry["actions"]
        interface = await wrapper.interface("sam3/sam3_interactive")
        assert "embed_images" in interface["actions"]
    finally:
        manager._backends.clear()
        manager.shutdown()


@pytest.mark.asyncio
async def test_infer_empty_image_becomes_images_none():
    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(
        model_id="sam3/sam3_final",
        image=b"",
        action="segment_with_visual_prompts",
        params={"image_hashes": ["h1"]},
    )
    kwargs = mgr.process_async.await_args.kwargs
    assert kwargs["images"] is None
    assert kwargs["image_hashes"] == ["h1"]


# ---------------------------------------------------------------------------
# multi-instance routing keys
# ---------------------------------------------------------------------------


def test_routing_key_matches_mmp_composite_format():
    assert routing_key("acme/1") == "acme/1"
    assert routing_key("acme/1", "") == "acme/1"
    assert routing_key("acme/1", "b") == "acme/1:b"


def test_routed_model_id_strips_instance_suffix():
    assert routed_model_id("acme/1") == "acme/1"
    assert routed_model_id("acme/1:b") == "acme/1"


def test_capability_instance_mirrors_the_registration_identity():
    assert capability_instance(None) == ""
    assert capability_instance([]) == ""
    assert capability_instance(["image_embeddings"]) == "capabilities=image_embeddings"
    assert (
        capability_instance(["image_embeddings"], "feature_vector")
        == "capabilities=image_embeddings"
    )
    assert (
        capability_instance(["image_embeddings"], "logits")
        == "capabilities=image_embeddings;output_type=logits"
    )


def test_capability_load_kwargs_decode_the_instance_of_a_capability_key():
    key = routing_key("acme/1", capability_instance(["image_embeddings"], "logits"))

    assert key == "acme/1:capabilities=image_embeddings;output_type=logits"
    assert routed_model_id(key) == "acme/1"
    assert capability_load_kwargs(key) == {
        "required_capabilities": ["image_embeddings"],
        "output_type": "logits",
    }
    assert capability_load_kwargs(
        routing_key("acme/1", capability_instance(["image_embeddings"]))
    ) == {"required_capabilities": ["image_embeddings"]}
    assert capability_load_kwargs("acme/1") == {}
    assert capability_load_kwargs("acme/1:b") == {}
    assert capability_load_kwargs("acme/1:capabilities=image_embeddings:b") == {}


def test_registration_key_is_the_legacy_form_of_a_capability_key():
    instance = capability_instance(["image_embeddings"], "logits")

    assert (
        registration_key("ds/1", instance)
        == "ds/1:capabilities=image_embeddings:output_type=logits"
    )
    assert registration_key("ds/1", "blue") == "ds/1:blue"
    assert registration_key("ds/1") == "ds/1"
    assert parse_registration_key(
        "ds/1:capabilities=image_embeddings:output_type=logits"
    ) == ("ds/1", instance)
    assert parse_registration_key("ds/1:blue") == ("ds/1:blue", "")
    assert parse_registration_key("ds/1") == ("ds/1", "")


@pytest.mark.asyncio
async def test_ensure_loaded_with_a_capability_instance_loads_with_the_capability():
    mgr = _fake_manager()
    mgr.__contains__ = MagicMock(return_value=False)
    wrapper = ModelManagerGateway(mgr)
    instance = capability_instance(["image_embeddings"], "logits")

    status = await wrapper.ensure_loaded("acme/1", instance, "key")

    assert status[0] == "model_ready"
    args, kwargs = mgr.load.call_args
    assert args[0] == "acme/1:capabilities=image_embeddings;output_type=logits"
    assert kwargs["model_id_or_path"] == "acme/1"
    assert kwargs["required_capabilities"] == ["image_embeddings"]
    assert kwargs["output_type"] == "logits"


@pytest.mark.asyncio
async def test_infer_routes_by_instance():
    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(model_id="acme/1", image=b"x", instance="b")
    assert mgr.process_async.await_args.args[0] == "acme/1:b"


@pytest.mark.asyncio
async def test_infer_without_instance_keeps_bare_model_id():
    mgr = _fake_manager(process_return="ok")
    wrapper = ModelManagerGateway(mgr)
    await wrapper.infer(model_id="acme/1", image=b"x")
    assert mgr.process_async.await_args.args[0] == "acme/1"


@pytest.mark.asyncio
async def test_ensure_loaded_registers_instance_under_composite_key():
    mgr = _fake_manager()
    mgr.__contains__ = MagicMock(return_value=False)
    wrapper = ModelManagerGateway(mgr)
    status = await wrapper.ensure_loaded("acme/1", "b", "key")
    assert status[0] == "model_ready"
    args, kwargs = mgr.load.call_args
    assert args[0] == "acme/1:b"
    assert kwargs["model_id_or_path"] == "acme/1"


@pytest.mark.asyncio
async def test_ensure_loaded_without_instance_passes_no_path_override():
    mgr = _fake_manager()
    mgr.__contains__ = MagicMock(return_value=False)
    wrapper = ModelManagerGateway(mgr)
    await wrapper.ensure_loaded("acme/1", "", "key")
    args, kwargs = mgr.load.call_args
    assert args[0] == "acme/1"
    assert "model_id_or_path" not in kwargs


@pytest.mark.asyncio
async def test_ensure_loaded_isolates_instances_from_each_other():
    mgr = _fake_manager()
    present: set[str] = set()
    mgr.__contains__ = MagicMock(side_effect=lambda key: key in present)
    mgr.load = MagicMock(side_effect=lambda key, *a, **kw: present.add(key))
    mgr.is_healthy = MagicMock(return_value=True)
    wrapper = ModelManagerGateway(mgr)

    await wrapper.ensure_loaded("acme/1", "b", "key")
    await wrapper.ensure_loaded("acme/1", "c", "key")
    await wrapper.ensure_loaded("acme/1", "b", "key")

    assert present == {"acme/1:b", "acme/1:c"}
    assert [call.args[0] for call in mgr.load.call_args_list] == [
        "acme/1:b",
        "acme/1:c",
    ]


@pytest.mark.asyncio
async def test_load_admin_route_splits_instance_suffix_for_weights():
    mgr = _fake_manager()
    mgr.__contains__ = MagicMock(return_value=False)
    wrapper = ModelManagerGateway(mgr)
    assert (await wrapper.load("acme/1:b", "key"))[0] == "ok"
    args, kwargs = mgr.load.call_args
    assert args[0] == "acme/1:b"
    assert kwargs["model_id_or_path"] == "acme/1"


class TestLoadPinsModel:
    @pytest.mark.asyncio
    async def test_gateway_load_pins_after_success(self):
        mgr = _fake_manager()
        pinned = []
        mgr.pin = lambda mid: pinned.append(mid)
        wrapper = ModelManagerGateway(mgr)
        result = await wrapper.load("m1", api_key="k")
        assert result == ("ok",)
        assert pinned == ["m1"]

    @pytest.mark.asyncio
    async def test_gateway_load_tolerates_manager_without_pin(self):
        class _Manager:
            def __contains__(self, model_id):
                return False

            def load(self, model_id, api_key, **kwargs):
                pass

        wrapper = ModelManagerGateway(_Manager())
        result = await wrapper.load("m1", api_key="k")
        assert result == ("ok",)

    @pytest.mark.asyncio
    async def test_gateway_load_pins_already_loaded_model(self):
        mgr = _fake_manager()
        mgr.__contains__ = MagicMock(return_value=True)
        pinned = []
        mgr.pin = lambda mid: pinned.append(mid)
        wrapper = ModelManagerGateway(mgr)
        result = await wrapper.load("m1", api_key="k")
        assert result == ("ok",)
        assert pinned == ["m1"]
        mgr.load.assert_not_called()


class TestPreloadModels:
    @pytest.mark.asyncio
    async def test_preloads_each_id_and_swallows_failures(self):
        from inference_server.app import _preload_models

        calls = []

        class _Proxy:
            async def load(self, mid, api_key="", timeout_s=None, pinned=True):
                calls.append((mid, api_key))
                if mid == "bad":
                    raise RuntimeError("boom")
                return ("ok",)

        state = SimpleNamespace(preload_finished=False)
        await _preload_models(
            state, _Proxy(), [("a", "k"), ("bad", "k"), ("b", "k")], []
        )
        assert {c[0] for c in calls} == {"a", "bad", "b"}
        assert all(c[1] == "k" for c in calls)
        assert state.preload_finished is True


class _CapBackend:
    """Backend stand-in for capacity/eviction tests against a real manager."""

    model = None

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.state = "loaded"
        self.device = "cpu"
        self.last_used_ts = None
        self.drained = False

    def drain_and_unload(self, timeout_s: float = 30.0) -> None:
        self.drained = True
        self.state = "unhealthy"

    def unload(self) -> None:
        self.state = "unhealthy"


class _PinTrackingManager:
    """Manager double recording whether each load asked to be pinned."""

    def __init__(self, evictions_before_pin: int = 0):
        self.loaded: set[str] = set()
        self.pinned: set[str] = set()
        self.load_calls = 0
        self._evictions_left = evictions_before_pin
        self.release = None

    def __contains__(self, model_id):
        return model_id in self.loaded

    def load(self, model_id, api_key, **kwargs):
        self.load_calls += 1
        if self.release is not None:
            self.release.wait(timeout=5)
        self.loaded.add(model_id)
        if kwargs.get("pinned"):
            self.pinned.add(model_id)

    def unload(self, model_id, **kwargs):
        self.loaded.discard(model_id)
        self.pinned.discard(model_id)

    def pin(self, model_id):
        if self._evictions_left:
            self._evictions_left -= 1
            self.loaded.discard(model_id)
            self.pinned.discard(model_id)
            raise KeyError(model_id)
        if model_id not in self.loaded:
            raise KeyError(model_id)
        self.pinned.add(model_id)


class TestPinnedLoadRace:
    @pytest.mark.asyncio
    async def test_concurrent_loads_at_cap_all_end_pinned_and_present(
        self, monkeypatch
    ):
        import asyncio
        import threading

        import inference_model_manager.configuration as mm_cfg
        from inference_model_manager.model_manager import ModelManager

        monkeypatch.setattr(mm_cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        manager = ModelManager()
        manager._create_backend = lambda model_id, api_key, backend, **kw: _CapBackend(
            model_id
        )
        model_ids = ["m0", "m1", "m2", "m3"]

        real_load = manager.load
        counter_lock = threading.Lock()
        pending = [len(model_ids)]
        all_registered = threading.Event()

        def _gated_load(model_id, api_key, **kwargs):
            real_load(model_id, api_key, **kwargs)
            with counter_lock:
                pending[0] -= 1
                if pending[0] == 0:
                    all_registered.set()
            all_registered.wait(timeout=5)

        manager.load = _gated_load
        try:
            wrapper = ModelManagerGateway(manager)
            results = await asyncio.gather(
                *(wrapper.load(mid, "key") for mid in model_ids)
            )
            assert results == [("ok",)] * len(model_ids)
            assert set(manager.loaded_models) == set(model_ids)
            assert manager._pinned == set(model_ids)
        finally:
            manager.load = real_load
            manager.shutdown()

    @pytest.mark.asyncio
    async def test_load_unpinned_evictable(self, monkeypatch):
        import inference_model_manager.configuration as mm_cfg
        from inference_model_manager.model_manager import ModelManager

        monkeypatch.setattr(mm_cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
        manager = ModelManager()
        manager._create_backend = lambda model_id, api_key, backend, **kw: _CapBackend(
            model_id
        )
        try:
            wrapper = ModelManagerGateway(manager)

            assert await wrapper.load("m0", "key", pinned=False) == ("ok",)
            assert manager._pinned == set()

            assert await wrapper.load("m1", "key", pinned=False) == ("ok",)
            assert manager.loaded_models == ["m1"]
            assert manager._pinned == set()
        finally:
            manager.shutdown()

    @pytest.mark.asyncio
    async def test_load_unpinned_skips_pin(self):
        mgr = _PinTrackingManager()
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.load("m", "key", pinned=False) == ("ok",)
        assert mgr.loaded == {"m"}
        assert mgr.pinned == set()

    @pytest.mark.asyncio
    async def test_ensure_loaded_keeps_auto_loads_unpinned(self):
        mgr = _PinTrackingManager()
        wrapper = ModelManagerGateway(mgr)

        assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"
        assert mgr.loaded == {"m"}
        assert mgr.pinned == set()

    @pytest.mark.asyncio
    async def test_load_joining_inflight_ensure_loaded_ends_pinned(self):
        import asyncio
        import threading

        mgr = _PinTrackingManager()
        mgr.release = threading.Event()
        wrapper = ModelManagerGateway(mgr)
        try:
            ensure = asyncio.create_task(wrapper.ensure_loaded("m", "", "key"))
            await asyncio.sleep(0.05)
            explicit = asyncio.create_task(wrapper.load("m", "key"))
            await asyncio.sleep(0.05)
        finally:
            mgr.release.set()

        assert (await ensure)[0] == "model_ready"
        assert await explicit == ("ok",)
        assert mgr.load_calls == 1
        assert mgr.pinned == {"m"}

    @pytest.mark.asyncio
    async def test_load_reloads_when_eviction_wins_the_pin_race(self):
        mgr = _PinTrackingManager(evictions_before_pin=1)
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.load("m", "key") == ("ok",)
        assert "m" in mgr.loaded
        assert mgr.pinned == {"m"}
        assert mgr.load_calls == 2

    @pytest.mark.asyncio
    async def test_load_errors_instead_of_ok_when_model_stays_absent(self):
        mgr = _PinTrackingManager(evictions_before_pin=2)
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.load("m", "key") == ("error", 5)
        assert "m" not in mgr.loaded
        assert mgr.load_calls == 2

    @pytest.mark.asyncio
    async def test_ensure_loaded_after_failed_pinned_load_is_pinned(self):
        class _FailingFirstLoadManager(_PinTrackingManager):
            def __init__(self):
                super().__init__()
                self._failed_once = False

            def load(self, model_id, api_key, **kwargs):
                if not self._failed_once:
                    self._failed_once = True
                    raise RuntimeError("weights unavailable")
                super().load(model_id, api_key, **kwargs)

        mgr = _FailingFirstLoadManager()
        wrapper = ModelManagerGateway(mgr)

        assert (await wrapper.load("m", "key"))[0] == "error"
        assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"
        assert mgr.loaded == {"m"}
        assert mgr.pinned == {"m"}

    @pytest.mark.asyncio
    async def test_unload_forgets_pin_request(self):
        mgr = _PinTrackingManager()
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.load("m", "key") == ("ok",)
        assert await wrapper.unload("m") == ("ok",)
        assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"
        assert mgr.loaded == {"m"}
        assert mgr.pinned == set()


class _VanishingManager:
    """Manager double whose process_async fails the first N calls."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.process_calls = 0
        self.load_calls = 0
        self.loaded: set[str] = set()

    def __contains__(self, model_id):
        return model_id in self.loaded

    def load(self, model_id, api_key, **kwargs):
        self.load_calls += 1
        self.loaded.add(model_id)

    async def process_async(self, model_id, **kwargs):
        self.process_calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return {"served": model_id}


class _EvictingManager:
    """Manager double whose first process_async call evicts the model, so a
    mid-request reload must actually run rather than short-circuit as healthy."""

    def __init__(self, error):
        self.error = error
        self.process_calls = 0
        self.load_calls: list[tuple[str, str]] = []
        self.loaded: set[str] = set()

    def __contains__(self, model_id):
        return model_id in self.loaded

    def load(self, model_id, api_key, **kwargs):
        self.load_calls.append((api_key, kwargs.get("device", "")))
        self.loaded.add(model_id)

    async def process_async(self, model_id, **kwargs):
        self.process_calls += 1
        if self.process_calls == 1:
            self.loaded.discard(model_id)
            raise self.error
        return {"served": model_id}


class TestInferRetriesLostModel:
    @pytest.mark.asyncio
    async def test_infer_reloads_and_retries_once_after_key_error(self):
        mgr = _VanishingManager([ModelNotLoadedError("Model 'm' is not loaded")])
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.infer(model_id="m", image=b"x") == {"served": "m"}
        assert mgr.process_calls == 2
        assert mgr.load_calls == 1

    @pytest.mark.asyncio
    async def test_infer_reloads_and_retries_once_after_drained_backend(self):
        mgr = _VanishingManager(
            [RuntimeError("Backend 'm' not accepting requests (state=draining)")]
        )
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.infer(model_id="m", image=b"x") == {"served": "m"}
        assert mgr.process_calls == 2
        assert mgr.load_calls == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "second_error",
        [
            ModelNotLoadedError("Model 'm' is not loaded"),
            RuntimeError("Backend 'm' not accepting requests (state=unhealthy)"),
        ],
    )
    async def test_infer_answers_server_busy_when_retry_loses_model_again(
        self, second_error
    ):
        from inference_server.errors import ServerBusyError

        mgr = _VanishingManager(
            [ModelNotLoadedError("Model 'm' is not loaded"), second_error]
        )
        wrapper = ModelManagerGateway(mgr)

        with pytest.raises(ServerBusyError) as raised:
            await wrapper.infer(model_id="m", image=b"x")
        assert raised.value.__cause__ is second_error
        assert raised.value.refusal is None
        assert mgr.process_calls == 2

    @pytest.mark.asyncio
    async def test_infer_answers_server_busy_when_reload_is_refused(self):
        from inference_model_manager.model_manager import ModelCapacityExhaustedError
        from inference_server.errors import ServerBusyError

        class _RefusingReloadManager(_VanishingManager):
            def load(self, model_id, api_key, **kwargs):
                self.load_calls += 1
                raise ModelCapacityExhaustedError("every loaded model is busy")

        mgr = _RefusingReloadManager([ModelNotLoadedError("Model 'm' is not loaded")])
        wrapper = ModelManagerGateway(mgr)

        with pytest.raises(ServerBusyError) as raised:
            await wrapper.infer(model_id="m", image=b"x")
        assert raised.value.refusal == "no_room"
        assert mgr.process_calls == 1
        assert mgr.load_calls == 1
        assert wrapper.last_load_failure("m") is None

    @pytest.mark.asyncio
    async def test_infer_propagates_unrelated_second_failure(self):
        mgr = _VanishingManager(
            [
                ModelNotLoadedError("Model 'm' is not loaded"),
                RuntimeError("model failed"),
            ]
        )
        wrapper = ModelManagerGateway(mgr)

        with pytest.raises(RuntimeError, match="model failed"):
            await wrapper.infer(model_id="m", image=b"x")
        assert mgr.process_calls == 2

    @pytest.mark.asyncio
    async def test_infer_retries_after_direct_backend_model_dropped(self):
        from inference_model_manager.backends.direct import DirectBackend

        backend = DirectBackend.__new__(DirectBackend)
        try:
            backend._model
        except AttributeError as dropped:
            error = dropped
        mgr = _VanishingManager([error])
        wrapper = ModelManagerGateway(mgr)

        assert await wrapper.infer(model_id="m", image=b"x") == {"served": "m"}
        assert mgr.process_calls == 2
        assert mgr.load_calls == 1

    @pytest.mark.asyncio
    async def test_infer_does_not_retry_unrelated_attribute_error(self):
        mgr = _VanishingManager([AttributeError("'NoneType' has no attribute 'x'")])
        wrapper = ModelManagerGateway(mgr)

        with pytest.raises(AttributeError):
            await wrapper.infer(model_id="m", image=b"x")
        assert mgr.process_calls == 1

    @pytest.mark.asyncio
    async def test_infer_does_not_retry_unrelated_runtime_error(self):
        mgr = _VanishingManager([RuntimeError("ModelManager is shutting down")])
        wrapper = ModelManagerGateway(mgr)

        with pytest.raises(RuntimeError, match="shutting down"):
            await wrapper.infer(model_id="m", image=b"x")
        assert mgr.process_calls == 1
        assert mgr.load_calls == 0

    @pytest.mark.asyncio
    async def test_infer_reload_reuses_original_load_context(self):
        mgr = _EvictingManager(ModelNotLoadedError("Model 'm' is not loaded"))
        wrapper = ModelManagerGateway(mgr)

        loaded = await wrapper.ensure_loaded("m", "", "authorized-key", "cuda:1")
        assert loaded == ("model_ready",)
        assert await wrapper.ensure_loaded("m") == ("model_ready",)

        assert await wrapper.infer(model_id="m", image=b"x") == {"served": "m"}
        assert mgr.load_calls == [
            ("authorized-key", "cuda:1"),
            ("authorized-key", "cuda:1"),
        ]

    @pytest.mark.asyncio
    async def test_infer_raises_server_busy_when_reload_times_out(self):
        from inference_server.errors import ServerBusyError

        mgr = _VanishingManager([ModelNotLoadedError("Model 'm' is not loaded")])
        wrapper = ModelManagerGateway(mgr)
        wrapper.ensure_loaded = AsyncMock(return_value=("load_timeout", 5))

        with pytest.raises(ServerBusyError) as raised:
            await wrapper.infer(model_id="m", image=b"x")
        assert raised.value.refusal == "load_timeout"
        assert mgr.process_calls == 1

    @pytest.mark.asyncio
    async def test_infer_raises_server_busy_when_reload_reports_server_full(self):
        from inference_server.errors import ServerBusyError

        mgr = _VanishingManager([ModelNotLoadedError("Model 'm' is not loaded")])
        wrapper = ModelManagerGateway(mgr)
        wrapper.ensure_loaded = AsyncMock(return_value=("server_full", 1))

        with pytest.raises(ServerBusyError, match="reload refused") as raised:
            await wrapper.infer(model_id="m", image=b"x")
        assert raised.value.refusal == "no_room"
        assert mgr.process_calls == 1

    @pytest.mark.asyncio
    async def test_infer_raises_runtime_error_when_reload_fails(self):
        mgr = _VanishingManager([ModelNotLoadedError("Model 'm' is not loaded")])
        wrapper = ModelManagerGateway(mgr)
        wrapper.ensure_loaded = AsyncMock(return_value=("error", 5))

        with pytest.raises(RuntimeError, match="reload after eviction failed"):
            await wrapper.infer(model_id="m", image=b"x")
        assert mgr.process_calls == 1


class _Stage:
    pass


@pytest.mark.asyncio
async def test_failed_pipeline_stage_is_released_without_cyclic_gc():
    from inference_model_manager.model_manager import ModelManager

    created = []

    def _det_then_fail(model_id, **kwargs):
        if model_id.startswith("pp-ocrv6-det/"):
            created.append(_Stage())
            return created[-1]
        raise ModelNotFoundError("rec")

    manager = ModelManager()
    gc.disable()
    try:
        wrapper = ModelManagerGateway(manager)
        with patch(
            "inference_models.models.auto_loaders.core.AutoModel.from_pretrained",
            side_effect=_det_then_fail,
        ):
            assert await wrapper.ensure_loaded("pp_ocr/small-small", api_key="k") == (
                "error",
                5,
                _detail("ModelNotFoundError", "rec"),
            )
        ref = weakref.ref(created[0])
        created.clear()
        assert ref() is None
    finally:
        gc.enable()
        manager.shutdown()


@pytest.mark.asyncio
async def test_stream_pipeline_methods_run_on_model_executor():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    threads = {}

    def _record(name, value):
        def _call(model_id):
            threads[name] = (threading.current_thread().name, model_id)
            return value

        return _call

    mgr = _fake_manager()
    mgr.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-exec")
    mgr.model_supports_stream_pipeline = _record("supports", True)
    mgr.get_model_pipeline_depth = _record("depth", 2)
    mgr.flush_model_stream_pipeline = _record("flush", ["tail"])
    mgr.shutdown_model_stream_pipeline = _record("shutdown", None)
    gateway = ModelManagerGateway(mgr)
    try:
        results = (
            await gateway.model_supports_stream_pipeline("seg/1"),
            await gateway.get_model_pipeline_depth("seg/1"),
            await gateway.flush_model_stream_pipeline("seg/1"),
            await gateway.shutdown_model_stream_pipeline("seg/1"),
        )
    finally:
        mgr.executor.shutdown(wait=True)

    assert results == (True, 2, ["tail"], None)
    assert set(threads) == {"supports", "depth", "flush", "shutdown"}
    for thread_name, model_id in threads.values():
        assert thread_name.startswith("model-exec")
        assert model_id == "seg/1"


class _SlowPinTrackingManager(_PinTrackingManager):
    def load(self, model_id, api_key, **kwargs):
        time.sleep(0.6)
        super().load(model_id, api_key, **kwargs)


@pytest.mark.asyncio
async def test_pinned_load_and_its_reload_after_eviction_share_one_deadline():
    wrapper = ModelManagerGateway(_SlowPinTrackingManager(evictions_before_pin=1))
    started = time.monotonic()

    with pytest.raises(asyncio.TimeoutError):
        await wrapper.load("m", "key", timeout_s=1.0)

    assert time.monotonic() - started < 1.15


@pytest.mark.asyncio
async def test_unload_waits_for_an_in_flight_load_of_the_same_model():
    mgr = _PinTrackingManager()
    mgr.release = threading.Event()
    wrapper = ModelManagerGateway(mgr)
    try:
        ensure = asyncio.create_task(wrapper.ensure_loaded("m", "", "key"))
        await asyncio.sleep(0.05)
        unload = asyncio.create_task(wrapper.unload("m"))
        await asyncio.sleep(0.05)
        assert not unload.done()
    finally:
        mgr.release.set()

    assert (await ensure)[0] == "model_ready"
    assert await unload == ("ok",)
    assert mgr.loaded == set()


class _SlowUnloadManager(_PinTrackingManager):
    def unload(self, model_id, **kwargs):
        time.sleep(1.0)
        super().unload(model_id, **kwargs)


async def _while_unloading(wrapper, call):
    assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"
    unload = asyncio.create_task(wrapper.unload("m"))
    await asyncio.sleep(0.05)
    started = time.monotonic()
    try:
        return await call(), time.monotonic() - started
    except asyncio.TimeoutError as error:
        return error, time.monotonic() - started
    finally:
        await unload


@pytest.mark.asyncio
async def test_load_waiting_for_an_unload_keeps_to_its_deadline():
    wrapper = ModelManagerGateway(_SlowUnloadManager())

    outcome, elapsed = await _while_unloading(
        wrapper, lambda: wrapper.load("m", "key", timeout_s=0.3)
    )

    assert isinstance(outcome, asyncio.TimeoutError)
    assert elapsed < 0.45


@pytest.mark.asyncio
async def test_ensure_loaded_waiting_for_an_unload_keeps_to_its_load_wait():
    wrapper = ModelManagerGateway(_SlowUnloadManager(), load_wait_s=0.3)

    outcome, elapsed = await _while_unloading(
        wrapper, lambda: wrapper.ensure_loaded("m", "", "key")
    )

    assert outcome == ("load_timeout", 0)
    assert elapsed < 0.45


class _SlowPinEvictingManager(_SlowUnloadManager):
    def pin(self, model_id):
        if self._evictions_left:
            time.sleep(0.3)
        super().pin(model_id)


@pytest.mark.asyncio
async def test_reload_after_eviction_does_not_wait_for_the_lock_once_the_budget_is_spent():
    wrapper = ModelManagerGateway(_SlowPinEvictingManager(evictions_before_pin=1))
    assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"

    async def _hold_briefly():
        async with wrapper._model_lock("m"):
            await asyncio.sleep(0.02)

    holder = asyncio.create_task(_hold_briefly())
    await asyncio.sleep(0)
    started = time.monotonic()
    load = asyncio.create_task(wrapper.load("m", "key", timeout_s=0.3))
    await asyncio.sleep(0.005)
    unload = asyncio.create_task(wrapper.unload("m"))

    with pytest.raises(asyncio.TimeoutError):
        await load
    elapsed = time.monotonic() - started
    await holder
    await unload

    assert elapsed < 0.45


@pytest.mark.asyncio
async def test_load_keeps_to_its_deadline_while_the_lock_passes_to_a_queued_waiter():
    wrapper = ModelManagerGateway(_PinTrackingManager())

    async def _hold(seconds):
        async with wrapper._model_lock("m"):
            await asyncio.sleep(seconds)

    async def _release_then_load():
        await _hold(0.02)
        started = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            await wrapper.load("m", "key", timeout_s=0.05)
        return time.monotonic() - started

    first = asyncio.create_task(_release_then_load())
    await asyncio.sleep(0)
    queued = asyncio.create_task(_hold(0.5))

    elapsed = await first
    await queued

    assert elapsed < 0.3


@pytest.mark.asyncio
async def test_zero_timeout_load_returns_at_once_during_an_unload_and_loads_after_it():
    wrapper = ModelManagerGateway(_SlowUnloadManager())

    outcome, elapsed = await _while_unloading(
        wrapper, lambda: wrapper.load("m", "key", timeout_s=0)
    )
    for _ in range(100):
        if "m" in wrapper.manager:
            break
        await asyncio.sleep(0.02)

    assert isinstance(outcome, asyncio.TimeoutError)
    assert elapsed < 0.3
    assert "m" in wrapper.manager


@pytest.mark.asyncio
async def test_repeated_timeouts_behind_one_unload_leave_a_single_deferred_start():
    mgr = _SlowUnloadManager()
    wrapper = ModelManagerGateway(mgr, load_wait_s=0)

    async def _timed_out_calls():
        tasks_before = len(asyncio.all_tasks())
        for _ in range(5):
            assert await wrapper.ensure_loaded("m", "", "key") == ("load_timeout", 0)
        return len(asyncio.all_tasks()) - tasks_before

    deferred, _ = await _while_unloading(wrapper, _timed_out_calls)
    for _ in range(100):
        if "m" in mgr:
            break
        await asyncio.sleep(0.02)

    assert deferred == 1
    assert mgr.load_calls == 2


async def _hold_the_model_lock(wrapper, release):
    async with wrapper._model_lock("m"):
        await release.wait()


@pytest.mark.asyncio
async def test_unload_queued_before_a_load_timed_out_is_not_undone_by_its_deferred_start():
    mgr = _PinTrackingManager()
    wrapper = ModelManagerGateway(mgr)
    assert (await wrapper.ensure_loaded("m", "", "key"))[0] == "model_ready"
    release = asyncio.Event()
    holder = asyncio.create_task(_hold_the_model_lock(wrapper, release))
    await asyncio.sleep(0)
    load = asyncio.create_task(wrapper.load("m", "other-key", timeout_s=0.1))
    await asyncio.sleep(0)
    unload = asyncio.create_task(wrapper.unload("m"))
    await asyncio.sleep(0)
    with pytest.raises(asyncio.TimeoutError):
        await load
    deferred_start, _ = wrapper._deferred_load_starts["m"]
    release.set()
    await holder

    assert await unload == ("ok",)
    await asyncio.wait([deferred_start])
    await asyncio.gather(*wrapper._pending_loads.values())
    assert "m" not in mgr
    assert mgr.load_calls == 1


@pytest.mark.asyncio
async def test_deferred_load_start_loads_nothing_once_shutdown_has_begun():
    class _Manager(_PinTrackingManager):
        def shutdown(self):
            pass

    mgr = _Manager()
    wrapper = ModelManagerGateway(mgr)
    release = asyncio.Event()
    holder = asyncio.create_task(_hold_the_model_lock(wrapper, release))
    await asyncio.sleep(0)
    with pytest.raises(asyncio.TimeoutError):
        await wrapper.load("m", "key", timeout_s=0)
    deferred_start, _ = wrapper._deferred_load_starts["m"]
    await wrapper.shutdown()
    release.set()
    await holder

    await deferred_start
    await asyncio.gather(*wrapper._pending_loads.values())
    assert mgr.load_calls == 0
