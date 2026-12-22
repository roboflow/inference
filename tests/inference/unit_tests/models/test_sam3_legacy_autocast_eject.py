"""Unit tests for the bf16 autocast eject in the legacy SAM3 interactive model."""

import importlib
import sys
from threading import RLock
from types import ModuleType, SimpleNamespace
from typing import Generator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

# Meta's `sam3` package is not installed in the unit-test environment, so the
# module under test cannot be imported without stubbing it.
_SAM3_PACKAGE_MODULES = [
    "sam3",
    "sam3.eval",
    "sam3.eval.postprocessors",
    "sam3.model",
    "sam3.model.data_misc",
    "sam3.model.sam3_image_processor",
    "sam3.model.utils",
    "sam3.model.utils.misc",
    "sam3.train",
    "sam3.train.masks_ops",
    "sam3.train.data",
    "sam3.train.data.collator",
    "sam3.train.data.sam3_image_dataset",
    "sam3.train.transforms",
    "sam3.train.transforms.basic_for_api",
]

MODULE = "inference.models.sam3.visual_segmentation"


@pytest.fixture()
def legacy_module() -> Generator[ModuleType, None, None]:
    """Imports the module under test with `sam3` stubbed, per test.

    `patch.dict` restores `sys.modules` to its pre-test state on exit, which
    drops both the stubs and the modules imported against them.
    """
    importlib.import_module("torchvision")
    importlib.import_module("inference.core.managers.sam3_metrics")
    stubs = {name: MagicMock() for name in _SAM3_PACKAGE_MODULES}
    with patch.dict(sys.modules, stubs):
        sys.modules.pop(MODULE, None)
        yield importlib.import_module(MODULE)


class _RecordingContext:
    def __init__(self, exit_error: Exception = None) -> None:
        self.exit_calls = []
        self._exit_error = exit_error

    def __exit__(self, *args) -> None:
        self.exit_calls.append(args)
        if self._exit_error is not None:
            raise self._exit_error


def _sam3_model_with_tracker_context(ctx) -> SimpleNamespace:
    tracker = SimpleNamespace(bf16_context=ctx)
    return SimpleNamespace(inst_interactive_predictor=SimpleNamespace(model=tracker))


def test_eject_exits_the_leaked_context_and_clears_it(
    legacy_module: ModuleType,
) -> None:
    # given
    ctx = _RecordingContext()
    sam3_model = _sam3_model_with_tracker_context(ctx)

    # when
    legacy_module._eject_sam3_leaked_bf16_autocast(sam3_model)

    # then
    assert ctx.exit_calls == [(None, None, None)]
    assert sam3_model.inst_interactive_predictor.model.bf16_context is None


def test_eject_turns_off_an_autocast_left_on_by_the_loader(
    legacy_module: ModuleType,
) -> None:
    # given - the leak in sam3: autocast entered with __enter__ and never exited
    # (CPU autocast here, so the test runs without a GPU)
    ctx = torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    ctx.__enter__()
    sam3_model = _sam3_model_with_tracker_context(ctx)
    try:
        assert torch.is_autocast_enabled("cpu")

        # when
        legacy_module._eject_sam3_leaked_bf16_autocast(sam3_model)

        # then
        assert not torch.is_autocast_enabled("cpu")
        assert sam3_model.inst_interactive_predictor.model.bf16_context is None
    finally:
        if torch.is_autocast_enabled("cpu"):
            ctx.__exit__(None, None, None)


@pytest.mark.parametrize(
    "sam3_model",
    [
        SimpleNamespace(),
        SimpleNamespace(inst_interactive_predictor=None),
        SimpleNamespace(inst_interactive_predictor=SimpleNamespace()),
        SimpleNamespace(
            inst_interactive_predictor=SimpleNamespace(model=SimpleNamespace())
        ),
        SimpleNamespace(
            inst_interactive_predictor=SimpleNamespace(
                model=SimpleNamespace(bf16_context=None)
            )
        ),
    ],
    ids=[
        "no-inst-predictor",
        "inst-predictor-none",
        "no-tracker",
        "no-context",
        "context-none",
    ],
)
def test_eject_does_nothing_when_there_is_no_leaked_context(
    legacy_module: ModuleType, sam3_model: SimpleNamespace
) -> None:
    # when / then - no error
    legacy_module._eject_sam3_leaked_bf16_autocast(sam3_model)


def test_eject_clears_the_context_even_when_exit_raises(
    legacy_module: ModuleType,
) -> None:
    # given
    ctx = _RecordingContext(exit_error=RuntimeError("exit failed"))
    sam3_model = _sam3_model_with_tracker_context(ctx)

    # when
    with pytest.raises(RuntimeError, match="exit failed"):
        legacy_module._eject_sam3_leaked_bf16_autocast(sam3_model)

    # then
    assert len(ctx.exit_calls) == 1
    assert sam3_model.inst_interactive_predictor.model.bf16_context is None


def test_init_ejects_the_context_of_the_built_model(
    legacy_module: ModuleType,
) -> None:
    # given
    ctx = _RecordingContext()
    built_model = _sam3_model_with_tracker_context(ctx)
    cls = legacy_module.Sam3ForInteractiveImageSegmentation

    # when
    with patch.object(
        legacy_module.RoboflowCoreModel, "__init__", return_value=None
    ), patch.object(cls, "cache_file", return_value="/tmp/weights"), patch.object(
        legacy_module, "build_sam3_image_model", return_value=built_model
    ) as build:
        model = cls(model_id="sam3/sam3_final", api_key="k")

    # then
    build.assert_called_once()
    assert build.call_args.kwargs["enable_inst_interactivity"] is True
    assert model.sam_model is built_model
    assert ctx.exit_calls == [(None, None, None)]
    assert built_model.inst_interactive_predictor.model.bf16_context is None


@pytest.fixture()
def cuda_autocast_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Lets `torch.autocast("cuda")` set this thread's state without a GPU."""
    monkeypatch.setattr(
        torch.cuda.amp.common, "amp_definitely_not_available", lambda: False
    )
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    before = _autocast_state()
    yield
    while _autocast_state()[-1] > before[-1]:
        torch.autocast_decrement_nesting()
    torch.set_autocast_enabled("cuda", before[0])
    torch.set_autocast_dtype("cuda", before[1])
    torch.set_autocast_cache_enabled(before[2])


def _autocast_state() -> tuple:
    torch.autocast_increment_nesting()
    return (
        torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda"),
        torch.is_autocast_cache_enabled(),
        torch.autocast_decrement_nesting(),
    )


def _load_with_failing_build(legacy_module: ModuleType, enter_autocast: bool) -> None:
    error = RuntimeError("build failed")

    def failing_build(**kwargs) -> None:
        if enter_autocast:
            torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
            assert torch.is_autocast_enabled("cuda")
        raise error

    cls = legacy_module.Sam3ForInteractiveImageSegmentation
    with patch.object(
        legacy_module.RoboflowCoreModel, "__init__", return_value=None
    ), patch.object(cls, "cache_file", return_value="/tmp/weights"), patch.object(
        legacy_module, "build_sam3_image_model", failing_build
    ):
        with pytest.raises(RuntimeError) as raised:
            cls(model_id="sam3/sam3_final", api_key="k")
    assert raised.value is error


@pytest.mark.parametrize(
    "enter_autocast", [True, False], ids=["after-tracker", "before-tracker"]
)
def test_failed_build_leaves_autocast_as_it_was(
    legacy_module: ModuleType, cuda_autocast_state: None, enter_autocast: bool
) -> None:
    # given
    before = _autocast_state()
    assert before[0] is False

    # when
    _load_with_failing_build(legacy_module, enter_autocast=enter_autocast)

    # then
    assert _autocast_state() == before


@pytest.mark.parametrize(
    "enter_autocast", [True, False], ids=["after-tracker", "before-tracker"]
)
def test_failed_build_keeps_the_autocast_of_the_caller(
    legacy_module: ModuleType, cuda_autocast_state: None, enter_autocast: bool
) -> None:
    # given
    outside = _autocast_state()
    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        inside = _autocast_state()
        assert inside[:3] == (True, torch.float16, False)

        # when
        _load_with_failing_build(legacy_module, enter_autocast=enter_autocast)

        # then
        assert _autocast_state() == inside
    assert _autocast_state() == outside


def test_segment_image_scopes_bf16_autocast_to_predict_inst(
    legacy_module: ModuleType, cuda_autocast_state: None
) -> None:
    # given
    before = _autocast_state()
    seen = []

    def predict_inst(embedding, **kwargs) -> tuple:
        seen.append(_autocast_state()[:2])
        return np.ones((1, 4, 4)), np.array([0.9]), np.ones((1, 2, 2))

    cls = legacy_module.Sam3ForInteractiveImageSegmentation
    model = cls.__new__(cls)
    model._state_lock = RLock()
    model.embedding_cache = {"image": {}}
    model.low_res_logits_cache = {}
    model.sam_model = SimpleNamespace(predict_inst=predict_inst)

    # when
    with patch.object(model, "embed_image", return_value=({}, (4, 4), "image")):
        model.segment_image(
            image=None,
            image_id="image",
            prompts={"prompts": [{"points": [{"x": 1, "y": 1, "positive": True}]}]},
        )

    # then
    assert seen == [(True, torch.bfloat16)]
    assert _autocast_state() == before
