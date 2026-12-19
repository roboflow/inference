"""Unit tests for the bf16 autocast eject in the legacy SAM3 interactive model."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Generator
from unittest.mock import MagicMock, patch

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
