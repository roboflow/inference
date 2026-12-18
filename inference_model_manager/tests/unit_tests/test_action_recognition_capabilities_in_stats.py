import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from inference_model_manager.model_manager import ModelManager
from inference_models.models.base.action_recognition import ActionRecognitionModel
from inference_models.models.common.action_recognition import DirectSquareResize


class _ActionRecognition(ActionRecognitionModel):
    @classmethod
    def from_pretrained(cls, model_name_or_path, **kwargs):
        return cls()

    @property
    def class_names(self):
        return ["wave"]

    def infer(self, frames, class_names=None, fps=None, **kwargs):
        return []


class _ScoringActionRecognition(_ActionRecognition):
    supports_confidence = True
    supports_observed_duration = True
    end_exclusive_spans = True
    direct_square_resize = DirectSquareResize(side=112, antialias=True)


@pytest.mark.parametrize(
    "model,expected",
    [
        pytest.param(
            _ScoringActionRecognition(),
            (True, True, True, {"side": 112, "antialias": True}),
            id="supported",
        ),
        pytest.param(
            _ActionRecognition(), (False, False, False, None), id="unsupported"
        ),
        pytest.param(SimpleNamespace(), (False, False, False, None), id="other-task"),
    ],
)
def test_stats_entry_reports_action_recognition_capabilities(model, expected):
    mm = ModelManager()
    try:
        with patch(
            "inference_models.models.auto_loaders.core.AutoModel.from_pretrained"
        ) as from_pretrained:
            from_pretrained.return_value = model
            mm.load("clips/1", api_key="k", warmup_iters=0)

        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "clips/1")

        assert (
            entry["supports_confidence"],
            entry["supports_observed_duration"],
            entry["end_exclusive_spans"],
            entry["direct_square_resize"],
        ) == expected
    finally:
        mm.shutdown()


class _RecordingActionRecognition(_ScoringActionRecognition):
    def __init__(self):
        self.calls = []

    def infer(self, frames, **kwargs):
        self.calls.append((frames, kwargs))
        return []


@pytest.mark.parametrize(
    "keywords",
    [
        pytest.param({"confidence": 0.3, "duration_seconds": 1.5}, id="forwarded"),
        pytest.param({}, id="absent"),
    ],
)
def test_params_only_call_reaches_model_infer_with_its_keywords(keywords):
    model = _RecordingActionRecognition()
    frames = [object(), object()]
    mm = ModelManager()
    try:
        with patch(
            "inference_models.models.auto_loaders.core.AutoModel.from_pretrained"
        ) as from_pretrained:
            from_pretrained.return_value = model
            mm.load("clips/1", api_key="k", warmup_iters=0)

        asyncio.run(
            mm.process_async(
                "clips/1",
                action="infer",
                serialize=False,
                wire_marshalling=True,
                frames=frames,
                class_names=["wave"],
                fps=2.0,
                **keywords,
            )
        )

        assert len(model.calls) == 1
        assert model.calls[0][0] is frames
        assert model.calls[0][1] == {"class_names": ["wave"], "fps": 2.0, **keywords}
    finally:
        mm.shutdown()
