import numpy as np
import pytest
import torch

from inference_model_manager.model_manager import ModelManager
from inference_model_manager.registry_defaults import lazy_register
from inference_models.models.base.instance_segmentation import (
    InstanceDetections,
    InstanceSegmentationModel,
)
from inference_models.models.base.types import InstancesRLEMasks
from tests.unit_tests.test_model_manager import _direct_backend
from tests.unit_tests.test_stream_pipeline import FakeSegmentationModel


class GridSegmentationModel(FakeSegmentationModel):
    def infer(self, images, **kwargs):
        self.sync_calls.append((images, kwargs))
        return [
            InstanceDetections(
                xyxy=torch.tensor([[0.0, 0.0, 2.0, 1.0]]),
                class_id=torch.tensor([0], dtype=torch.int32),
                confidence=torch.tensor([0.9], dtype=torch.float32),
                mask=InstancesRLEMasks(
                    image_size=(4, 6), masks=[b"0"], mask_size=(2, 3)
                ),
            )
        ]


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.delenv("RFDETR_PIPELINE_DEPTH", raising=False)
    lazy_register(InstanceSegmentationModel)
    mm = ModelManager()
    model = GridSegmentationModel(supports_stream_pipeline=False)
    mm._create_backend = lambda model_id, api_key, **kwargs: _direct_backend(
        model_id, model
    )
    mm.load("seg/1", api_key="")
    yield mm, model
    mm.shutdown()


def test_infer_forwards_the_resolution_factor_and_keeps_the_mask_grid(manager):
    mm, model = manager

    result = mm.process(
        "seg/1",
        serialize=False,
        wire_marshalling=True,
        images=np.zeros((4, 6, 3), dtype=np.uint8),
        masks_resolution_factor=0.0,
    )

    assert model.sync_calls[-1][1]["masks_resolution_factor"] == 0.0
    assert tuple(result.mask_size) == (2, 3)
    assert tuple(result.mask.mask_size) == (2, 3)


def test_infer_sends_no_resolution_factor_by_default(manager):
    mm, model = manager

    mm.process(
        "seg/1",
        serialize=False,
        wire_marshalling=True,
        images=np.zeros((4, 6, 3), dtype=np.uint8),
    )

    assert "masks_resolution_factor" not in model.sync_calls[-1][1]
