import os
from pathlib import Path

import numpy as np
import pytest
import torch

from inference_models import AutoModel


@pytest.mark.e2e_model_inference
@pytest.mark.gpu_only
@pytest.mark.skipif(
    not os.environ.get("TEST_VIT_TRT_PACKAGE_ID"),
    reason="Requires a registered ViT package and its matching GPU profile",
)
def test_vit_model_id_loads_expected_trt_package():
    """Run separately on the whole GPU and on each equivalent MIG device."""
    from inference_models.models.vit.vit_classification_trt import (
        VITForClassificationTRT,
    )

    assert torch.cuda.device_count() == 1
    expected_package = os.environ["TEST_VIT_TRT_PACKAGE_ID"]
    expected_device = os.environ["TEST_VIT_CUDA_DEVICE_TYPE"]
    assert torch.cuda.get_device_name(0).lower().replace(" ", "-") == expected_device

    directories = []
    model = AutoModel.from_pretrained(
        "car-classification/23", point_model_directory=directories.append
    )
    assert isinstance(model, VITForClassificationTRT)
    assert Path(directories[-1]).name == expected_package

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    result = model.infer([frame], input_color_format="rgb")
    assert result.class_id.shape == (1,)
    assert result.confidence.shape == (1, len(model.class_names))
    assert torch.isfinite(result.confidence).all()
