import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch

from inference_models import PreProcessingOverrides
from inference_models.models.qwen25vl import qwen25vl_hf


def test_patch_preprocessor_config_does_not_mutate_cached_artifact(
    tmp_path,
    monkeypatch,
) -> None:
    blob_path = tmp_path / "shared-preprocessor-blob"
    blob_path.write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2_5_VLImageProcessor",
                "size": {"longest_edge": 1280},
            },
            indent=2,
        )
    )
    config_path = tmp_path / "preprocessor_config.json"
    config_path.symlink_to(blob_path)
    original_content = blob_path.read_bytes()
    original_md5 = hashlib.md5(original_content).hexdigest()
    monkeypatch.delattr(
        qwen25vl_hf.Qwen2_5_VLProcessor,
        "image_processor_class",
        raising=False,
    )

    qwen25vl_hf._patch_preprocessor_config(cache_dir=str(tmp_path))

    assert config_path.is_symlink()
    assert blob_path.read_bytes() == original_content
    assert hashlib.md5(blob_path.read_bytes()).hexdigest() == original_md5
    assert (
        qwen25vl_hf.Qwen2_5_VLProcessor.image_processor_class == "Qwen2VLImageProcessor"
    )


def test_prompt_passes_pre_processing_overrides_to_image_pre_processing(
    monkeypatch,
) -> None:
    received = {}

    def fake_pre_process(images, **kwargs):
        received.update(kwargs)
        return [torch.zeros((3, 2, 2), dtype=torch.uint8)], None

    monkeypatch.setattr(
        qwen25vl_hf, "pre_process_network_input_to_image_list", fake_pre_process
    )
    model = qwen25vl_hf.Qwen25VLHF(
        model=MagicMock(),
        processor=MagicMock(return_value={}),
        inference_config=SimpleNamespace(
            image_pre_processing=MagicMock(), network_input=MagicMock()
        ),
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(model, "generate", lambda inputs, **kwargs: None)
    monkeypatch.setattr(
        model, "post_process_generation", lambda generated_ids, **kwargs: ["ok"]
    )
    overrides = PreProcessingOverrides(disable_static_crop=True)

    result = model.prompt(
        images=np.zeros((2, 2, 3), dtype=np.uint8),
        prompt="hi",
        pre_processing_overrides=overrides,
    )

    assert result == ["ok"]
    assert received["pre_processing_overrides"] is overrides
