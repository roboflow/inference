import json

import pytest

pytest.importorskip(
    "tensorrt",
    reason="the compilation handlers import the TensorRT engine builder",
)

from inference_cli.lib.enterprise.inference_compiler.core.compilation_handlers.default import (
    prepare_adjusted_inference_config,
)


def test_compiled_package_keeps_the_class_heading_policy(tmp_path):
    """Native OBB models read which classes have a front from inference_config.json; compiling must keep it."""
    source = tmp_path / "inference_config.json"
    target = tmp_path / "adjusted_inference_config.json"
    policy = {"class_heading": {"ship": True, "tank": False}}
    source.write_text(
        json.dumps(
            {
                "network_input": {"dynamic_spatial_size_supported": True},
                "oriented_boxes": policy,
            }
        )
    )

    prepare_adjusted_inference_config(
        inference_config_path=str(source), target_path=str(target)
    )

    assert json.loads(target.read_text())["oriented_boxes"] == policy
