import json

import pytest

from inference_model_manager import configuration as manager_configuration
from inference_model_manager.model_manager import ModelManager
from inference_server.gateway import ModelManagerGateway
from tests.unit_tests.legacy.test_router_core_models import _image

PACKAGE_MODULE = """
from pathlib import Path

import torch

from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)

Path(__file__).with_name("imported").touch()


class LocalPackageModel(ObjectDetectionModel):
    @classmethod
    def from_pretrained(cls, model_name_or_path, **kwargs):
        return cls()

    @property
    def class_names(self):
        return ["thing"]

    def pre_process(self, images, **kwargs):
        return images, None

    def forward(self, pre_processed_images, **kwargs):
        return None

    def post_process(self, model_results, pre_processing_meta, **kwargs):
        return [
            Detections(
                xyxy=torch.zeros((0, 4)),
                class_id=torch.zeros((0,), dtype=torch.int64),
                confidence=torch.zeros((0,)),
            )
        ]
"""


@pytest.fixture
def local_package(tmp_path):
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    (package_dir / "local_package_model.py").write_text(PACKAGE_MODULE)
    (package_dir / "model_config.json").write_text(
        json.dumps(
            {
                "model_module": "local_package_model.py",
                "model_class": "LocalPackageModel",
            }
        )
    )

    return package_dir


def _post_local_package(legacy_client, package_dir):
    response = legacy_client(ModelManagerGateway(ModelManager())).post(
        "/infer/object_detection",
        json={"model_id": str(package_dir), "image": _image()},
    )

    return response


def test_offline_local_package_directory_is_refused_without_the_opt_in(
    legacy_client, local_package, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    monkeypatch.setattr(
        manager_configuration,
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES",
        False,
    )

    response = _post_local_package(legacy_client, local_package)

    assert response.status_code == 500
    assert not (local_package / "imported").exists()


def test_offline_local_package_directory_is_served_with_the_opt_in(
    legacy_client, local_package, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    monkeypatch.setattr(
        manager_configuration,
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES",
        True,
    )

    response = _post_local_package(legacy_client, local_package)

    assert response.status_code == 200, response.text
    assert response.json()["predictions"] == []
    assert (local_package / "imported").exists()
