"""Exercise the V1 response boundary without weights or network access."""

import numpy as np
import pytest
import torch
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.row_identity import (
    row_record,
    with_classification_parent,
    with_row_identity,
)

from inference_models.models.base.classification import (
    ClassificationPrediction,
    MultiLabelClassificationPrediction,
)
from inference_models.models.base.object_detection import Detections
from inference_server.workflows import compatibility
from inference_server.workflows.compatibility import serialize_row


def _boxes():
    return with_row_identity(
        Detections(
            xyxy=torch.tensor([[10.0, 20.0, 30.0, 50.0]]),
            class_id=torch.tensor([0]),
            confidence=torch.tensor([0.75]),
            image_metadata={
                "class_names": {0: "dog"},
                "image_dimensions": [80, 90],
                "parent_id": "image",
                "root_parent_id": "image",
            },
            bboxes_metadata=[{"tracker_id": 7}],
        )
    )


def test_v1_boxes_and_crop_identity_survive_separate_projection():
    boxes = _boxes()
    crop = with_classification_parent(
        ClassificationPrediction(
            confidence=torch.tensor([[0.5, 0.875]]),
            class_id=torch.tensor([1]),
            images_metadata=[
                {
                    "class_names": {0: "cat", 1: "dog"},
                    "image_dimensions": [30, 20],
                    "parent_id": "crop",
                    "root_parent_id": "image",
                    "prediction_type": "classification",
                }
            ],
        ),
        row_record(boxes).refs()[0],
    )
    output = serialize_row(
        {"boxes": boxes, "crops": [crop], "nested": {"boxes": boxes, "missing": None}}
    )
    assert output["boxes"] == output["nested"]["boxes"]
    assert output["nested"]["missing"] is None
    assert output["boxes"]["image"] == {"width": 90, "height": 80}
    item = output["boxes"]["predictions"][0]
    assert (item["x"], item["y"], item["width"], item["height"]) == (20, 35, 20, 30)
    assert item["class"] == "dog" and item["tracker_id"] == 7
    assert output["crops"][0]["top"] == "dog"
    assert output["crops"][0]["parent_id"] == item["detection_id"]
    assert boxes.bboxes_metadata == [{"tracker_id": 7}]
    assert crop.images_metadata[0]["parent_id"] == "crop"


def test_excluded_fields_are_never_materialized(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Excluded native fields must never be serialized")

    image = ImageData.from_numpy_rgb(np.zeros((10, 20, 3), dtype=np.uint8))
    monkeypatch.setattr(compatibility, "_image", fail)
    monkeypatch.setattr(compatibility, "_detections", fail)
    row = {"frame": image, "boxes": _boxes(), "nested": {"frame": 7}}
    assert serialize_row(row, excluded_fields=["frame", "boxes"]) == {
        "nested": {"frame": 7}
    }


def test_multi_label_uses_v1_class_mapping():
    prediction = MultiLabelClassificationPrediction(
        confidence=torch.tensor([0.75, 0.125]),
        class_ids=torch.tensor([0]),
        image_metadata={
            "class_names": {0: "dog", 1: "cat"},
            "image_dimensions": [30, 20],
            "parent_id": "image",
            "root_parent_id": "image",
            "prediction_type": "multi-label-classification",
        },
    )
    result = serialize_row({"value": prediction})["value"]
    assert result["predicted_classes"] == ["dog"]
    assert result["predictions"]["cat"] == {"class_id": 1, "confidence": 0.125}


def test_static_crop_reports_its_own_identity_and_root_origin():
    image = ImageData.from_numpy_rgb(
        np.zeros((40, 50, 3), dtype=np.uint8), image_id="source"
    )
    crop = image.crop((3, 5, 23, 25))
    result = serialize_row({"original": image, "crop": crop})
    assert "parent_id" not in result["original"]
    assert result["crop"]["parent_id"] == crop.image_id
    assert result["crop"]["root_parent_id"] == "source"
    assert result["crop"]["root_parent_origin"] == {
        "offset_x": 3,
        "offset_y": 5,
        "width": 50,
        "height": 40,
    }
