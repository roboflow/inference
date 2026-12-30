"""Oriented model phases, options and frame provenance."""

import pytest
import torch
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.models import OrientedObjectDetectionBlock
from roboflow_workflows.v2.data.frames import frame_of
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.row_identity import row_record
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.plan import CompileOptions

from inference_models.models.base.object_detection import (
    ObjectDetectionModelWithOrientedBoxes,
    OrientedDetections,
)


class Detector(ObjectDetectionModelWithOrientedBoxes):
    class_names = ["car", "person"]

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def pre_process(self, images, *, input_color_format):
        assert input_color_format == "rgb"
        return torch.stack(images), len(images)

    def forward(self, pre_processed_images):
        return pre_processed_images

    def post_process(self, model_results, pre_processing_meta, **kwargs):
        assert kwargs == {"confidence": 0.7, "max_detections": 15}
        assert pre_processing_meta == len(model_results) == 2
        return [
            OrientedDetections(
                obb=torch.tensor(
                    [[6.0, 4.0, 3.0, 2.0, 0.5], [8.0, 7.0, 4.0, 3.0, -0.75]]
                ),
                confidence=torch.tensor([0.85, 0.9]),
                class_id=torch.tensor([1, 0]),
                heading=torch.tensor([False, True]),
                image_metadata={"index": i},
                bboxes_metadata=[{"tag": "a"}, {"tag": "b"}],
            )
            for i in range(len(model_results))
        ]


@pytest.mark.parametrize("mode", ["run", "phases"])
def test_obb_batch_preserves_heading_metadata_and_provenance(mode):
    graph = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowBatchInput", "name": "image", "kind": ["image"]}],
        "steps": [
            {
                "type": OrientedObjectDetectionBlock.type,
                "name": "model",
                "image": "$inputs.image",
                "model_id": "obb/1",
                "confidence": 0.7,
                "max_detections": 15,
                "class_filter": ["car"],
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": n, "selector": f"$steps.model.{n}"}
            for n in OrientedObjectDetectionBlock.outputs
        ],
    }
    plan = compile_workflow(
        graph,
        catalogue=create_catalogue(),
        options=CompileOptions(block_execution=mode),
    )
    session = plan.create_session({"models": {"obb/1": Detector()}})
    images = [
        ImageData.from_tensor(torch.zeros((3, 20, 30), dtype=torch.uint8), image_id=i)
        for i in ("a", "b")
    ]
    rows = session.run({"image": images}).rows()
    assert len({row["inference_id"] for row in rows}) == 2
    for i, row in enumerate(rows):
        prediction = row["predictions"]
        assert isinstance(prediction, OrientedDetections)
        assert prediction.obb.tolist() == [[8.0, 7.0, 4.0, 3.0, -0.75]]
        assert prediction.heading.tolist() == [True]
        assert prediction.bboxes_metadata == [{"tag": "b"}]
        assert prediction.image_metadata["index"] == i
        assert (
            prediction.image_metadata["prediction_type"] == "oriented-object-detection"
        )
        assert frame_of(prediction).image_id == images[i].image_id
        assert row_record(prediction).namespace == row["inference_id"]
        assert row["model_id"] == "obb/1"
