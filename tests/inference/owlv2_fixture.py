from pathlib import Path

import numpy as np

BASE_MODEL_ID = "owlv2/owlv2-large-patch14-ensemble"
DOGS_IMAGE = (
    Path(__file__).resolve().parents[1]
    / "workflows/integration_tests/execution/assets/dogs.jpg"
)
TEXT_PROMPTS = ["a city bus", "dog"]


def assert_dogs_detected(predictions):
    assert len(predictions) == 2
    for prediction in predictions:
        assert prediction["class"] == "dog"
        assert prediction["class_id"] == TEXT_PROMPTS.index("dog")
    boxes = sorted(predictions, key=lambda prediction: prediction["x"])
    np.testing.assert_allclose(
        [[box[key] for key in ("x", "y", "width", "height")] for box in boxes],
        [[324, 226, 196, 309], [453, 316, 260, 185]],
        atol=30,
        rtol=0,
    )


def owlv2_workflow(model_id, confidence=0.2):
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "prompts"},
        ],
        "steps": [
            {
                "type": "roboflow_core/owlv2_model@v1",
                "name": "detect",
                "images": "$inputs.image",
                "model_id": model_id,
                "text_prompts": "$inputs.prompts",
                "confidence": confidence,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.detect.predictions",
            }
        ],
    }
