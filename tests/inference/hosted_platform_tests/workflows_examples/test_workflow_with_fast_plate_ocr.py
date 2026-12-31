import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.fast_plate_ocr_fixture import render_plate
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    apply_auth_mode,
)

FAST_PLATE_OCR_WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/fast_plate_ocr@v1",
            "name": "reader",
            "images": "$inputs.image",
            "model_size": "s",
            "include_region": True,
            "include_region_confidence": True,
            "include_character_confidences": True,
        }
    ],
    "outputs": [
        {"type": "JsonField", "name": field, "selector": f"$steps.reader.{field}"}
        for field in ("result", "region", "region_confidence", "character_confidences")
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
def test_workflow_with_fast_plate_ocr(
    object_detection_service_url: str,
    auth_mode: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)
    plates = ["AB123CD", "MN55KLP"]

    outputs = client.run_workflow(
        specification=FAST_PLATE_OCR_WORKFLOW,
        images={"image": [render_plate(text) for text in plates]},
    )

    assert [output["result"] for output in outputs] == plates
    for output in outputs:
        assert output["region"]
        assert 0 < output["region_confidence"] <= 1
        assert len(output["character_confidences"]) == 10
        assert all(0 <= score <= 1 for score in output["character_confidences"])
