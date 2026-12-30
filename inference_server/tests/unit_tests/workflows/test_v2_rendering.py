"""JPEG rendering and channel order through both engines, without model weights."""

import base64

import cv2
import numpy as np

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway


def test_v2_zone_pixels_match_v1_at_1080p(legacy_client, monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", True)
    client = legacy_client(FakeGateway())
    source = np.full((1080, 1920, 3), (190, 80, 20), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", source)
    assert ok
    frame = {"type": "base64", "value": base64.b64encode(encoded).decode("ascii")}
    steps = [
        {
            "name": "paint",
            "type": "roboflow_core/polygon_zone_visualization@v1",
            "image": "$inputs.image",
            "opacity": 0.8,
            "color": "#ff0000",
            "zone": [[100, 100], [900, 100], [900, 800], [100, 800]],
        }
    ]
    images = []
    for version in ("1.0", "2.0"):
        graph = {
            "version": version,
            "steps": steps,
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "outputs": [
                {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
            ],
        }
        response = client.post(
            "/workflows/run", json={"specification": graph, "inputs": {"image": frame}}
        )
        assert response.status_code == 200, response.text[:300]
        raw = base64.b64decode(response.json()["outputs"][0]["image"]["value"])
        pixels = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert pixels.shape == source.shape
        # V1 and V2 add opacity * color to the original BGR channels.
        assert np.allclose(pixels[450, 450], (190, 80, 224), atol=5)
        assert np.allclose(pixels[920, 1500], source[920, 1500], atol=5)
        images.append(pixels)
    assert cv2.absdiff(*images).mean() < 1
