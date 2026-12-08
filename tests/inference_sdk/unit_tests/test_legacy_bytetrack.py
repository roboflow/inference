"""Replay tracking sequences against frozen Supervision 0.30.9 outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

FIXTURE = Path(__file__).with_name("bytetrack_supervision_0309.json")
CONFIGS = [
    {"minimum_consecutive_frames": minimum, "frame_rate": fps, "lost_track_buffer": 3}
    for minimum in (1, 2, 4)
    for fps in (15, 29.97, 60)
]


def _frames():
    for frame in range(45):
        boxes, scores, sources = [], [], []
        for object_id in range(3):
            if (object_id == 0 and 10 <= frame < 13) or (
                object_id == 1 and 18 <= frame < 29
            ):
                continue
            x = 15 + frame if object_id == 0 else 80 - frame
            y = 20 if object_id < 2 else 80
            boxes.append([x, y, x + 25, y + 30])
            scores.append(0.15 if frame % 7 in (2, 3) else 0.9)
            sources.append(object_id)
        if frame in (32, 33):
            boxes, scores, sources = [], [], []
        yield sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            confidence=np.asarray(scores, dtype=np.float32),
            class_id=np.asarray(sources, dtype=int),
            data={"source": np.asarray(sources, dtype=int)},
        )


def _replay(tracker):
    result = []
    for frame in _frames():
        original_boxes = frame.xyxy.copy()
        tracked = tracker.update_with_detections(frame)
        assert np.array_equal(frame.xyxy, original_boxes)
        result.append(
            {
                name: getattr(tracked, name).tolist()
                for name in ("tracker_id", "class_id", "xyxy", "confidence")
            }
        )
        if len(tracked):
            assert np.array_equal(tracked.data["source"], tracked.class_id)
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("config", CONFIGS)
def test_legacy_bytetrack_preserves_ids_and_detections_after_upgrade(config):
    from inference_sdk._compat.bytetrack import ByteTrack

    tracker = ByteTrack(**config)
    expected = json.loads(FIXTURE.read_text())[json.dumps(config, sort_keys=True)]
    assert _replay(tracker=tracker) == expected
    tracker.reset()
    assert _replay(tracker=tracker) == expected


if __name__ == "__main__":
    assert sv.__version__ == "0.30.9", "Record only the pre-upgrade baseline"
    outputs = {
        json.dumps(config, sort_keys=True): _replay(tracker=sv.ByteTrack(**config))
        for config in CONFIGS
    }
    FIXTURE.write_text(json.dumps(outputs, indent=2) + "\n")
