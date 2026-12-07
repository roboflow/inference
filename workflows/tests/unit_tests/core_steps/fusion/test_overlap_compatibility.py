"""Frozen 0.30.9 outputs, independent of the upgraded Supervision oracle.

Regenerate only in a 0.30.9 environment by running this file directly. The
snapshot covers all output arrays (including dtype), masks, data and metadata.
"""

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import supervision as sv

FIXTURE = Path(__file__).with_name("overlap_supervision_0309.json")
CASES = [
    (seed, compact, method, threshold)
    for seed in range(8)
    for compact in (None, False, True)
    for method in ("nms", "nmm")
    for threshold in (0.0, 0.3, 0.5, 0.7, 1.0)
]


def _input(seed: int, compact: Optional[bool]) -> sv.Detections:
    rng = np.random.default_rng(seed)
    masks = np.zeros((12, 48, 64), dtype=bool)
    for index in range(10):
        x, y = rng.integers(0, 20, size=2)
        masks[index, y : y + 24, x : x + 32] = True
        masks[index, y + 4 : y + 7, x + 3 : x + 8] = False
    masks[10] = masks[0]
    boxes = sv.mask_to_xyxy(masks).astype(np.float32 if seed % 2 else np.float64)
    return sv.Detections(
        xyxy=boxes,
        mask=(
            None
            if compact is None
            else (
                sv.CompactMask.from_dense(masks, boxes, masks.shape[1:])
                if compact
                else masks
            )
        ),
        confidence=rng.choice([0.3, 0.6, 0.9], size=12),
        class_id=rng.integers(0, 3, size=12),
        tracker_id=np.arange(12),
        data={"class_name": np.array(["object"] * 12), "source": np.arange(12)},
        metadata={"video": "fixture"},
    )


def _digest(detections: sv.Detections) -> str:
    digest = hashlib.sha256()
    for name in ("xyxy", "confidence", "class_id", "tracker_id", "mask"):
        value = getattr(detections, name)
        if value is None:
            digest.update(b"None")
            continue
        array = np.asarray(value)
        digest.update(str((name, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    digest.update(
        json.dumps(
            {key: value.tolist() for key, value in detections.data.items()},
            sort_keys=True,
        ).encode()
    )
    digest.update(json.dumps(detections.metadata, sort_keys=True).encode())
    return digest.hexdigest()


@pytest.mark.parametrize("seed,compact,method,threshold", CASES)
def test_mask_filter_matches_pre_upgrade_outputs(seed, compact, method, threshold):
    from roboflow_workflows.core_steps.fusion.detections_stitch.overlap import (
        with_nmm,
        with_nms,
    )

    detections = _input(seed=seed, compact=compact)
    before = _digest(detections=detections)
    operation = with_nmm if method == "nmm" else with_nms
    result = operation(detections=detections, threshold=threshold)
    expected = json.loads(FIXTURE.read_text())[str((seed, compact, method, threshold))]

    assert _digest(detections=result) == expected
    assert _digest(detections=detections) == before
    assert isinstance(result.mask, sv.CompactMask) == (compact is True)


def test_compact_nmm_never_expands_full_frame_stack(monkeypatch):
    from roboflow_workflows.core_steps.fusion.detections_stitch.overlap import with_nmm

    detections = _input(seed=0, compact=True)

    def fail_to_dense(*args, **kwargs):
        raise AssertionError("compact NMM must not materialize full-frame stacks")

    monkeypatch.setattr(sv.CompactMask, "to_dense", fail_to_dense)
    result = with_nmm(detections=detections, threshold=0)
    assert len(result) == len(np.unique(detections.class_id))


if __name__ == "__main__":
    assert sv.__version__ == "0.30.9", "Record only the pre-upgrade baseline"
    outputs = {}
    for seed, compact, method, threshold in CASES:
        detections = _input(seed=seed, compact=compact)
        result = getattr(detections, f"with_{method}")(threshold=threshold)
        outputs[str((seed, compact, method, threshold))] = _digest(detections=result)
    FIXTURE.write_text(json.dumps(outputs, indent=2) + "\n")
