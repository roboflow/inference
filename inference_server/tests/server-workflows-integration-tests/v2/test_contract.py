"""Compare live engines and verify the server rejects invalid V2 graphs."""

import pytest
from scenarios import _image, execute, request_workflow, specification


@pytest.mark.parametrize(
    "case", ["segmentation", "pose", "classification", "dog_breeds", "batch", "empty"]
)
def test_parity(case):
    legacy, native = [execute(case, version=version) for version in ("1.0", "2.0")]
    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        if case in ("classification", "dog_breeds"):
            for a, b in zip(
                left.get("breeds", [left.get("breed")]),
                right.get("breeds", [right.get("breed")]),
                strict=True,
            ):
                assert a["top"] == b["top"]
                assert a["confidence"] == pytest.approx(b["confidence"], abs=0.01)
        key = "pose" if case == "pose" else "detections"
        if key not in left:
            continue
        assert left[key]["image"] == right[key]["image"]

        def ordered(row):
            return sorted(
                row[key]["predictions"], key=lambda box: (box["class"], box["x"])
            )

        for old, new in zip(ordered(left), ordered(right), strict=True):
            assert old.keys() == new.keys()
            assert old["class"] == new["class"]
            for field in ("x", "y", "width", "height"):
                assert new[field] == pytest.approx(old[field], abs=1.0)
            if case == "segmentation":
                assert old["rle_mask"] == new["rle_mask"]
            if case == "pose":
                assert len(old["keypoints"]) == len(new["keypoints"])


@pytest.mark.parametrize(
    "fault",
    [
        "block",
        "selector",
        "missing_image",
        "duplicate_step",
        "explicit_package",
        "profiling",
    ],
)
def test_rejected(fault):
    graph = specification("detection", version="2.0")
    if fault == "block":
        graph["steps"][0]["type"] = "roboflow_core/unknown_block@v1"
    elif fault == "selector":
        graph["outputs"][0]["selector"] = "$steps.missing.predictions"
    elif fault == "duplicate_step":
        graph["steps"].append(graph["steps"][0].copy())
    elif fault == "explicit_package":
        graph["steps"][0]["model_package_id"] = "unavailable"
    request_workflow(
        graph,
        inputs={} if fault == "missing_image" else {"image": _image("dogs")},
        expected=422,
        enable_profiling=fault == "profiling",
    )
