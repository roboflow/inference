"""Check the rules every block output with oriented detections must keep.

Test code only. No production module holds this check, by maintainer decision
(2026-12-30). This file has two identical copies, because the two test trees
cannot import each other:

* ``workflows/tests/unit_tests/core_steps/_oriented_invariants.py``
* ``tests/workflows/integration_tests/execution/_oriented_invariants.py``

Change both together. A test in ``workflows/tests`` fails when they differ.
"""

from typing import Any

import numpy as np
import supervision as sv
from roboflow_workflows.core_steps.common.oriented import (
    NATIVE_OBB,
    _native_rows,
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_entities import (
    OrientedWorkflowInferenceResponse,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    _host_float64,
    corners_to_xyxy,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    HOST_CLASS_ID_KEY,
    HOST_XYXY_KEY,
)
from roboflow_workflows.execution_engine.constants import (
    INFERENCE_ID_KEY,
    PREDICTION_TYPE_KEY,
)


def assert_native_invariants(detections: Any, *, atol: float = 1e-3) -> None:
    """Check the rules every block output with oriented detections must keep.

    The rules:

    1. the value is a native oriented carrier, also when it has zero rows, and
       its header holds ``native_obb`` (True), ``class_heading`` (a dict) and
       ``image_dimensions``;
    2. every row has corners, and ``xyxy`` equals their upright bounds within
       ``atol`` pixels;
    3. every row's ``heading`` equals ``class_heading`` of its class;
    4. in tensor mode, a per-box host mirror of ``xyxy`` or of the class id
       equals the tensor it mirrors (visualization blocks read the mirror);
    5. the carrier can leave the workflow and come back: ``serialise_native_obb``
       accepts it, the payload matches ``OrientedWorkflowInferenceResponse`` and
       ``native_obb_from_inference`` reads it. This is the second half of plan
       test T4, so a block test needs no separate serialization check;
    6. the carrier states its prediction type and its inference id: a NumPy
       carrier in the two data columns, a tensor carrier at least the type in
       its header. A block that rebuilds a carrier must carry them over.

    Args:
        detections: A block output in either representation.
        atol: Tolerance in pixels for the bounds in rules 2 and 4.

    Raises:
        AssertionError: Listing every broken rule.
    """
    if not is_native_obb(detections):
        raise AssertionError("not a native oriented detections carrier")
    is_sv = isinstance(detections, sv.Detections)
    header = detections.metadata if is_sv else (detections.image_metadata or {})
    problems = []
    if header.get(NATIVE_OBB) is not True:
        problems.append(f"header `{NATIVE_OBB}` is not True")
    class_heading = header.get("class_heading")
    if not isinstance(class_heading, dict):
        problems.append("header `class_heading` is not a dict")
        class_heading = {}
    if header.get("image_dimensions") is None:
        problems.append("header `image_dimensions` is missing")
    stated = set(detections.data) if is_sv else set(header)
    for key in (PREDICTION_TYPE_KEY,) + ((INFERENCE_ID_KEY,) if is_sv else ()):
        if key not in stated:
            problems.append(f"the carrier does not state `{key}`")
    try:
        corners = native_corners(detections)
        names, headings, class_ids, _ = _native_rows(detections)
    except (ValueError, KeyError, TypeError) as error:
        problems.append(f"rows cannot be read: {error}")
    else:
        xyxy = _host_float64(detections.xyxy).reshape(-1, 4)
        if not np.allclose(xyxy, corners_to_xyxy(corners), rtol=0.0, atol=atol):
            problems.append("`xyxy` differs from the upright bounds of the corners")
        for index, (name, heading) in enumerate(zip(names, headings)):
            if name not in class_heading or class_heading[name] != bool(heading):
                problems.append(
                    f"row {index}: `heading` is {bool(heading)} but `class_heading` "
                    f"of '{name}' is {class_heading.get(name)}"
                )
        rows = [] if is_sv else (detections.bboxes_metadata or [])
        for index, entry in enumerate(rows):
            if HOST_XYXY_KEY in entry and not np.allclose(
                entry[HOST_XYXY_KEY], xyxy[index], rtol=0.0, atol=atol
            ):
                problems.append(f"row {index}: stale host mirror of `xyxy`")
            if entry.get(HOST_CLASS_ID_KEY, class_ids[index]) != class_ids[index]:
                problems.append(f"row {index}: stale host mirror of `class_id`")
    # Whatever a step raises is the finding, so every exception type is caught.
    try:
        payload = serialise_native_obb(detections)
        OrientedWorkflowInferenceResponse.model_validate(payload)
        native_obb_from_inference(payload)
    except Exception as error:
        problems.append(
            "the carrier does not serialize and read back: "
            f"{type(error).__name__}: {error}"
        )
    if problems:
        raise AssertionError(
            "Native oriented detections break the carrier rules:\n- "
            + "\n- ".join(problems)
        )
