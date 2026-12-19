"""End-of-video reports over streamed workflow data."""

from datetime import datetime

import numpy as np
import pytest
from roboflow_workflows.core_steps.analytics.data_aggregator.v2 import (
    BlockManifest,
    DataAggregatorBlockV2,
)
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    ActionRecognitionPropertyExtract,
)
from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import WILDCARD_KIND


def _frame(index, *, source="a", total=2, fps=4, file=True):
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=source),
        numpy_image=np.zeros((2, 2, 3), dtype=np.uint8),
        video_metadata=VideoMetadata(
            video_identifier=source,
            frame_number=index,
            frame_timestamp=datetime(2026, 1, 1),
            comes_from_video_file=file,
            total_frames=total,
            fps=fps,
        ),
    )


def _report(block, frame, events, *, latest=None):
    return block.run(
        data={"actions": events, "index": events, "latest": latest},
        data_operations={},
        aggregation_mode={
            "actions": ["count", "sum", "avg"],
            "index": ["collect"],
            "latest": ["last"],
        },
        group_by={"actions": "class"},
        value_field={"actions": "duration_s"},
        interval_unit="end_of_video",
        interval=None,
        video_reference_image=frame,
    )


def test_interleaved_sources_keep_final_frame_and_order_completed_ranges():
    block = DataAggregatorBlockV2()
    early = {"class": "jump", "start_frame_idx": 1, "end_frame_idx": 2, "class_id": 1}
    late = ActionRecognitionPrediction(
        class_name="jump",
        class_id=1,
        start_frame_idx=3,
        end_frame_idx=3,
        confidence=0.5,
    )
    pending = _report(block, _frame(3, total=4), [late], latest=["prior"])
    assert all(value is None for value in pending.values())
    _report(block, _frame(1, source="b"), [], latest=0)

    final = _report(block, _frame(4, total=4, fps=30), [early], latest=[])
    quiet = _report(block, _frame(2, source="b"), None)

    assert final["actions_count"] == {"jump": 2}
    assert final["actions_sum"] == {"jump": 0.75}
    assert final["actions_avg"] == {"jump": 0.375}
    assert final["latest_last"] == []
    assert final["index_collect"] == [
        {**early, "start_s": 0, "end_s": 0.5, "duration_s": 0.5},
        {
            **late.model_dump(by_alias=True),
            "start_s": 0.5,
            "end_s": 0.75,
            "duration_s": 0.25,
        },
    ]
    assert quiet == {
        "actions_count": {},
        "actions_sum": {},
        "actions_avg": {},
        "index_collect": [],
        "latest_last": 0,
    }
    with pytest.raises(ValueError, match="ended or failed"):
        _report(block, _frame(2, source="b"), [])


def test_last_field_can_project_a_list_of_records():
    manifest = BlockManifest(
        name="summary",
        type="roboflow_core/data_aggregator@v2",
        data={"status": "$inputs.results"},
        aggregation_mode={"status": ["last"]},
        value_field={"status": "analyzed_until_frame"},
        interval_unit="runs",
        interval=1,
    )
    assert manifest.get_actual_outputs()[0].kind == [WILDCARD_KIND]
    result = DataAggregatorBlockV2().run(
        data={"status": [{"analyzed_until_frame": 2}, {"analyzed_until_frame": 9}]},
        data_operations={},
        aggregation_mode=manifest.aggregation_mode,
        group_by={},
        value_field=manifest.value_field,
        interval_unit=manifest.interval_unit,
        interval=manifest.interval,
    )
    assert result == {"status_last": [2, 9]}


def test_runs_report_resets_and_keeps_latest_snapshot():
    block = DataAggregatorBlockV2()
    results = [
        block.run(
            data={"items": value},
            data_operations={},
            aggregation_mode={"items": ["count", "collect", "last"]},
            group_by={},
            value_field={},
            interval_unit="runs",
            interval=2,
        )
        for value in (["one", "two"], None, [], ["three"])
    ]
    assert results[1] == {
        "items_count": 2,
        "items_collect": ["one", "two"],
        "items_last": ["one", "two"],
    }
    assert results[3] == {
        "items_count": 1,
        "items_collect": ["three"],
        "items_last": ["three"],
    }


@pytest.mark.parametrize(
    "frame,reason",
    [
        (_frame(1, total=None), "frame count"),
        (_frame(1, file=False), "video file"),
        (_frame(1, fps=0), "source FPS"),
        (_frame(1, fps=None), "source FPS"),
    ],
)
def test_invalid_source_fails_instead_of_reporting_invented_times(frame, reason):
    with pytest.raises(ValueError, match=reason):
        _report(
            DataAggregatorBlockV2(),
            frame,
            [{"class": "x", "start_frame_idx": 1, "end_frame_idx": 1}],
        )


@pytest.mark.parametrize("extract", [False, True])
def test_rejects_reset_before_the_end_of_a_video(extract):
    block = DataAggregatorBlockV2()
    operations = (
        [
            ActionRecognitionPropertyExtract(
                type="ActionRecognitionPropertyExtract",
                property_name="analyzed_until_frame",
            )
        ]
        if extract
        else []
    )

    def feed(index, generation):
        block.run(
            data={
                "status": ActionRecognitionResult(
                    timeline=[],
                    stream_generation=generation,
                    analyzed_from_frame=1,
                    analyzed_until_frame=index,
                )
            },
            data_operations={"status": operations},
            aggregation_mode={"status": ["last"]},
            group_by={},
            value_field={},
            interval_unit="end_of_video",
            interval=None,
            video_reference_image=_frame(index),
        )

    feed(1, "a")
    with pytest.raises(ValueError, match="restarted"):
        feed(2, "b")


@pytest.mark.parametrize(
    "mode,item",
    [
        ("max", "jump"),
        ("min", _frame(1)),
        ("distinct", _frame(1)),
        ("sum", float("inf")),
    ],
)
def test_invalid_first_observation_never_enters_a_numeric_or_scalar_result(mode, item):
    def reduce_value(value):
        return DataAggregatorBlockV2().run(
            data={"measurement": value},
            data_operations={},
            aggregation_mode={"measurement": [mode]},
            group_by={},
            value_field={},
            interval_unit="runs",
            interval=1,
        )

    with pytest.raises(ValueError, match="requires"):
        reduce_value(item)
    assert reduce_value(0) == {f"measurement_{mode}": [0] if mode == "distinct" else 0}


@pytest.mark.parametrize("data", [[0] * 10001, ["x" * (8 * 1024 * 1024)]])
def test_collect_fails_instead_of_silently_truncating(data):
    with pytest.raises(ValueError, match="limit"):
        DataAggregatorBlockV2().run(
            data={"records": data},
            data_operations={},
            aggregation_mode={"records": ["collect"]},
            group_by={},
            value_field={},
            interval_unit="runs",
            interval=1,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"interval": 3},
        {"video_reference_image": None},
        {"aggregation_mode": {"events": ["count", "count"]}},
        {"group_by": {"missing": "class"}},
        {"group_by": {"events": "class"}, "aggregation_mode": {"events": ["collect"]}},
        {"interval_unit": "runs"},
    ],
)
def test_invalid_reports_are_rejected_at_compilation(changes):
    settings = {
        "name": "summary",
        "type": "roboflow_core/data_aggregator@v2",
        "video_reference_image": "$inputs.image",
        "data": {"events": "$steps.ar.completed_actions"},
        "interval_unit": "end_of_video",
        "aggregation_mode": {"events": ["count"]},
    }
    with pytest.raises(ValueError):
        BlockManifest(**{**settings, **changes})


def test_failed_frame_cannot_leave_a_partial_report_for_the_next_call():
    block = DataAggregatorBlockV2()
    good = {"class": "jump", "start_frame_idx": 1, "end_frame_idx": 1}
    with pytest.raises(ValueError, match="Missing aggregation field"):
        _report(block, _frame(1), [good, {"class": "broken"}])

    with pytest.raises(ValueError, match="failed"):
        _report(block, _frame(2), [])
    assert _report(block, _frame(1, source="ok", total=1), [good])["actions_count"] == {
        "jump": 1
    }
