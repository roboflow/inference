"""Structured exports from workflow videos."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from inference_cli.lib.workflows.entities import OutputFileType
from inference_cli.lib.workflows.video_adapter import (
    WorkflowsStructuredDataSink,
    process_video_with_workflow,
)


def test_sparse_jsonl_keeps_explicit_values_and_preserves_image_outputs(tmp_path):
    sink = WorkflowsStructuredDataSink(
        str(tmp_path), OutputFileType.JSONL, numbers_of_streams=3, skip_empty_rows=True
    )
    image = {"type": "base64", "value": "frame"}
    empty = {"result": None, "preview": image}
    sink.on_prediction([empty, {}, None], None)
    values = [0, False, "", [], {}, {"a": None}, "<deducted_image>"]
    for value in values:
        sink.on_prediction({"result": value, "other": None}, None)

    saved, filtered, missing = sink.flush()

    assert empty["preview"] is image
    assert [json.loads(line) for line in Path(saved).read_text().splitlines()] == [
        {"result": value, "other": None} for value in values
    ]
    assert Path(filtered).read_bytes() == b""
    assert missing is None
    assert sink.flush() == [None, None, None]
    assert Path(saved).read_text().count("\n") == len(values)


@pytest.mark.parametrize("format", list(OutputFileType))
def test_default_video_export_preserves_empty_rows(tmp_path, format):
    sink = WorkflowsStructuredDataSink(str(tmp_path), format)
    sink.on_prediction({"result": None}, None)
    sink.on_prediction({"result": 1}, None)

    (saved,) = sink.flush()

    lines = Path(saved).read_text().splitlines()
    if format == OutputFileType.JSONL:
        assert [json.loads(line) for line in lines] == [{"result": None}, {"result": 1}]
    else:
        assert len(lines) == 3


def test_sparse_csv_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="JSONL"):
        WorkflowsStructuredDataSink(
            str(tmp_path), OutputFileType.CSV, skip_empty_rows=True
        )


def _video_and_workflow(tmp_path, frames):
    path = tmp_path / "file.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 64))
    assert writer.isOpened()
    for index in range(1, frames + 1):
        writer.write(np.full((64, 64, 3), index * 10, dtype=np.uint8))
    writer.release()

    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "event", "default_value": "jump"},
        ],
        "steps": [
            {
                "type": "roboflow_core/data_aggregator@v2",
                "name": "summary",
                "video_reference_image": "$inputs.image",
                "interval_unit": "end_of_video",
                "data": {"events": "$inputs.event"},
                "aggregation_mode": {"events": ["count", "collect"]},
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.summary.events_count",
            },
            {
                "type": "JsonField",
                "name": "index",
                "selector": "$steps.summary.events_collect",
            },
        ],
    }
    return path, workflow


@pytest.mark.parametrize("selector", ["$inputs.image", "$steps.summary.events_last"])
def test_terminal_callback_allows_image_only_and_null_last_outputs(tmp_path, selector):
    path, workflow = _video_and_workflow(tmp_path, 2)
    workflow["inputs"][1]["default_value"] = None
    workflow["steps"][0]["aggregation_mode"] = {"events": ["last"]}
    workflow["outputs"] = [
        {"type": "JsonField", "name": "output", "selector": selector}
    ]
    result = process_video_with_workflow(
        str(path),
        str(tmp_path),
        OutputFileType.JSONL,
        workflow_specification=workflow,
        skip_empty_rows=True,
        save_image_outputs_as_video=False,
        workflow_parameters={"event": None},
    )
    assert not result.processing_errors
    assert Path(result.structured_results_file).read_bytes() == b""


@pytest.mark.parametrize(
    "frames,expected", [(1, [1]), (12, [1, 7, 12]), (13, [1, 7, 13])]
)
def test_sampled_file_includes_last_frame_once_in_the_report(
    tmp_path, frames, expected
):
    path, workflow = _video_and_workflow(tmp_path, frames)
    # MJPEG is lossy. Decode every frame independently of the pipeline's sampling.
    decoded = list(sv.get_video_frames_generator(source_path=str(path)))
    assert len(decoded) == frames
    assert len({image.tobytes() for image in decoded}) == frames

    seen = []
    result = process_video_with_workflow(
        str(path),
        str(tmp_path),
        OutputFileType.JSONL,
        workflow_specification=workflow,
        max_fps=5,
        save_image_outputs_as_video=False,
        skip_empty_rows=True,
        on_prediction=lambda _, frame: seen.append(frame),
    )
    assert not result.processing_errors
    assert [frame.frame_id for frame in seen] == expected
    for frame in seen:
        assert frame.fps == 30
        np.testing.assert_array_equal(frame.image, decoded[frame.frame_id - 1])

    assert json.loads(Path(result.structured_results_file).read_text()) == {
        "count": len(expected),
        "index": ["jump"] * len(expected),
    }
