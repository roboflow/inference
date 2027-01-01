import json
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from roboflow_workflows.core_steps.analytics.data_aggregator.v1 import (
    BlockManifest,
    DataAggregatorBlockV1,
    ValuesDifferenceState,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)


def _feed(state: ValuesDifferenceState, values):
    for value in values:
        state.on_data(value=value)
    return state.get_result()


def test_values_difference_with_decreasing_then_min_pair():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [10, 1])

    # Assert
    assert result == 9


def test_values_difference_with_max_first_then_smaller_values():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [10, 1, 5])

    # Assert
    assert result == 9


def test_values_difference_with_monotonically_decreasing_values():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [5, 4, 3, 2, 1])

    # Assert
    assert result == 4


def test_values_difference_with_monotonically_increasing_values():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [1, 2, 3, 4, 5])

    # Assert
    assert result == 4


def test_values_difference_with_single_value_returns_zero():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [7])

    # Assert
    assert result == 0


def test_values_difference_with_no_values_returns_none():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = state.get_result()

    # Assert
    assert result is None


def test_values_difference_with_all_equal_values_returns_zero():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [5, 5, 5])

    # Assert
    assert result == 0


def test_values_difference_with_negative_values():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [-10, -3, -7])

    # Assert
    assert result == 7


def test_values_difference_with_float_values():
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [1.5, 3.7, 2.0])

    # Assert
    assert result == pytest.approx(2.2)


def test_values_difference_is_never_negative():
    # Regression test: previously the first observed value was locked into the
    # min slot and the second into the max slot without cross-comparison, so a
    # descending stream like [10, 1] produced -9 instead of 9.
    # Arrange
    state = ValuesDifferenceState()

    # Act
    result = _feed(state, [10, 1])

    # Assert
    assert result == 9
    assert result >= 0


def test_values_difference_matches_max_minus_min_end_to_end():
    # Regression test at the block level: the documented behaviour is
    # values_difference == max - min. Before the fix the block could return
    # values_difference=0 while reporting max=10 and min=1.
    # Arrange
    block = DataAggregatorBlockV1()
    aggregation_mode = {"speed": ["values_difference", "max", "min"]}
    observations = [10, 1, 5, 5]

    # Act
    result = None
    for value in observations:
        result = block.run(
            data={"speed": value},
            data_operations={},
            aggregation_mode=aggregation_mode,
            interval_unit="runs",
            interval=4,
        )

    # Assert
    assert result is not None
    assert result["speed_max"] == 10
    assert result["speed_min"] == 1
    assert (
        result["speed_values_difference"] == result["speed_max"] - result["speed_min"]
    )
    assert result["speed_values_difference"] == 9


def _frame(stream, number):
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=stream),
        numpy_image=np.zeros((240, 640, 3), dtype=np.uint8),
        video_metadata=VideoMetadata(
            video_identifier=stream,
            frame_number=number,
            frame_timestamp=datetime.now(),
        ),
    )


def test_running_count_workflow():
    example = Path(__file__).parents[4] / "examples" / "running_count.json"
    engine = ExecutionEngine.init(
        workflow_definition=json.loads(example.read_text()), init_parameters={}
    )
    with closing(engine):
        results = []
        for number, events in enumerate([[], ["A"], [], ["B", "C"], []], start=1):
            inputs = {"image": [_frame("first", number)], "events": [events]}
            results.append(engine.run(runtime_parameters=inputs)[0])

        batch = engine.run(
            runtime_parameters={
                "image": [_frame("other", 1), _frame("first", 6)],
                "events": [["A", "A"], []],
            }
        )
        restarted = engine.run(
            runtime_parameters={"image": [_frame("first", 1)], "events": [[]]}
        )
        other_continued = engine.run(
            runtime_parameters={"image": [_frame("other", 2)], "events": [["B"]]}
        )

    assert [r["total"] for r in results] == [0, 1, 1, 3, 3]
    assert [r["total"] for r in batch] == [2, 3]
    assert restarted[0]["total"] == 0
    assert other_continued[0]["total"] == 3
    images = [r["display"].numpy_image for r in results]
    assert images[0].any()
    assert not np.array_equal(images[0], images[1])
    assert np.array_equal(images[1], images[2])
    assert not np.array_equal(images[2], images[3])


@pytest.mark.parametrize("failed_frame", [1, 3, 10])
@pytest.mark.parametrize("mode, outlier", [("sum", -100), ("values_difference", 100)])
def test_failed_frame_preserves_cumulative_statistics(mode, outlier, failed_frame):
    block = DataAggregatorBlockV1()

    def run(frame, sample, amount):
        result = block.run(
            data={"sample": sample, "amount": amount},
            data_operations={},
            aggregation_mode={
                "sample": ["count", "sum", "avg", "min", "max", "values_difference"],
                "amount": [mode],
            },
            interval_unit="cumulative",
            video_reference_image=_frame("video", frame),
        )
        return result

    run(2, 1, 1)
    with pytest.raises(TypeError):
        run(failed_frame, outlier, "invalid")

    assert run(3, 3, 2) == {
        "sample_count": 2,
        "sample_sum": 4,
        "sample_avg": 2,
        "sample_min": 1,
        "sample_max": 3,
        "sample_values_difference": 2,
        f"amount_{mode}": 3 if mode == "sum" else 1,
    }


def _manifest(modes, **kwargs):
    manifest = BlockManifest(
        type="roboflow_core/data_aggregator@v1",
        name="stats",
        data={"events": "$inputs.events"},
        aggregation_mode={"events": modes},
        **kwargs,
    )
    return manifest


@pytest.mark.parametrize(
    "mode, error",
    [
        ("distinct", "'distinct'.*requires a periodic interval"),
        ("count_distinct", "'count_distinct'.*requires a periodic interval"),
        ("values_counts", "'values_counts'.*requires a periodic interval"),
        ("count", "unique output names"),
    ],
)
def test_invalid_cumulative_modes(mode, error):
    with pytest.raises(ValueError, match=error):
        _manifest(
            ["count", mode],
            interval_unit="cumulative",
            video_reference_image="$inputs.image",
        )


def test_periodic_counts_and_collections_reset_together():
    modes = ["count", "distinct", "count_distinct", "values_counts"]
    manifest = _manifest(modes, interval_unit="runs", interval=2)
    block = DataAggregatorBlockV1()
    reports = [
        block.run(
            data={"events": events},
            data_operations={},
            aggregation_mode=manifest.aggregation_mode,
            interval_unit=manifest.interval_unit,
            interval=manifest.interval,
        )
        for events in [["A"], ["A", "B"], [], ["B"]]
    ]
    for pending in (reports[0], reports[2]):
        assert all(value is None for value in pending.values())

    first, second = reports[1], reports[3]
    assert (first["events_count"], second["events_count"]) == (3, 1)
    assert (first["events_count_distinct"], second["events_count_distinct"]) == (2, 1)
    assert sorted(first["events_distinct"]) == ["A", "B"]
    assert second["events_distinct"] == ["B"]
    assert first["events_values_counts"] == {"A": 2, "B": 1}
    assert second["events_values_counts"] == {"B": 1}


def test_builder_shows_only_the_required_field_for_each_interval_unit():
    fields = BlockManifest.model_json_schema()["properties"]
    assert fields["interval_unit"]["default"] == "seconds"
    assert fields["interval_unit"]["enum"][:2] == ["seconds", "cumulative"]
    # The editor uses the first field example as a placeholder for an unset value.
    assert not fields["interval"].get("examples")
    assert fields["interval"]["relevant_for"]["interval_unit"] == {
        "values": ["seconds", "minutes", "hours", "runs"],
        "required": True,
    }
    assert fields["video_reference_image"]["relevant_for"]["interval_unit"] == {
        "values": ["cumulative"],
        "required": True,
    }


def test_interval_configuration():
    assert _manifest(["count"], interval=2).interval_unit == "seconds"
    with pytest.raises(ValueError, match="greater than 0"):
        _manifest(["count"], interval=0)
    with pytest.raises(ValueError, match="requires interval"):
        _manifest(["count"])
    with pytest.raises(ValueError, match="video_reference_image"):
        _manifest(["count"], interval_unit="cumulative")
    with pytest.raises(ValueError, match="does not accept video_reference_image"):
        _manifest(
            ["count"],
            interval_unit="seconds",
            interval=2,
            video_reference_image="$inputs.image",
        )
    with pytest.raises(ValueError, match="does not accept video_reference_image"):
        _manifest(
            ["count"],
            interval_unit="runs",
            interval=2,
            video_reference_image="$inputs.image",
        )


def test_cumulative_crop_reference_without_video_metadata_does_not_store_state():
    block = DataAggregatorBlockV1()
    crop_a = WorkflowImageData.create_crop(
        origin_image_data=_frame("video", 1),
        crop_identifier="det-1",
        cropped_image=np.zeros((32, 32, 3), dtype=np.uint8),
        offset_x=0,
        offset_y=0,
    )
    crop_b = WorkflowImageData.create_crop(
        origin_image_data=_frame("video", 2),
        crop_identifier="det-2",
        cropped_image=np.zeros((32, 32, 3), dtype=np.uint8),
        offset_x=0,
        offset_y=0,
    )

    first = block.run(
        data={"events": ["A", "B"]},
        data_operations={},
        aggregation_mode={"events": ["count"]},
        interval_unit="cumulative",
        video_reference_image=crop_a,
    )
    second = block.run(
        data={"events": ["C"]},
        data_operations={},
        aggregation_mode={"events": ["count"]},
        interval_unit="cumulative",
        video_reference_image=crop_b,
    )

    assert not crop_a.has_video_metadata()
    assert not crop_b.has_video_metadata()
    assert first == {"events_count": 2}
    assert second == {"events_count": 1}
    assert block._streams == {}


def test_periodic_window_still_counts_failed_runs():
    block = DataAggregatorBlockV1()

    def run(value):
        result = block.run(
            data={"amount": value},
            data_operations={},
            aggregation_mode={"amount": ["sum"]},
            interval_unit="runs",
            interval=3,
        )
        return result["amount_sum"]

    assert run(1) is None
    with pytest.raises(TypeError):
        run("invalid")

    assert run(2) == 3
    assert run(4) is None


def test_string_values_are_counted_as_single_values() -> None:
    # given
    block = DataAggregatorBlockV1()
    modes = {"label": ["count", "count_distinct", "values_counts"]}

    # when
    for label in ["cat", "person", "cat"]:
        result = block.run(
            data={"label": label},
            data_operations={},
            aggregation_mode=modes,
            interval_unit="runs",
            interval=3,
        )

    # then
    assert result == {
        "label_count": 3,
        "label_count_distinct": 2,
        "label_values_counts": {"cat": 2, "person": 1},
    }


@pytest.mark.parametrize("container", [list, tuple, set])
def test_values_counts_counts_elements_of_any_collection(container: type) -> None:
    # given
    block = DataAggregatorBlockV1()

    # when
    result = block.run(
        data={"labels": container(["cat", "dog"])},
        data_operations={},
        aggregation_mode={"labels": ["count", "values_counts"]},
        interval_unit="runs",
        interval=1,
    )

    # then
    assert result == {
        "labels_count": 2,
        "labels_values_counts": {"cat": 1, "dog": 1},
    }
