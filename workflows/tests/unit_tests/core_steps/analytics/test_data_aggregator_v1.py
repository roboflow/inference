import json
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


@pytest.fixture
def running_count_engine():
    example = Path(__file__).parents[4] / "examples" / "running_count.json"
    engine = ExecutionEngine.init(
        workflow_definition=json.loads(example.read_text()), init_parameters={}
    )
    try:
        yield engine
    finally:
        engine.close()


def test_running_count_workflow(running_count_engine):
    engine = running_count_engine
    results = []
    for number, events in enumerate([[], ["A"], [], ["B", "C"], []], start=1):
        result = engine.run(
            runtime_parameters={
                "image": [_frame("first", number)],
                "events": [events],
            }
        )
        results.append(result[0])

    batch = engine.run(
        runtime_parameters={
            "image": [_frame("other", 1), _frame("first", 6)],
            "events": [["A", "A"], []],
        }
    )
    restarted = engine.run(
        runtime_parameters={"image": [_frame("first", 1)], "events": [[]]}
    )

    assert [r["total"] for r in results] == [0, 1, 1, 3, 3]
    assert [r["total"] for r in batch] == [2, 3]
    assert restarted[0]["total"] == 0
    images = [r["display"].numpy_image for r in results]
    assert images[0].any()
    assert not np.array_equal(images[0], images[1])
    assert np.array_equal(images[1], images[2])
    assert not np.array_equal(images[2], images[3])


@pytest.mark.parametrize("failed_frame", [1, 3, 10])
@pytest.mark.parametrize("mode, expected", [("sum", 3), ("values_difference", 1)])
def test_failed_frame_preserves_running_count(mode, expected, failed_frame):
    block = DataAggregatorBlockV1()

    def run(frame, events, amount):
        result = block.run(
            data={"events": events, "amount": amount},
            data_operations={},
            aggregation_mode={"events": ["count"], "amount": [mode]},
            interval_unit="cumulative",
            video_reference_image=_frame("video", frame),
        )
        return result

    run(2, ["A"], 1)
    with pytest.raises(TypeError):
        run(failed_frame, ["B", "C"], "invalid")

    assert run(3, ["B", "C"], 2) == {"events_count": 3, f"amount_{mode}": expected}


@pytest.mark.parametrize("mode", ["distinct", "count_distinct", "values_counts"])
def test_collection_modes_require_an_interval(mode):
    config = dict(
        type="roboflow_core/data_aggregator@v1",
        name="stats",
        data={"events": "$inputs.events"},
        aggregation_mode={"events": ["count", mode]},
    )
    with pytest.raises(ValueError, match=f"'{mode}'.*requires a periodic interval"):
        BlockManifest(
            **config, interval_unit="cumulative", video_reference_image="$inputs.image"
        )

    manifest = BlockManifest(**config, interval_unit="runs", interval=2)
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
    key = f"events_{mode}"
    assert reports[0][key] is None
    if mode == "distinct":
        assert sorted(reports[1][key]) == ["A", "B"]
        assert reports[3][key] == ["B"]
    elif mode == "count_distinct":
        assert reports[1][key] == 2
        assert reports[3][key] == 1
    else:
        assert reports[1][key] == {"A": 2, "B": 1}
        assert reports[3][key] == {"B": 1}


def test_builder_shows_only_the_required_field_for_each_interval_unit():
    fields = BlockManifest.model_json_schema()["properties"]
    assert fields["interval"]["relevant_for"]["interval_unit"] == {
        "values": ["seconds", "minutes", "hours", "runs"],
        "required": True,
    }
    assert fields["video_reference_image"]["relevant_for"]["interval_unit"] == {
        "values": ["cumulative"],
        "required": True,
    }


def test_interval_configuration_and_reset():
    config = dict(
        type="roboflow_core/data_aggregator@v1",
        name="stats",
        data={"events": "$inputs.events"},
        aggregation_mode={"events": ["count"]},
    )
    assert BlockManifest(**config, interval=2).interval_unit == "seconds"
    with pytest.raises(ValueError, match="requires interval"):
        BlockManifest(**config)
    with pytest.raises(ValueError, match="video_reference_image"):
        BlockManifest(**config, interval_unit="cumulative")

    with pytest.raises(ValueError, match="unique output names"):
        BlockManifest(
            **{**config, "aggregation_mode": {"events": ["count", "count"]}},
            interval_unit="cumulative",
            video_reference_image="$inputs.image",
        )

    block = DataAggregatorBlockV1()
    reports = [
        block.run(
            data={"events": events},
            data_operations={},
            aggregation_mode=config["aggregation_mode"],
            interval_unit="runs",
            interval=2,
        )
        for events in [["A", "A"], [], [], ["B"]]
    ]
    assert [r["events_count"] for r in reports] == [None, 2, None, 1]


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
