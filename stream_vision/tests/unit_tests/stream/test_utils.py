import json
import os
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from inspect import signature
from unittest import mock
from unittest.mock import MagicMock

import pytest
from streamvision.stream import utils
from streamvision.stream.utils import (
    broadcast_elements,
    initialise_video_sources,
    on_pipeline_end,
    prepare_video_sources,
    save_workflows_profiler_trace,
    wrap_in_list,
)


def test_wrap_in_list_when_list_provided() -> None:
    # given
    element = [1, 2, 3]

    # when
    result = wrap_in_list(element=element)

    # then
    assert result == [1, 2, 3], "Order of elements must be preserved"
    assert result is element, "The same object should be returned"


def test_wrap_in_list_when_single_element_provided() -> None:
    # given
    element = 1

    # when
    result = wrap_in_list(element=element)

    # then
    assert result == [1], "Expected to wrap element with list"


def test_broadcast_elements_when_desired_length_matches_elements() -> None:
    # given
    element = [1, 2, 3]

    # when
    result = broadcast_elements(
        elements=element, desired_length=3, error_description="some"
    )

    # then
    assert result == [1, 2, 3], "Order of elements must be preserved"
    assert result is element, "The same object should be returned"


def test_broadcast_elements_when_desired_length_do_not_match_elements() -> None:
    # given
    element = [1, 2, 3]

    # when
    with pytest.raises(ValueError):
        _ = broadcast_elements(
            elements=element, desired_length=4, error_description="some"
        )


def test_broadcast_elements_when_desired_length_do_not_match_elements_but_can_be_broadcast() -> (
    None
):
    # given
    element = [1]

    # when
    result = broadcast_elements(
        elements=element, desired_length=3, error_description="some"
    )

    # then
    assert result == [1, 1, 1]


def test_broadcast_elements_when_input_is_empty() -> None:
    # given
    element = []

    # when
    with pytest.raises(ValueError):
        _ = broadcast_elements(
            elements=element, desired_length=3, error_description="some"
        )


@pytest.mark.parametrize(
    "callable_under_test",
    [prepare_video_sources, initialise_video_sources],
)
def test_video_source_helpers_preserve_legacy_positional_parameter_order(
    callable_under_test,
) -> None:
    legacy_parameters = (
        "video_reference",
        "video_source_properties",
        "status_update_handlers",
        "source_buffer_filling_strategy",
        "source_buffer_consumption_strategy",
        "desired_source_fps",
        "decoding_buffer_size",
        "allow_tensor_frames",
    )

    assert tuple(signature(callable_under_test).parameters) == (
        *legacy_parameters,
        "video_source_options",
    )


@mock.patch.object(utils.VideoSource, "init")
def test_prepare_video_sources_accepts_legacy_positional_arguments(
    video_source_init: MagicMock,
) -> None:
    prepare_video_sources(["a"], None, None, None, None, 12, 3, True)

    video_source_init.assert_called_once_with(
        video_reference="a",
        status_update_handlers=None,
        buffer_filling_strategy=None,
        buffer_consumption_strategy=None,
        video_source_properties=None,
        video_source_options=None,
        source_id=0,
        desired_fps=12,
        buffer_size=3,
        allow_tensor_frames=True,
    )


@mock.patch.object(utils.VideoSource, "init")
def test_prepare_video_sources_broadcasts_per_source_options(
    video_source_init: MagicMock,
) -> None:
    prepare_video_sources(
        video_reference=["a", "b"],
        video_source_properties=None,
        video_source_options={"rtsp_tls_validation_flags": 0},
        status_update_handlers=None,
        source_buffer_filling_strategy=None,
        source_buffer_consumption_strategy=None,
    )

    assert video_source_init.call_count == 2
    for call in video_source_init.call_args_list:
        assert call.kwargs["video_source_options"] == {"rtsp_tls_validation_flags": 0}


@mock.patch.object(utils.VideoSource, "init")
def test_prepare_video_sources_applies_aligned_per_source_options(
    video_source_init: MagicMock,
) -> None:
    prepare_video_sources(
        video_reference=["a", "b"],
        video_source_properties=None,
        video_source_options=[
            {"rtsp_tls_validation_flags": 0},
            None,
        ],
        status_update_handlers=None,
        source_buffer_filling_strategy=None,
        source_buffer_consumption_strategy=None,
    )

    assert video_source_init.call_count == 2
    assert video_source_init.call_args_list[0].kwargs["video_source_options"] == {
        "rtsp_tls_validation_flags": 0
    }
    assert video_source_init.call_args_list[1].kwargs["video_source_options"] is None


def test_save_workflows_profiler_trace(empty_directory: str) -> None:
    # when
    save_workflows_profiler_trace(
        directory=empty_directory,
        profiler_trace=[{"my": "trace"}],
    )

    # then
    json_files_in_directory = glob(os.path.join(empty_directory, "*.json"))
    assert len(json_files_in_directory) == 1, "Expected single JSON file to be created"
    with open(json_files_in_directory[0], "r") as f:
        result = json.load(f)
    assert result == [{"my": "trace"}], "Expected dump to preserve content"


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_when_profiling_disabled(empty_directory: str) -> None:
    # given
    profiler = MagicMock()
    profiler.export_trace.return_value = [{"my": "trace"}]
    thread_pool_executor = ThreadPoolExecutor(max_workers=3)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=profiler,
        profiling_directory=empty_directory,
    )

    # then
    assert thread_pool_executor._shutdown is True, "Expected pool executor to be closed"
    json_files_in_directory = glob(os.path.join(empty_directory, "*.json"))
    assert len(json_files_in_directory) == 0, "Expected no profiler trace saved"


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", True)
def test_on_pipeline_end_when_profiling_enabled(empty_directory: str) -> None:
    # given
    profiler = MagicMock()
    profiler.export_trace.return_value = [{"my": "trace"}]
    thread_pool_executor = ThreadPoolExecutor(max_workers=3)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=profiler,
        profiling_directory=empty_directory,
    )

    # then
    assert thread_pool_executor._shutdown is True, "Expected pool executor to be closed"
    json_files_in_directory = glob(os.path.join(empty_directory, "*.json"))
    assert len(json_files_in_directory) == 1, "Expected profiler trace saved"
    assert "inference_pipeline_workflow_execution_track_" in os.path.basename(
        json_files_in_directory[0]
    )
    with open(json_files_in_directory[0], "r") as f:
        result = json.load(f)
    assert result == [{"my": "trace"}], "Expected dump to preserve content"


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", True)
def test_on_pipeline_end_when_profiling_directory_readonly(
    empty_directory: str,
) -> None:
    """Pipeline should stop cleanly even when profiling directory is read-only."""
    # given
    profiler = MagicMock()
    profiler.export_trace.return_value = [{"my": "trace"}]
    thread_pool_executor = ThreadPoolExecutor(max_workers=3)
    read_only_dir = os.path.join(empty_directory, "readonly_profiling")

    # Mock os.makedirs to raise OSError (read-only filesystem)
    original_makedirs = os.makedirs

    def mock_makedirs(name, *args, **kwargs):
        if name == os.path.abspath(read_only_dir):
            raise OSError(30, "Read-only file system", name)
        return original_makedirs(name, *args, **kwargs)

    # when
    with mock.patch("os.makedirs", side_effect=mock_makedirs):
        on_pipeline_end(
            thread_pool_executor=thread_pool_executor,
            cancel_thread_pool_tasks_on_exit=True,
            profiler=profiler,
            profiling_directory=read_only_dir,
        )

    # then - pipeline should still stop cleanly
    assert thread_pool_executor._shutdown is True, "Expected pool executor to be closed"
    # No profiling files should have been created
    json_files_in_directory = glob(os.path.join(read_only_dir, "*.json"))
    assert (
        len(json_files_in_directory) == 0
    ), "Expected no profiler trace saved on read-only FS"


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_closes_the_execution_engine_after_the_pools(
    empty_directory: str,
) -> None:
    # given
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    execution_engine = MagicMock()
    execution_engine.close.side_effect = lambda: order.append(
        ("close", thread_pool_executor._shutdown)
    )
    order = []

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=execution_engine,
    )

    # then: blocks are closed once, with the pool already shut down
    execution_engine.close.assert_called_once_with()
    assert order == [("close", True)]


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_survives_a_failing_engine_close(empty_directory: str) -> None:
    # given
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    execution_engine = MagicMock()
    execution_engine.close.side_effect = RuntimeError("cannot close")

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=execution_engine,
    )

    # then
    assert thread_pool_executor._shutdown is True


@pytest.mark.parametrize("execution_engine", [None, object()])
@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_accepts_engines_without_close(
    empty_directory: str, execution_engine
) -> None:
    # given an absent engine, or one from a roboflow-workflows without close()
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=execution_engine,
    )

    # then
    assert thread_pool_executor._shutdown is True


class RecordingEngine:
    """Engine stand-in recording both close phases against the pools' state."""

    def __init__(self, *pools: ThreadPoolExecutor, fail_prepare: bool = False):
        self.calls = []
        self._pools = pools
        self._fail_prepare = fail_prepare

    def _pools_shut_down(self) -> list:
        return [pool._shutdown for pool in self._pools]

    def prepare_close(self, deadline_seconds) -> None:
        self.calls.append(("prepare_close", deadline_seconds, self._pools_shut_down()))
        if self._fail_prepare:
            raise RuntimeError("cannot prepare")

    def close(self) -> None:
        self.calls.append(("close", self._pools_shut_down()))


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_prepares_blocks_before_the_pools_and_closes_after(
    empty_directory: str,
) -> None:
    # given
    blocks_pool = ThreadPoolExecutor(max_workers=1)
    engine_pool = ThreadPoolExecutor(max_workers=1)
    execution_engine = RecordingEngine(blocks_pool, engine_pool)

    # when
    on_pipeline_end(
        thread_pool_executor=blocks_pool,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine_thread_pool_executor=engine_pool,
        execution_engine=execution_engine,
        block_close_deadline_seconds=4.0,
    )

    # then: prepare_close -> both pools shut down -> close
    assert execution_engine.calls == [
        ("prepare_close", 4.0, [False, False]),
        ("close", [True, True]),
    ]


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
@mock.patch.object(utils, "WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS", 12.5)
def test_on_pipeline_end_defaults_to_the_configured_block_close_deadline(
    empty_directory: str,
) -> None:
    # given
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    execution_engine = RecordingEngine(thread_pool_executor)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=execution_engine,
    )

    # then
    assert execution_engine.calls[0] == ("prepare_close", 12.5, [False])


def test_the_standalone_block_close_deadline_is_thirty_seconds() -> None:
    from streamvision.stream.configuration import StreamsConfiguration

    assert StreamsConfiguration().workflows_block_close_deadline_seconds == 30.0


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_still_closes_when_prepare_close_fails(
    empty_directory: str, caplog
) -> None:
    # given
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    execution_engine = RecordingEngine(thread_pool_executor, fail_prepare=True)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=execution_engine,
        block_close_deadline_seconds=1.0,
    )

    # then
    assert thread_pool_executor._shutdown is True
    assert execution_engine.calls[-1] == ("close", [True])
    assert "Could not prepare workflow blocks for close: cannot prepare" in caplog.text


@mock.patch.object(utils, "ENABLE_WORKFLOWS_PROFILING", False)
def test_on_pipeline_end_closes_an_older_engine_without_prepare_close(
    empty_directory: str,
) -> None:
    # given an engine from a roboflow-workflows release without prepare_close()
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    closes = []

    class OlderEngine:
        def close(self) -> None:
            closes.append(thread_pool_executor._shutdown)

    # when
    on_pipeline_end(
        thread_pool_executor=thread_pool_executor,
        cancel_thread_pool_tasks_on_exit=True,
        profiler=MagicMock(),
        profiling_directory=empty_directory,
        execution_engine=OlderEngine(),
        block_close_deadline_seconds=1.0,
    )

    # then
    assert closes == [True]


def test_prepare_video_sources_mismatch_error_message() -> None:
    # given
    video_reference = ["video1.mp4", "video2.mp4"]
    properties = [{"fps": 30}, {"fps": 30}, {"fps": 30}]
    # when / then
    with pytest.raises(ValueError, match="due to mismatch in number of entries"):
        prepare_video_sources(
            video_reference=video_reference,
            video_source_properties=properties,
            status_update_handlers=None,
            source_buffer_filling_strategy=None,
            source_buffer_consumption_strategy=None,
        )
