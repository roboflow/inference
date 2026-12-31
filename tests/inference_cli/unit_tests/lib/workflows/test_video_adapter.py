from unittest import mock

import pytest

from inference_cli.lib.workflows import video_adapter
from inference_cli.lib.workflows.entities import OutputFileType


@pytest.fixture
def init_with_workflow():
    with mock.patch.object(
        video_adapter, "InferencePipeline"
    ) as pipeline, mock.patch.object(video_adapter, "ProgressSink"):
        yield pipeline.init_with_workflow


def _process_video(tmp_path, **kwargs) -> None:
    video_adapter.process_video_with_workflow(
        input_video_path="video.mp4",
        output_directory=str(tmp_path),
        output_file_type=OutputFileType.JSONL,
        save_image_outputs_as_video=False,
        **kwargs,
    )


def test_engine_init_params_reach_the_pipeline(tmp_path, init_with_workflow) -> None:
    sandbox = object()
    init_params = {"workflows_core.custom_python_sandbox": sandbox}

    _process_video(tmp_path, workflows_execution_engine_init_params=init_params)

    passed = init_with_workflow.call_args.kwargs["workflow_init_parameters"]
    assert passed == init_params
    assert passed["workflows_core.custom_python_sandbox"] is sandbox
    # The pipeline adds its own parameters to the dictionary it gets.
    passed["workflows_core.api_key"] = "key"
    assert init_params == {"workflows_core.custom_python_sandbox": sandbox}


def test_pipeline_gets_no_init_params_by_default(tmp_path, init_with_workflow) -> None:
    _process_video(tmp_path)

    assert init_with_workflow.call_args.kwargs["workflow_init_parameters"] is None
