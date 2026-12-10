import json
import os.path
import subprocess
import sys
from pathlib import Path
from typing import Callable, List
from unittest import mock

import pytest

from inference_cli.lib.utils import (
    IMAGES_EXTENSIONS,
    dump_json,
    ensure_target_directory_is_empty,
    get_all_images_in_directory,
    get_all_videos_in_directory,
    read_env_file,
    read_file_lines,
)
from inference_cli.lib.workflows.common import open_progress_log


def test_read_file_lines(text_file_path: str) -> None:
    # when
    result = read_file_lines(path=text_file_path)

    # then
    assert result == [
        "KEY_1=VALUE_1",
        "KEY_2",
        "KEY_3=VALUE_3",
    ], "Results must contain only non-empty lines from origin files without whitespaces at start and at the end of line"


def test_read_env_file(text_file_path: str) -> None:
    # when
    result = read_env_file(path=text_file_path)

    # then
    assert result == {
        "KEY_1": "VALUE_1",
        "KEY_3": "VALUE_3",
    }, "Decoded value must only contain lines with valid KEY=VALUE format"


@pytest.mark.parametrize(
    "line, expected",
    [
        (
            "DB_URL=postgres://u:p@h/db?sslmode=require",
            {"DB_URL": "postgres://u:p@h/db?sslmode=require"},
        ),
        ("TOKEN=YWJjZA==", {"TOKEN": "YWJjZA=="}),
        ("KEY=", {"KEY": ""}),
        ("NOT_A_PAIR", {}),
    ],
)
def test_read_env_file_splits_on_first_equals_sign_only(
    empty_directory: str, line: str, expected: dict
) -> None:
    # given
    path = os.path.join(empty_directory, "server.env")
    with open(path, "w") as f:
        f.write(f"{line}\n")

    # when
    result = read_env_file(path=path)

    # then
    assert result == expected


def test_dump_json(empty_directory: str) -> None:
    # given
    target_path = os.path.join(empty_directory, "some", "file.json")
    content = {"some": "content"}

    # when
    dump_json(path=target_path, content=content)

    # then
    with open(target_path, "r") as f:
        result = json.load(f)
    assert result == {"some": "content"}


@pytest.mark.parametrize("allow_override", [True, False])
@pytest.mark.parametrize("only_files", [True, False])
def test_ensure_target_directory_is_empty_when_empty_directory_given(
    empty_directory: str,
    allow_override: bool,
    only_files: bool,
) -> None:
    # when
    ensure_target_directory_is_empty(
        output_directory=empty_directory,
        allow_override=allow_override,
        only_files=only_files,
    )

    # then - no errors


def test_ensure_target_directory_is_empty_when_directory_with_sub_dir_provided_but_only_files_matter(
    empty_directory: str,
) -> None:
    # given
    sub_dir_path = os.path.join(empty_directory, "sub_dir")
    os.makedirs(sub_dir_path, exist_ok=True)

    # when
    ensure_target_directory_is_empty(
        output_directory=empty_directory,
        allow_override=False,
        only_files=True,
    )

    # then - no errors


def test_ensure_target_directory_is_empty_when_directory_with_sub_dir_provided_but_not_only_files_matter(
    empty_directory: str,
) -> None:
    # given
    sub_dir_path = os.path.join(empty_directory, "sub_dir")
    os.makedirs(sub_dir_path, exist_ok=True)

    # when
    with pytest.raises(RuntimeError):
        ensure_target_directory_is_empty(
            output_directory=empty_directory,
            allow_override=False,
            only_files=False,
        )


def test_ensure_target_directory_is_empty_when_directory_with_sub_dir_provided_but_not_only_files_matter_and_override_allowed(
    empty_directory: str,
) -> None:
    # given
    sub_dir_path = os.path.join(empty_directory, "sub_dir")
    os.makedirs(sub_dir_path, exist_ok=True)

    # when
    ensure_target_directory_is_empty(
        output_directory=empty_directory,
        allow_override=True,
        only_files=False,
    )

    # then - no errors


def test_get_all_images_in_directory(empty_directory: str) -> None:
    # given
    for extension in IMAGES_EXTENSIONS:
        _create_empty_file(directory=empty_directory, file_name=f"image.{extension}")
    _create_empty_file(directory=empty_directory, file_name=f".tmp")
    _create_empty_file(directory=empty_directory, file_name=f".bin")
    expected_files = len(os.listdir(empty_directory)) - 2

    # when
    result = get_all_images_in_directory(input_directory=empty_directory)

    # then
    assert len(result) == expected_files


@pytest.mark.parametrize(
    "list_directory,file_names",
    [
        (get_all_images_in_directory, ["IMG_0001.JPG", "Frame_B.png", "lower.jpg"]),
        (get_all_videos_in_directory, ["CLIP_0001.MP4", "Take_B.mov", "lower.mp4"]),
    ],
)
def test_directory_listing_preserves_path_case(
    tmp_path: Path,
    list_directory: Callable[[str], List[str]],
    file_names: List[str],
) -> None:
    # given
    directory = tmp_path / "Shots"
    directory.mkdir()
    for file_name in file_names:
        (directory / file_name).touch()

    # when
    result = list_directory(input_directory=str(directory))

    # then
    assert sorted(result) == sorted(
        (directory / file_name).as_posix() for file_name in file_names
    )
    assert all(os.path.exists(path) for path in result)


@pytest.mark.parametrize(
    "list_directory",
    [get_all_images_in_directory, get_all_videos_in_directory],
)
def test_directory_listing_deduplicates_discovered_paths_keeping_order(
    list_directory: Callable[[str], List[str]],
) -> None:
    # given
    first_path, second_path = Path("Shots/Second.JPG"), Path("Shots/First.JPG")

    # when
    with mock.patch(
        "inference_cli.lib.utils.sv.list_files_with_extensions",
        return_value=[first_path, second_path, first_path],
    ):
        result = list_directory(input_directory="Shots")

    # then
    assert result == [first_path.as_posix(), second_path.as_posix()]


@pytest.mark.parametrize(
    "list_directory,upper_name,lower_name",
    [
        (get_all_images_in_directory, "FRAME.PNG", "frame.png"),
        (get_all_videos_in_directory, "CLIP.MP4", "clip.mp4"),
    ],
)
def test_directory_listing_keeps_case_distinct_files(
    tmp_path: Path,
    list_directory: Callable[[str], List[str]],
    upper_name: str,
    lower_name: str,
) -> None:
    # given
    upper_path, lower_path = tmp_path / upper_name, tmp_path / lower_name
    upper_path.touch()
    if lower_path.exists():
        pytest.skip("The filesystem does not support case-distinct file names")
    lower_path.touch()

    # when
    result = list_directory(input_directory=str(tmp_path))

    # then
    assert sorted(result) == sorted([upper_path.as_posix(), lower_path.as_posix()])


def _create_empty_file(directory: str, file_name: str) -> None:
    file_path = os.path.join(directory, file_name)
    path = Path(file_path)
    path.touch(exist_ok=True)


NON_UTF8_LOCALE_ENV = {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0"}


def _run_with_locale_encoding(script: str, path: str) -> str:
    # runs the script in a child with UTF-8 mode off, so that `open()` without an
    # encoding falls back to the locale one - ASCII here, cp1252 on a default
    # Windows install
    env = {
        k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "LANG", "LC_ALL")
    }
    env.update(NON_UTF8_LOCALE_ENV)
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script, path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _call_with_locale_encoding(function: str, path: str) -> object:
    module, name = function.rsplit(".", 1)
    script = (
        "import json, sys\n"
        f"from {module} import {name}\n"
        f"print(json.dumps({name}(path=sys.argv[1])))\n"
    )
    return json.loads(_run_with_locale_encoding(script=script, path=path))


@pytest.mark.parametrize(
    "function, content, expected",
    [
        pytest.param(
            "inference_cli.lib.utils.read_json",
            '{"prompt": "¿Qué ves?", "classes": ["猫", "loďka"]}',
            {"prompt": "¿Qué ves?", "classes": ["猫", "loďka"]},
            id="read_json",
        ),
        pytest.param(
            "inference_cli.lib.utils.read_file_lines",
            "PROMPT=¿Qué ves?\nCLASS=猫\n",
            ["PROMPT=¿Qué ves?", "CLASS=猫"],
            id="read_file_lines",
        ),
        pytest.param(
            "inference_cli.lib.roboflow_cloud.common.read_jsonl_file",
            '{"name": "café.jpg"}\n{"name": "猫.jpg"}\n',
            [{"name": "café.jpg"}, {"name": "猫.jpg"}],
            id="read_jsonl_file",
        ),
    ],
)
def test_file_readers_decode_utf8_whatever_the_locale_encoding(
    empty_directory: str, function: str, content: str, expected: object
) -> None:
    # given
    path = os.path.join(empty_directory, "input.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    # when
    result = _call_with_locale_encoding(function=function, path=path)

    # then
    assert result == expected


PROGRESS_LOG_SCRIPT = r"""
import sys
from inference_cli.lib.workflows.common import denote_image_processed, open_progress_log

log, _ = open_progress_log(output_directory=sys.argv[1])
denote_image_processed(log_file=log, image_path="/some/\u732b.jpg")
log.close()
log, processed = open_progress_log(output_directory=sys.argv[1])
log.close()
assert processed == {"\u732b.jpg"}, processed
"""

IMPORT_LOG_SCRIPT = r"""
import sys
from inference_cli.lib.roboflow_cloud.data_staging.api_operations import DataImportLog

log = DataImportLog.init(sources_dir=sys.argv[1], batch_id="batch")
log.record_file(path="/some/\u732b.jpg")
log._log_file.close()
log = DataImportLog.init(sources_dir=sys.argv[1], batch_id="batch")
assert log.is_file_recorded(path="/some/\u732b.jpg")
"""

METADATA_SAVER_SCRIPT = r"""
import os, sys
from inference_cli.lib.roboflow_cloud.data_staging.api_operations import MetadataSaver
from inference_cli.lib.roboflow_cloud.data_staging.entities import FileMetadata

path = os.path.join(sys.argv[1], "metadata.jsonl")
saver = MetadataSaver.init(file_path=path)
saver.save_metadata(
    FileMetadata(downloadURL="url", fileName="\u732b.jpg", contentType="image/jpeg")
)
saver._file_handler.close()
assert "\u732b.jpg" in open(path, encoding="utf-8").read()
"""


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(PROGRESS_LOG_SCRIPT, id="progress_log"),
        pytest.param(IMPORT_LOG_SCRIPT, id="import_log"),
        pytest.param(METADATA_SAVER_SCRIPT, id="metadata_saver"),
    ],
)
def test_logs_keep_non_ascii_file_names_whatever_the_locale_encoding(
    empty_directory: str, script: str
) -> None:
    _run_with_locale_encoding(script=script, path=empty_directory)


def test_open_progress_log_when_log_was_saved_in_other_encoding(
    empty_directory: str,
) -> None:
    # given
    with open(os.path.join(empty_directory, "progress.log"), "wb") as f:
        f.write("café.jpg\nsome.jpg\n".encode("cp1252"))

    # when
    log, processed = open_progress_log(output_directory=empty_directory)
    log.close()

    # then
    assert "some.jpg" in processed
