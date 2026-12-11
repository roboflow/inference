"""Exports keep same-named loose files published by different shards.

Cloud Job shards can each publish a loose file with the same name (for example
``aggregated_results.csv``) in one batch part. The export writes every file of a
part to one directory, so these tests run ``export_part`` with mocked listing
pages and downloads but real file writes, and check that every shard's file
survives the first export and later re-runs.
"""

import gc
import io
import json
import os
import shutil
import tarfile
import unicodedata
from pathlib import Path
from threading import Barrier, Lock, Thread
from typing import Dict, List, Optional

import pytest

from inference_cli.lib.roboflow_cloud.data_staging import api_operations
from inference_cli.lib.roboflow_cloud.data_staging.entities import (
    FileMetadata,
    ListBatchResponse,
    MultipartBatchPartMetadata,
)
from inference_cli.lib.roboflow_cloud.errors import RoboflowCloudCommandError

BATCH_ID = "job-123-processing"
PART_NAME = "aggregated_results"
FIRST_SHARD_TABLE = b"image,class\nshard-a-1.jpg,dog\n"
SECOND_SHARD_TABLE = b"image,class\nshard-b-1.jpg,cat\nshard-b-2.jpg,cat\n"


class _FakeResponse:
    def __init__(self, content: bytes):
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1):
        for start in range(0, len(self._content), chunk_size):
            yield self._content[start : start + chunk_size]


class _FakeDownloads:
    def __init__(self, url2content: Dict[str, bytes]):
        self._url2content = url2content
        self._lock = Lock()
        self.requested_urls: List[str] = []

    def __call__(self, url: str, **kwargs) -> _FakeResponse:
        with self._lock:
            self.requested_urls.append(url)
        return _FakeResponse(self._url2content[url])


def _file_metadata(
    file_name: str,
    shard_id: Optional[str],
    download_url: str,
    part_name: str = PART_NAME,
) -> FileMetadata:
    return FileMetadata(
        downloadURL=download_url,
        fileName=file_name,
        partName=part_name,
        shardId=shard_id,
        contentType="text/csv",
    )


FIRST_SHARD_FILE = _file_metadata(
    file_name="aggregated_results.csv",
    shard_id="shard-a",
    download_url="https://storage.example.com/shard-a/aggregated_results.csv?sig=1",
)
SECOND_SHARD_FILE = _file_metadata(
    file_name="aggregated_results.csv",
    shard_id="shard-b",
    download_url="https://storage.example.com/shard-b/aggregated_results.csv?sig=2",
)
URL2CONTENT = {
    FIRST_SHARD_FILE.download_url: FIRST_SHARD_TABLE,
    SECOND_SHARD_FILE.download_url: SECOND_SHARD_TABLE,
}


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    pages: List[List[FileMetadata]],
    url2content: Dict[str, bytes],
) -> _FakeDownloads:
    total_files = sum(len(page) for page in pages)

    def get_batch_count(**kwargs) -> int:
        return total_files

    def get_one_page_of_batch_content(
        next_page_token: Optional[str] = None, **kwargs
    ) -> ListBatchResponse:
        page_index = 0 if next_page_token is None else int(next_page_token)
        next_page_index = page_index + 1
        new_next_page_token = None
        if next_page_index < len(pages):
            new_next_page_token = str(next_page_index)
        listing_page = ListBatchResponse(
            filesMetadata=pages[page_index],
            nextPageToken=new_next_page_token,
        )

        return listing_page

    downloads = _FakeDownloads(url2content=url2content)
    monkeypatch.setattr(api_operations, "get_batch_count", get_batch_count)
    monkeypatch.setattr(
        api_operations,
        "get_one_page_of_batch_content",
        get_one_page_of_batch_content,
    )
    monkeypatch.setattr(api_operations.requests, "get", downloads)

    return downloads


def _export_part(target_directory: Path, override_existing: bool = False) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(target_directory))
    api_operations.export_part(
        workspace="my-workspace",
        batch_id=BATCH_ID,
        api_key="my-api-key",
        target_directory=str(target_directory),
        part_name=PART_NAME,
        export_log=export_log,
        override_existing=override_existing,
    )
    # The log flushes and closes its file when collected, as at CLI exit.
    del export_log
    gc.collect()


def _part_files(target_directory: Path) -> Dict[str, bytes]:
    part_directory = target_directory / PART_NAME
    files = {
        path.name: path.read_bytes()
        for path in part_directory.iterdir()
        if path.is_file()
    }

    return files


def _assert_both_tables_intact(target_directory: Path) -> Dict[str, bytes]:
    files = _part_files(target_directory=target_directory)
    assert sorted(files.values()) == sorted([FIRST_SHARD_TABLE, SECOND_SHARD_TABLE])
    assert len(files) == 2

    return files


def test_export_part_keeps_same_named_tables_from_shards_on_different_pages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )

    _export_part(target_directory=tmp_path)

    files = _assert_both_tables_intact(target_directory=tmp_path)
    assert files["aggregated_results.csv"] == FIRST_SHARD_TABLE
    assert files["shard-b_aggregated_results.csv"] == SECOND_SHARD_TABLE


def test_export_part_keeps_same_named_tables_from_shards_on_one_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE, SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }


def test_export_part_gives_listed_names_priority_over_generated_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A file really named like the generated name of a colliding file of the
    # same page keeps its name; the colliding file takes the next free one.
    really_prefixed_file = _file_metadata(
        file_name="shard-b_aggregated_results.csv",
        shard_id="shard-c",
        download_url="https://storage.example.com/shard-c/table.csv",
    )
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE, SECOND_SHARD_FILE, really_prefixed_file]],
        url2content={**URL2CONTENT, really_prefixed_file.download_url: b"c"},
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": b"c",
        "1_shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }


def test_export_part_rerun_skips_downloaded_tables_and_keeps_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    _export_part(target_directory=tmp_path)
    files_after_first_export = _assert_both_tables_intact(target_directory=tmp_path)
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert _part_files(target_directory=tmp_path) == files_after_first_export


def test_export_part_rerun_with_override_rewrites_the_same_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    _export_part(target_directory=tmp_path)
    files_after_first_export = _assert_both_tables_intact(target_directory=tmp_path)
    for path in (tmp_path / PART_NAME).iterdir():
        path.write_bytes(b"stale")
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path, override_existing=True)

    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    assert _part_files(target_directory=tmp_path) == files_after_first_export


def _write_legacy_export_log(
    target_directory: Path, logged_files: List[FileMetadata]
) -> None:
    # A log written before the fix records every shard at one path, holding
    # only the table of the shard that was written last.
    part_directory = target_directory / PART_NAME
    part_directory.mkdir()
    shared_path = part_directory / "aggregated_results.csv"
    shared_path.write_bytes(SECOND_SHARD_TABLE)
    log_lines = [
        json.dumps(
            {
                "file_metadata": file_metadata.model_dump(by_alias=True),
                "local_path": str(shared_path),
            }
        )
        for file_metadata in logged_files
    ]
    (target_directory / ".export_log.jsonl").write_text("\n".join(log_lines) + "\n")


@pytest.mark.parametrize("override_existing", [False, True])
@pytest.mark.parametrize(
    "logged_files",
    [[FIRST_SHARD_FILE, SECOND_SHARD_FILE], [SECOND_SHARD_FILE, FIRST_SHARD_FILE]],
    ids=["log-order-a-b", "log-order-b-a"],
)
def test_export_part_rerun_restores_tables_lost_by_legacy_log(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    logged_files: List[FileMetadata],
    override_existing: bool,
) -> None:
    _write_legacy_export_log(target_directory=tmp_path, logged_files=logged_files)
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )

    _export_part(target_directory=tmp_path, override_existing=override_existing)

    expected_files = {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }
    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    assert _part_files(target_directory=tmp_path) == expected_files
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert _part_files(target_directory=tmp_path) == expected_files


def test_export_part_finishes_interrupted_legacy_log_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The recovery run stops after the second shard is downloaded again, while
    # the shared path still holds the second shard's table under both names.
    _write_legacy_export_log(
        target_directory=tmp_path,
        logged_files=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
    )
    pages = [[SECOND_SHARD_FILE], [FIRST_SHARD_FILE]]
    _install_fakes(monkeypatch=monkeypatch, pages=pages, url2content=URL2CONTENT)

    def interrupted_listing(next_page_token: Optional[str] = None, **kwargs):
        if next_page_token is not None:
            raise KeyboardInterrupt()
        return ListBatchResponse(filesMetadata=pages[0], nextPageToken="1")

    monkeypatch.setattr(
        api_operations, "get_one_page_of_batch_content", interrupted_listing
    )
    with pytest.raises(KeyboardInterrupt):
        _export_part(target_directory=tmp_path)
    gc.collect()
    downloads = _install_fakes(
        monkeypatch=monkeypatch, pages=pages, url2content=URL2CONTENT
    )

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == [FIRST_SHARD_FILE.download_url]
    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": SECOND_SHARD_TABLE,
        "shard-a_aggregated_results.csv": FIRST_SHARD_TABLE,
    }


def test_export_part_keeps_bare_names_for_unique_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    predictions = _file_metadata(
        file_name="predictions.jsonl",
        shard_id="shard-b",
        download_url="https://storage.example.com/shard-b/predictions.jsonl?sig=3",
    )
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [predictions]],
        url2content={
            FIRST_SHARD_FILE.download_url: FIRST_SHARD_TABLE,
            predictions.download_url: b"{}\n",
        },
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "predictions.jsonl": b"{}\n",
    }


def test_export_part_numbers_colliding_files_without_shard_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Without a shard, files sharing name and part are one file, so the only
    # shard-less collision is between names differing in case.
    first_file = _file_metadata(
        file_name="Results.csv",
        shard_id=None,
        download_url="https://storage.example.com/1/Results.csv",
    )
    second_file = _file_metadata(
        file_name="results.csv",
        shard_id=None,
        download_url="https://storage.example.com/2/results.csv",
    )
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[first_file], [second_file]],
        url2content={first_file.download_url: b"1", second_file.download_url: b"2"},
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "Results.csv": b"1",
        "1_results.csv": b"2",
    }


def test_reserve_local_path_is_stable_for_the_same_file(tmp_path: Path) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    first_path = export_log.reserve_local_path(
        file_metadata=FIRST_SHARD_FILE, target_directory=str(tmp_path)
    )
    second_path = export_log.reserve_local_path(
        file_metadata=SECOND_SHARD_FILE, target_directory=str(tmp_path)
    )
    first_path_again = export_log.reserve_local_path(
        file_metadata=FIRST_SHARD_FILE, target_directory=str(tmp_path)
    )

    assert first_path == str(tmp_path / "aggregated_results.csv")
    assert second_path == str(tmp_path / "shard-b_aggregated_results.csv")
    assert first_path_again == first_path


def test_archives_unpacked_into_one_directory_stay_exported(tmp_path: Path) -> None:
    # Archive entries log the directory they were unpacked into; sharing it is
    # expected and must not trigger the legacy re-download of loose files.
    archives = [
        _file_metadata(
            file_name=f"images-{shard_id}.tar.gz",
            shard_id=shard_id,
            download_url=f"https://storage.example.com/{shard_id}.tar.gz",
        )
        for shard_id in ("shard-a", "shard-b")
    ]
    log_lines = [
        json.dumps(
            {
                "file_metadata": archive.model_dump(by_alias=True),
                "local_path": str(tmp_path),
            }
        )
        for archive in archives
    ]
    (tmp_path / ".export_log.jsonl").write_text("\n".join(log_lines) + "\n")

    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    assert all(
        export_log.is_already_exported(file_metadata=archive, override_existing=False)
        for archive in archives
    )


def test_reserve_local_path_gives_concurrent_callers_distinct_paths(
    tmp_path: Path,
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    files = [
        _file_metadata(
            file_name="aggregated_results.csv",
            shard_id=f"shard-{index}",
            download_url=f"https://storage.example.com/{index}.csv",
        )
        for index in range(50)
    ]
    barrier = Barrier(len(files))
    reserved_paths: List[str] = []
    reserved_paths_lock = Lock()

    def reserve(file_metadata: FileMetadata) -> None:
        barrier.wait()
        local_path = export_log.reserve_local_path(
            file_metadata=file_metadata, target_directory=str(tmp_path)
        )
        with reserved_paths_lock:
            reserved_paths.append(local_path)

    threads = [Thread(target=reserve, args=(element,)) for element in files]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(reserved_paths) == len(files)
    assert len(set(reserved_paths)) == len(files)
    assert all(os.path.dirname(path) == str(tmp_path) for path in reserved_paths)


def test_reserve_local_path_treats_names_differing_in_case_as_colliding(
    tmp_path: Path,
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    upper_case_file = _file_metadata(
        file_name="Results.csv", shard_id="shard-a", download_url="https://x/1"
    )
    lower_case_file = _file_metadata(
        file_name="results.csv", shard_id="shard-b", download_url="https://x/2"
    )

    upper_case_path = export_log.reserve_local_path(
        file_metadata=upper_case_file, target_directory=str(tmp_path)
    )
    lower_case_path = export_log.reserve_local_path(
        file_metadata=lower_case_file, target_directory=str(tmp_path)
    )

    assert upper_case_path == str(tmp_path / "Results.csv")
    assert lower_case_path == str(tmp_path / "shard-b_results.csv")


@pytest.mark.parametrize(
    "file_name, shard_id, expected_name",
    [
        (f"..{os.sep}..{os.sep}outside.csv", "shard-a", ".._.._outside.csv"),
        (f"nested{os.sep}results.csv", "shard-a", "nested_results.csv"),
        (
            "aggregated_results.csv",
            f"..{os.sep}..{os.sep}evil",
            ".._.._evil_aggregated_results.csv",
        ),
        (
            "aggregated_results.csv",
            f"{os.sep}tmp{os.sep}evil",
            "_tmp_evil_aggregated_results.csv",
        ),
    ],
)
def test_reserve_local_path_keeps_files_inside_target_directory(
    tmp_path: Path, file_name: str, shard_id: str, expected_name: str
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name="aggregated_results.csv",
            shard_id="shard-z",
            download_url="https://x/0",
        ),
        target_directory=str(tmp_path),
    )

    local_path = export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name=file_name, shard_id=shard_id, download_url="https://x/1"
        ),
        target_directory=str(tmp_path),
    )

    assert local_path == str(tmp_path / expected_name)


@pytest.mark.parametrize("file_name", ["..", ".", ""])
def test_reserve_local_path_rejects_names_outside_target_directory(
    tmp_path: Path, file_name: str
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    with pytest.raises(RoboflowCloudCommandError):
        export_log.reserve_local_path(
            file_metadata=_file_metadata(
                file_name=file_name, shard_id=None, download_url="https://x/1"
            ),
            target_directory=str(tmp_path),
        )


def test_export_part_keeps_legacy_files_whose_paths_differ_only_in_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # On case-sensitive file systems these are two distinct, intact files, so
    # the legacy recovery must not treat them as overwritten.
    if not _is_case_sensitive(directory=tmp_path):
        pytest.skip("paths differing only in case are one file here")
    upper_case_file = _file_metadata(
        file_name="IMG_1.JPG", shard_id="shard-a", download_url="https://x/upper"
    )
    lower_case_file = _file_metadata(
        file_name="img_1.jpg", shard_id="shard-b", download_url="https://x/lower"
    )
    part_directory = tmp_path / PART_NAME
    part_directory.mkdir()
    log_lines = []
    for file_metadata in (upper_case_file, lower_case_file):
        local_path = part_directory / file_metadata.file_name
        local_path.write_bytes(b"exported")
        log_lines.append(
            json.dumps(
                {
                    "file_metadata": file_metadata.model_dump(by_alias=True),
                    "local_path": str(local_path),
                }
            )
        )
    log_path = tmp_path / ".export_log.jsonl"
    log_path.write_text("\n".join(log_lines) + "\n")
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[upper_case_file], [lower_case_file]],
        url2content={
            upper_case_file.download_url: b"upper",
            lower_case_file.download_url: b"lower",
        },
    )

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert log_path.read_text() == "\n".join(log_lines) + "\n"


@pytest.mark.skipif(os.sep == "\\", reason="a backslash separates paths here")
def test_reserve_local_path_keeps_characters_that_do_not_separate_paths(
    tmp_path: Path,
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    local_path = export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name="a\\b.csv", shard_id="shard-a", download_url="https://x/1"
        ),
        target_directory=str(tmp_path),
    )

    assert local_path == str(tmp_path / "a\\b.csv")


@pytest.mark.skipif(os.sep == "\\", reason="a backslash separates paths here")
def test_reserve_local_path_replaces_the_alternative_path_separator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(api_operations.os, "altsep", "\\")
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    local_path = export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name="a\\b.csv", shard_id="shard-a", download_url="https://x/1"
        ),
        target_directory=str(tmp_path),
    )

    assert local_path == str(tmp_path / "a_b.csv")


def _is_case_sensitive(directory: Path) -> bool:
    probe_path = directory / "CaseProbe"
    probe_path.touch()
    is_case_sensitive = not (directory / "caseprobe").exists()
    probe_path.unlink()

    return is_case_sensitive


def test_export_part_override_rewrites_legacy_files_differing_only_in_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    upper_case_file = _file_metadata(
        file_name="IMG_1.JPG", shard_id="shard-a", download_url="https://x/upper"
    )
    lower_case_file = _file_metadata(
        file_name="img_1.jpg", shard_id="shard-b", download_url="https://x/lower"
    )
    _write_export_log_of_intact_files(
        target_directory=tmp_path, logged_files=[upper_case_file, lower_case_file]
    )
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[upper_case_file], [lower_case_file]],
        url2content={
            upper_case_file.download_url: b"upper",
            lower_case_file.download_url: b"lower",
        },
    )

    _export_part(target_directory=tmp_path, override_existing=True)

    # Where case tells files apart, both are intact and rewritten in place.
    # Elsewhere they were one file, so the second one moves to its own name.
    expected_files = {"IMG_1.JPG": b"upper", "shard-b_img_1.jpg": b"lower"}
    if _is_case_sensitive(directory=tmp_path):
        expected_files = {"IMG_1.JPG": b"upper", "img_1.jpg": b"lower"}
    assert _part_files(target_directory=tmp_path) == expected_files


def _write_export_log_of_intact_files(
    target_directory: Path, logged_files: List[FileMetadata]
) -> List[str]:
    part_directory = target_directory / PART_NAME
    part_directory.mkdir(exist_ok=True)
    log_lines = []
    for file_metadata in logged_files:
        local_path = part_directory / file_metadata.file_name
        local_path.write_bytes(b"exported")
        log_lines.append(
            json.dumps(
                {
                    "file_metadata": file_metadata.model_dump(by_alias=True),
                    "local_path": str(local_path),
                }
            )
        )
    with (target_directory / ".export_log.jsonl").open("a") as log_file:
        log_file.write("\n".join(log_lines) + "\n")

    return log_lines


UNRELATED_FILE = _file_metadata(
    file_name="predictions.jsonl",
    shard_id="shard-a",
    download_url="https://storage.example.com/shard-a/predictions.jsonl?sig=3",
)


def test_export_part_legacy_log_recovery_keeps_unrelated_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_legacy_export_log(
        target_directory=tmp_path,
        logged_files=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
    )
    _write_export_log_of_intact_files(
        target_directory=tmp_path, logged_files=[UNRELATED_FILE]
    )
    pages = [[FIRST_SHARD_FILE, UNRELATED_FILE], [SECOND_SHARD_FILE]]
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=pages,
        url2content={**URL2CONTENT, UNRELATED_FILE.download_url: b"new"},
    )

    _export_part(target_directory=tmp_path)

    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
        "predictions.jsonl": b"exported",
    }


def test_export_part_override_does_not_write_outside_the_part_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The log records the file in another directory, as after a part directory
    # was renamed; an override writes the part directory, not the logged path.
    other_directory = tmp_path / "elsewhere"
    other_directory.mkdir()
    logged_path = other_directory / "aggregated_results.csv"
    logged_path.write_bytes(b"stale")
    log_line = json.dumps(
        {
            "file_metadata": FIRST_SHARD_FILE.model_dump(by_alias=True),
            "local_path": str(logged_path),
        }
    )
    (tmp_path / ".export_log.jsonl").write_text(f"{log_line}\n")
    _install_fakes(
        monkeypatch=monkeypatch, pages=[[FIRST_SHARD_FILE]], url2content=URL2CONTENT
    )

    _export_part(target_directory=tmp_path, override_existing=True)

    assert logged_path.read_bytes() == b"stale"
    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE
    }


def test_reserve_local_paths_holds_the_lock_while_claiming_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    lock_states: List[bool] = []
    claim_local_path = export_log._claim_local_path

    def recording_claim_local_path(**kwargs) -> None:
        lock_states.append(export_log._lock.locked())
        claim_local_path(**kwargs)

    monkeypatch.setattr(export_log, "_claim_local_path", recording_claim_local_path)

    export_log.reserve_local_paths(
        files_metadata=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
        target_directory=str(tmp_path),
    )

    assert lock_states == [True, True]


def test_legacy_log_rewrite_leaves_no_temporary_file_when_it_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_legacy_export_log(
        target_directory=tmp_path,
        logged_files=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
    )
    log_path = tmp_path / ".export_log.jsonl"
    log_before = log_path.read_text()
    # A leftover of the old fixed temporary name must not be followed or used.
    planted_path = tmp_path / ".export_log.jsonl.tmp"
    planted_path.write_text("planted")

    def failing_replace(*args, **kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(api_operations.os, "replace", failing_replace)

    with pytest.raises(OSError):
        api_operations.DataExportLog.init(export_dir=str(tmp_path))

    assert log_path.read_text() == log_before
    assert planted_path.read_text() == "planted"
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_file()) == [
        ".export_log.jsonl",
        ".export_log.jsonl.tmp",
    ]


LONG_FILE_NAME = "é" * 125 + ".csv"


def test_reserve_local_path_truncates_generated_names_to_the_file_name_limit(
    tmp_path: Path,
) -> None:
    # The bare name takes 254 of the 255 bytes a file name may have, so the
    # shard prefix and the number only fit once the stem is cut.
    first_file, second_file = [
        _file_metadata(
            file_name=LONG_FILE_NAME,
            shard_id=shard_id,
            download_url=f"https://x/{shard_id}",
        )
        for shard_id in ("shard-a", "shard-b")
    ]
    numbered_file = _file_metadata(
        file_name=LONG_FILE_NAME.upper(), shard_id=None, download_url="https://x/3"
    )
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))

    local_paths = export_log.reserve_local_paths(
        files_metadata=[first_file, second_file, numbered_file],
        target_directory=str(tmp_path),
    )

    names = [os.path.basename(local_path) for local_path in local_paths]
    assert names == [
        LONG_FILE_NAME,
        "shard-b_" + "é" * 121 + ".csv",
        "1_" + "É" * 124 + ".CSV",
    ]
    for local_path in local_paths:
        Path(local_path).write_bytes(b"content")


@pytest.mark.parametrize(
    "file_name, shard_id, expected_name",
    [
        ("table.csv", "s" * 300, "s" * 251 + ".csv"),
        ("a." + "x" * 300, "shard-b", "shard-b_a." + "x" * 245),
    ],
    ids=["long-shard-id", "long-extension"],
)
def test_reserve_local_path_truncates_names_without_room_for_the_stem(
    tmp_path: Path, file_name: str, shard_id: str, expected_name: str
) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name=file_name, shard_id="shard-a", download_url="https://x/0"
        ),
        target_directory=str(tmp_path),
    )

    local_path = export_log.reserve_local_path(
        file_metadata=_file_metadata(
            file_name=file_name, shard_id=shard_id, download_url="https://x/1"
        ),
        target_directory=str(tmp_path),
    )

    assert os.path.basename(local_path) == expected_name


def _export_multipart_batch(
    monkeypatch: pytest.MonkeyPatch, target_directory: Path
) -> None:
    monkeypatch.setattr(
        api_operations,
        "list_multipart_batch_parts",
        lambda **kwargs: [
            MultipartBatchPartMetadata(
                partName=PART_NAME,
                partType="data",
                contentType="text/csv",
            )
        ],
    )
    api_operations.export_multipart_batch(
        workspace="my-workspace",
        batch_id=BATCH_ID,
        api_key="my-api-key",
        target_directory=str(target_directory),
    )
    gc.collect()


def test_export_reports_repaired_log_entries_and_generated_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    _write_legacy_export_log(
        target_directory=tmp_path,
        logged_files=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
    )
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )

    _export_multipart_batch(monkeypatch=monkeypatch, target_directory=tmp_path)

    output = " ".join(capsys.readouterr().out.split())
    assert "2 files recorded at a local path shared with another file" in output
    assert "1 file shares its name with another file" in output


def test_export_reports_nothing_when_no_file_names_collide(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    _install_fakes(
        monkeypatch=monkeypatch, pages=[[FIRST_SHARD_FILE]], url2content=URL2CONTENT
    )

    _export_multipart_batch(monkeypatch=monkeypatch, target_directory=tmp_path)

    output = capsys.readouterr().out
    assert "shared with another file" not in output
    assert "another file" not in output


def test_export_rerun_skipping_every_file_reports_no_generated_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    # The first shard's file is logged in another directory, so it reserves a
    # generated name in the part directory on every run, yet nothing is written
    # to that name while the file is skipped as already exported.
    other_directory = tmp_path / "elsewhere"
    other_directory.mkdir()
    logged_path = other_directory / "aggregated_results.csv"
    logged_path.write_bytes(FIRST_SHARD_TABLE)
    log_line = json.dumps(
        {
            "file_metadata": FIRST_SHARD_FILE.model_dump(by_alias=True),
            "local_path": str(logged_path),
        }
    )
    (tmp_path / ".export_log.jsonl").write_text(f"{log_line}\n")
    second_shard_file = _file_metadata(
        file_name="aggregated_results.csv",
        shard_id="shard-b",
        download_url="https://x/second",
    )
    _write_export_log_of_intact_files(
        target_directory=tmp_path, logged_files=[second_shard_file]
    )
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[second_shard_file, FIRST_SHARD_FILE]],
        url2content={},
    )

    _export_multipart_batch(monkeypatch=monkeypatch, target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert "another file" not in capsys.readouterr().out
    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": b"exported"
    }


def test_generated_names_count_only_counts_exported_files(tmp_path: Path) -> None:
    export_log = api_operations.DataExportLog.init(export_dir=str(tmp_path))
    local_paths = export_log.reserve_local_paths(
        files_metadata=[FIRST_SHARD_FILE, SECOND_SHARD_FILE],
        target_directory=str(tmp_path),
    )
    count_after_reservation = export_log.generated_names_count

    export_log.denote_export(file_metadata=FIRST_SHARD_FILE, local_path=local_paths[0])
    count_after_bare_name_export = export_log.generated_names_count
    export_log.denote_export(file_metadata=SECOND_SHARD_FILE, local_path=local_paths[1])
    export_log.denote_export(file_metadata=SECOND_SHARD_FILE, local_path=local_paths[1])

    assert count_after_reservation == 0
    assert count_after_bare_name_export == 0
    assert export_log.generated_names_count == 1


def test_export_part_generated_name_skips_unlogged_file_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A file the export did not write holds the generated name of the second
    # shard's table: it is kept and the table takes the next free name.
    part_directory = tmp_path / PART_NAME
    part_directory.mkdir()
    (part_directory / "shard-b_aggregated_results.csv").write_bytes(b"not exported")
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    expected_files = {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": b"not exported",
        "1_shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == expected_files
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert _part_files(target_directory=tmp_path) == expected_files


def test_export_part_override_rewrites_logged_files_holding_generated_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Files on disk that the log assigns to a file are its own: an override
    # rewrites them in place instead of moving on to further generated names.
    part_directory = tmp_path / PART_NAME
    part_directory.mkdir()
    (part_directory / "shard-b_aggregated_results.csv").write_bytes(b"not exported")
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    _export_part(target_directory=tmp_path)
    files_after_first_export = _part_files(target_directory=tmp_path)
    (part_directory / "aggregated_results.csv").write_bytes(b"stale")
    (part_directory / "1_shard-b_aggregated_results.csv").write_bytes(b"stale")

    _export_part(target_directory=tmp_path, override_existing=True)

    assert _part_files(target_directory=tmp_path) == files_after_first_export


def test_export_part_overwrites_unlogged_file_holding_a_listed_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Only generated names avoid files on disk; a file keeps its listed name
    # even when an unlogged file holds it, as before names were generated.
    part_directory = tmp_path / PART_NAME
    part_directory.mkdir()
    (part_directory / "aggregated_results.csv").write_bytes(b"not exported")
    _install_fakes(
        monkeypatch=monkeypatch, pages=[[FIRST_SHARD_FILE]], url2content=URL2CONTENT
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE
    }


@pytest.mark.parametrize("override_existing", [False, True])
def test_export_keeps_one_file_per_part_when_part_and_shard_names_join_alike(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override_existing: bool
) -> None:
    # Joined with hyphens, both files read `table.csv-model-a-b`.
    first_file = _file_metadata(
        file_name="table.csv",
        shard_id="b",
        download_url="https://x/model-a/b",
        part_name="model-a",
    )
    second_file = _file_metadata(
        file_name="table.csv",
        shard_id="a-b",
        download_url="https://x/model/a-b",
        part_name="model",
    )
    part_name2file = {"model-a": first_file, "model": second_file}
    monkeypatch.setattr(api_operations, "get_batch_count", lambda **kwargs: 1)
    monkeypatch.setattr(
        api_operations,
        "get_one_page_of_batch_content",
        lambda part_name, **kwargs: ListBatchResponse(
            filesMetadata=[part_name2file[part_name]], nextPageToken=None
        ),
    )
    monkeypatch.setattr(
        api_operations.requests,
        "get",
        _FakeDownloads(
            url2content={
                first_file.download_url: b"model-a",
                second_file.download_url: b"model",
            }
        ),
    )
    monkeypatch.setattr(
        api_operations,
        "list_multipart_batch_parts",
        lambda **kwargs: [
            MultipartBatchPartMetadata(
                partName=part_name, partType="data", contentType="text/csv"
            )
            for part_name in part_name2file
        ],
    )

    api_operations.export_multipart_batch(
        workspace="my-workspace",
        batch_id=BATCH_ID,
        api_key="my-api-key",
        target_directory=str(tmp_path),
        override_existing=override_existing,
    )
    gc.collect()

    assert (tmp_path / "model-a" / "table.csv").read_bytes() == b"model-a"
    assert (tmp_path / "model" / "table.csv").read_bytes() == b"model"
    logged_files = [
        json.loads(line)["file_metadata"]
        for line in (tmp_path / ".export_log.jsonl").read_text().splitlines()
    ]
    assert sorted(entry["partName"] for entry in logged_files) == ["model", "model-a"]


def test_file_metadata_key_tells_apart_fields_joining_to_the_same_text() -> None:
    first_key = api_operations._generate_file_metadata_key(
        _file_metadata(
            file_name="table.csv", shard_id="b", download_url="", part_name="model-a"
        )
    )
    second_key = api_operations._generate_file_metadata_key(
        _file_metadata(
            file_name="table.csv", shard_id="a-b", download_url="", part_name="model"
        )
    )

    assert first_key == ("table.csv", "model-a", "b")
    assert second_key == ("table.csv", "model", "a-b")


def _name_the_same_file(directory: Path, first_name: str, second_name: str) -> bool:
    probe_path = directory / first_name
    probe_path.touch()
    name_the_same_file = (directory / second_name).exists()
    probe_path.unlink()

    return name_the_same_file


def _write_export_log_of_files_sharing_content(
    target_directory: Path, logged_files: List[FileMetadata], link_files: bool
) -> str:
    # Every file is logged at its own name while the names lead to one file
    # holding the table written last: where the file system takes the names for
    # one, or, with `link_files`, through hard links standing in for it.
    part_directory = target_directory / PART_NAME
    part_directory.mkdir()
    log_lines = []
    first_path = part_directory / logged_files[0].file_name
    for file_metadata in logged_files:
        local_path = part_directory / file_metadata.file_name
        if link_files and not local_path.exists():
            if first_path.exists():
                os.link(first_path, local_path)
        local_path.write_bytes(SECOND_SHARD_TABLE)
        log_lines.append(
            json.dumps(
                {
                    "file_metadata": file_metadata.model_dump(by_alias=True),
                    "local_path": str(local_path),
                }
            )
        )
    log_content = "\n".join(log_lines) + "\n"
    (target_directory / ".export_log.jsonl").write_text(log_content)

    return log_content


UPPER_CASE_REPORT = _file_metadata(
    file_name="Report.csv",
    shard_id="shard-a",
    download_url="https://storage.example.com/shard-a/Report.csv",
)
LOWER_CASE_REPORT = _file_metadata(
    file_name="report.csv",
    shard_id="shard-b",
    download_url="https://storage.example.com/shard-b/report.csv",
)
REPORT_URL2CONTENT = {
    UPPER_CASE_REPORT.download_url: FIRST_SHARD_TABLE,
    LOWER_CASE_REPORT.download_url: SECOND_SHARD_TABLE,
}


@pytest.mark.parametrize("override_existing", [False, True])
def test_export_part_rerun_restores_legacy_files_whose_case_variant_paths_are_one_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override_existing: bool
) -> None:
    # Hard links stand in for a case-insensitive file system where needed, so
    # the repair is exercised on every file system.
    _write_export_log_of_files_sharing_content(
        target_directory=tmp_path,
        logged_files=[UPPER_CASE_REPORT, LOWER_CASE_REPORT],
        link_files=True,
    )
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[UPPER_CASE_REPORT], [LOWER_CASE_REPORT]],
        url2content=REPORT_URL2CONTENT,
    )

    _export_part(target_directory=tmp_path, override_existing=override_existing)

    assert sorted(downloads.requested_urls) == sorted(REPORT_URL2CONTENT)
    files = _part_files(target_directory=tmp_path)
    assert files["Report.csv"] == FIRST_SHARD_TABLE
    assert files["shard-b_report.csv"] == SECOND_SHARD_TABLE
    downloads.requested_urls.clear()

    _export_part(target_directory=tmp_path)

    assert downloads.requested_urls == []
    assert _part_files(target_directory=tmp_path) == files


def test_export_part_rerun_follows_the_file_system_for_legacy_case_variant_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    is_case_sensitive = _is_case_sensitive(directory=tmp_path)
    log_content = _write_export_log_of_files_sharing_content(
        target_directory=tmp_path,
        logged_files=[UPPER_CASE_REPORT, LOWER_CASE_REPORT],
        link_files=False,
    )
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[UPPER_CASE_REPORT], [LOWER_CASE_REPORT]],
        url2content=REPORT_URL2CONTENT,
    )

    _export_part(target_directory=tmp_path)

    if is_case_sensitive:
        # Two intact files: nothing to repair.
        assert downloads.requested_urls == []
        assert (tmp_path / ".export_log.jsonl").read_text() == log_content
        return None

    assert sorted(downloads.requested_urls) == sorted(REPORT_URL2CONTENT)
    assert _part_files(target_directory=tmp_path) == {
        "Report.csv": FIRST_SHARD_TABLE,
        "shard-b_report.csv": SECOND_SHARD_TABLE,
    }


def test_find_overwritten_files_ignores_one_file_logged_under_unrelated_names(
    tmp_path: Path,
) -> None:
    # Hard-linked files with unrelated names are not a path collision.
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"
    first_path.write_bytes(b"content")
    os.link(first_path, second_path)
    log_content = [
        api_operations.DownloadLogEntry(
            file_metadata=_file_metadata(
                file_name=local_path.name, shard_id="shard-a", download_url=""
            ),
            local_path=str(local_path),
        )
        for local_path in (first_path, second_path)
    ]

    overwritten_keys = api_operations._find_overwritten_metadata_keys(
        log_content=log_content
    )

    assert overwritten_keys == set()


COMPOSED_NAME = unicodedata.normalize("NFC", "café.csv")
DECOMPOSED_NAME = unicodedata.normalize("NFD", "café.csv")
COMPOSED_FILE = _file_metadata(
    file_name=COMPOSED_NAME,
    shard_id="shard-a",
    download_url="https://storage.example.com/shard-a/composed.csv",
)
DECOMPOSED_FILE = _file_metadata(
    file_name=DECOMPOSED_NAME,
    shard_id="shard-b",
    download_url="https://storage.example.com/shard-b/decomposed.csv",
)
CAFE_URL2CONTENT = {
    COMPOSED_FILE.download_url: FIRST_SHARD_TABLE,
    DECOMPOSED_FILE.download_url: SECOND_SHARD_TABLE,
}


@pytest.mark.parametrize(
    "pages",
    [
        [[COMPOSED_FILE], [DECOMPOSED_FILE]],
        [[DECOMPOSED_FILE, COMPOSED_FILE]],
    ],
    ids=["composed-first", "decomposed-first"],
)
def test_export_part_keeps_files_whose_names_differ_only_in_unicode_form(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pages: List[List[FileMetadata]]
) -> None:
    assert COMPOSED_NAME != DECOMPOSED_NAME
    _install_fakes(monkeypatch=monkeypatch, pages=pages, url2content=CAFE_URL2CONTENT)

    _export_part(target_directory=tmp_path)

    files = _assert_both_tables_intact(target_directory=tmp_path)
    second_file = pages[-1][-1]
    generated_name = f"{second_file.shard_id}_{second_file.file_name}"
    generated_path = tmp_path / PART_NAME / generated_name
    assert (
        generated_path.read_bytes() == URL2CONTENT_BY_FILE_NAME[second_file.file_name]
    )
    assert len(files) == 2


URL2CONTENT_BY_FILE_NAME = {
    COMPOSED_NAME: FIRST_SHARD_TABLE,
    DECOMPOSED_NAME: SECOND_SHARD_TABLE,
}


def test_export_part_rerun_follows_the_file_system_for_legacy_unicode_variant_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name_the_same_file = _name_the_same_file(
        tmp_path, first_name=COMPOSED_NAME, second_name=DECOMPOSED_NAME
    )
    log_content = _write_export_log_of_files_sharing_content(
        target_directory=tmp_path,
        logged_files=[COMPOSED_FILE, DECOMPOSED_FILE],
        link_files=False,
    )
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[COMPOSED_FILE], [DECOMPOSED_FILE]],
        url2content=CAFE_URL2CONTENT,
    )

    _export_part(target_directory=tmp_path)

    if not name_the_same_file:
        assert downloads.requested_urls == []
        assert (tmp_path / ".export_log.jsonl").read_text() == log_content
        return None

    assert sorted(downloads.requested_urls) == sorted(CAFE_URL2CONTENT)
    _assert_both_tables_intact(target_directory=tmp_path)


@pytest.mark.parametrize("fold_path_case", [False, True], ids=["native", "case-folded"])
def test_export_part_override_writes_the_requested_copy_of_an_export_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fold_path_case: bool,
) -> None:
    # A copied export keeps a log of absolute paths into the original directory.
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    original_directory = tmp_path / "Results"
    original_directory.mkdir()
    _export_part(target_directory=original_directory)
    exported_files = _assert_both_tables_intact(target_directory=original_directory)
    copied_directory = tmp_path / "results"
    is_copy = _is_case_sensitive(directory=tmp_path)
    if is_copy:
        shutil.copytree(original_directory, copied_directory)
    for directory in (original_directory, copied_directory):
        for path in (directory / PART_NAME).iterdir():
            path.write_bytes(b"stale")
    downloads.requested_urls.clear()

    if fold_path_case:
        # Windows folds path case even when the filesystem distinguishes the names.
        normcase = os.path.normcase
        monkeypatch.setattr(os.path, "normcase", lambda path: normcase(path).lower())

    _export_part(target_directory=copied_directory, override_existing=True)

    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    # Where case does not tell directories apart, `results` is the original
    # directory under another spelling and its files are rewritten in place.
    assert _part_files(target_directory=copied_directory) == exported_files
    if is_copy:
        assert _part_files(target_directory=original_directory) == {
            name: b"stale" for name in exported_files
        }


def test_export_part_override_reuses_logged_paths_through_a_linked_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The requested directory is the logged one under another spelling, so the
    # logged paths are the files to rewrite. Allocating new paths instead would
    # skip the files on disk and leave the second table under a third name.
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    original_directory = tmp_path / "Results"
    part_directory = original_directory / PART_NAME
    part_directory.mkdir(parents=True)
    (part_directory / "shard-b_aggregated_results.csv").write_bytes(b"not exported")
    _export_part(target_directory=original_directory)
    exported_files = _part_files(target_directory=original_directory)
    linked_directory = tmp_path / "linked"
    linked_directory.symlink_to(original_directory, target_is_directory=True)
    (part_directory / "aggregated_results.csv").write_bytes(b"stale")
    (part_directory / "1_shard-b_aggregated_results.csv").write_bytes(b"stale")
    downloads.requested_urls.clear()

    _export_part(target_directory=linked_directory, override_existing=True)

    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    assert exported_files == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": b"not exported",
        "1_shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }
    assert _part_files(target_directory=original_directory) == exported_files
    # The log keeps one spelling of every path instead of gaining a second one.
    logged_paths = {
        json.loads(line)["local_path"]
        for line in (original_directory / ".export_log.jsonl").read_text().splitlines()
    }
    assert logged_paths == {
        str(part_directory / "aggregated_results.csv"),
        str(part_directory / "1_shard-b_aggregated_results.csv"),
    }


def test_export_part_override_keeps_logged_names_in_a_renamed_export_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The log still records the old directory, which is gone. Files keep the
    # names they were logged with, generated ones included, in the new one.
    downloads = _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    original_directory = tmp_path / "original"
    original_directory.mkdir()
    _export_part(target_directory=original_directory)
    exported_files = _assert_both_tables_intact(target_directory=original_directory)
    renamed_directory = tmp_path / "renamed"
    original_directory.rename(renamed_directory)
    for path in (renamed_directory / PART_NAME).iterdir():
        path.write_bytes(b"stale")
    downloads.requested_urls.clear()

    _export_part(target_directory=renamed_directory, override_existing=True)

    assert sorted(downloads.requested_urls) == sorted(URL2CONTENT)
    assert _part_files(target_directory=renamed_directory) == exported_files
    assert not original_directory.exists()


class _BrokenResponse(_FakeResponse):
    """Delivers the first half of the content, then loses the connection."""

    def iter_content(self, chunk_size: int = 1):
        yield self._content[: len(self._content) // 2]
        raise ConnectionError("connection lost")


class _FlakyDownloads(_FakeDownloads):
    """Breaks the first ``failures`` downloads of the URLs in ``broken_urls``."""

    def __init__(
        self, url2content: Dict[str, bytes], broken_urls: List[str], failures: int
    ):
        super().__init__(url2content=url2content)
        self._broken_urls = broken_urls
        self._remaining_failures = failures

    def __call__(self, url: str, **kwargs) -> _FakeResponse:
        response = super().__call__(url, **kwargs)
        with self._lock:
            if url not in self._broken_urls or self._remaining_failures < 1:
                return response
            self._remaining_failures -= 1

        return _BrokenResponse(self._url2content[url])


@pytest.fixture
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backoff._sync.time.sleep", lambda seconds: None)


FILE_URL = "https://storage.example.com/table.csv"


def test_pull_file_to_directory_leaves_no_file_when_every_attempt_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_retry_delay: None
) -> None:
    downloads = _FlakyDownloads(
        url2content={FILE_URL: FIRST_SHARD_TABLE}, broken_urls=[FILE_URL], failures=3
    )
    monkeypatch.setattr(api_operations.requests, "get", downloads)

    with pytest.raises(ConnectionError):
        api_operations.pull_file_to_directory(
            url=FILE_URL, target_directory=str(tmp_path), file_name="table.csv"
        )

    assert downloads.requested_urls == [FILE_URL] * 3
    assert list(tmp_path.iterdir()) == []


def test_pull_file_to_directory_keeps_the_existing_file_when_the_download_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_retry_delay: None
) -> None:
    target_path = tmp_path / "table.csv"
    target_path.write_bytes(b"previous export")
    downloads = _FlakyDownloads(
        url2content={FILE_URL: FIRST_SHARD_TABLE}, broken_urls=[FILE_URL], failures=3
    )
    monkeypatch.setattr(api_operations.requests, "get", downloads)

    with pytest.raises(ConnectionError):
        api_operations.pull_file_to_directory(
            url=FILE_URL, target_directory=str(tmp_path), file_name="table.csv"
        )

    assert target_path.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [target_path]


def test_pull_file_to_directory_writes_the_whole_file_after_a_failed_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_retry_delay: None
) -> None:
    downloads = _FlakyDownloads(
        url2content={FILE_URL: FIRST_SHARD_TABLE}, broken_urls=[FILE_URL], failures=1
    )
    monkeypatch.setattr(api_operations.requests, "get", downloads)

    result_path = api_operations.pull_file_to_directory(
        url=FILE_URL, target_directory=str(tmp_path), file_name="table.csv"
    )

    target_path = tmp_path / "table.csv"
    assert result_path == str(target_path)
    assert target_path.read_bytes() == FIRST_SHARD_TABLE
    assert list(tmp_path.iterdir()) == [target_path]


def test_pull_file_to_directory_gives_new_and_replaced_files_the_usual_permissions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A new file gets the permissions of any file created here, not the
    # private ones of a temporary file; a replaced file keeps its own.
    reference_path = tmp_path / "reference"
    reference_path.touch()
    existing_path = tmp_path / "existing.csv"
    existing_path.touch()
    existing_path.chmod(0o600)
    monkeypatch.setattr(
        api_operations.requests,
        "get",
        _FakeDownloads(url2content={FILE_URL: FIRST_SHARD_TABLE}),
    )

    for file_name in ("new.csv", "existing.csv"):
        api_operations.pull_file_to_directory(
            url=FILE_URL, target_directory=str(tmp_path), file_name=file_name
        )

    new_file_mode = (tmp_path / "new.csv").stat().st_mode
    assert new_file_mode == reference_path.stat().st_mode
    assert existing_path.stat().st_mode & 0o777 == 0o600
    assert existing_path.read_bytes() == FIRST_SHARD_TABLE


def test_export_part_rerun_reuses_the_generated_name_of_an_interrupted_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_retry_delay: None
) -> None:
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )
    monkeypatch.setattr(
        api_operations.requests,
        "get",
        _FlakyDownloads(
            url2content=URL2CONTENT,
            broken_urls=[SECOND_SHARD_FILE.download_url],
            failures=3,
        ),
    )
    with pytest.raises(ConnectionError):
        _export_part(target_directory=tmp_path)
    gc.collect()
    files_after_interruption = _part_files(target_directory=tmp_path)
    _install_fakes(
        monkeypatch=monkeypatch,
        pages=[[FIRST_SHARD_FILE], [SECOND_SHARD_FILE]],
        url2content=URL2CONTENT,
    )

    _export_part(target_directory=tmp_path)

    assert files_after_interruption == {"aggregated_results.csv": FIRST_SHARD_TABLE}
    assert _part_files(target_directory=tmp_path) == {
        "aggregated_results.csv": FIRST_SHARD_TABLE,
        "shard-b_aggregated_results.csv": SECOND_SHARD_TABLE,
    }


def _tar_archive(member_name2content: Dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar_file:
        for member_name, content in member_name2content.items():
            member = tarfile.TarInfo(name=member_name)
            member.size = len(content)
            tar_file.addfile(member, io.BytesIO(content))
    archive = buffer.getvalue()

    return archive


def test_export_part_unpacks_archive_after_a_failed_download_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_retry_delay: None
) -> None:
    archive_file = _file_metadata(
        file_name="images.tar.gz",
        shard_id="shard-a",
        download_url="https://storage.example.com/shard-a/images.tar.gz",
    )
    url2content = {
        archive_file.download_url: _tar_archive(
            member_name2content={"1.jpg": b"first", "2.jpg": b"second"}
        )
    }
    _install_fakes(
        monkeypatch=monkeypatch, pages=[[archive_file]], url2content=url2content
    )
    monkeypatch.setattr(
        api_operations.requests,
        "get",
        _FlakyDownloads(
            url2content=url2content,
            broken_urls=[archive_file.download_url],
            failures=1,
        ),
    )

    _export_part(target_directory=tmp_path)

    assert _part_files(target_directory=tmp_path) == {
        "1.jpg": b"first",
        "2.jpg": b"second",
    }
