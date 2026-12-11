import hashlib
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest import mock

import pytest

from inference_models.errors import FileHashSumMissmatch
from inference_models.models.auto_loaders import core
from inference_models.utils import download


def test_download_files_to_directory_forwards_artifact_cache(tmp_path: Path) -> None:
    artifact_cache = mock.MagicMock()
    files_specs = [
        (
            "model.bin",
            "https://example.test/model.bin",
            "c770e3485f6f6cd5bf2f78504bd56c50",
        )
    ]

    with mock.patch.object(download, "OFFLINE_MODE", False), mock.patch.object(
        download, "safe_download_file"
    ) as safe_download_file:
        download.download_files_to_directory(
            target_dir=str(tmp_path),
            files_specs=files_specs,
            content_addressed_artifact_cache=artifact_cache,
        )

    assert (
        safe_download_file.call_args.kwargs["content_addressed_artifact_cache"]
        is artifact_cache
    )


def test_download_files_to_directory_returns_cached_file_in_offline_mode(
    tmp_path: Path,
) -> None:
    """Cached downloads remain idempotent when network access is disabled."""
    # given
    target_file = tmp_path / "model.bin"
    target_file.write_bytes(b"cached model")
    files_specs = [("model.bin", "https://example.test/model.bin", None)]

    # when
    with mock.patch.object(download, "OFFLINE_MODE", True), mock.patch.object(
        download, "safe_download_file"
    ) as safe_download_file_mock:
        result = download.download_files_to_directory(
            target_dir=str(tmp_path), files_specs=files_specs
        )

    # then
    assert result == {"model.bin": str(target_file)}
    safe_download_file_mock.assert_not_called()


def test_download_files_to_directory_rejects_missing_file_in_offline_mode(
    tmp_path: Path,
) -> None:
    """An uncached file still fails before any download attempt in offline mode."""
    # given
    files_specs = [("model.bin", "https://example.test/model.bin", None)]

    # when
    with mock.patch.object(download, "OFFLINE_MODE", True), mock.patch.object(
        download, "safe_download_file"
    ) as safe_download_file_mock, pytest.raises(RuntimeError, match="OFFLINE_MODE"):
        download.download_files_to_directory(
            target_dir=str(tmp_path), files_specs=files_specs
        )

    # then
    safe_download_file_mock.assert_not_called()


@pytest.mark.parametrize(
    "network_helper,args",
    [
        (
            download.check_range_download_option,
            ("https://example.test/model.bin", 5, set()),
        ),
        (
            download.get_content_length,
            ("https://example.test/model.bin",),
        ),
        (
            download.download_chunk,
            ("https://example.test/model.bin", 0, 0, "/tmp/model.bin", set()),
        ),
        (
            download.stream_download,
            (
                "https://example.test/model.bin",
                "/tmp/model.bin",
                5,
                set(),
                None,
                True,
            ),
        ),
    ],
)
def test_low_level_download_helpers_reject_offline_network_access(
    network_helper,
    args,
) -> None:
    with mock.patch.object(download, "OFFLINE_MODE", True), mock.patch.object(
        download.requests,
        "get",
    ) as get_mock, mock.patch.object(
        download.requests,
        "head",
    ) as head_mock, pytest.raises(
        RuntimeError,
        match="OFFLINE_MODE",
    ):
        network_helper(*args)

    get_mock.assert_not_called()
    head_mock.assert_not_called()


@pytest.fixture
def range_server():
    """Serves ``payload`` with range requests, the earliest range last."""
    payload = bytes(range(256)) * 40

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            value = self.headers["Range"].removeprefix("bytes=")
            start, end = map(int, value.split("-"))
            if start == 0:
                time.sleep(0.2)
            self.send_response(206)
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(payload[start : end + 1])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    with mock.patch.object(download, "OFFLINE_MODE", False), mock.patch.object(
        download, "MIN_SIZE_FOR_THREADED_DOWNLOAD", 1
    ), mock.patch.object(download, "THREAD_CHUNK_SIZE", 1000):
        yield f"http://127.0.0.1:{server.server_port}/model.bin", payload
    server.shutdown()
    server.server_close()


def test_threaded_download_verifies_chunks_that_arrive_out_of_order(
    range_server, tmp_path: Path
) -> None:
    # given
    url, payload = range_server
    md5_hash = hashlib.md5(payload).hexdigest()

    # when
    result = download.download_files_to_directory(
        target_dir=str(tmp_path), files_specs=[("model.bin", url, md5_hash)]
    )

    # then
    assert Path(result["model.bin"]).read_bytes() == payload
    assert download.get_verified_md5(result["model.bin"]) == md5_hash


def test_threaded_download_rejects_wrong_content(range_server, tmp_path: Path) -> None:
    # given
    url, _ = range_server

    # when
    with pytest.raises(FileHashSumMissmatch):
        download.download_files_to_directory(
            target_dir=str(tmp_path), files_specs=[("model.bin", url, "0" * 32)]
        )

    # then
    assert not (tmp_path / "model.bin").exists()


def test_changed_file_is_no_longer_verified(range_server, tmp_path: Path) -> None:
    # given
    url, payload = range_server
    path = download.download_files_to_directory(
        target_dir=str(tmp_path),
        files_specs=[("model.bin", url, hashlib.md5(payload).hexdigest())],
    )["model.bin"]

    # when
    Path(path).write_bytes(payload[::-1])

    # then
    assert download.get_verified_md5(path) is None


def test_loading_a_package_does_not_hash_a_verified_download_again(
    range_server, tmp_path: Path
) -> None:
    # given
    url, payload = range_server
    md5_hash = hashlib.md5(payload).hexdigest()
    path = download.download_files_to_directory(
        target_dir=str(tmp_path), files_specs=[("model.bin", url, md5_hash)]
    )["model.bin"]

    # when
    with mock.patch.object(core, "_hash_regular_file") as hash_file:
        result = core._md5_file(path)

    # then
    assert result == md5_hash
    hash_file.assert_not_called()
