import hashlib
from unittest import mock

import pytest

from inference_models.utils import download

CONTENT = b"weights bytes"
CONTENT_MD5 = hashlib.md5(CONTENT).hexdigest()


def _fake_download(**kwargs) -> None:
    with open(kwargs["target_file_path"], "wb") as target:
        target.write(CONTENT)


@pytest.mark.parametrize(
    "md5_hash,verify,expected_calls",
    [
        (CONTENT_MD5, True, 1),
        (CONTENT_MD5, False, 0),
        (None, True, 0),
    ],
)
def test_on_file_verified_is_called_only_for_a_checked_download(
    tmp_path, md5_hash, verify, expected_calls
) -> None:
    # given
    verified = []

    # when
    with mock.patch.object(
        download, "safe_execute_download", side_effect=_fake_download
    ):
        mapping = download.download_files_to_directory(
            target_dir=str(tmp_path),
            files_specs=[("weights.pt", "https://store.example.test/w", md5_hash)],
            verbose=False,
            verify_hash_while_download=verify,
            download_files_without_hash=True,
            on_file_verified=verified.append,
        )

    # then
    assert verified == [mapping["weights.pt"]] * expected_calls


def test_on_file_verified_is_not_called_for_a_file_already_on_disk(tmp_path) -> None:
    # given
    (tmp_path / "weights.pt").write_bytes(CONTENT)
    verified = []

    # when
    with mock.patch.object(download, "safe_execute_download") as download_mock:
        download.download_files_to_directory(
            target_dir=str(tmp_path),
            files_specs=[("weights.pt", "https://store.example.test/w", CONTENT_MD5)],
            verbose=False,
            on_file_verified=verified.append,
        )

    # then
    download_mock.assert_not_called()
    assert verified == []
