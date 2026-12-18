import hashlib
import os
from unittest import mock

import pytest

from inference_models.errors import CorruptedModelPackageError
from inference_models.models.auto_loaders import core, model_cache_paths

CONTENT = b"weights bytes"
CONTENT_MD5 = hashlib.md5(CONTENT).hexdigest()


def _package_with_shared_blob(tmp_path, content: bytes = CONTENT):
    blob_dir = model_cache_paths.generate_shared_blobs_path()
    os.makedirs(blob_dir)
    blob_path = os.path.join(blob_dir, CONTENT_MD5)
    with open(blob_path, "wb") as blob_file:
        blob_file.write(content)
    package_dir = str(tmp_path / "package")
    os.makedirs(package_dir)
    os.symlink(blob_path, os.path.join(package_dir, "weights.pt"))
    declarations = [
        {
            "file_handle": "weights.pt",
            "md5_hash": CONTENT_MD5,
            "unhashed": False,
            "source_hash": None,
            "storage": "shared_blob",
        }
    ]
    return package_dir, blob_path, declarations


def test_identity_record_is_equal_with_and_without_the_verified_skip(tmp_path) -> None:
    with mock.patch.object(model_cache_paths, "INFERENCE_HOME", str(tmp_path)):
        # given
        package_dir, blob_path, declarations = _package_with_shared_blob(tmp_path)

        # when
        with mock.patch.object(core, "_md5_file", wraps=core._md5_file) as md5_mock:
            full_read = core._materialize_package_artifact_identities(
                package_dir=package_dir, declarations=declarations
            )
            reads_without_skip = md5_mock.call_count
            skipped_read = core._materialize_package_artifact_identities(
                package_dir=package_dir,
                declarations=declarations,
                verified_blob_paths={blob_path},
            )
            reads_with_skip = md5_mock.call_count - reads_without_skip

    # then
    assert skipped_read == full_read
    assert reads_without_skip == 1
    assert reads_with_skip == 0


def test_a_blob_found_on_disk_is_still_read_and_rejected_when_it_differs(
    tmp_path,
) -> None:
    with mock.patch.object(model_cache_paths, "INFERENCE_HOME", str(tmp_path)):
        # given
        package_dir, _, declarations = _package_with_shared_blob(
            tmp_path, content=b"other bytes"
        )

        # when / then
        with pytest.raises(CorruptedModelPackageError):
            core._materialize_package_artifact_identities(
                package_dir=package_dir,
                declarations=declarations,
                verified_blob_paths={str(tmp_path / "some-other-blob")},
            )


def test_the_verified_skip_keeps_the_link_checks(tmp_path) -> None:
    with mock.patch.object(model_cache_paths, "INFERENCE_HOME", str(tmp_path)):
        # given
        package_dir, blob_path, declarations = _package_with_shared_blob(tmp_path)
        os.unlink(os.path.join(package_dir, "weights.pt"))
        with open(os.path.join(package_dir, "weights.pt"), "wb") as copy:
            copy.write(CONTENT)

        # when / then
        with pytest.raises(CorruptedModelPackageError):
            core._materialize_package_artifact_identities(
                package_dir=package_dir,
                declarations=declarations,
                verified_blob_paths={blob_path},
            )
