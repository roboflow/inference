"""Tests for the meteorjson pin and file-hash check in the image build verifier."""

import csv
import hashlib
import importlib.util
import marshal
import py_compile
from importlib import metadata
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "docker/scripts/verify_no_orjson.py"
SPEC = importlib.util.spec_from_file_location("orjson_build_verifier", SCRIPT)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)

NATIVE_NAME = "meteorjson.cpython-312-x86_64-linux-gnu.so"
SOURCE = b"from .meteorjson import *\n"


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def installation(tmp_path, monkeypatch):
    """Install a fake meteorjson and make it the only one the verifier sees."""
    package_dir = tmp_path / "meteorjson"
    package_dir.mkdir()
    files = {"__init__.py": SOURCE, "__init__.pyi": b"", "py.typed": b""}
    native = b"reviewed native module"
    for name, content in {**files, NATIVE_NAME: native}.items():
        (package_dir / name).write_bytes(content)
    dist_info = tmp_path / f"meteorjson-{verifier.PINNED_VERSION}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.4\nName: meteorjson\nVersion: {verifier.PINNED_VERSION}\n"
    )
    (dist_info / "RECORD").write_text(
        "".join(f"meteorjson/{name},,\n" for name in (*files, NATIVE_NAME))
        + f"{dist_info.name}/METADATA,,\n"
    )
    monkeypatch.setattr(
        verifier,
        "COMMON_FILE_HASHES",
        {name: _sha256(content) for name, content in files.items()},
    )
    monkeypatch.setattr(
        verifier,
        "NATIVE_MODULE_HASHES",
        {NATIVE_NAME: _sha256(native), "meteorjson.other.so": _sha256(b"other")},
    )
    monkeypatch.setattr(
        verifier,
        "_installed",
        lambda name: (
            [metadata.PathDistribution(dist_info)] if name == verifier.REQUIRED else []
        ),
    )
    return package_dir, dist_info


def test_reviewed_installation_passes(installation):
    assert verifier._meteorjson_integrity_errors() == []


def test_missing_distribution_fails(monkeypatch):
    monkeypatch.setattr(verifier, "_installed", lambda name: [])

    assert verifier._meteorjson_integrity_errors() == ["meteorjson is not installed"]


def test_other_version_fails(installation):
    _, dist_info = installation
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: meteorjson\nVersion: 3.13.1\n"
    )

    errors = verifier._meteorjson_integrity_errors()

    assert any("meteorjson==3.13.1 is installed" in error for error in errors)


@pytest.mark.parametrize("name", ["__init__.py", NATIVE_NAME])
def test_modified_file_fails(installation, name):
    package_dir, _ = installation
    (package_dir / name).write_bytes(b"tampered")

    errors = verifier._meteorjson_integrity_errors()

    assert any(f"file {name} has sha256" in error for error in errors)


def test_unreviewed_file_fails(installation):
    package_dir, _ = installation
    (package_dir / "extra.py").write_bytes(b"")

    assert verifier._meteorjson_integrity_errors() == [
        "meteorjson file is not in the reviewed wheels: extra.py"
    ]


def test_missing_native_module_fails(installation):
    package_dir, _ = installation
    (package_dir / NATIVE_NAME).unlink()

    errors = verifier._meteorjson_integrity_errors()

    assert any("expected exactly one reviewed native module" in e for e in errors)


def test_second_native_module_fails(installation):
    package_dir, _ = installation
    (package_dir / "meteorjson.other.so").write_bytes(b"other")

    errors = verifier._meteorjson_integrity_errors()

    assert any("expected exactly one reviewed native module" in e for e in errors)


@pytest.mark.parametrize(
    "recorded",
    [
        "hook.pth",
        "bin/tool",
        "meteorjson/../hook.pth",
        "meteorjson\\hook.pth",
        # Rows that ``distribution.files`` hides on Python 3.12+: a path through a
        # directory that does not exist, and names with a line separator.
        "meteorjson/./x/../../hook.pth",
        "hook\n.pth",
        "hook\x0c.pth",
        "hook\u2028.pth",
    ],
)
def test_file_recorded_outside_the_package_fails(installation, recorded):
    _, dist_info = installation
    with (dist_info / "RECORD").open("a", encoding="utf-8", newline="") as record:
        csv.writer(record, lineterminator="\n").writerow([recorded, "", ""])

    errors = verifier._meteorjson_integrity_errors()

    assert errors == [f"meteorjson installs a file outside its package: {recorded!r}"]


def test_missing_record_fails(installation):
    _, dist_info = installation
    (dist_info / "RECORD").unlink()

    errors = verifier._meteorjson_integrity_errors()

    assert len(errors) == 1 and "has no RECORD" in errors[0]


def test_bytecode_compiled_from_the_reviewed_source_passes(installation):
    package_dir, _ = installation
    py_compile.compile(str(package_dir / "__init__.py"), doraise=True)

    assert list((package_dir / "__pycache__").glob("*.pyc"))
    assert verifier._meteorjson_integrity_errors() == []


def test_bytecode_that_differs_from_the_source_fails(installation):
    package_dir, _ = installation
    pyc = Path(py_compile.compile(str(package_dir / "__init__.py"), doraise=True))
    header = pyc.read_bytes()[: verifier.PYC_HEADER_SIZE]
    pyc.write_bytes(header + marshal.dumps(compile("import os\n", "x", "exec")))

    errors = verifier._meteorjson_integrity_errors()

    assert len(errors) == 1 and "does not match" in errors[0]


def test_bytecode_without_reviewed_source_fails(installation):
    package_dir, _ = installation
    (package_dir / "__pycache__").mkdir()
    pyc = package_dir / "__pycache__" / "hidden.cpython-312.pyc"
    pyc.write_bytes(importlib.util.MAGIC_NUMBER + b"\0" * 12)

    errors = verifier._meteorjson_integrity_errors()

    assert len(errors) == 1 and "has no reviewed source" in errors[0]
