"""Build-time check that an image ships meteorjson and no copy of orjson.

orjson has unpatched memory-safety and key-cache vulnerabilities:
https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/
The Inference packages import meteorjson, the patched fork, by name. This check
fails the build when a base image or a transitive dependency brings orjson back.

Run it with the interpreter and environment the image uses at runtime. It fails when:
- a distribution named ``orjson`` is installed,
- ``import orjson`` would resolve to anything, including the ``meteorjson[orjson]``
  import shim, which would hide an unmigrated import,
- meteorjson is missing or cannot serialise and parse,
- the installed meteorjson is not the pinned version, or its files differ from the
  reviewed PyPI wheels (see ``PINNED_VERSION`` and the hash tables below).

Standalone on purpose: it uses the standard library only, so it runs in every image.
"""

import csv
import hashlib
import importlib.util
import io
import marshal
import posixpath
import re
import sys
from importlib import metadata
from pathlib import Path

FORBIDDEN = "orjson"
FORBIDDEN_SHIM = "meteorjson-orjson"
REQUIRED = "meteorjson"

# meteorjson is a young fork. The check fails the build when the meteorjson files an
# image ships differ from the files reviewed here. It runs after installation, so it
# does not stop code that a hostile wheel runs in earlier build steps, for example
# from a ``.pth`` file that later removes itself.
#
# The values are the sha256 of each file under ``meteorjson/`` inside the
# manylinux wheels of PINNED_VERSION for CPython 3.11-3.14 on x86_64 and aarch64.
# The wheels themselves were checked against the sha256 that
# ``stream_vision/uv.lock`` records for them. To bump the version: update the pin in
# ``requirements/requirements.http.txt``, ``inference_server/pyproject.toml`` and
# ``stream_vision/pyproject.toml``, re-lock stream_vision, download the wheels the
# lock lists, verify their sha256, and replace the tables with
# ``unzip -p <wheel> meteorjson/<file> | sha256sum``.
PINNED_VERSION = "3.13.0"
COMMON_FILE_HASHES = {
    "__init__.py": "6fe4cff090602a51e6e651a6e5d444cfa98d7c4cc89895b4987e231d75affc68",
    "__init__.pyi": "0294c082983be62d5f2a3ca2e50c00901d9e3f4c3bdc824535aa8a4b1ef40121",
    "py.typed": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}
# Exactly one of these must be present: the one built for the image's interpreter.
NATIVE_MODULE_HASHES = {
    "meteorjson.cpython-311-aarch64-linux-gnu.so": "be792ecb7fde88a3b1a3dc005e92756c0c97176004a25644580ec0675364044d",
    "meteorjson.cpython-311-x86_64-linux-gnu.so": "c8b045518e2b9f7f0761b88c43eb9cd6581213dc0824fb07cd7b8a86a4aca383",
    "meteorjson.cpython-312-aarch64-linux-gnu.so": "82d88b8d13f1eb9a90c31af35edc5c65ffe37d9dcb493efe0a2f220d6fd980d4",
    "meteorjson.cpython-312-x86_64-linux-gnu.so": "9314a4cdf9dc8f149b107dc5004e5554d04d7645cb584d9640a2a295f0e56a1c",
    "meteorjson.cpython-313-aarch64-linux-gnu.so": "5cfbb616a30d63553a0f751ef45e3209fffdf2c7593e042163d79a8a7f81c767",
    "meteorjson.cpython-313-x86_64-linux-gnu.so": "77415c2b381738f2c3924562a738afc05c5f349967bda0e824fab20b5d810e17",
    "meteorjson.cpython-314-aarch64-linux-gnu.so": "9a3e29cd996b8deb0435441958c30d3ed8938adb467bf99a40e4e0a1857627bd",
    "meteorjson.cpython-314-x86_64-linux-gnu.so": "e618ab3aa974f37eab2a51575c3d1d54c3ce5f8bac5d3bc45f5e9e10335a4c3d",
}
PYC_HEADER_SIZE = 16


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    return _canonical(re.split(r"[\s\[<>=!~;(@]", requirement.strip(), maxsplit=1)[0])


def _installed(name: str) -> list:
    return [
        distribution
        for distribution in metadata.distributions()
        if _canonical(distribution.metadata["Name"] or "") == name
    ]


def _dependents(name: str) -> list:
    dependents = set()
    for distribution in metadata.distributions():
        for requirement in distribution.requires or []:
            if _requirement_name(requirement) == name:
                dependents.add(f"{distribution.metadata['Name']} ({requirement})")
    return sorted(dependents)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytecode_errors(pyc: Path, package_dir: Path) -> list:
    """Check a cached ``.pyc`` against the verified source it claims to come from.

    Python runs a matching ``.pyc`` instead of the source, so a wheel could ship
    clean sources and hostile bytecode.
    """
    data = pyc.read_bytes()
    if data[:4] != importlib.util.MAGIC_NUMBER:
        return []  # written by another interpreter; this one ignores it
    name_parts = pyc.name.split(".")
    source = package_dir / f"{name_parts[0]}.py"
    if pyc.parent.parent != package_dir or source.name not in COMMON_FILE_HASHES:
        return [f"bytecode file {pyc} has no reviewed source"]
    optimize = int(name_parts[-2][4:]) if name_parts[-2].startswith("opt-") else 0
    try:
        cached = marshal.loads(data[PYC_HEADER_SIZE:])
        expected = compile(
            source.read_bytes(),
            str(source),
            "exec",
            dont_inherit=True,
            optimize=optimize,
        )
    except Exception as error:
        return [f"bytecode file {pyc} cannot be checked: {error!r}"]
    if cached != expected:
        return [f"bytecode file {pyc} does not match {source}"]
    return []


def _meteorjson_integrity_errors() -> list:
    """Compare every installed meteorjson with the reviewed wheel contents."""
    distributions = _installed(REQUIRED)
    if not distributions:
        return [f"{REQUIRED} is not installed"]
    errors = []
    for distribution in distributions:
        errors.extend(_distribution_integrity_errors(distribution))
    return errors


def _distribution_integrity_errors(distribution) -> list:
    errors = []
    if distribution.version != PINNED_VERSION:
        errors.append(
            f"{REQUIRED}=={distribution.version} is installed "
            f"at {distribution.locate_file('')}, the pinned version is {PINNED_VERSION}"
        )

    # Read RECORD directly. ``distribution.files`` on Python 3.12+ drops rows whose
    # path does not exist and splits rows on every Unicode line separator, so a
    # hostile file name can hide its own row.
    record = distribution.read_text("RECORD")
    if not record:
        return errors + [f"{REQUIRED} has no RECORD at {distribution.locate_file('')}"]
    dist_info = f"{REQUIRED}-{distribution.version}.dist-info"
    for recorded, *_ in filter(None, csv.reader(io.StringIO(record, newline=""))):
        # Resolve ".." first: "meteorjson/../x.pth" installs at the site root. No
        # backslash translation: on Linux "meteorjson\x.pth" is one file name.
        top = posixpath.normpath(recorded).split("/", 1)[0]
        if top not in (REQUIRED, dist_info):
            errors.append(
                f"{REQUIRED} installs a file outside its package: {recorded!r}"
            )

    package_dir = Path(str(distribution.locate_file(REQUIRED)))
    if not package_dir.is_dir():
        return errors + [f"{REQUIRED} package directory is missing: {package_dir}"]
    found = {}
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.parent.name == "__pycache__" and path.suffix == ".pyc":
            errors.extend(_bytecode_errors(path, package_dir))
        else:
            found[path.relative_to(package_dir).as_posix()] = _sha256(path)

    native = [name for name in found if name in NATIVE_MODULE_HASHES]
    if len(native) != 1:
        errors.append(
            f"expected exactly one reviewed native module in {package_dir}, "
            f"found {native}"
        )
    expected = {**COMMON_FILE_HASHES, **{n: NATIVE_MODULE_HASHES[n] for n in native}}
    for name in sorted(expected.keys() - found.keys()):
        errors.append(f"{REQUIRED} file is missing: {name}")
    for name, digest in sorted(found.items()):
        if name not in expected:
            errors.append(f"{REQUIRED} file is not in the reviewed wheels: {name}")
        elif digest != expected[name]:
            errors.append(
                f"{REQUIRED} file {name} has sha256 {digest}, expected {expected[name]}"
            )
    return errors


def main() -> int:
    errors = []
    for name in (FORBIDDEN, FORBIDDEN_SHIM):
        for distribution in _installed(name):
            errors.append(
                f"distribution {name}=={distribution.version} is installed "
                f"at {distribution.locate_file('')}"
            )
    spec = importlib.util.find_spec(FORBIDDEN)
    if spec is not None:
        errors.append(f"`import {FORBIDDEN}` resolves to {spec.origin}")
    if errors:
        dependents = _dependents(FORBIDDEN)
        errors.append(
            "installed distributions that declare orjson: "
            + (
                ", ".join(dependents)
                if dependents
                else "none (installed directly, by a base image, or by the shim)"
            )
        )

    # Hash the files before importing them: a tampered module must not run first.
    integrity_errors = _meteorjson_integrity_errors()
    errors.extend(integrity_errors)
    if not integrity_errors:
        try:
            import meteorjson

            payload = {"key": [1, 2.5, None, "value"]}
            if meteorjson.loads(meteorjson.dumps(payload)) != payload:
                errors.append("meteorjson round trip changed the payload")
        except Exception as error:  # the build must report any load failure
            errors.append(f"{REQUIRED} is not usable: {error!r}")

    if errors:
        print("orjson check FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(
        f"orjson check passed: no orjson, meteorjson=={metadata.version(REQUIRED)} "
        "matches the reviewed wheel hashes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
