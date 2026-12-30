#!/usr/bin/env python3
"""Apply registered source patches and prove the result is the reviewed one.

Every patch under a subdirectory of ``docker/patches/`` is listed in
``manifest.toml`` with the upstream commit it targets, the SHA-256 of the patch
file, and the SHA-256 of each file it touches before and after it is applied.
A build applies a patch only through this script, so a build fails when the
upstream checkout, the patch, or the patched result differs from what was
reviewed. See ``README.md`` in this directory.

Commands:
  apply            apply patches to a source checkout (used inside image builds)
  check            validate the registry without network access (used in CI)
  verify-upstream  fetch each pinned source and apply its patches (used in CI)
  hash             print SHA-256 digests, for writing a new manifest entry

Only the standard library is used: the script runs in build stages that have
nothing but a Python 3.11+ interpreter and git.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SCHEMA_VERSION = 1
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{2,99}$")
UPSTREAM_KINDS = ("backport", "local")


class PatchError(Exception):
    """Raised when a patch, its source, or its result does not match the registry."""


@dataclass(frozen=True)
class PatchedFile:
    path: str
    before_sha256: str
    after_sha256: str


@dataclass(frozen=True)
class PatchEntry:
    id: str
    patch: str
    patch_sha256: str
    repository: str
    ref: str
    commit: str
    upstream_kind: str
    used_by: List[str]
    files: List[PatchedFile]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(table: dict, key: str, where: str) -> object:
    if key not in table:
        raise PatchError(f"{where}: missing required key '{key}'")
    return table[key]


def _require_str(table: dict, key: str, where: str) -> str:
    value = _require(table, key, where)
    if not isinstance(value, str) or not value:
        raise PatchError(f"{where}: '{key}' must be a non-empty string")
    return value


def _require_sha256(table: dict, key: str, where: str) -> str:
    value = _require_str(table, key, where)
    if not SHA256_PATTERN.match(value):
        raise PatchError(f"{where}: '{key}' must be a lowercase SHA-256 hex digest")
    return value


def _safe_relative(path: str, where: str) -> str:
    if path.startswith("/") or "\\" in path or any(part in ("", ".", "..") for part in path.split("/")):
        raise PatchError(f"{where}: path '{path}' must be relative, without '.' or '..' parts")
    return path


def load_manifest(manifest_path: Path) -> List[PatchEntry]:
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PatchError(f"cannot read manifest {manifest_path}: {error}") from None
    if data.get("schema_version") != SCHEMA_VERSION:
        raise PatchError(f"{manifest_path}: schema_version must be {SCHEMA_VERSION}")
    raw_entries = data.get("patches", [])
    if not isinstance(raw_entries, list):
        raise PatchError(f"{manifest_path}: 'patches' must be an array of tables")
    entries: List[PatchEntry] = []
    seen_ids = set()
    for index, raw in enumerate(raw_entries):
        where = f"patches[{index}]"
        entry_id = _require_str(raw, "id", where)
        where = f"patch '{entry_id}'"
        if not ID_PATTERN.match(entry_id):
            raise PatchError(f"{where}: id must match {ID_PATTERN.pattern}")
        if entry_id in seen_ids:
            raise PatchError(f"{where}: duplicate id")
        seen_ids.add(entry_id)
        source = _require(raw, "source", where)
        upstream = _require(raw, "upstream", where)
        if not isinstance(source, dict) or not isinstance(upstream, dict):
            raise PatchError(f"{where}: 'source' and 'upstream' must be tables")
        commit = _require_str(source, "commit", f"{where}.source")
        if not COMMIT_PATTERN.match(commit):
            raise PatchError(f"{where}.source: 'commit' must be a full 40-character commit hash")
        kind = _require_str(upstream, "kind", f"{where}.upstream")
        if kind not in UPSTREAM_KINDS:
            raise PatchError(f"{where}.upstream: 'kind' must be one of {', '.join(UPSTREAM_KINDS)}")
        if kind == "backport":
            for key in ("pull_request", "commit"):
                _require_str(upstream, key, f"{where}.upstream")
        _require_str(raw, "reason", where)
        used_by = _require(raw, "used_by", where)
        if not isinstance(used_by, list) or not used_by or not all(isinstance(p, str) for p in used_by):
            raise PatchError(f"{where}: 'used_by' must be a non-empty list of paths")
        raw_files = _require(raw, "files", where)
        if not isinstance(raw_files, list) or not raw_files:
            raise PatchError(f"{where}: 'files' must list every file the patch changes")
        files = []
        for file_index, raw_file in enumerate(raw_files):
            file_where = f"{where}.files[{file_index}]"
            files.append(
                PatchedFile(
                    path=_safe_relative(_require_str(raw_file, "path", file_where), file_where),
                    before_sha256=_require_sha256(raw_file, "before_sha256", file_where),
                    after_sha256=_require_sha256(raw_file, "after_sha256", file_where),
                )
            )
        if len({f.path for f in files}) != len(files):
            raise PatchError(f"{where}: a file is listed twice")
        entries.append(
            PatchEntry(
                id=entry_id,
                patch=_safe_relative(_require_str(raw, "patch", where), where),
                patch_sha256=_require_sha256(raw, "patch_sha256", where),
                repository=_require_str(source, "repository", f"{where}.source"),
                ref=_require_str(source, "ref", f"{where}.source"),
                commit=commit,
                upstream_kind=kind,
                used_by=[_safe_relative(p, f"{where}.used_by") for p in used_by],
                files=files,
            )
        )
    return entries


def _git(args: Sequence[str], cwd: Optional[Path] = None) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise PatchError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def paths_in_patch(patch_path: Path) -> List[str]:
    """Return every path the patch touches, as git reads it (old and new names)."""
    output = _git(["apply", "--numstat", "-z", str(patch_path)])
    paths: List[str] = []
    fields = output.split("\0")
    i = 0
    while i < len(fields):
        record = fields[i]
        if not record:
            i += 1
            continue
        parts = record.split("\t")
        if len(parts) == 3 and parts[2]:
            paths.append(parts[2])
            i += 1
        else:
            # A rename or copy: "added\tdeleted\t" followed by old and new path fields.
            paths.extend(fields[i + 1 : i + 3])
            i += 3
    return paths


def verify_patch_file(entry: PatchEntry, patches_root: Path) -> Path:
    patch_path = patches_root / entry.patch
    if not patch_path.is_file():
        raise PatchError(f"patch '{entry.id}': file {entry.patch} not found")
    actual = sha256_of(patch_path)
    if actual != entry.patch_sha256:
        raise PatchError(
            f"patch '{entry.id}': {entry.patch} has SHA-256 {actual}, manifest expects {entry.patch_sha256}"
        )
    declared = sorted(f.path for f in entry.files)
    touched = sorted(set(paths_in_patch(patch_path)))
    if touched != declared:
        raise PatchError(f"patch '{entry.id}': patch touches {touched}, manifest declares {declared}")
    return patch_path


def _file_digests(source: Path, files: Sequence[PatchedFile]) -> Dict[str, Optional[str]]:
    digests: Dict[str, Optional[str]] = {}
    for patched in files:
        target = source / patched.path
        digests[patched.path] = sha256_of(target) if target.is_file() else None
    return digests


def apply_entry(entry: PatchEntry, patches_root: Path, source: Path) -> None:
    patch_path = verify_patch_file(entry, patches_root)
    head = _git(["rev-parse", "HEAD"], cwd=source).strip()
    if head != entry.commit:
        raise PatchError(
            f"patch '{entry.id}': source is at {head}, the patch was reviewed against {entry.ref} ({entry.commit})"
        )
    before = _file_digests(source, entry.files)
    for patched in entry.files:
        if before[patched.path] != patched.before_sha256:
            raise PatchError(
                f"patch '{entry.id}': {patched.path} has SHA-256 {before[patched.path]} before patching, "
                f"manifest expects {patched.before_sha256}"
            )
    _git(["apply", "--check", str(patch_path)], cwd=source)
    _git(["apply", str(patch_path)], cwd=source)
    after = _file_digests(source, entry.files)
    for patched in entry.files:
        if after[patched.path] != patched.after_sha256:
            raise PatchError(
                f"patch '{entry.id}': {patched.path} has SHA-256 {after[patched.path]} after patching, "
                f"manifest expects {patched.after_sha256}"
            )
    print(f"applied {entry.id}: {', '.join(f.path for f in entry.files)} match the reviewed result")


def select(entries: Sequence[PatchEntry], ids: Sequence[str]) -> List[PatchEntry]:
    by_id = {entry.id: entry for entry in entries}
    missing = [patch_id for patch_id in ids if patch_id not in by_id]
    if missing:
        raise PatchError(f"unknown patch id(s): {', '.join(missing)}")
    return [by_id[patch_id] for patch_id in ids]


def check_registry(manifest_path: Path, repo_root: Path) -> List[PatchEntry]:
    patches_root = manifest_path.parent
    entries = load_manifest(manifest_path)
    registered = set()
    for entry in entries:
        verify_patch_file(entry, patches_root)
        registered.add(entry.patch)
        for user in entry.used_by:
            user_path = repo_root / user
            if not user_path.is_file():
                raise PatchError(f"patch '{entry.id}': used_by file {user} not found")
            if entry.id not in user_path.read_text(encoding="utf-8"):
                raise PatchError(f"patch '{entry.id}': {user} does not apply it (id not found in the file)")
    # Patches in subdirectories are the structured area: each one must be registered.
    for candidate in sorted(patches_root.glob("*/**/*")):
        if candidate.is_file() and candidate.suffix in (".patch", ".diff"):
            relative = candidate.relative_to(patches_root).as_posix()
            if relative not in registered:
                raise PatchError(f"{relative} is not registered in {manifest_path.name}")
    print(f"registry OK: {len(entries)} patch(es)")
    return entries


def verify_upstream(manifest_path: Path, repo_root: Path, workdir: Optional[Path]) -> None:
    entries = check_registry(manifest_path, repo_root)
    with tempfile.TemporaryDirectory(dir=workdir) as scratch:
        for entry in entries:
            checkout = Path(scratch) / entry.id
            checkout.mkdir()
            _git(["init", "-q"], cwd=checkout)
            _git(["remote", "add", "origin", entry.repository], cwd=checkout)
            _git(["sparse-checkout", "set", "--no-cone", *[f"/{f.path}" for f in entry.files]], cwd=checkout)
            _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", entry.commit], cwd=checkout)
            _git(["checkout", "-q", "FETCH_HEAD"], cwd=checkout)
            apply_entry(entry, manifest_path.parent, checkout)


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_manifest = Path(__file__).resolve().parent / "manifest.toml"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    apply_cmd = sub.add_parser("apply", help="apply patches to a source checkout")
    apply_cmd.add_argument("--manifest", type=Path, default=default_manifest)
    apply_cmd.add_argument("--source", type=Path, required=True, help="git checkout to patch")
    apply_cmd.add_argument("--id", dest="ids", action="append", required=True, help="patch id (repeatable)")

    for name in ("check", "verify-upstream"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--manifest", type=Path, default=default_manifest)
        cmd.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
        if name == "verify-upstream":
            cmd.add_argument("--workdir", type=Path, default=None)

    hash_cmd = sub.add_parser("hash", help="print SHA-256 digests")
    hash_cmd.add_argument("files", nargs="+", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "apply":
            for entry in select(load_manifest(args.manifest), args.ids):
                apply_entry(entry, args.manifest.parent, args.source)
        elif args.command == "check":
            check_registry(args.manifest, args.repo_root)
        elif args.command == "verify-upstream":
            verify_upstream(args.manifest, args.repo_root, args.workdir)
        else:
            for path in args.files:
                print(f"{sha256_of(path)}  {path}")
    except PatchError as error:
        print(f"apply_source_patches: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
