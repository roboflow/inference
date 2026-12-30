"""Tests for the source patch registry and the build-time patch verifier."""

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "docker/patches/apply_source_patches.py"
SPEC = importlib.util.spec_from_file_location("apply_source_patches", SCRIPT)
patches = importlib.util.module_from_spec(SPEC)
# dataclasses look the defining module up in sys.modules.
sys.modules[SPEC.name] = patches
SPEC.loader.exec_module(patches)

PATCH_ID = "demo-1.0-fix"
ORIGINAL = "int answer() {\n  return 41;\n}\n"
PATCHED = "int answer() {\n  return 42;\n}\n"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def upstream(tmp_path):
    """A one-commit upstream repository with src/answer.c."""
    repo = tmp_path / "upstream"
    (repo / "src").mkdir(parents=True)
    (repo / "src/answer.c").write_text(ORIGINAL)
    (repo / "README").write_text("demo\n")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _make_patch(upstream: Path, new_text: str = PATCHED, path: str = "src/answer.c") -> str:
    target = upstream / path
    old = target.read_text() if target.exists() else None
    target.write_text(new_text)
    diff = _git(upstream, "diff")
    if old is None:
        target.unlink()
    else:
        target.write_text(old)
    return "Header text that git apply ignores.\n\n" + diff


@pytest.fixture
def registry(tmp_path, upstream):
    """A patches folder plus a fake repo root whose Dockerfile applies the patch."""
    root = tmp_path / "repo"
    patches_root = root / "docker/patches"
    (patches_root / "demo/1.0").mkdir(parents=True)
    patch_text = _make_patch(upstream)
    patch_file = patches_root / "demo/1.0/0001-fix.patch"
    patch_file.write_text(patch_text)
    dockerfile = root / "Dockerfile"
    dockerfile.write_text(f"RUN apply_source_patches.py apply --id {PATCH_ID}\n")
    commit = _git(upstream, "rev-parse", "HEAD").strip()
    values = {
        "patch_sha256": _sha(patch_text),
        "commit": commit,
        "before": _sha(ORIGINAL),
        "after": _sha(PATCHED),
        "repository": upstream.as_uri(),
    }
    write_manifest(patches_root, **values)
    return root, patches_root, values


def write_manifest(patches_root: Path, **values) -> Path:
    manifest = patches_root / "manifest.toml"
    manifest.write_text(
        f"""schema_version = 1

[[patches]]
id = "{PATCH_ID}"
patch = "demo/1.0/0001-fix.patch"
patch_sha256 = "{values['patch_sha256']}"
reason = "demo"
used_by = ["Dockerfile"]

[patches.source]
repository = "{values['repository']}"
ref = "main"
commit = "{values['commit']}"

[patches.upstream]
kind = "local"

[[patches.files]]
path = "src/answer.c"
before_sha256 = "{values['before']}"
after_sha256 = "{values['after']}"
"""
    )
    return manifest


def run(*argv: str) -> int:
    return patches.main(list(argv))


def test_apply_changes_the_file_to_the_reviewed_content(registry, upstream):
    _, patches_root, _ = registry

    rc = run("apply", "--manifest", str(patches_root / "manifest.toml"), "--source", str(upstream), "--id", PATCH_ID)

    assert rc == 0
    assert (upstream / "src/answer.c").read_text() == PATCHED


def test_apply_refuses_a_different_upstream_commit(registry, upstream, capsys):
    _, patches_root, _ = registry
    (upstream / "README").write_text("changed\n")
    _git(upstream, "commit", "-q", "-am", "move HEAD")

    rc = run("apply", "--manifest", str(patches_root / "manifest.toml"), "--source", str(upstream), "--id", PATCH_ID)

    assert rc == 1
    assert "reviewed against" in capsys.readouterr().err
    assert (upstream / "src/answer.c").read_text() == ORIGINAL


def test_apply_refuses_a_source_file_that_differs_before_patching(registry, upstream, capsys):
    _, patches_root, _ = registry
    (upstream / "src/answer.c").write_text(ORIGINAL + "// local edit\n")

    rc = run("apply", "--manifest", str(patches_root / "manifest.toml"), "--source", str(upstream), "--id", PATCH_ID)

    assert rc == 1
    assert "before patching" in capsys.readouterr().err


def test_apply_refuses_a_modified_patch_file(registry, upstream, capsys):
    _, patches_root, _ = registry
    patch_file = patches_root / "demo/1.0/0001-fix.patch"
    patch_file.write_text(patch_file.read_text().replace("return 42", "return 43"))

    rc = run("apply", "--manifest", str(patches_root / "manifest.toml"), "--source", str(upstream), "--id", PATCH_ID)

    assert rc == 1
    assert "has SHA-256" in capsys.readouterr().err
    assert (upstream / "src/answer.c").read_text() == ORIGINAL


def test_apply_refuses_a_result_that_differs_from_the_reviewed_one(registry, upstream, capsys):
    _, patches_root, values = registry
    write_manifest(patches_root, **{**values, "after": _sha("something else\n")})

    rc = run("apply", "--manifest", str(patches_root / "manifest.toml"), "--source", str(upstream), "--id", PATCH_ID)

    assert rc == 1
    assert "after patching" in capsys.readouterr().err


def test_check_refuses_a_patch_that_touches_an_undeclared_file(registry, upstream, capsys):
    root, patches_root, values = registry
    extra = _make_patch(upstream, "demo, changed\n", "README")
    patch_file = patches_root / "demo/1.0/0001-fix.patch"
    patch_file.write_text(patch_file.read_text() + extra.split("\n\n", 1)[1])
    write_manifest(patches_root, **{**values, "patch_sha256": _sha(patch_file.read_text())})

    rc = run("check", "--manifest", str(patches_root / "manifest.toml"), "--repo-root", str(root))

    assert rc == 1
    assert "manifest declares" in capsys.readouterr().err


def test_check_refuses_an_unregistered_patch(registry, capsys):
    root, patches_root, _ = registry
    (patches_root / "demo/1.0/0002-stray.patch").write_text("stray\n")

    rc = run("check", "--manifest", str(patches_root / "manifest.toml"), "--repo-root", str(root))

    assert rc == 1
    assert "0002-stray.patch is not registered" in capsys.readouterr().err


def test_check_refuses_a_used_by_file_that_does_not_apply_the_patch(registry, capsys):
    root, patches_root, _ = registry
    (root / "Dockerfile").write_text("RUN true\n")

    rc = run("check", "--manifest", str(patches_root / "manifest.toml"), "--repo-root", str(root))

    assert rc == 1
    assert "does not apply it" in capsys.readouterr().err


def test_check_refuses_an_abbreviated_commit(registry, capsys):
    root, patches_root, values = registry
    write_manifest(patches_root, **{**values, "commit": values["commit"][:12]})

    rc = run("check", "--manifest", str(patches_root / "manifest.toml"), "--repo-root", str(root))

    assert rc == 1
    assert "40-character" in capsys.readouterr().err


def test_verify_upstream_fetches_the_pinned_commit_and_applies(registry, tmp_path):
    root, patches_root, _ = registry

    rc = run("verify-upstream", "--manifest", str(patches_root / "manifest.toml"), "--repo-root", str(root),
             "--workdir", str(tmp_path))

    assert rc == 0


def test_repository_registry_is_consistent():
    # No network: hashes, registration and Dockerfile references of the real registry.
    assert run("check") == 0
