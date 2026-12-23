"""Exercise the release recovery script without network or registry credentials."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import promote_docker_tags as tags
import pytest
import yaml


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    state = {}
    writes = []

    def read(args, **kwargs):
        if args[0] == "gh":
            if args[2].endswith("releases/latest"):
                return json.dumps(
                    {"tag_name": "v1.12.0", "draft": False, "prerelease": False}
                )
            assert args[2].endswith("commits/v1.12.0")
            return "b" * 40
        assert args[:-1] == [*tags.BUILDX, "inspect", "--raw"]
        ref = args[-1]
        if ref in state:
            return state[ref]
        arch = ["amd64"]
        if "server-cpu" in ref:
            arch.append("arm64")
        if "jetson" in ref:
            arch = ["arm64"]
        manifests = [
            {"platform": {"os": "linux", "architecture": name}} for name in arch
        ]
        manifests.append({"platform": {"os": "unknown", "architecture": "unknown"}})
        data = json.dumps({"manifests": manifests, "tag": ref.split(":")[-1]}).encode()
        state[ref] = data
        return data

    def write(args, check):
        assert check
        assert args[:-2] == [*tags.BUILDX, "create", "--prefer-index=false", "--tag"]
        dest, source = args[-2:]
        repo, alias = dest.split(":")
        assert alias in {"latest", "latest-ubuntu24.04"}
        data = state[dest.replace(":latest", ":1.12.0")]
        assert source == repo + "@sha256:" + hashlib.sha256(data).hexdigest()
        writes.append(dest)
        state[dest] = data

    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setattr(subprocess, "run", write)
    return state, writes


MIRROR = "us-docker.pkg.dev/example/"
CPU = "roboflow/roboflow-inference-server-cpu"


def run(mode="preview", digest="", version="1.12.0"):
    return tags.promote(version, MIRROR, mode, digest, io.StringIO())


def test_preview_apply_and_idempotent_resume(registry):
    state, writes = registry
    digest = run()
    assert not writes
    assert len(state) == 34
    run("apply", digest)
    assert len(set(writes)) == 17
    assert sum(name.startswith(MIRROR) for name in writes) == 4
    assert CPU + ":latest" in writes
    assert all(
        any(f"jetson-{v}:latest" in r for r in writes)
        for v in ("5.1.1", "6.2.0", "7.2.0")
    )
    assert sum(name.endswith(":latest-ubuntu24.04") for name in writes) == 2
    run("apply", run())
    assert len(writes) == 17


@pytest.mark.parametrize("version", ["1.12.0-rc1", "1.11.0", "latest", "1.12.0\n"])
def test_only_current_stable_release(registry, version):
    with pytest.raises(ValueError):
        run(version=version)
    assert not registry[1]


def test_requires_exact_preview(registry, monkeypatch):
    state, writes = registry
    digest = run()
    with pytest.raises(ValueError, match="preview"):
        run("apply", "")
    state[CPU + ":latest"] += b" "
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest)
    digest = run()
    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest)
    assert not writes


def test_mirror_mismatch_and_missing_platform_abort_before_writes(registry):
    state, writes = registry
    digest = run()
    state[MIRROR + CPU + ":1.12.0"] += b" "
    with pytest.raises(ValueError, match="Mirror"):
        run("apply", digest)
    state[MIRROR + CPU + ":1.12.0"] = state[CPU + ":1.12.0"]
    state["roboflow/roboflow-inference-server-jetson-7.2.0:1.12.0"] = (
        b'{"manifests":[]}'
    )
    with pytest.raises(ValueError, match="platforms"):
        run("apply", digest)
    assert not writes


def test_release_drift_stops_partial_run(registry, monkeypatch):
    digest = run()
    _, writes = registry
    monkeypatch.setattr(tags, "release", lambda version: ("c" if writes else "b") * 40)
    with pytest.raises(ValueError, match="changed"):
        run("apply", digest)
    assert writes == [CPU + ":latest"]


def test_failed_readback_stops_before_next_write(registry, monkeypatch):
    digest = run()
    monkeypatch.setattr(subprocess, "run", lambda args, check: None)
    with pytest.raises(ValueError, match="verify"):
        run("apply", digest)


def test_manual_only_on_main_and_preview_by_default():
    path = Path(__file__).resolve().parents[1] / "workflows/promote-docker-tags.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert list(workflow["on"]) == ["workflow_dispatch"]
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"version", "mode", "preview_digest"}
    assert inputs["mode"]["default"] == "preview"
    job = workflow["jobs"]["promote"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "github.repository == 'roboflow/inference'" in job["if"]
    assert workflow["concurrency"]["cancel-in-progress"] == "false"


@pytest.mark.parametrize(
    "variant,arch",
    [("gpu", "amd64"), ("jetson-5.1.1", "arm64"), ("trt", "amd64")],
)
@pytest.mark.parametrize("tag", ["1.12.0", "latest"])
def test_single_platform_config_is_read_by_digest(monkeypatch, variant, arch, tag):
    repo = "roboflow/roboflow-inference-server-" + variant
    raw = b'{"config": {}, "layers": []}'
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()

    def inspect(args):
        if args[-2] == "--raw":
            assert args[-1] == repo + ":" + tag
            return raw
        assert args[-3:] == ["--format", "{{json .Image}}", repo + "@" + digest]
        return json.dumps({"os": "linux", "architecture": arch})

    monkeypatch.setattr(subprocess, "check_output", inspect)
    assert tags.inspect(repo + ":" + tag, variant) == digest


@pytest.mark.parametrize("variant", ["cpu", "jetson-7.2.0"])
def test_plain_amd64_cannot_replace_cpu_index_or_arm_image(monkeypatch, variant):
    def inspect(args):
        if args[-2] == "--raw":
            return b'{"config": {}, "layers": []}'
        return b'{"os": "linux", "architecture": "amd64"}'

    monkeypatch.setattr(subprocess, "check_output", inspect)
    with pytest.raises(ValueError, match="platforms"):
        tags.inspect("example:latest", variant)
