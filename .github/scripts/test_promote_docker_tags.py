"""Exercise the release recovery script without network or registry credentials."""

import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import promote_docker_tags as tags
import pytest
import yaml


def _provenance(revision="b" * 40):
    return {
        "SLSA": {
            "invocation": {
                "configSource": {
                    "uri": "https://github.com/roboflow/inference.git#" + revision,
                    "digest": {"sha1": revision},
                }
            }
        }
    }


def _checkout_provenance(revision="b" * 40):
    """Match CPU images built from a local checkout, whose source has no URI."""
    return {
        "SLSA": {
            "invocation": {"configSource": {"entryPoint": "Dockerfile.onnx.cpu"}},
            "metadata": {
                "https://mobyproject.org/buildkit@v1#metadata": {
                    "vcs": {
                        "source": "https://github.com/roboflow/inference",
                        "revision": revision,
                    }
                }
            },
        }
    }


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
        if args[-2] == "{{json .Provenance}}":
            assert args[:-1] == [
                *tags.BUILDX,
                "inspect",
                "--format",
                "{{json .Provenance}}",
            ]
            repo, digest = args[-1].split("@")
            assert not repo.startswith(MIRROR)
            assert any(
                ref.startswith(repo + ":1.12.0")
                and digest == "sha256:" + hashlib.sha256(raw).hexdigest()
                for ref, raw in state.items()
            )
            if "server-cpu" in repo:
                return json.dumps(
                    {
                        "linux/amd64": _checkout_provenance(),
                        "linux/arm64": _checkout_provenance(),
                    }
                )

            return json.dumps(_provenance())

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


def run(
    mode="preview",
    digest="",
    version="1.12.0",
    *,
    selection="all",
    number=None,
    attempt=1,
    summary=None,
):
    number = number or (11 if mode == "preview" else 12)
    with patch.dict(
        tags.os.environ, GITHUB_RUN_NUMBER=str(number), GITHUB_RUN_ATTEMPT=str(attempt)
    ):
        return tags.promote(
            version, MIRROR, mode, digest, summary or io.StringIO(), selection=selection
        )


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


def test_preview_reports_previous_and_target_digests_and_plan(registry):
    state, _ = registry
    summary = io.StringIO()
    digest = run(summary=summary)
    report = summary.getvalue().splitlines()
    assert "| Registry | Image | Previous digest | Target digest |" in report
    for registry_name, prefix in (("Docker Hub", ""), ("Mirror", MIRROR)):
        previous, target = (
            "sha256:" + hashlib.sha256(state[f"{prefix}{CPU}:{tag}"]).hexdigest()
            for tag in ("latest", "1.12.0")
        )
        assert previous != target
        assert f"| {registry_name} | cpu:latest | `{previous}` | `{target}` |" in report
    assert f"Plan SHA-256 `{digest}` for run #12" in report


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
    assert set(inputs) == {"version", "selection", "mode", "preview_digest"}
    assert inputs["mode"]["default"] == "preview"
    job = workflow["jobs"]["promote"]
    assert (
        job["if"]
        == "github.repository == 'roboflow/inference' && github.ref == 'refs/heads/main'"
    )
    assert workflow["permissions"] == {"contents": "read"}
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert workflow["concurrency"] == {
        "group": "promote-stable-docker-tags",
        "cancel-in-progress": "false",
    }
    assert set(workflow["jobs"]) == {"promote", "reject-invalid-ref"}
    reject = workflow["jobs"]["reject-invalid-ref"]
    assert (
        reject["if"]
        == "github.repository != 'roboflow/inference' || github.ref != 'refs/heads/main'"
    )
    assert reject["permissions"] == {}
    assert reject["steps"][-1]["run"].splitlines()[-1] == "exit 1"
    assert job["steps"][-1]["run"] == "python3 .github/scripts/promote_docker_tags.py"
    assert inputs["selection"]["default"] == "all"
    assert set(inputs["selection"]["options"]) == {
        "all",
        "gpu-ubuntu24.04",
        *tags.IMAGES,
    }
    assert inputs["mode"]["options"] == ["preview", "apply"]
    for item in workflow["jobs"].values():
        for step in item["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[\w./-]+@[a-f0-9]{40}", step["uses"])
            assert "${{" not in step.get("run", "")
            assert "permissions" not in step
    assert job["steps"][0]["with"]["persist-credentials"] == "false"
    env = job["steps"][-1]["env"]
    for field in inputs:
        assert env[field.upper()] == "${{ inputs." + field + " }}"


def test_rollback_guards_exit_explicitly():
    """Bash 3.2 on macOS ignores a failed [[ ]] under set -e."""
    path = Path(__file__).resolve().parents[1] / "docker-tag-promotion.md"
    block = re.search(r"```bash\n(.*?)```", path.read_text(), re.S)[1]
    guards = [line for line in block.splitlines() if line.startswith("[[")]
    assert len(guards) == 6
    assert all(line.endswith("]] || exit 1") for line in guards)
    # A row copied from a preview taken after a partial apply has OLD == NEW.
    # Restoring it would rewrite the alias to itself and report success.
    assert '[[ "$OLD" != "$NEW" ]] || exit 1' in guards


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


@pytest.mark.parametrize("field", ["draft", "prerelease"])
def test_release_flags_are_checked_even_when_tag_matches(registry, monkeypatch, field):
    digest = run()
    read = subprocess.check_output

    def flagged(args, **kwargs):
        if args[0] == "gh" and args[2].endswith("releases/latest"):
            return json.dumps(
                {
                    "tag_name": "v1.12.0",
                    "draft": False,
                    "prerelease": False,
                    field: True,
                }
            )
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", flagged)
    with pytest.raises(ValueError, match="latest stable"):
        run("apply", digest)
    assert registry[1] == []


@pytest.mark.parametrize("commit", ["", "1" * 39, "b" * 40 + "extra", "not-a-commit"])
def test_invalid_commit_is_rejected_before_registry_reads(
    registry, monkeypatch, commit
):
    read = subprocess.check_output

    def malformed(args, **kwargs):
        if args[0] == "gh" and "commits/" in args[2]:
            return commit
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", malformed)
    with pytest.raises(ValueError, match="resolve"):
        run()
    assert registry == ({}, [])


@pytest.mark.parametrize("tag", ["1.12.0", "latest"])
@pytest.mark.parametrize("prefix", ["", MIRROR])
def test_drift_after_inventory_prevents_the_affected_write(
    registry, monkeypatch, tag, prefix
):
    state, writes = registry
    digest = run()
    inspect = tags.inspect
    ref = prefix + CPU + ":" + tag
    reads = 0

    def drift(image, variant, **kwargs):
        nonlocal reads
        if image == ref:
            reads += 1
            if reads == 2:
                state[ref] += b" "
        return inspect(image, variant, **kwargs)

    monkeypatch.setattr(tags, "inspect", drift)
    with pytest.raises(ValueError, match="changed before"):
        run("apply", digest)
    assert reads == 2
    assert writes == ([CPU + ":latest"] if prefix else [])


def test_target_only_change_invalidates_preview(registry):
    state, writes = registry
    digest = run()
    for prefix in ("", MIRROR):
        state[prefix + CPU + ":1.12.0"] += b" "
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest)
    assert not writes


def test_changing_release_commit_invalidates_preview(registry, monkeypatch):
    digest = run()
    monkeypatch.setattr(tags, "release", lambda version: "d" * 40)
    monkeypatch.setattr(tags, "_check_provenance", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest)
    assert not registry[1]


def test_final_release_check_runs_after_all_writes(registry, monkeypatch):
    _, writes = registry
    digest = run()
    monkeypatch.setattr(
        tags, "release", lambda version: ("e" if len(writes) == 17 else "b") * 40
    )
    summary = io.StringIO()
    with pytest.raises(ValueError, match="Release changed during"):
        run("apply", digest, summary=summary)
    assert len(writes) == 17
    assert summary.getvalue().count("- Verified ") == 17
    assert "Stopped" in summary.getvalue()


def test_preview_cannot_be_replayed_after_rollback_or_retry(registry):
    state, writes = registry
    digest = run()
    before = dict(state)
    run("apply", digest)
    state.update(before)
    writes.clear()
    for number, attempt in [(12, 2), (13, 1)]:
        with pytest.raises(ValueError, match="preview"):
            run("apply", digest, number=number, attempt=attempt)
    assert not writes


def test_missing_alias_reports_other_rows_and_requires_new_selection(
    registry, monkeypatch
):
    read = subprocess.check_output

    def missing(args, **kwargs):
        if args[-1] == CPU + ":latest":
            raise subprocess.CalledProcessError(1, args)
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", missing)
    summary = io.StringIO()
    with pytest.raises(ValueError, match="Registry read failed"):
        run("apply", summary=summary)
    report = summary.getvalue()
    assert "cpu:1.12.0 or latest" in report
    assert "jetson-7.2.0:latest" in report
    assert "Plan SHA-256" not in report
    assert not registry[1]

    digest = run(selection="gpu-ubuntu24.04")
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest, selection="gpu")
    assert not registry[1]
    run("apply", digest, selection="gpu-ubuntu24.04")
    assert registry[1] == [
        p + "roboflow/roboflow-inference-server-gpu:latest-ubuntu24.04"
        for p in ("", MIRROR)
    ]


def _fail_alias_read(monkeypatch, ref, message):
    """Fail reads of one tag with a registry message until it is written."""
    read, write = subprocess.check_output, subprocess.run
    written = []

    def failing(args, **kwargs):
        if args[-1] == ref and not written:
            raise subprocess.CalledProcessError(1, args, stderr=message.encode())
        return read(args, **kwargs)

    def record(args, check):
        write(args, check)
        if args[-2] == ref:
            written.append(ref)

    monkeypatch.setattr(subprocess, "check_output", failing)
    monkeypatch.setattr(subprocess, "run", record)


@pytest.mark.parametrize("prefix", ["", MIRROR])
def test_missing_alias_is_repaired_only_when_selected_alone(
    registry, monkeypatch, prefix
):
    ref = prefix + CPU + ":latest"
    host = "" if prefix else "docker.io/"
    _fail_alias_read(monkeypatch, ref, f"ERROR: {host}{ref}: not found\n")
    with pytest.raises(ValueError, match="Registry read failed"):
        run()
    summary = io.StringIO()
    digest = run(selection="cpu", summary=summary)
    assert "| cpu:latest | `missing` |" in summary.getvalue()
    assert "cpu:latest — Missing tag" in summary.getvalue()
    assert not registry[1]
    run("apply", digest, selection="cpu")
    assert registry[1] == [CPU + ":latest", MIRROR + CPU + ":latest"]


@pytest.mark.parametrize(
    "message",
    [
        "",
        "ERROR: pull access denied, repository does not exist or may require authorization",
        "ERROR: failed to do request: connection refused",
        "ERROR: docker.io/other/image:latest: not found",
    ],
)
def test_other_registry_errors_are_not_treated_as_a_missing_alias(
    registry, monkeypatch, message
):
    _fail_alias_read(monkeypatch, CPU + ":latest", message)
    with pytest.raises(ValueError, match="Registry read failed"):
        run(selection="cpu")
    assert not registry[1]


@pytest.mark.parametrize(
    "content,problem",
    [
        (
            b'{"manifests": [{"platform": {"os": "linux", "architecture": "amd64"}}]}',
            "Unexpected platforms",
        ),
        (b'{"manifests": [{"platform": {"os": "linux"}}]}', "Malformed image"),
        (b'{"manifests": null}', "Malformed image"),
        (b"{}", "Unrecognized manifest"),
    ],
)
def test_unexpected_alias_is_repaired_only_when_selected_alone(
    registry, monkeypatch, content, problem
):
    state, writes = registry
    state[CPU + ":latest"] = content
    read = subprocess.check_output

    def by_digest(args, **kwargs):
        if args[-2] == "--raw" and "@" in args[-1]:
            repo, digest = args[-1].split("@")
            return next(
                raw
                for ref, raw in state.items()
                if ref.startswith(repo + ":")
                and digest == "sha256:" + hashlib.sha256(raw).hexdigest()
            )
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", by_digest)
    with pytest.raises(ValueError, match=problem):
        run()
    summary = io.StringIO()
    digest = run(selection="cpu", summary=summary)
    previous = "sha256:" + hashlib.sha256(content).hexdigest()
    assert f"| cpu:latest | `{previous}` |" in summary.getvalue()
    assert f"cpu:latest — {problem}" in summary.getvalue()
    state[CPU + ":latest"] = content + b" "
    with pytest.raises(ValueError, match="preview"):
        run("apply", digest, selection="cpu")
    assert not writes
    state[CPU + ":latest"] = content
    run("apply", digest, selection="cpu")
    assert writes == [CPU + ":latest", MIRROR + CPU + ":latest"]


@pytest.mark.parametrize(
    "record",
    [
        {"linux/amd64": None, "linux/arm64": None},
        {"linux/amd64": {"SLSA": []}, "linux/arm64": {"SLSA": {"metadata": None}}},
        {
            "linux/amd64": {"SLSA": {"invocation": {"configSource": "x"}}},
            "linux/arm64": _provenance(),
        },
    ],
)
def test_malformed_provenance_names_the_image(registry, monkeypatch, record):
    read = subprocess.check_output

    def replace(args, **kwargs):
        if args[-2] == "{{json .Provenance}}" and args[-1].startswith(CPU + "@"):
            return json.dumps(record)
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", replace)
    summary = io.StringIO()
    with pytest.raises(ValueError, match="Malformed image or provenance|Missing Git"):
        run(summary=summary)
    assert "- Docker Hub cpu:1.12.0 or latest — M" in summary.getvalue()
    assert "jetson-7.2.0:latest" in summary.getvalue()
    assert not registry[1]


@pytest.mark.parametrize(
    "mode,selection,mirror",
    [
        ("publish", "all", MIRROR),
        ("apply", "unknown", MIRROR),
        ("preview", "all", "untrusted/"),
    ],
)
def test_unexpected_mode_variant_or_mirror_cannot_write(
    registry, mode, selection, mirror
):
    with pytest.raises(ValueError):
        tags.promote("1.12.0", mirror, mode, "", io.StringIO(), selection=selection)
    assert not registry[1]


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        {"SLSA": {}},
        _provenance("c" * 40),
        {"linux/amd64": _provenance()},
        {"linux/amd64": _provenance(), "linux/arm64": _provenance("d" * 40)},
        {
            "linux/amd64": _provenance(),
            "linux/arm64": _provenance(),
            "linux/386": _provenance(),
        },
    ],
)
def test_wrong_or_incomplete_source_provenance_cannot_write(
    registry, monkeypatch, record
):
    digest = run()
    read = subprocess.check_output

    def replace(args, **kwargs):
        if args[-2] == "{{json .Provenance}}" and args[-1].startswith(CPU + "@"):
            return json.dumps(record)
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", replace)
    with pytest.raises(ValueError, match="provenance|Provenance|revision"):
        run("apply", digest)
    assert not registry[1]


@pytest.mark.parametrize(
    "source,revision,passes",
    [
        ("https://github.com/roboflow/inference", "b" * 40, True),
        ("https://github.com/other/inference", "b" * 40, False),
        ("https://github.com/roboflow/inference", "a" * 40, False),
    ],
)
def test_buildkit_local_checkout_provenance(monkeypatch, source, revision, passes):
    vcs = {"source": source, "revision": revision}
    data = {
        "SLSA": {
            "metadata": {"https://mobyproject.org/buildkit@v1#metadata": {"vcs": vcs}}
        }
    }
    monkeypatch.setattr(subprocess, "check_output", lambda args: json.dumps(data))

    def check():
        tags._check_provenance(
            "example@sha256:" + "a" * 64, platforms={"linux/amd64"}, commit="b" * 40
        )

    if passes:
        check()
    else:
        with pytest.raises(ValueError, match="Wrong source"):
            check()


@pytest.mark.parametrize("case", ["missing", "fork", "commit", "conflict"])
def test_invalid_single_platform_git_provenance(registry, monkeypatch, case):
    data = _provenance()
    source = data["SLSA"]["invocation"]["configSource"]
    if case == "missing":
        data = {"SLSA": {}}
    elif case == "fork":
        source["uri"] = "https://github.com/other/inference.git"
    elif case == "commit":
        source["digest"]["sha1"] = "c" * 40
    else:
        data["SLSA"]["metadata"] = {
            "https://mobyproject.org/buildkit@v1#metadata": {
                "vcs": {
                    "source": "https://github.com/roboflow/inference",
                    "revision": "d" * 40,
                }
            }
        }
    digest = run(selection="jetson-5.1.1")
    read = subprocess.check_output

    def replace(args, **kwargs):
        if args[-2] == "{{json .Provenance}}":
            return json.dumps(data)
        return read(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", replace)
    with pytest.raises(ValueError, match="Missing Git|Wrong source"):
        run("apply", digest, selection="jetson-5.1.1")
    assert not registry[1]


@pytest.mark.parametrize("plain", [False, True])
def test_release_requires_one_attested_image_per_platform(registry, monkeypatch, plain):
    state, writes = registry
    digest = run(selection="trt")
    ref = "roboflow/roboflow-inference-server-trt:1.12.0"
    data = json.loads(state[ref])
    if plain:
        data = {"config": {}, "layers": []}
        read = subprocess.check_output

        def replace(args, **kwargs):
            if args[-2] == "{{json .Image}}":
                return json.dumps({"os": "linux", "architecture": "amd64"})
            return read(args, **kwargs)

        monkeypatch.setattr(subprocess, "check_output", replace)
    else:
        data["manifests"].append(data["manifests"][0])
    state[ref] = json.dumps(data).encode()
    with pytest.raises(ValueError, match="one attested image per platform"):
        run("apply", digest, selection="trt")
    assert not writes
