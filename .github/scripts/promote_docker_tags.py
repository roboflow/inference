"""Preview or restore the classic Docker aliases of the selected stable release."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

# Only the public release images. Models and Server v2 have separate lifecycles.
IMAGES = (
    "cpu",
    "gpu",
    "gpu-cu13",
    "cpu-slim",
    "gpu-slim",
    "cpu-parallel",
    "gpu-parallel",
    "udp-gpu",
    "trt",
    "jetson-5.1.1",
    "jetson-6.2.0",
    "jetson-7.2.0",
)
BUILDX = ("docker", "buildx", "imagetools")


def release(version):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a stable X.Y.Z version without v")
    api = "repos/roboflow/inference/"
    latest = json.loads(subprocess.check_output(["gh", "api", api + "releases/latest"]))
    if latest["tag_name"] != f"v{version}" or latest["draft"] or latest["prerelease"]:
        raise ValueError("The requested version is not the latest stable release")
    commit = subprocess.check_output(
        ["gh", "api", api + f"commits/v{version}", "--jq", ".sha"], text=True
    ).strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Cannot resolve release commit")
    return commit


def inspect(ref, variant):
    # --raw preserves the exact bytes of the registry object.
    data = subprocess.check_output([*BUILDX, "inspect", "--raw", ref])
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    manifest = json.loads(data)
    if "manifests" in manifest:
        platforms = {
            entry["platform"]["architecture"]
            for entry in manifest["manifests"]
            if entry.get("platform", {}).get("os") == "linux"
        }
    elif "config" in manifest and "layers" in manifest:
        # Plain manifests carry platform details in the image config. Inspect
        # the digest we just read so a concurrent tag change cannot mix images.
        pinned = ref.rsplit(":", 1)[0] + "@" + digest
        config = json.loads(
            subprocess.check_output(
                [*BUILDX, "inspect", "--format", "{{json .Image}}", pinned]
            )
        )
        platforms = {config["architecture"]} if config.get("os") == "linux" else set()
    else:
        raise ValueError(f"Unrecognized manifest for {variant}")
    expected = {"amd64"}
    if variant.startswith("cpu"):
        expected.add("arm64")
    elif variant.startswith("jetson-"):
        expected = {"arm64"}
    if platforms != expected:
        raise ValueError(f"Unexpected platforms for {variant}: {sorted(platforms)}")
    return digest


def inventory(version, mirror):
    if not re.fullmatch(r"us-docker\.pkg\.dev/[a-z0-9-]+/", mirror):
        raise ValueError("Invalid publisher mirror")
    rows = []
    variants = [(name, "") for name in IMAGES] + [("gpu", "-ubuntu24.04")]
    for variant, suffix in variants:
        image = "roboflow/roboflow-inference-server-" + variant
        source = version + suffix
        alias = "latest" + suffix
        target = inspect(f"{image}:{source}", variant)
        prefixes = ("", mirror) if variant in {"cpu", "gpu", "gpu-cu13"} else ("",)
        for prefix in prefixes:
            repo = prefix + image
            if prefix and inspect(f"{repo}:{source}", variant) != target:
                raise ValueError(f"Mirror differs for {variant}:{source}")
            current = inspect(f"{repo}:{alias}", variant)
            rows.append((repo, variant, source, alias, current, target))
    return rows


def promote(version, mirror, mode, confirmation, summary):
    if mode not in {"preview", "apply"}:
        raise ValueError("Choose preview or apply")
    commit = release(version)
    rows = inventory(version, mirror)
    # Bind approval to this workflow revision, release and all source/old digests.
    plan = [os.environ["GITHUB_SHA"], version, commit, rows]
    digest = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    print(f"## Docker aliases for v{version} at `{commit}`", file=summary)
    print(f"\nPlan SHA-256 `{digest}`\n", file=summary)
    print("| Registry | Image | Previous digest | Target digest |", file=summary)
    print("|---|---|---|---|", file=summary)
    for repo, variant, source, alias, old, new in rows:
        registry = "Mirror" if repo.startswith(mirror) else "Docker Hub"
        print(f"| {registry} | {variant}:{alias} | `{old}` | `{new}` |", file=summary)
    print(file=summary, flush=True)
    if mode == "preview":
        return digest
    if confirmation != digest:
        raise ValueError("The preview is missing or stale. Review a new preview.")

    # Registry updates are not transactional. Stop on drift and retain receipts
    # for completed writes so a new preview can safely resume a partial run.
    for repo, variant, source, alias, old, new in rows:
        dest = f"{repo}:{alias}"
        registry = "Mirror" if repo.startswith(mirror) else "Docker Hub"
        label = f"{registry} {variant}:{alias}"
        if (
            release(version) != commit
            or inspect(f"{repo}:{source}", variant) != new
            or inspect(dest, variant) != old
        ):
            raise ValueError(f"Release or tag changed before {label}")
        if old != new:
            print(f"- Updating {label}", file=summary, flush=True)
            subprocess.run(
                [
                    *BUILDX,
                    "create",
                    "--prefer-index=false",
                    "--tag",
                    dest,
                    f"{repo}@{new}",
                ],
                check=True,
            )
            if inspect(dest, variant) != new:
                raise ValueError(f"Could not verify {label}")
        print(
            f"- Verified {label} ({'unchanged' if old == new else 'updated'})",
            file=summary,
            flush=True,
        )
    if release(version) != commit:
        raise ValueError("Release changed during promotion. Check the tags.")
    return digest


if __name__ == "__main__":
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        promote(
            os.environ["VERSION"],
            os.environ["MIRROR"],
            os.environ["MODE"],
            os.environ["PREVIEW_DIGEST"],
            output,
        )
