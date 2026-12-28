"""Preview or restore the classic Docker aliases of the selected stable release."""

import hashlib
import json
import os
import re
import subprocess
import sys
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


def _check_provenance(pinned, *, platforms, commit):
    """Validate BuildKit's Git context or local-checkout metadata on every platform."""
    provenance = json.loads(
        subprocess.check_output(
            [*BUILDX, "inspect", "--format", "{{json .Provenance}}", pinned]
        )
    )

    if not isinstance(provenance, dict):
        raise ValueError("Missing source provenance")

    if "SLSA" in provenance and len(platforms) == 1:
        provenance = {next(iter(platforms)): provenance}

    if set(provenance) != platforms:
        raise ValueError("Provenance does not cover the release platforms")

    for platform, record in provenance.items():
        predicate = record.get("SLSA") or {}
        source = predicate.get("invocation", {}).get("configSource", {})
        metadata = predicate.get("metadata", {}).get(
            "https://mobyproject.org/buildkit@v1#metadata", {}
        )
        vcs = metadata.get("vcs", {})
        claims = []
        if source.get("uri") or source.get("digest"):
            claims.append((source.get("uri"), source.get("digest", {}).get("sha1")))
        if vcs.get("source") or vcs.get("revision"):
            claims.append((vcs.get("source"), vcs.get("revision")))

        if not claims:
            raise ValueError(f"Missing Git provenance for {platform}")

        for url, revision in claims:
            repo = (url or "").partition("#")[0].removesuffix(".git")
            if repo != "https://github.com/roboflow/inference" or revision != commit:
                raise ValueError(f"Wrong source repository or revision for {platform}")


def inspect(ref, variant, *, commit=None):
    """Read a tag and optionally verify its immutable source provenance.

    Args:
        ref: Registry tag to read.
        variant: Image variant determining the expected Linux platforms.
        commit: Release commit for a source image.

    Returns:
        The complete registry object digest.

    Raises:
        ValueError: The image or its source metadata fails validation.
    """
    try:
        return _inspect(ref, variant, commit=commit)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(
            f"Malformed image or provenance metadata ({type(error).__name__})"
        ) from error


def _inspect(ref, variant, *, commit):
    # --raw preserves the exact bytes of the registry object.
    data = subprocess.check_output([*BUILDX, "inspect", "--raw", ref])
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    manifest = json.loads(data)
    pinned = ref if "@" in ref else ref.rsplit(":", 1)[0] + "@" + digest
    if "manifests" in manifest:
        platforms = {
            entry["platform"]["architecture"]
            for entry in manifest["manifests"]
            if entry.get("platform", {}).get("os") == "linux"
        }
    elif "config" in manifest and "layers" in manifest:
        # Plain manifests carry platform details in the image config. Inspect
        # the digest we just read so a concurrent tag change cannot mix images.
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
    if commit is not None:
        names = {"linux/" + arch for arch in platforms}
        if "manifests" not in manifest or len(names) != sum(
            entry.get("platform", {}).get("os") == "linux"
            for entry in manifest["manifests"]
        ):
            raise ValueError("Release sources require one attested image per platform")

        _check_provenance(pinned, platforms=names, commit=commit)

    return digest


def _read_alias(ref, variant, *, repair):
    """Read a default tag, tolerating a broken one only when repairing it.

    Args:
        ref: Default tag to read.
        variant: Image variant determining the expected Linux platforms.
        repair: Accept a missing tag or unexpected content.

    Returns:
        The digest, or None for a missing tag, and any problem found.

    Raises:
        ValueError: The tag fails validation outside a repair.
        subprocess.CalledProcessError: The registry could not be read.
    """
    if not repair:
        return inspect(ref, variant), None
    try:
        data = subprocess.check_output(
            [*BUILDX, "inspect", "--raw", ref], stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as error:
        message = (error.stderr or b"").decode(errors="replace").strip()
        # Only an explicit answer for this tag means missing. Access errors and
        # outages must still stop the run.
        if message.endswith(f"{ref}: not found"):
            return None, "Missing tag"
        print(message, file=sys.stderr)
        raise
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    try:
        inspect(ref.rsplit(":", 1)[0] + "@" + digest, variant)
    except ValueError as error:
        return digest, str(error)
    return digest, None


def _inventory(version, *, mirror, commit, selection, summary):
    if not re.fullmatch(r"us-docker\.pkg\.dev/[a-z0-9-]+/", mirror):
        raise ValueError("Invalid publisher mirror")
    rows = []
    failures = []
    repairs = []
    variants = [(name, "") for name in IMAGES] + [("gpu", "-ubuntu24.04")]
    if selection != "all":
        variants = [v for v in variants if "".join(v) == selection]
        if not variants:
            raise ValueError("Unknown image selection")

    for variant, suffix in variants:
        image = "roboflow/roboflow-inference-server-" + variant
        source = version + suffix
        alias = "latest" + suffix
        target = None
        prefixes = ("", mirror) if variant in {"cpu", "gpu", "gpu-cu13"} else ("",)
        for prefix in prefixes:
            registry = "Mirror" if prefix else "Docker Hub"
            repo = prefix + image
            try:
                if not prefix:
                    target = inspect(f"{repo}:{source}", variant, commit=commit)
                elif not target or inspect(f"{repo}:{source}", variant) != target:
                    raise ValueError("Mirror source cannot be matched to Docker Hub")

                current, problem = _read_alias(
                    f"{repo}:{alias}", variant, repair=selection != "all"
                )
            except (ValueError, subprocess.CalledProcessError) as error:
                reason = (
                    "Registry read failed"
                    if isinstance(error, subprocess.CalledProcessError)
                    else str(error)
                )
                failures.append(f"{registry} {variant}:{source} or {alias} — {reason}")
                continue

            rows.append((repo, variant, source, alias, current, target))
            print(
                f"| {registry} | {variant}:{alias} | `{current or 'missing'}` "
                f"| `{target}` |",
                file=summary,
            )
            if problem:
                repairs.append(f"{registry} {variant}:{alias} — {problem}")

    if failures:
        print("\n### Blocked before any writes", file=summary)
        for problem in failures:
            print(f"- {problem}", file=summary)
        raise ValueError("\n".join(failures))

    if repairs:
        print("\n### Default tags to repair", file=summary)
        for problem in repairs:
            print(f"- {problem}", file=summary)

    return rows


def _promote(version, mirror, mode, confirmation, summary, selection):
    if mode not in {"preview", "apply"}:
        raise ValueError("Choose preview or apply")

    commit = release(version)
    print(f"## Docker aliases for v{version} at `{commit}`\n", file=summary)
    print("| Registry | Image | Previous digest | Target digest |", file=summary)
    print("|---|---|---|---|", file=summary)
    rows = _inventory(
        version, mirror=mirror, commit=commit, selection=selection, summary=summary
    )
    # Bind approval to this workflow revision, release and all source/old digests.
    # Only the very next dispatch can apply a preview, even after rollback.
    number = int(os.environ["GITHUB_RUN_NUMBER"])
    apply_number = number + 1 if mode == "preview" else number
    plan = [os.environ["GITHUB_SHA"], apply_number, version, commit, rows]
    digest = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    if mode == "preview":
        print(f"\nPlan SHA-256 `{digest}` for run #{apply_number}\n", file=summary)
        return digest
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1" or confirmation != digest:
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
            or _read_alias(dest, variant, repair=selection != "all")[0] != old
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


def promote(version, mirror, mode, confirmation, summary, *, selection="all"):
    """Preview a release plan or apply an approved plan.

    Args:
        version: Stable release version.
        mirror: Prefix of the release publisher's mirror.
        mode: Preview or apply.
        confirmation: Reviewed plan digest for apply.
        summary: Workflow summary stream.
        selection: A classic variant with its mirrors, or all variants.

    Returns:
        The plan digest.

    Raises:
        ValueError: Safety checks did not pass.
    """
    try:
        result = _promote(version, mirror, mode, confirmation, summary, selection)
    except Exception as error:
        reason = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(
            f"\n**Stopped** — {reason}. Check completed rows before retrying.",
            file=summary,
        )
        raise

    return result


if __name__ == "__main__":
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        promote(
            os.environ["VERSION"],
            os.environ["MIRROR"],
            os.environ["MODE"],
            os.environ["PREVIEW_DIGEST"],
            output,
            selection=os.environ["SELECTION"],
        )
