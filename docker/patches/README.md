# Source patches for image builds

Image builds sometimes have to change third-party source before compiling it, for example to backport an upstream fix to a release we cannot upgrade. Patches in subdirectories of this folder are registered in `manifest.toml` and applied only through `apply_source_patches.py`. A build then fails, instead of producing a silently different binary, when any of these differ from what was reviewed:

- the upstream checkout (pinned by full commit hash),
- the patch file (SHA-256),
- each file the patch changes, before and after applying it (SHA-256),
- the set of files the patch touches.

The two flat files `cuda-13.2-cccl-gcc.patch` and `flash-attention-sm87.patch` predate this registry and are applied directly by `docker/dockerfiles/Dockerfile.wheels.jetson.7.2.0`.

## Layout

```
docker/patches/
  manifest.toml                 registry: one [[patches]] entry per patch
  apply_source_patches.py       apply / check / verify-upstream / hash
  <project>/<version>/NNNN-<summary>.patch
```

Each patch file is a `git diff`. Text before the first `diff --git` line is ignored by `git apply`; use it to say what the patch does and where it comes from.

## Adding a patch

1. Check out the upstream source at the exact commit you will build, make the change, and save `git diff` as `<project>/<version>/NNNN-<summary>.patch`. For a backport, take the upstream hunks that apply and say which ones you left out.
2. Print the digests: `python3 docker/patches/apply_source_patches.py hash <patch> <file before> <file after>`.
3. Add a `[[patches]]` entry to `manifest.toml`: `id`, `patch`, `patch_sha256`, `reason`, `used_by` (the Dockerfiles that apply it), `[patches.source]` (`repository`, `ref`, full `commit`), `[patches.upstream]` (`kind = "backport"` with `pull_request` and `commit`, or `kind = "local"`), and one `[[patches.files]]` per changed file with `before_sha256` and `after_sha256`.
4. Apply it in the Dockerfile after checking out the pinned commit. The build needs this folder as the `patches` named context:

   ```dockerfile
   RUN --mount=type=bind,from=patches,target=/tmp/patches,ro \
       python3 /tmp/patches/apply_source_patches.py apply \
           --manifest /tmp/patches/manifest.toml --source . --id <patch id>
   ```

   CI passes the context with `build-contexts: patches=./docker/patches`. A local build passes `--build-context patches=docker/patches`.
5. Run the checks:

   ```bash
   python3 docker/patches/apply_source_patches.py check            # registry only, no network
   python3 docker/patches/apply_source_patches.py verify-upstream  # fetches each pinned source and applies its patches
   python -m pytest tests/docker/test_apply_source_patches.py -q
   ```

`check` also fails when a `used_by` file does not mention the patch id, and when a patch file in a subdirectory is not registered. Pull requests run `check` through `tests/docker/test_apply_source_patches.py` in the inference unit tests. The `docker.l4t-ml.jetson.5.1.1.yml` workflow (manual dispatch only) runs `check` and `verify-upstream` before it builds the image.

## Registered patches

| id | target | upstream |
|---|---|---|
| `onnxruntime-1.21.1-arm-cpuidinfo-bounds-check` | onnxruntime v1.21.1 in the JetPack 5.1 base image | backport of [microsoft/onnxruntime#28344](https://github.com/microsoft/onnxruntime/pull/28344), fixes [#24092](https://github.com/microsoft/onnxruntime/issues/24092) |
| `onnxruntime-1.20.0-arm-cpuidinfo-bounds-check` | onnxruntime v1.20.0 in the JetPack 6.2 image (`Dockerfile.onnx.jetson.6.2.0`) | same backport as the row above |
