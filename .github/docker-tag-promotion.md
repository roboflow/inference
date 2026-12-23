# Promoting stable Docker tags

Use **Actions → Promote stable Docker tags** on `main` if a stable publication
left default tags behind. Ordinary manual image builds publish versioned tags
only. Release publishers listen for GitHub’s `published` event so both direct
publication and publication of a saved draft start the same workflows.

1. Verify the release commit, successful builds and versioned registry digests.
   Confirm the version is GitHub’s current stable release. Wait for every
   classic publisher and its mirrors to finish.
2. Run **preview** with a three-part version such as `1.12.0`. Leave the
   preview digest blank. Check the job summary against the original build
   results. Save the old digests for rollback. A preview reads registry
   manifests and writes no tags.
3. Review all 13 Docker Hub rows and four mirror rows. The Ubuntu image uses
   `latest-ubuntu24.04`. CPU, GPU, parallel, slim, CUDA 13, UDP, TensorRT and
   JetPack 5.1.1, 6.2.0 and 7.2.0 use `latest`. Check downstream users of
   default tags before approving.
4. Once authorized, run **apply** with the same version and paste the full
   **Plan SHA-256** from the preview. A changed workflow revision, release
   commit or manifest requires a fresh preview. The job copies each complete
   index by digest, verifies the result and skips matching aliases.
5. Check the job summary for every destination. Run another preview to confirm
   the old and target columns now match. Models images, Server v2, package
   uploads, release notifications and deployments are separate.

Registry writes are sequential. If a run stops, compare the recorded changes
with a new preview before resuming. If a rollback is approved, have a registry
maintainer restore each affected alias from its saved index digest only after
confirming the alias still points to the digest written by this run. Verify
the restored digests in both registries.
