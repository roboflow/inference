# Recovering stable Docker tags

Use **Actions → Promote stable Docker tags** on `main` when the versioned
classic Docker images have been published and a default tag still points to
an older release. Stable release publishers also move these tags. This
workflow changes them only through a manual dispatch.

## Before starting

- Confirm the release is the current stable GitHub release, with a three-part
  version such as `1.12.0`. RC and post-release versions are unsupported.
- Check all release jobs, including mirrors. Publishing a saved draft can miss
  workflows listening for `release.created`. This tool leaves the publisher
  triggers unchanged. Check PyPI, versioned images, documentation, installers
  and notifications separately before starting recovery.
- Reserve a quiet window with no tag writers or rollbacks from preview until
  final verification. A Docker registry cannot atomically compare and update
  all aliases. The workflow serializes its own runs only.
- Check which services and external users depend on the moving tags.

## Preview and apply

1. Select **preview** and enter the version without `v`. Leave the confirmation
   blank. Select **all** for the 13 Docker Hub aliases and four mirrors, or
   choose one variant and its associated mirror if present. GPU Ubuntu uses
   `latest-ubuntu24.04`. All other variants use `latest`.
2. Review the summary and save every previous digest. Compare the proposed
   digests to the original successful build logs. Each source index must have
   the expected Linux platforms and BuildKit provenance linking each platform
   to the release repository and commit. This checks consistency.
   It does not authenticate a publisher signature. A mirror must match Docker Hub by digest.
3. A missing tag, unsupported source, invalid platform set or mismatched mirror
   blocks **every write in the selection**. The summary lists the affected
   rows. Fix the publisher or start a fresh preview for an unaffected variant.
   A previous single-platform alias is allowed if its image configuration
   matches the expected platform. A source without provenance is blocked.
   To repair a default tag that is missing or has unexpected content, select
   its variant alone. The summary lists it under **Default tags to repair**.
   Other registry errors still block the run.
4. After approval, make the **very next dispatch** an **apply** with the same
   selection and version. Paste the full preview SHA-256. The plan binds the
   exact `main` revision, next workflow run number, release commit and all
   source and previous digests. Any intervening dispatch, merge to main,
   inventory change or retry needs a fresh preview. Do not rerun an apply.
5. The job rechecks the release and both tags before each update, then verifies
   the written tag. If interrupted, check the recorded results before resuming
   with a new preview. Repeat preview at the end and verify every digest matches.

## Rollback

With rollback approval, use an authenticated registry operator in the same
quiet window. Restore one affected row at a time. Set `REPO` to the full image
repository in that registry, `ALIAS` to its exact alias and `OLD` and `NEW`
to the previous and promoted digests from that row of the approved plan.
Take `OLD` from the summary of the first apply run that changed the row. A
preview made after an interrupted apply shows the same digest in both columns
for rows that were already updated, so it cannot be used for rollback.
A row whose previous digest is `missing` has nothing to restore. Undo it by
deleting that alias in the registry.
Use the following in Bash with Docker Buildx and `sha256sum` available.

```bash
set -euo pipefail
: "${REPO:?}" "${ALIAS:?}" "${OLD:?}" "${NEW:?}"
[[ "$ALIAS" == latest || "$ALIAS" == latest-ubuntu24.04 ]] || exit 1
[[ "$OLD" =~ ^sha256:[0-9a-f]{64}$ && "$NEW" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
[[ "$OLD" != "$NEW" ]] || exit 1
manifest_digest() {
  docker buildx imagetools inspect --raw "$1" | sha256sum | awk '{print "sha256:" $1}'
}
[[ "$(manifest_digest "$REPO@$OLD")" == "$OLD" ]] || exit 1
[[ "$(manifest_digest "$REPO:$ALIAS")" == "$NEW" ]] || exit 1
docker buildx imagetools create --prefer-index=false --tag "$REPO:$ALIAS" "$REPO@$OLD"
[[ "$(manifest_digest "$REPO:$ALIAS")" == "$OLD" ]] || exit 1
```

Stop on drift. Verify each restored alias and mirror, record the rollback,
and discard the old preview.
