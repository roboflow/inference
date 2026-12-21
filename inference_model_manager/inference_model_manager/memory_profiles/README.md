# Memory template admission

The optional memory profile reader estimates the peak GPU and host memory of a new, dedicated model worker.
[The producer](https://github.com/roboflow/inference-memory-template-producer) validates and publishes the measurements.
Only a trusted serving adapter can choose a catalog, normalize a package candidate and supply the request.

```python
from inference_model_manager.memory_profiles.firestore import FirestoreCatalog
from inference_model_manager.memory_profiles.matching import resolve

store = FirestoreCatalog(client, project=project)
estimate = resolve(store.read_active(deployment_group), request=request)
gpu_bytes = estimate["estimatedGpuPeakBytes"]
rss_bytes = estimate["estimatedHostRssPeakBytes"]
```

## Selecting an estimate

Each template declares the family, structural key, GPU environment, common source runtime and allowed deployment policy.
Each workload range supplies both positive byte counts and pinned evidence. The two peaks can come from different
repetitions, workloads or compatible templates. For example, two ranges could have these measurements.

| Range | Process GPU peak | Worker RSS high-water mark |
| --- | ---: | ---: |
| A | 900 MiB | 1,500 MiB |
| B | 800 MiB | 2,100 MiB |

With `maximum`, the result is 900 MiB GPU and 2,100 MiB host RAM. The two peaks need not occur simultaneously.
`contributingRanges` lists each relevant range with both estimates and its manifest hashes. `evidenceRefs` contains
the corresponding bucket, object name, generation and SHA-256 digest. The producer's manifest identifies the
individual captures and repetitions behind the estimates.

- A family declares every workload parameter as `higher`, `lower` or `exact`. Ranges have inclusive joint bounds.
  A supplied workload must include effective values for all axes, including defaults. All modes reject a supplied
  workload outside coverage with `outside_profile_envelope`. Separate measurements of each axis cannot establish
  joint coverage.
- `first_containing` uses the first compatible range covering the entire workload, in catalog and then envelope order.
- `next_containing` requires a subsequent strictly broader range covering the *entire* first range. It takes the higher
  value for each metric across both ranges. If no such range exists, the lookup reports a coverage gap.
- `maximum` takes each maximum across all compatible ranges. Omitting the workload selects this mode automatically.
- The GPU claim must match exactly. Used-library versions match exactly unless a reviewed directional rule allows
  transfer. Denies win. Explicit ranges include prereleases, while same-minor patch operators exclude prereleases.
  Inference Models build and version coverage is observe-only by default. Gaps add a limitation. An explicit
  incompatibility, unknown execution behavior or unsupported process layout prevents matching.

These values are estimates for admission. RSS includes shared pages and can overstate the incremental cost of another
worker, especially with forkserver preloading. Decoding, concurrency and other serving differences can also make memory
use higher than measured. Neither estimate guarantees an upper bound. Never sum worker RSS peaks to calculate machine
usage. The serving layer accounts for observed capacity, outstanding reservations, margins and eviction. Deployment
settings stay outside template identity. A changed effective workload still requires coverage.

## Firestore

Install the `memory-profiles` extra. Pass an authenticated client and its explicit project to `FirestoreCatalog`.
Templates live under `memory_profile_templates/{id}/versions/{version}`. Catalogs embed bounded envelope and family
definitions and pin templates by content hash. Policies live under `memory_profile_policies/{id}`.

1. The producer validates capture integrity, package and runtime consistency, coverage and per-metric provenance. It
   stores immutable evidence in GCS. `stage(snapshot)` creates immutable Firestore objects and a draft in one transaction.
2. `mark_ready(id, approval=...)` requires an operator's review reference. Restrict writer credentials to authorized
   publication tooling.
3. `activate(..., expected_revision=...)` switches catalog and policy together with compare-and-swap.
4. `withdraw(id)` prevents future lookups. Restaging or marking ready cannot restore a withdrawn catalog.

Each lookup reads readiness, active revision and immutable definitions in a read-only transaction. Firestore object
hashes use sorted compact UTF-8 JSON. The manager checks the full template digest, including both peaks and each
manifest reference. Serving requires no GCS access or knowledge of profiler artifacts. The repository ships no active
catalog. Synthetic test fixtures must never be published as measurements.
