# Estimate memory for one new model worker

A trusted serving adapter resolves the authorized package, normalizes effective inputs and selects the worker batch
limit. It uses this client only for a prospective load. The Models API owns storage, policy selection and matching.
Serving needs a read credential and the target project. The Python package requires no Firestore client.

```python
from inference_model_manager.memory_profiles.client import MemoryProfilesClient

# Set INFERENCE_MEMORY_TEMPLATE_PROJECT and INFERENCE_MEMORY_RESOLVER_TOKEN in the serving environment.
client = MemoryProfilesClient.from_env()
estimate = client.resolve(request, deployment_group="pilot", batch_limit=4)
gpu_bytes = estimate["estimatedGpuPeakBytes"]
rss_bytes = estimate["estimatedHostRssPeakBytes"]
```

Use a trusted deployment group and an authorized candidate. The client checks local authorization context
and sends only the registry project, family, structural facts, device, runtime and effective workload with the
deployment information. Model and package IDs, file hashes and labels stay outside the resolver request.
The response must echo the structural key. Authentication, provenance and evidence publication are separate.

RF-DETR Torch FP32 segmentation uses the standard dedicated-worker layout. Read verified package metadata before
loading weights. Always send actual dimensions, query count or `"default"`, and unremapped class count.
A measured structure may cover a smaller one on `higher_axes` enabled by both the template and deployment policy.
For `trainingResolution` each measured dimension must cover its target. Only explicit numeric `numQueries` and
`classSlots` can transfer. A default count only matches another default. All other fields match exactly.
The response echoes the requested key and reports larger measured values in each applicable range's
`structuralTransfer`. Check the assumption on held-out packages before enabling enforcement.
Publisher coverage uses the requested axes in place of deployment policy and returns `structural_transfer`.
Transferred coverage cannot establish a same-package measurement.

## What counts as coverage

- The family defines required execution fields, dependency probes, behavior keys and workload axes. The package
  and registered artifacts identify its spatial defaults. For static and dynamic inputs alike, preserve source
  dimensions and independent overrides. Unreviewed overrides cannot silently disappear from the effective workload.
- A complete known workload needs joint coverage, including the effective batch limit. Missing request context
  selects the maximum and still needs batch coverage. A preload cannot infer safety for arbitrary future inputs.
- The API prefers the family binding over the deployment default. Multiple policies
  can use the same measurements. Tightest coverage retains equal or incomparable minimal ranges. A broader policy
  requires an additional enclosing range. Maximum coverage may use separate witnesses for each resource.
- A deployment can declare its own workload envelope. Check the actual workload and effective batch against it.
  GPU SKU matching is the default. Transfer by compute capability or family needs both source and policy consent.
- `MemoryProfileError.fallback_allowed` is possible only for a policy-authorized missing template or device.
  Serving decides whether to use its configured floor and warn. Credential failures, invalid responses and
  known coverage gaps never grant fallback.

For example, measurements of 900 MiB GPU and 1,500 MiB RAM in one contributing range and 800 MiB GPU and
2,100 MiB RAM in another yield 900 MiB GPU and 2,100 MiB RAM. Both estimates describe one dedicated worker.
Peak RSS includes shared pages and may overstate incremental cost, especially with forkserver preloading.
Neither peak guarantees an upper bound. Never sum worker RSS peaks to calculate machine usage. Account for
observed capacity, outstanding reservations and margins locally. Sampled USS is diagnostic only.

## Publish incremental measurements

The [producer](https://github.com/roboflow/inference-memory-template-producer) validates captures, stores immutable
evidence and calls the staging API using a separate publisher credential. Register a new package, device or measured
range independently. Review and approve it by manifest hash. Use explicit supersession to replace existing evidence
or withdraw a template with a reason. The platform manages deployment policy separately. No catalog rebuild is needed.
