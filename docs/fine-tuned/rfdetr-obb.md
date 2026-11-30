# Native RF-DETR oriented object detection

This implementation adds the `oriented-object-detection` task for an exported
RF-DETR OBB model. It does not register the artifact as ordinary object detection.

## Artifact and geometry contract

The producer registers a standard RF-DETR ONNX package containing `weights.onnx`,
`class_names.txt`, and `inference_config.json`. The loader generates
`model_config.json` for its cache and offline loading. The registry identity is
architecture `rfdetr`, task `oriented-object-detection`, backend `onnx`, with model
variant `rfdetr-obb-preview-2xl`. The registry also accepts the producer's
`obb-detection` task alias; responses use `oriented-object-detection`.

The package's `inference_config.json` carries the class heading policy, frozen from
the model's dataset version at training: `"oriented_boxes": {"class_heading":
{"<class>": true | false}}`. It travels with every copy of the package, compiled TRT
packages included. Packages trained before it was written there take the policy from
the model metadata response's `orientedBoxMetadata` `classHeading` map, which
follows the model through cached and offline loads; when both are present they must
agree. A package with neither is refused: the runtime does not infer class heading
capability from the graph's heading head.

The graph emits raw `dets[B,Q,5]`, `labels[B,Q,C]`, and `heading[B,Q,4]` before
selection. `dets` contains normalized center and ordered side lengths, followed by
a clockwise-radian angle. `labels` contains class logits; output zero is background.
`class_names.txt` identifies output columns, and the package's standard
`class_names_operations` removes the background class. Response class IDs are
zero-based indices after that remapping, rather than COCO category IDs. Frozen
class heading policy is matched by class name. Zero-area padded query slots are
discarded before selection. Nonfinite graph values and missing heading outputs
are errors.

For a directed class, heading side `k` adds `k*pi/2` to the raw angle and swaps
width/height iff `k` is odd. This preserves the exact footprint and designates the
predicted front. Undirected classes retain the raw ordered rectangle axis.
No independent front vector is persisted.

The package declares the dataset version's resize, division by 255 and ImageNet
normalization. Oriented-box versions are resized to a square with Fit (black or
white edges) in or Fill (with center crop) in, so the declared resize is what the
training images went through:

- `letterbox` with `padding_value` 0 or 255 (Fit (black/white edges) in), or 114
  (no resize; the trainer's own letterbox). For an image of width `w`, height `h`
  and square model input size `S`, the runtime resizes to `round(w*S/max(w,h))` by
  `round(h*S/max(w,h))`, with each dimension at least one pixel, and pads to a
  centered square in the declared value. Pillow bilinear resizing and integer
  centered padding match the producer's training transform.
- `center-crop` (Fill (with center crop) in): no scaling; the image is centered on
  the `S` x `S` input, cut where larger and padded black where smaller, with the
  odd pixel on the right/bottom, as the version's crop.

Other resize modes change the aspect ratio, which a rotated rectangle cannot
follow, and are refused.

Rounding can make the realized width and height ratios differ. The inverse maps
centers using their respective ratios and ordered sides using the mean of those
two ratios, matching the training-target transform; angles remain unchanged.
The producer's current postprocessing uses a continuous max-side inverse.
Comparison with that postprocessing and validation against trained weights remain
pending. Roboflow static crop, grayscale and contrast preprocessing from
`inference_config.json` runs before model normalization. The inverse includes the
static-crop offset. Returned geometry remains floating point in original
input-image coordinates.

## Response and SDK

`POST /infer/oriented_object_detection` accepts the shared image/confidence request
fields. Each prediction contains `obb: [cx, cy, width, height, theta]`, `class_id`,
`class`, `confidence`, `heading`, and `detection_id`. The response includes
`task_type: "oriented-object-detection"` and frozen `class_heading` semantics.
Detection IDs use a fresh namespace for each input result, so repeated calls and
separate models produce distinct IDs. IDs remain stable through Workflow transport.
Bounding AABBs and corners are compatibility views derived from native geometry.

The current Inference SDK in API v1 mode routes the native task to this endpoint. It disables
client resizing for this task so a second rounded resize cannot alter the native
shape before the server's declared preprocessing. Select API v1 explicitly when connecting to a hosted URL that otherwise defaults to the legacy API v0 client; API v0 client downsizing is not part of the advertised native path.

## Workflows

`roboflow_core/roboflow_oriented_object_detection_model@v1` produces the separate
`oriented_object_detection_prediction` kind. Numeric confidence, class filtering,
row selection, row combination, dynamic crop offsets, original-coordinate output,
serialization, and `roboflow_core/oriented_box_visualization@v1` retain the ordered
footprint and class front. The visualization highlights the native front edge for
directed classes. NumPy and tensor carriers retain the same semantic fields.

Inside Workflows, ordered corners carry geometry/front through coordinate changes.
A general affine/perspective warp can produce a quadrilateral: serialization then
emits `geometry_type: "quadrilateral"` and ordered `corners`, without inventing an
OBB fit. Such results require an explicit rectangle-fit policy before use as native
rectangle annotations. Isotropic scaling and crop offsets preserve native tuples
without integer rounding.

The existing Detections Merge block fits a union AABB and is not compatible with
this native kind. Row combination concatenates detections without refitting them.
Query-language `DetectionsShift` and `DetectionsOffset` are also excluded and reject
native inputs at execution, because their geometry operations only update AABBs.
Opt-in `roboflow_core/detections_consensus@v2` compares native footprints using
rotated IoU and retains the highest-confidence contributor of the selected class,
including its ordered geometry, front and identity. It reuses v1 voting and class
selection, with configured confidence aggregation. Its geometry overlap code ports
Agis Kounelis's [PR #2420](https://github.com/roboflow/inference/pull/2420) at
`ee7fe5288255df1c8401877feda3ddaca0118eef`. Frozen class policies survive consensus
and combination, including empty outputs; incompatible policies or mixed tasks
raise errors. Ordinary tensor inputs remain unsupported by v2; v1 retains its
existing behavior.
Dataset writeback and annotation acceptance need the platform's native adapters and
workspace admission checks; ordinary AABB upload paths are not advertised for OBB.

## Validation and deployment matrix

| Target | Implementation and validation |
| --- | --- |
| Local CPU ONNX model package | Implemented; synthetic three-output ONNX fixtures use the standard producer package files and frozen class metadata; pinned producer letterbox pixels and target geometry tested across five image shapes |
| Server request consumer | Implemented; metadata retrieval, AutoModel loading, cache/offline reloads, native request lifecycle and original-coordinate response tested locally with synthetic fixtures |
| Current Inference SDK | Native route exercised through the request adapter and SDK with a synthetic ONNX fixture; its response passes native preview and evaluation parsers; no hosted request executed |
| Local Workflow model, transport and visualization | Implemented; NumPy/tensor semantic and coordinate tests |
| Query-language `DetectionsShift` / `DetectionsOffset` | Excluded; native NumPy/tensor inputs reject before geometry mutation |
| Hosted production serving | Requires compatible package releases, trained artifact registration and serving deployment; no hosted/cloud run claimed |
| ONNX Runtime CUDA and TensorRT execution providers | Implemented; the ONNX package runs on TensorRT, CUDA or CPU providers (environment selection, TensorRT FP16 engine cached in the package directory). On a trained 2XL export (1024 px, L4) CUDA and TensorRT match CPU within 0.24 px and 0.0005 rad |
| Compiled TRT packages (TRT compilation job) | Implemented; `RFDetrForOrientedObjectDetectionTRT` runs `engine.plan` with the shared native preprocessing and decoding. The compiler passes the model's frozen class heading policy to package verification and the local install. A trained 2XL export compiled to FP32/FP16 engines (L4) gives the ONNX detections within 0.21 px and 0.0012 rad |
| CoreML, OpenVINO, browser inferencejs | Excluded from this backend registration |
| Legacy `roboflow-python` `version.model` | Excluded; current Inference SDK support does not add legacy task dispatch |

Synthetic fixtures establish package and transport compatibility; they do not
establish trained-model accuracy or an end-to-end platform training run. No model
package release, cloud/GPU run, deployment or feature activation is part of these
local validation results. Existing authorized model reads remain independent
of the platform's default-off gate for new OBB authoring/jobs.

## Package and worker release gate

This feature is pending release. Its version numbers are set by the release PR
that publishes it, as for other changes; this branch keeps main's versions and
pins, and CI tests the checkout's packages. The first releases containing it are
required by these consumers:

| Distribution | Release | Consumer |
| --- | --- | --- |
| `inference-sdk` | first after `1.8.6` | Remote native task dispatch in Workflows and model evaluation |
| `inference-models` | first after `0.39.10` | Native RF-DETR ONNX/TRT registry/runtime |
| `roboflow-workflows` | first after `0.2.17` | Canonical native response entities, blocks and consensus v2 |
| `inference`, `inference-cpu`, `inference-gpu`, `inference-core` | first after `1.8.6` | HTTP server and model adapters |

### Build validation before release

Build candidate packages from the same reviewed checkout:

```bash
make create_pypi_sdk_wheel
(cd inference_models && uv build)
make download_fonts
(cd workflows && uv build --wheel --out-dir ../dist)
```

These commands produce local distributions without publishing them. Same-checkout
wheels can validate source compatibility and package isolation in a disposable
environment. They do not establish registry availability or make a committed
registry lock valid. The existing SDK and Models workflows also support manual
build-only validation; publishing is a separate release operation.

### Dependency order and release gates

SDK and Models changes must merge before their normal, separately approved
releases. Consumer pins and registry locks require those published dependencies.
With the existing registry-lock gates, this requires a merge boundary between the
SDK/Models changes and the Workflows/server consumer changes; the combined change
cannot satisfy that order by publishing from an unmerged branch. This dependency
order is required for release; no package publication or deployment is established
by the local build checks above.

1. Merge the SDK and Models changes, then release the SDK and Models
   through their existing release workflows after separate release approval.
   Verify the registry wheels' metadata and contents against the merged source.
2. Once those registry releases are verified, update the consumer pins and run
   `cd workflows && uv lock`. Verify the genuine generated registry lock and a
   fresh constrained installation before merging the consumer changes. Use the
   same-checkout Workflows wheel when testing its unpublished version; that
   installed-wheel check is separate from the registry-lock check. Update the
   Streamvision registry lock if its dependency graph requires it, and verify
   which Workflows release it actually selects.
   The Models project lock must also pass
   `cd inference_models && uv lock --check`. Local wheel overrides, fabricated
   hashes, and vendored wheels do not satisfy the registry-lock gate.
3. After the consumer changes merge, release Workflows through its
   existing workflow. Verify the registry wheel contains
   `core_steps/common/oriented_entities.py`, and verify clean ordinary server
   imports with the released dependency set. Workflows must be available before
   root distributions requiring its exact version become consumable.
4. Release the root packages after their consumer changes merge and build
   server images. `make create_wheels` builds the root release set, including the
   SDK; the root workflow handles the SDK upload separately. Every image gets the
   native OBB Models code from the released `inference-models` through its
   requirements pin. Verify installed model registration and a CPU ONNX fixture in
   actual deployed images and US/EU targets.
5. Deploy compatible serving and queue workers before enabling platform native
   producers. Native custom Auto Label jobs use direct HTTP and require no queue
   SDK/Supervision upgrade. Unavailable endpoints or non-native responses fail the
   job without an ordinary detection fallback. Native Workflow Auto Label
   admission is a separate unsupported path.

Before publication, a PyPI project owner must verify the project's Trusted
Publisher settings. The expected repository is `roboflow/inference`, with
`publish.pypi.yml` for SDK/root distributions,
`publish.pypi.inference_exp.yml` for Models, and
`publish.pypi.roboflow_workflows.yml` for Workflows. The workflow filename is part
of the trusted identity, and any configured environment or protection must match.
Private publisher settings have not been verified by the local checks. See
[PyPI's publisher setup](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).

Python Supervision's native parser/NMM feature is independent. Its development
version is outside the platform's existing `<0.31.0` cap; the server/Workflows
native carrier constructs compatible `Detections` directly and does not require
that upgrade. Existing ordinary/legacy task discriminators remain valid.
