# Changelog

## Unreleased

### Added

- An `executorch` backend runs RF-DETR object detection from local ExecuTorch packages
  (`weights.pte`, plus `weights.ptd` when the program keeps data outside it). The program takes the
  same normalized input as the ONNX export, and the backend reuses the ONNX path's pre- and
  post-processing. Programs lowered to TensorRT, alone or with ExecuTorch's CUDA backend, run on
  NVIDIA GPUs, and XNNPACK programs run on the CPU. A program exported for one batch size runs larger
  batches in chunks. ExecuTorch is not a dependency of any extra: install
  `torch_tensorrt[executorch]>=2.15` for TensorRT programs or `executorch>=1.6` for XNNPACK programs
  in the same command as `inference-models` (ExecuTorch 1.6 pins `torch==2.15.0`).

## `0.45.2`

### Fixed

- EasyOCR (`EasyOCRTorch`) reads images that are a subclass of `np.ndarray`,
  such as shared-memory frames. Before, `easyocr` rejected them; the model now
  passes a plain array view of the same pixels (no copy).

## `0.45.1`

### Fixed

- SmolVLM's `prompt()` keeps an explicitly empty prompt and uses its default
  sentence only when the prompt is omitted.

- YOLOv5 instance segmentation models on the ONNX backend run when the ONNX graph
  has more than two outputs (exports that keep the raw detection-head outputs next
  to the predictions and the mask prototypes). The first two outputs are used.
  Before, every inference on such a model failed with
  `ValueError: too many values to unpack (expected 2)`.
- The SAM 2 and SAM 3 video trackers (`sam2video`, `sam3trackervideo`, `sam3video`) leave out of each mask the parts with less than 1% of the area of its largest part. For a frame or two a tracker can mark a few pixels far from the object, and a box measured around the mask then covered them too. The tracking itself does not change.
- `sam3video` measures `boxes` around the masks it returns. Before, a box was measured first and could cover pixels that the returned mask no longer has, because they were given to another object.

- A cached package whose `recommended_parameters` changed in the provider's metadata
  (for example after model evaluation) has its cached manifest updated on the next
  online load that fetches the provider's metadata, instead of failing with
  `CorruptedModelPackageError` until the cache is cleared. The package files are not
  downloaded again. A model whose dependency's manifest was refreshed this way records
  the dependency's new manifest identity, and stays loadable from the cache until then;
  the refreshed manifest keeps the hashes it was refreshed from
  (`refreshed_from_manifest_hashes`), and a dependency that changed
  in any other way, including one materialized again under the same package id, is
  still refused in caches this library maintains. A manifest published anew starts
  without a refresh history. Other differences from the published manifest are still
  refused, and the error names the changed fields.

- `AutoModel` accepts ONNX packages up to opset 23 on onnxruntime 1.23 and newer.
  Before, those versions were limited to opset 19, so packages with opset 20 to 23
  (for example `dinov3/vits16`) were rejected with `NoModelPackagesAvailableError`.

- `AutoModel` no longer selects ONNX packages with opset 23 on onnxruntime 1.22.
  That version supports opsets up to 22 and refuses to load them.

- A SAM 3 load that fails after its tracker was built no longer leaves CUDA bf16
  autocast on in the thread that ran it. Before, other models that later ran on
  that thread could run in bf16.

## `0.45.0`

### Added

- The Hugging Face streaming video tracker accepts a single pixel-space XYXY `box` with optional labeled points for the same object, or an exclusive binary `mask` matching the frame.
- DINOv3 ViT-S/16 (`dinov3/vits16`) pretrained image embedding ONNX packages,
  registered as `("dinov3", "embedding", "onnx")` and served by
  `PretrainedImageEmbeddingOnnx`. The vector is the CLS token of
  `last_hidden_state` (`dinov3-cls-token@v1`, 384 values). Preprocessing reads
  `DINOv3ViTImageProcessor` configs, with or without the `Fast` suffix, and
  rescales before resizing as that processor does. DINOv3 is under the
  [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md);
  a copy ships as `LICENSE.DINOv3.txt`. The graph uses ONNX opset 20, so
  `AutoModel` loads the registered package only with onnxruntime 1.17 to 1.22,
  the versions its opset table lists.

### Fixed

- SAM3 `segment_with_text_prompts` raises `ModelInputError` when a box prompt does not
  have exactly one label per box. Before, boxes without labels failed with an
  `AssertionError`, which the server answered with 500 instead of 400.

- SAM3 `segment_with_visual_prompts` raises `ModelInputError` when it is given
  `embeddings` without image features (`embeddings.embeddings` is `None`, as returned
  with `return_embeddings=False`). Before, the call failed inside the model.

- `AutoModel.from_pretrained(..., allow_vllm_proxy=True)` with `VLLM_PROXY_ENABLED`
  set runs the same model access hooks as a regular load when the model is served
  through the vLLM proxy (alias and dependency discovery, package access granted,
  model loaded; access forbidden on an authorisation failure).

- The vLLM proxy honours `model_package_id`; before, the pin was ignored on the
  proxy path. Only the requested package is considered, also when the proxy
  registers an adapter again after vLLM lost it. A pin to a package that the proxy
  cannot serve (not a Hugging Face package) raises `NotServableOnVLLMError`. A pin
  to a package id the model does not have goes through the regular package
  selection. For the served base model itself the proxy selects no package, so a
  pin to one of its packages changes nothing.

- `Qwen25VLHF.prompt` now applies `pre_processing_overrides`; they were previously
  passed under a wrong keyword and ignored.

- SAM image embedding cache keys now include the image shape and dtype, so two
  images with the same bytes but different shapes no longer share cached
  embeddings.

- SAM2, SAM3 and OWLv2 image cache keys now include the image shape and dtype as
  well, so equal bytes with a different shape or dtype no longer share cached
  embeddings or reference features.

- SAM and SAM2 raise `ModelInputError` when a prompt given as a nested list cannot
  be converted into an array because its rows differ in length; SAM also when a
  `mask_input` list contains values that cannot be converted to `float32`. Before,
  numpy's `ValueError` or `TypeError` escaped. `ModelInputError` is not a
  `ValueError`: code that caught `ValueError` for such a prompt must catch
  `ModelInputError`.

- The vLLM proxy reuses a patched LoRA adapter from its cache only when the
  adapter's `patch_report.json` still matches the deployment: the LoRA rank is
  within `VLLM_MAX_LORA_RANK`, the key template equals `VLLM_ADAPTER_KEY_TEMPLATE`,
  a declared base model matches the served base, and a DoRA source was patched
  under the current `VLLM_DORA_POLICY`. Otherwise, and when the report is missing
  or malformed, the adapter goes through preparation again: source files are
  downloaded as needed and patched, or the adapter is refused when the current
  settings forbid it. Before, a patched adapter was reused whenever its files
  were present. An adapter that a running vLLM engine already holds under the
  same name is not replaced.

- The wheel now ships the licence files of every bundled model, and the `torch-cu126` extra pins `Mako>=1.4.2`.

- When every model package fails to load, `ModelPackageAlternativesExhaustedError`
  still lists the error of each package in `alternatives_errors`, but those errors
  (and their causes) no longer carry tracebacks. Before, the frames of a failed load
  stayed alive with the error and held the partly built model; a failed load of a
  model that did not fit the GPU left its GPU memory in use, and later loads failed
  until the process restarted.

### Changed

- `AutoModel.from_pretrained(..., allow_vllm_proxy=True)` with `VLLM_PROXY_ENABLED`
  set consults the auto-resolution cache before it fetches the model metadata (the
  offline warm-up pre-fetch still comes first), under a cache key of its own.
  Resolution-cache entries written without the proxy do not match these requests: a
  regular load that succeeds writes an entry under the new key, and the old entry
  stays. Models served through the proxy are not written to the cache.
  
 
- Loading a newly downloaded package no longer reads each shared blob a second
  time when its MD5 was already checked during the download. A blob found on disk
  is still read and checked. `download_files_to_directory` and
  `safe_download_file` take a new optional `on_file_verified` callback, called with
  the final path of each file whose MD5 was checked while it was downloaded.
  

## `0.44.0`

### Added

- TRT compiler (`inference enterprise inference-compiler compile-model`):
  - FP16 engines on TensorRT 11. TensorRT 11 has no FP16 builder flag, so the compiler converts the ONNX graph to FP16 with `onnxconverter-common` before parsing it. Inputs and outputs stay FP32. On TensorRT 10 the builder flag is used as before.
  - `--verification-config <file.json>` runs the ONNX model and every compiled engine on the images from the file and compares their predictions with the tolerances from the file. An engine outside the tolerance fails the command and is neither installed nor uploaded. See [TRT compilation](getting-started/trt-compilation.md).
  - `--no-platform-registration` compiles, verifies and installs locally without writing anything to the Roboflow platform.
  - A failed compilation inside the container now fails the host command. Before, the host command exited with code 0.
- CUDA 13 extras for Python 3.14: `onnx-cu13` (`onnxruntime-gpu>=1.27.0,<1.30.0`, the CUDA 13 builds on PyPI), `trt11-cu13` and `trt11-cu13-runtime` (`tensorrt-cu13` packages, `>=11.1.0,<12.0.0`). Use them with `torch-cu130`. On Python 3.11-3.13 they install no ONNX Runtime and no TensorRT. Do not combine `trt11-cu13` with `trt11`: both ship the `tensorrt` module. Registry TensorRT engines are built by TensorRT 10 for CUDA 12; only forward-compatible ones are eligible, and loading them under CUDA 13 is not validated yet.

### Changed

- RF-DETR `triton-universal-v1` preprocessing accepts a batch whose images have
  different source dimensions, for example frames from cameras of different
  resolutions. Such a batch previously used the base CPU preprocessor for every
  image. The preprocessor keeps one set of staging buffers per source shape, bounded
  by the new `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES` (default `4`)
  and by `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS` across the
  distinct shapes of a batch. Batches beyond either limit use the fallback as before,
  and each image yields the same tensor as when it is preprocessed alone.
- `torch` is limited to versions below 2.16.0. PyTorch 2.16 removed `torch.jit.load`
  and `torch.jit.script`, so TorchScript model packages cannot be loaded with it.

### Fixed

- YOLACT ONNX packages load on `onnxruntime` 1.28.0 and newer. These packages come from an opset 9 export whose `Upsample` scales are `float32(output_size / input_size)`. For some sizes that value is slightly below the exact ratio (18 × `float32(35 / 18)` is 34.9999995). The ONNX Runtime kernel multiplies in float32 and gets 35; shape inference in 1.28.0+ gets 34 and failed the load with `ShapeInferenceError` on node `Add_244`. The loader now loads the file as it is and, only when ONNX Runtime refuses it with that error, moves such a scale up by one float32 step in memory and loads the repaired model. Runtimes that load the file (`onnxruntime` below 1.28.0) keep their outputs unchanged; on 1.28.0+ the outputs of the test package differ from 1.27.0 by at most 7e-6. The `onnx-cpu` bound (`<1.28.0`) is not changed here.
- RF-DETR `triton-universal-v1` preprocessing allocates its output on the
  preprocessing CUDA stream. Before, a `uint8` batch could be written to memory that
  had just been freed on the caller's stream and was still in use there. When batches
  ran in parallel and the images were decoded on the GPU, some of them returned no
  detections or wrong ones.
- RF-DETR Atto, Femto and Pico Torch packages and standalone checkpoints now load
  the learned position grid from the weights when its size differs from the input patch grid.
- `get_driver_version()` reads the driver version from NVML when
  `/proc/driver/nvidia/version` is missing on a host that is not a Jetson (WSL2,
  native Windows). Before, it returned `None` there. The driver version is part of
  the auto-negotiation hash, so on those hosts each cached auto-resolution misses
  once after the upgrade. Local TRT packages compiled earlier on such hosts carry
  `driverVersion: "None"`; they are still skipped and must be recompiled.
- With `allow_untrusted_packages=True`, `AutoModel.from_pretrained` skips an
  auto-resolution cache entry when a local TRT package of the same model was
  installed after the entry was created. Before, a package compiled after the first
  load stayed unused until the entry expired (24 hours by default). The full
  resolution replaces the entry, so the skip happens once.
- RF-DETR instance segmentation, keypoint detection and semantic segmentation
  preprocessing reads a `uint8` image tensor whose first dimension is 3 as
  channel-first, whatever its last dimension. Channel-first tensors 1, 3 or 4
  pixels wide were read as channel-last: 1 pixel failed with `TypeError: Cannot
  handle this data type: (1, 1, 1), |u1`, 4 pixels failed with a `RuntimeError`
  in normalization, and 3 pixels gave a result computed from wrong pixels. A
  channel-last `uint8` tensor that is 3 pixels high is now read as channel-first;
  pass such an image as a numpy array.

## `0.43.0`

### Changed

- With `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_ENABLED=True`, RF-DETR TensorRT
  instance segmentation (`RFDetrForInstanceSegmentationTRT`) runs its Triton
  preprocessing fast path for CUDA `uint8` image tensors (CHW or HWC, including
  non-contiguous views) as well as numpy images, through
  `UniversalFastPreprocessRuntime`. Images larger than
  `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS` or
  `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION` take the
  reference path. Each preprocessed tensor carries its own readiness event
  instead of one event shared by the model.

### Added

- FastPlateOCR v2 global license plate readers (`fast-plate-ocr/xs-v2-global`,
  `fast-plate-ocr/s-v2-global`), registered as
  `("fast-plate-ocr", "text-only-ocr", "onnx" | "trt")` and served by
  `FastPlateOCROnnx` and `FastPlateOCRTRT`. Packages hold the unmodified
  upstream graph as `weights.onnx` (or a compiled `engine.plan` with an optional
  `trt_config.json`), the upstream `plate_config.yaml` and the MIT `LICENSE.txt`.
  `infer` returns one plate string per crop. `recognize_plates` adds optional
  per-slot `char_probs`, `region` and `region_prob`. Both backends share the
  upstream pre-processing and decoding. Without `quantization` or
  `model_package_id` it loads FP32 packages and ONNX Runtime TensorRT builds
  FP32 engines; models declare such defaults in
  `REGISTERED_DEFAULT_QUANTIZATION`. See [FastPlateOCR](models/fast-plate-ocr.md).

- Python 3.14 support (`requires-python` is now `>=3.11,<3.15`). The `pycuda` and TensorRT pins below are gated on `python_version >= '3.14'`, so they resolve as before on Python 3.11-3.13. `uv.lock` keeps the previous versions for Python 3.11-3.13, with one exception that was never installable: `onnx-cu12` on Linux aarch64 (`onnxruntime-gpu` has no aarch64 wheels).
  - `onnxruntime` (`onnx-cpu`) is now `>=1.15.1,<1.28.0` (was `<1.23.0`) and `onnxruntime-gpu` (`onnx-cu12`) is `>=1.17.0,<1.27.0` (was `<1.23.0`) on every Python version. 1.24.1 is the first release with Python 3.14 wheels. The PyPI `onnxruntime-gpu` wheel is a CUDA 12.8 build for 1.24.1-1.26.x and a CUDA 13 build from 1.27.0 on. `onnxruntime` 1.28.0 and newer fail to load YOLACT ONNX packages (`ShapeInferenceError` on node `Add_244`). Installs without the lockfile can now pick these releases on Python 3.11-3.13 too.
  - `scikit-image` is now `>=0.24.0,<0.27.0` (was `<0.26.0`) and `pybase64` is `>=1.0.0,<2.0.0` (was `~=1.0.0`) on every Python version. Python 3.14 wheels start at `scikit-image` 0.26.0 and `pybase64` 1.4.2, so installs without the lockfile can now pick those releases on Python 3.11-3.13 too.
  - `pycuda>=2026.1,<2027.0.0` on Python 3.14 in every GPU extra. `pycuda` 2025.x builds against `numpy<2.3`, which has no Python 3.14 wheels.
  - PyTorch: use `torch-cpu`, `torch-cu126`, `torch-cu128` or `torch-cu130`. The `torch-cu118` and `torch-cu124` indexes stop before torch 2.9, the first release with Python 3.14 wheels. `uv.lock` still records those two extras for Python 3.14, so `uv sync --locked` is not supported on Python 3.14 yet.
  - TensorRT: NVIDIA publishes Python 3.14 bindings from TensorRT 11.1 on, none for TensorRT 10. Use the new `trt11` extra on Python 3.14.
- `trt11` and `trt11-runtime` extras: TensorRT 11 (`>=11.1.0,<12.0.0` for the meta-package, the bindings and the libs), for Python 3.14 only. On Python 3.11-3.13 they install no TensorRT. Of the engines built by TensorRT 10, only forward-compatible ones are eligible under TensorRT 11; running them there is not validated yet.

### Fixed

- The `trt10` and `trt10-runtime` extras now bound `tensorrt-cu12-bindings`, `tensorrt-cu12-libs` and their `lean` variants to `>=10.0.0,<11.0.0`. Before, only the meta-package was bound, so a `uv` install of this project without the lockfile (as GPU CI does) paired a TensorRT 10 meta-package with TensorRT 11 bindings and libs. Installs from `uv.lock` are not affected: they stay on 10.12.0.36.
- The `trt10`, `trt10-runtime` and `trt10-serving` extras install TensorRT only on Python < 3.14. Use `trt11` on Python 3.14.
- With the flag on, a BGR network called with `input_color_format=None` takes
  the reference path. The previous fast path skipped the channel swap the
  reference path applies, so the two paths returned different results.
- With the flag on, concurrent callers of one `RFDetrForInstanceSegmentationTRT`
  no longer share a three-slot output ring and a single readiness event, which
  could hand a request another request's buffer or make it wait on another
  request's event.
- `SAM2Video` and `SAM3TrackerVideo` no longer keep the image and the model outputs of every
  tracked frame. They used about 3.4 MiB of GPU memory per object and 5.8 MiB of host memory per
  frame with SAM3, so long videos ran out of memory. They now keep only the recent frames that
  the model reads, according to its config, and the prompted frames. Masks are unchanged.

## `0.42.0`

### Added

- Pretrained image embeddings for DINOv2 (`dinov2/small`) and SigLIP2
  (`siglip2/base-patch16-224`) ONNX packages, registered as
  `("dinov2" | "siglip2", "embedding", "onnx")` and served by
  `PretrainedImageEmbeddingOnnx`. A package holds `model.onnx` (with an optional
  `model.onnx_data` sidecar), the verbatim Hugging Face `preprocessor_config.json`
  and an `embedding_config.json` naming the output and token that hold the vector.
  Embeddings are raw float32 `feature_vector`s, and `get_embedding_info()` reports
  their feature definition and the effective preprocessing; the
  `image_embeddings` capability accepts these packages.
- `ClipOnnx` and `ClipTorch` describe their image embeddings:
  `get_embedding_info()` reports raw `clip-image-embeds@v1` feature vectors and,
  under `preprocessing`, the resize, center crop and normalization that
  `embed_images` applies. Embedding outputs are unchanged.

### Changed

- Dropped Python 3.10 support after interpreter EOL.
- The JetPack 6 extras raise the NumPy requirement on Python 3.12 from
  `<2.0` to `>=2.1,<2.4`. The previous
  Python 3.10 wheel index was removed. Bare-metal installs must supply compatible
  [Orin CUDA wheels](getting-started/installation.md#jetpack-62-on-orin-cuda-126) alongside the extras.
- Security maintenance, no functional change in the package code. Dependency floors move to the first release that fixes each advisory and the lockfile is refreshed to match:
  - `filelock>=4.2.1,<5.0.0` (was `>=3.20.3,<5.0.0`): GHSA-v4x8-3wr5-3wq8 (`ReadWriteLock` overwrites or unlinks files through a planted symlink or journal file), GHSA-69hj-f68j-2879 (`UnixFileLock` truncates and chmods a file another user links onto the lock path), GHSA-fq56-3cx3-fjxp and GHSA-rfpc-qcw5-3pc4 (`SoftFileLock` admits two holders), GHSA-j8f7-rjxc-mr56, GHSA-cwqr-hh33-gh44, GHSA-8mx5-7m5m-r77g, GHSA-9vhv-jxww-xfm5 and GHSA-567q-5qvw-pf92. Lockfile: 3.29.0 -> 4.3.2 (major version).
  - `hydra-core>=1.3.8` (was `>=1.3.7`): GHSA-wf6j-7hvr-gr93, the legacy target blacklist allowed unsafe PyYAML loading in `hydra.utils.instantiate()` (code execution). Lockfile: 1.3.7 -> 1.3.8.
  - `mistune>=3.3.4,<4.0.0` (was `>=3.3.3,<4.0.0`) in the `docs` group: GHSA-phmp-hrw4-r36r and GHSA-ww7q-mxrj-5ffg, quadratic-time parsing of links and inline images. Lockfile: 3.3.3 -> 3.3.4.
  - `soupsieve>=4.0.0,<5.0.0` (was `>=2.8.4,<3.0.0`) in the `docs` group: GHSA-mmhr-3c5m-f64f (polynomial-time descendant combinator), GHSA-6655-6qjp-jx7x (exponential ReDoS in selector compilation), GHSA-7g44-g9rc-x53w (uncontrolled recursion in the CSS parser) and GHSA-4j63-6c4x-wfg4 (quadratic-time sibling combinator inside `:has()`). Lockfile: 2.9 -> 4.1.4.
  - `tornado>=6.6.1` (was `>=6.5.10`) in the `docs` group: GHSA-pcg2-g6cj-q92c (quadratic CPU use on folded HTTP headers), GHSA-r4j5-9xpp-3985 (event loop blocking on chunked bodies), GHSA-pw9p-v7r6-gx4p and GHSA-5cjw-f85j-cv6r (open redirects). Lockfile: 6.5.10 -> 6.6.2.
- The `docs` extra installs `nbconvert`, `mkdocs-jupyter` and `soupsieve` only on Python 3.11.5 and newer, because `soupsieve` 4 does not support Python 3.11.0-3.11.4. On those interpreters the extra installs without the notebook tooling.
- **Operator warning: `filelock` 4 fails in two setups where `filelock` 3 worked.** Both raise `PermissionError` (`EACCES`), and model loading and downloads do not catch it, so the operation fails instead of waiting for the lock.
  - Lock file in a sticky directory (mode `1777`, such as `/tmp`) that is owned by a user other than the current user and the directory owner. The default lock paths are not affected: they sit in subdirectories of `MODEL_CACHE_DIR`. Affected: a download whose target directory is itself sticky (the downloader puts `.<file>.lock` beside the target), and a shared cache directory created with mode `1777` and used by containers that run as different users. Use a directory without the sticky bit, or run every writer as the same user.
  - Model cache on a filesystem without `flock` support (`ENOSYS`, for example Lustre mounted with `noflock` or some FUSE daemons) where new files get group or other write bits (forced mount file mode, default ACLs) and atomic rename-exchange is not supported. `filelock` 3 silently switched to a soft lock there. Mount with `flock` support, or make new files in the cache private to the owner.

### Fixed

- OWLv2 (`OWLv2HF`) raises `ModelInputError` that names each text query longer than the text
  encoder limit (16 tokens for the released checkpoints). Such queries previously failed in the
  tokenizer with an unrelated tensor error.
- OWLv2 (`OWLv2HF`) text-query inference accepts `input_color_format`. With `"bgr"`, `infer`
  converts the images to RGB before the processor reads them. Servers that declare the colour
  order of decoded images previously sent BGR arrays that the model read as RGB. The default
  (`None`) keeps the previous behaviour, and the reference-example methods are unchanged.

## `0.41.0`

### Added

- RF-DETR oriented object detection (preview, RF-DETR 2X Large): task `oriented-object-detection` (also registered
  as `obb-detection`, the training task name) for the `onnx` and `trt` backends, as
  `RFDetrForOrientedObjectDetectionONNX` and `RFDetrForOrientedObjectDetectionTRT`. They return
  `[cx, cy, width, height, theta]` boxes in original-image pixels (clockwise radians), with each class's front
  along the box's +x axis where the class has one. Preprocessing follows the package's declared `letterbox` or
  `center-crop` resize; other resize modes are refused. As for the other models, NumPy images are BGR and tensors
  RGB unless `input_color_format` says otherwise. The ONNX model runs on the TensorRT, CUDA or CPU execution
  provider. See the [model page](models/rfdetr-oriented-object-detection.md).
- `ObjectDetectionModelWithOrientedBoxes`: base class for models that predict rotated boxes. It is not an
  `ObjectDetectionModel`, so code that expects axis-aligned `Detections` does not pick such a model up.
- `OrientedDetections`: the prediction of those models. It stores `obb`, `class_id`, `confidence` and an optional
  `heading` flag per box (the box's +x axis points to the object's front); `xyxyxyxy` (ordered corners) and `xyxy`
  (axis-aligned bounds) are derived from `obb`. `to_supervision()` puts the corners, `obb` and `heading` in `data`.
- `oriented_boxes.class_heading` in a package's `inference_config.json`: the RF-DETR oriented-box model's class
  heading policy (which classes have a front), frozen at training. Each `OrientedDetections` of that model carries
  it in `image_metadata["class_heading"]`.

## `0.40.2`

### Added

- `ONNXRUNTIME_INTRA_OP_NUM_THREADS` and `ONNXRUNTIME_ALLOW_SPINNING` set the
  intra-op thread count and busy-waiting of every ONNX model session. By default
  each session starts one thread per physical core and those threads spin, so
  several models running on the CPU in one process oversubscribe it. Unset, both
  keep onnxruntime's defaults. All ONNX model loaders now create their sessions
  through `create_onnx_inference_session`, which applies them.

## `0.40.0`

### Added

- `get_action_recognition_contract(model_id, api_key=...)` returns an
  `ActionRecognitionContract` (class names, `VideoSampling`, confidence and
  observed-duration support, span convention and frame storage transform)
  without downloading weights. It suits clients that window video themselves
  and run the model elsewhere, such as the Action Recognition Model workflow
  block under REMOTE execution.
- `ActionRecognitionModel.contract_from_package(package_dir)` and
  `ActionRecognitionModel.contract_files`. V-JEPA 2.1 and Cosmos3 Edge action
  recognition implement them, and their loaders read the package through the
  same code. Other subclasses raise `ModelImplementationNotFoundError`.
- `ActionRecognitionModel.end_exclusive_spans` states whether predictions use
  half-open spans. V-JEPA 2.1 sets it.

### Fixed

- Retry a Roboflow artifact download once after HTTP 403 by refreshing its signed
  URL, including through `SECURE_GATEWAY`, while preserving the selected package
  contract and cached files.

## `0.39.10`

### Added

- [ConvNeXt](https://arxiv.org/abs/2201.03545) classifiers trained on the Roboflow
  platform, single-label and multi-label, with their own default confidence
  (`INFERENCE_MODELS_CONVNEXT_DEFAULT_CONFIDENCE`). ONNX and PyTorch packages
  also support image embeddings. See the
  [model page](models/convnext-classification.md).
- The PyTorch backend loads RF-DETR Atto, Femto and Pico (`rfdetr-atto`, `rfdetr-femto`,
  `rfdetr-pico`), the PE-Core-T sizes fine-tuned on the Roboflow platform. Their `torch-dynamic`
  packages previously failed with `CorruptedModelPackageError`. The new encoder is a timm
  `vit_pe_core_tiny_patch16_384` trunk with windowed rotary attention; it needs `timm>=1.0.18`
  and raises `MissingDependencyError` with an older timm. Inputs other than the trained size
  work as for the DINOv2 sizes. Models fine-tuned at another resolution store a
  `resolution // patch_size` position-embedding grid, as in training, and checkpoints saved by
  `rfdetr_plus` (without the unused CLIP head) load as well as platform checkpoints.
- The Torch RF-DETR object-detection and instance-segmentation loaders
  (`RFDetrForObjectDetectionTorch.from_pretrained` and
  `RFDetrForInstanceSegmentationTorch.from_pretrained`) accept an optional
  `num_queries` in `model_type.json` and build the network with that decoder
  query count. Packages trained with a non-default `num_queries`, which failed
  with `size mismatch for query_feat.weight`, now load; packages without the key
  keep the variant default. A malformed value (not an integer, a bool, or less
  than 1) raises `CorruptedModelPackageError`.

### Changed

- `VLLMConnectionError` (vLLM proxy backend) carries a `status_code`: `504` when
  the vLLM sidecar does not answer within `VLLM_REQUEST_TIMEOUT_S`, `503` when
  the connection cannot be established or is dropped. Hosting servers read it to
  tag usage rows with `error_status_code` and to answer with that status instead
  of a generic `500`, also when the failure happens while a model loads (a
  fine-tuned model registers its LoRA adapter with the sidecar on first use).
  The exception type and message are unchanged, and the constructor still takes
  `help_url`; `status_code` is keyword-only.
- Clients that retry `503` and `504` now retry these failures. `inference_sdk`
  makes up to 3 attempts, so a sidecar that keeps timing out holds a caller for
  up to 3 × `VLLM_REQUEST_TIMEOUT_S` (6 minutes at the default 120 s) where the
  former `500` failed after one attempt. Lower `VLLM_REQUEST_TIMEOUT_S` where
  that wait is too long.
- `filelock` 4 is allowed (`filelock>=3.20.3,<5.0.0`), so `inference-models` can be
  installed next to packages that need it, such as Torch-TensorRT 2.15
  (`filelock>=4.2.1`). filelock 4.0 changed only `SoftReadWriteLock`;
  `inference-models` uses `FileLock`.

### Fixed

- Loading a TensorRT engine while other threads run TensorRT models no longer
  freezes the whole process. Engines are deserialized with TensorRT's built-in
  logger instead of a Python one, so a TensorRT call never waits for the GIL.
  TensorRT runtime messages now go to the process output, and a corrupted engine
  error points there instead of embedding them.

## `0.39.9`

### Changed

- Pillow 13 is required on Python 3.11 and newer (`pillow>=13.0.0,<14.0.0`), so
  installs pick up its security fixes. Python 3.10 keeps `pillow>=12.3.0,<13.0.0`,
  because Pillow 13 does not support it.
- Python 3.10 is deprecated and planned for removal in inference 1.10.0. It stays
  on Pillow 12.3, which lacks the Pillow 13 security fixes; move to Python 3.11 or
  newer.

### Fixed

- RF-DETR pre-processing keeps Pillow's horizontal-first resize order. Pillow 13
  runs the vertical pass first when height shrinks far more than width, which
  changed 8-bit rounding and shifted predicted boxes.
- RF-DETR ONNX models with static input shapes (object detection, instance
  segmentation, semantic segmentation and keypoints) no longer run out of GPU
  memory at high input resolution on the CUDA execution provider. When
  `CUDAExecutionProvider` is the first provider, the loader rewrites each unmasked
  exported `MatMul -> Softmax -> MatMul` attention block into ONNX Runtime's
  `com.microsoft.MultiHeadAttention` op, which runs a memory-efficient CUDA kernel
  instead of building the full attention score tensor. The rewritten model is
  cached in an `attention_fusion/` directory inside the model package and reused
  on later loads. Other provider lists, models without a matching block, and a
  fusion that fails (logged as a warning) load the original model.

## `0.39.8`

### Fixed

- Pre-processing casts integer images to `torch.float32` before dividing by
  `scaling_factor` in the stretch, center-crop and fit-longer-edge paths (numpy,
  tensor and list inputs, and the letterbox batch). Integer division returned
  `torch.get_default_dtype()`, so a process whose default dtype had been left at
  `torch.bfloat16` sent bfloat16 inputs to ONNX models, which failed with
  `ModelRuntimeError: model requires the input type to be torch.float32`.
- RF-DETR pre-processing builds its numpy-path input tensor in `torch.float32`
  instead of `TF.to_tensor`'s default dtype. With the default left at
  `torch.bfloat16`, RF-DETR models were fed bfloat16-rounded inputs and returned
  lower-precision predictions without raising an error.
- Hugging Face model loads run inside a process-wide lock
  (`torch_default_dtype_lock()` in `inference_models.models.common.torch`).
  transformers' `from_pretrained` sets the process-global default dtype while it
  builds a model and restores it afterwards. That is not thread-safe, and
  overlapping loads (for example several bfloat16 VLMs loaded at once) could leave
  the default stuck at `torch.bfloat16` for the rest of the process.
- `AutoModel` loads check the default dtype after each model is built. If it is not
  `torch.float32`, they log a warning naming the model and reset it.
  `ModelManager` does not perform an additional reset after arbitrary model loads:
  legacy Hugging Face loaders do not acquire the shared dtype lock, so another
  model finishing could otherwise reset their temporary dtype mid-construction.
  Legacy loader locking and recovery remain a follow-up.

## `0.39.7`

### Fixed

- TensorRT CUDA graph capture and replay wait on the caller's CUDA stream and
  record the input tensor on the graph stream before copying or executing it.
  Previously, an input still being produced on the caller stream without a
  tensor readiness event (RF-DETR tracker-based preprocessing, batch padding)
  could be read too early and yield predictions for stale input when CUDA
  graphs were enabled.

### Changed

- `FILE_LOCK_ACQUIRE_TIMEOUT` (`INFERENCE_MODELS_FILE_LOCK_ACQUIRE_TIMEOUT`) defaults to
  600 seconds instead of 20, so a model whose weights package is being downloaded by
  another process waits for that download instead of failing on the package
  materialization lock.

## `0.39.6`

### Changed

- Security maintenance release, no functional change. Dependency floors move to the first release that fixes each advisory and the lockfile is refreshed to match:
  - `GitPython>=3.2.1` (was `>=3.1.59`): GHSA-83vg-56qc-22m7, a submodule `.git` path was validated only after cloning into it (remote code execution). Lockfile: 3.1.62 -> 3.2.1.
  - `onnx>=1.22.0` (was `>=1.21.0`) in every `onnx-*` extra: GHSA-hwpq-hmq9-wj77 (null dereference in the Upsample version-converter adapter) and GHSA-p893-rvq9-2xf9 (heap over-read in the Gemm version-converter adapter). Lockfile: 1.21.0 -> 1.23.2.
  - `setuptools>=84.1.0` (was `>=83.0.0`): GHSA-xmj3-9gf7-h52w, Windows path escape through `namespace_packages.txt` during legacy wheel installation. Lockfile: 83.0.0 -> 84.2.1.
  - `nbconvert>=7.17.2` (was `>=7.17.1`) in the `docs` group: GHSA-pjvx-prjx-h659, arbitrary file write through cell output filenames when exporting to Markdown. Lockfile: 7.17.1 -> 7.17.2.

## `0.39.5`

### Added

- Anomaly detection models put `anomaly_scale` in `images_metadata[i]`, next to `anomaly_score`, `anomaly_threshold` and `is_anomalous`, so a caller can re-decide against its own threshold with the same rule.
- `RoboflowModelMetadata.model_latency_ms` exposes the registry's `modelLatencyMs`.
  A non-numeric value is read as `None` instead of failing the metadata parse.
- `SAM3Torch.segment_with_visual_prompts(...)` accepts `mask_format="rle"` to return
  COCO RLE dictionaries (`masks`, `scores`) instead of dense `SAM3Prediction` objects;
  the default stays `"dense"`.
- `SAM3Torch.embed_images(..., return_embeddings=False)` populates the embeddings cache
  without returning the embedding tensors (`SAM3ImageEmbeddings.embeddings` is `None`).
- A `vllm` backend proxies Qwen3-VL, Qwen3.5 and Qwen3.8 VLM requests to a vLLM HTTP
  sidecar and registers LoRA adapters there. It is selected only when the caller passes
  `AutoModel.from_pretrained(..., allow_vllm_proxy=True)` and `VLLM_PROXY_ENABLED` is set;
  without the argument, loading is unchanged. The `VLLM_*` settings are validated by
  `validate_vllm_proxy_settings()` only when the proxy is selected, so an invalid value never
  breaks importing the package or other loads.
- `AutoModel.from_pretrained(..., preloaded_model_dependencies=...)` reuses already loaded
  dependency models (validated against the dependency's model id and package id) instead
  of loading them again. `AutoModel.from_pretrained(..., disabled_backends=...)` excludes
  backends from auto-negotiation; the `DISABLED_INFERENCE_MODELS_BACKENDS` environment
  variable is exposed as `configuration.DISABLED_INFERENCE_MODELS_BACKENDS` but is not
  applied unless passed; listing `"disabled_backends"` in `forwarded_kwargs` applies the
  exclusions to dependency models too. Both parameters are keyword-only and default to the
  previous behaviour.
- `ModelPackageMetadata.memory_profile` carries the package's `MemoryProfile` (peak VRAM
  per batch size, `vram_for_batch(...)`) from the Roboflow API. A malformed profile is
  replaced with an empty one and never rejects the package.
- `InstanceSegmentationModel.max_batch_size` reports the model's batch limit.
- SAM and SAM2 accept plain Python lists for point, label, box and mask prompts.
- OWLv2 `infer_from_reference_examples(...)` accepts reference examples as dictionaries.

### Changed

- TensorRT models fall back to `tensorrt_lean` when `tensorrt` is not installed.
- Boolean environment variables also accept `1/0`, `t/f`, `yes/no`, `y/n`, `on/off` and
  surrounding whitespace. An empty value is still rejected.

### Fixed

- SAM3 `embed_images`, `segment_with_visual_prompts` and
  `segment_with_text_prompts` accept `input_color_format`. With `"bgr"` the
  image channels are reversed before inference; the default keeps treating
  inputs as RGB.
- GLM-OCR table recognition sent the formula-recognition prompt.

### Changed

- Anomaly detection (PatchCore, FoundAD): `is_anomalous` and `class_id` are decided by the request `confidence` — `sigmoid((anomaly_score - anomaly_threshold) / anomaly_scale) >= confidence` — instead of always `anomaly_score >= anomaly_threshold`. `post_process(..., confidence=...)` accepts a number in `[0, 1]`, `"best"` (the model-eval recommendation through `recommended_parameters`, which both models now accept at load) or `"default"` (0.5, the calibrated decision, identical to the previous rule).

### Fixed

- PatchCore bounds its nearest-neighbour distance matrix by elements (`NEAREST_NEIGHBOURS_CHUNK_ELEMENTS = 2**26`, 256 MiB in fp32) instead of 4096 rows, and computes it in place. A 640 px model with a ~140k-entry memory bank allocated about 2 GiB per chunk per request and ran out of GPU memory under concurrent requests.

## `0.39.4`

### Added

- `INFERENCE_MODELS_TENSOR_RESIZE_MATCH_OPENCV` (default `true`). The shared
  Roboflow stretch, letterbox and fit-longer-edge preprocessor now resizes uint8
  tensors with OpenCV-compatible values. CPU tensors use `cv2.resize`; CUDA
  tensors target OpenCV's generic fixed-point `INTER_LINEAR` arithmetic, which
  can differ from platform-specific OpenCV implementations. Triton activates
  after matching the eager torch reference bit-for-bit; pending preparation,
  unsupported inputs and recognized Triton JIT failures use that same reference.
  Same-size tensors bypass resizing and Triton preparation. Set the flag to
  `false` to retain the previous PyTorch bilinear resize. Float tensors, NumPy
  preprocessing and RF-DETR's separate Pillow resize are unaffected by the flag.

### Fixed

- Histogram equalization of torch-tensor inputs returns `uint8` values like the
  numpy path instead of keeping float output. On the RF-DETR float `[0, 1]` path
  the result is rescaled, which also stops adaptive equalization from crashing
  and histogram equalization from returning out-of-range values.
- Letterbox resizing of lists of torch tensors computes the target size and
  padding with the same arithmetic as single images and the numpy path.
  Previously float32 arithmetic could make the resized size one pixel off.
- Grayscale conversion of torch-tensor inputs honours the declared input colour
  order and matches OpenCV exactly. Previously BGR tensors were treated as RGB
  and results could differ from OpenCV by one. Single-channel tensors still pass
  through unchanged.
- Center crop of torch-tensor inputs floors the crop offset like the numpy path.
  Previously the offset was rounded, so odd margins shifted the crop by one pixel.
- RF-DETR NAS TensorRT packages for object detection and instance segmentation
  load on TensorRT again. These packages now declare their subnet as model
  features (`resolution`, `patch_size`, `num_windows`, `dec_layers`,
  `num_queries`, `num_select`), which the TensorRT registry entries did not
  accept. Previously negotiation rejected them and fell back to ONNX.

## `0.39.3`

### Added

- V-JEPA 2.1 action recognition for Roboflow-trained PyTorch packages. The loader
  validates the saved input settings and uses the trained labels, normalization,
  and sampling policy. Predictions include frame ranges and confidence scores.
- `safetensors` as a runtime dependency for loading V-JEPA weights.

- Configurable mask resolution through `masks_resolution_factor` in `[0.0, 1.0]`
  for YOLOv5, YOLOv7, YOLOv8, YOLO26, YOLACT, and RF-DETR instance segmentation.
  Supported implementations forward the factor through dense and RLE
  post-processing, including ONNX, TorchScript, TensorRT, and RF-DETR PyTorch
  and CoreML. `1.0` retains image-resolution masks; `0.0` uses the unpadded model
  grid before crop-canvas placement; intermediate values interpolate the target.
  Lower factors do not guarantee smaller masks or lower latency when the image
  is smaller than the model grid. Non-finite and out-of-range factors are rejected.
- `mask_size` on `InstanceDetections` and `InstancesRLEMasks` records the encoded
  grid independently of the image dimensions. Omitted values are inferred from
  the dense tensor shape or default to the RLE carrier's image size.
  `InstanceDetections.image_size` and `mask_frame_size` retain the original image
  dimensions and image-space extent of the mask. Model results carry these
  dimensions through dense, RLE, and empty-detection paths.
- `scale_polygons_to_image` maps contours from mask-grid coordinates to image
  coordinates without resizing the mask or restoring lost contour detail.

### Changed

- Action-recognition models can prepare frames before HTTP or Workflows stores
  them. V-JEPA resizes full frames to the saved square size without cropping.
  Cosmos keeps its existing aspect-ratio-preserving resize.
- V-JEPA supports overlapping windows, an end-aligned final HTTP window, and
  package or model-eval confidence thresholds. Same-class spans merge after
  filtering. Invalid frame inputs and request options raise `ModelInputError`.
- Direct instance-segmentation model results now return `xyxy` boxes in the same
  `mask_size` coordinate grid as dense or RLE masks for YOLOv5, YOLOv7, YOLOv8,
  YOLO26, YOLACT, and RF-DETR. Previously, reduced masks and image-space boxes
  used different coordinate systems until the HTTP adapter scaled the boxes.
  Boxes now map directly from network coordinates onto the resized mask grid
  inside `inference_models`, without an intermediate image-space conversion.
  Static crops use the same rounded canvas offsets for boxes and masks.
  Boxes retain float32 fractional coordinates when the grids differ, avoiding
  intermediate image-space rounding and float16 overflow on large images.
  Factor `1.0` retains its existing final integer rounding and image-space behavior.
  The HTTP adapter no longer repeats the scaling, preserving the existing
  opted-in and default HTTP coordinate contracts.
  **Direct-call compatibility:** callers reading `.xyxy` from reduced results
  must now interpret those boxes in `mask_size` coordinates. Use
  `InstanceDetections.to_supervision()` to restore both boxes and masks to
  original-image coordinates. Manually constructed detections should supply
  mask-grid boxes and retain `image_size`. Reduced-box values can differ from
  earlier responses because intermediate image-space rounding is removed.
- Server requests using `inference_models` require
  `allow_reduced_mask_resolution=true` to apply `mask_decode_mode` and
  `tradeoff_factor`. Without this opt-in, masks retain image resolution.
  The legacy backend retains its existing decoding behavior.
  With opt-in, boxes, polygon points and RLE masks all use the selected mask
  grid, reported in response `image`. `original_image` retains the input dimensions
  and `mask_metadata` maps all output geometry back to them, including when both
  grids have the same dimensions. Without opt-in, all outputs use image coordinates.
  The SDK defaults the flag to `False`; during client downsizing it preserves an
  opted-in output grid and geometry, updating only original-image dimensions and
  mapping scales. Server visualizations project geometry onto the original image
  without mutating returned predictions.
  The active-learning manager projects a separate copy to image-space polygon
  annotations before passing it to sampling and registration.
  Direct `inference_models` callers use `masks_resolution_factor` without the HTTP
  opt-in. Reduced-grid workflow support is deferred to a separate PR.
- RLE export and `InstanceDetections` iteration declare the encoded mask grid in
  COCO `size`. Manually constructed reduced dense detections must supply
  `image_size` for image-space conversion because it cannot be inferred from the
  reduced tensor.
- The RF-DETR fused Triton RLE post-processor now honors `masks_resolution_factor`
  for native and upsampled mask grids, including multiclass and deferred streaming
  results. Boxes and masks share the selected grid, with float32 fractional boxes
  when that grid differs from the image and final integer rounding otherwise.
  Empty and deferred results preserve the same grid and box dtype. Antialiased
  downsampling and previously unsupported transforms use the reference path.
  Multiclass results respect RF-DETR's query-count cap even when `max_detections`
  is larger. Multiclass and deferred selection use global top-k before remapping,
  without a four-class-per-query cutoff, and encode each selected query mask once.
- The `inference_models` adapter now rejects unknown `mask_decode_mode` values
  with `InvalidMaskDecodeArgument`; it previously ignored the mode. The legacy
  backend already rejected invalid modes. Validation also runs without opt-in.

- PatchCore and FoundAD return the optional heatmap (`include_anomaly_map=True`)
  at the network input resolution, a float32 array of shape
  `(image_size, image_size)`, instead of resized to the input image. The patch
  grid is the map's real resolution and the map covers the whole image as the
  network saw it, so callers stretch it to the image size themselves (one
  `cv2.resize`). Behavior change for callers that overlaid
  `images_metadata[i]["anomaly_map"]` at the input image size.

### Fixed

- Empty RLE instance-segmentation results retain the selected mask grid for
  YOLOv5, YOLOv7, YOLOv8, YOLO26, YOLACT, and RF-DETR, including padding and
  static crops. Output dimensions and HTTP coordinate metadata no longer
  fall back to the original image size when no detections survive.

- Origin-anchored static-crop masks now use a canvas representing the original
  image, matching crops with non-zero offsets. Dense and RLE results retain the
  crop's position when converted to image-resolution masks. Reduced canvases and
  empty results follow the same coordinate convention.

- Cosmos 3 Edge loads and runs on Apple Silicon GPUs (`DEFAULT_DEVICE=mps`), in bf16 with SDPA
  attention. Loading used to crash or hang from a thread race in PyTorch's Metal kernel cache.

---

## `0.39.1`

### Added

- `ImageEmbeddingModel` and the `image_embeddings` capability for existing
  single-label and multi-label ResNet, ViT and DINOv3 classifiers.
  `AutoModel.from_pretrained` accepts `required_capabilities=["image_embeddings"]`
  to select a compatible ONNX, PyTorch or Hugging Face package, with
  `output_type="feature_vector"` or `output_type="logits"` selecting features or
  pre-activation logits using the model's original preprocessing. Recoverable
  ONNX classifier boundaries are
  extracted into separately cached graphs without retraining. Classification-only
  TensorRT engines are excluded from embedding package negotiation.
- A `coreml` backend runs native Core ML packages (`coreml-model-package-v1`) for RF-DETR object
  detection and instance segmentation on Apple Silicon Macs running macOS 13+, installed with the new
  `coreml` extra (a no-op on other platforms). When a model has a Core ML package, `AutoModel`
  ranks it above every other backend on such a Mac; FP16 packages are accepted under the default quantization because Core ML runs them on the GPU. It
  reads both the image-input packages Roboflow Train already builds for the iOS SDKs and the
  tensor-input packages from `rfdetr`'s `format="coreml"` export, and keeps the ONNX path's pre-
  and post-processing. The Roboflow API lists Core ML packages only for clients that ask for them
  (`includeCoreMLPackages=true`, sent when Core ML can run), so other platforms and older releases
  never see them. Core ML availability is part of the cached package-resolution key, so installing
  coremltools re-resolves models that were cached on another backend. On an M4 Max, end to end per image: RF-DETR Nano 10 ms, Large 19 ms and Seg-Nano
  11 ms (ONNX Runtime ML Program: 13 / 27 / 22 ms; CPU: 49 / 200 / 89 ms), with COCO AP within 0.01
  of the CPU path. Packages load in 0.3-0.4 s with no compile step.

### Changed

- RF-DETR ONNX models on Apple Silicon run CoreML as an ML Program on the GPU
  (`ModelFormat=MLProgram`, `MLComputeUnits=CPUAndGPU`) with onnxruntime 1.21+,
  instead of onnxruntime's NeuralNetwork default, which cannot run LayerNorm, GELU
  or GridSample and split the graph into ~100 CoreML/CPU partitions. On an M4 Max,
  RF-DETR Nano goes from 72 ms to 16 ms per image end to end (CPU-only: 61 ms), with
  COCO mAP unchanged. The compiled model is cached in the package's `coreml_cache/`
  directory, keyed by the model file so replaced weights compile again: the first load
  compiles for about 20 s, later loads take 0.2 s instead of 5 s. If CoreML cannot
  compile the model with these options, the session falls back to onnxruntime's default
  CoreML configuration, as before. Configure with `INFERENCE_MODELS_COREML_MODEL_FORMAT`,
  `INFERENCE_MODELS_COREML_COMPUTE_UNITS` (both validated) and
  `INFERENCE_MODELS_COREML_MODEL_CACHE_ENABLED`.

### Fixed

- CLIP ONNX and PyTorch models now raise `ModelInputError` when text exceeds the
  tokenizer's context length, allowing HTTP endpoints to return 400 instead of
  500 with guidance to shorten the text. The public error message does not echo
  the input text; unrelated runtime errors continue to propagate unchanged.
- RF-DETR Core ML loaders validate the model's actual input dimensions before
  compilation and runtime loading, preserving input-size alignment when package
  metadata disagrees with the model.
- RF-DETR ONNX models (object detection, instance segmentation, keypoints) use the ONNX model's static
  input size when the package's `inference_config.json` declares a different one, and log a warning.
  Some registered packages carry a config whose training size does not match the exported weights
  (for example 640 declared, 384 exported), which made every inference call fail. The
  `rf_detr_max_input_resolution` limit now applies to the model's input size.
- Bumped `urllib3` to version `2.8.0` or above (GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw, GHSA-gh4c-6fx4-qh6g)
- Bumped `tornado` in the `docs` extra to version `6.5.10` or above (GHSA-c2m8-h5v5-343r, GHSA-chx6-46f5-w4vp, GHSA-3hv7-mjh2-fv65)
- Bumped `accelerate` to version `1.15.0` or above (GHSA-4j2p-28q2-5m79 has no upstream fix; the affected checkpoint-loading helpers are not used by `inference-models`)

---

## `0.39.0`

### Added

- RF-DETR Torch and ONNX object detection now use the five-stage execution plan,
  sharing Triton Universal preprocessing, reference fallback, compatibility checks
  and per-request selection metadata with TensorRT.
- Explicit `pillow-simd-v1` preprocessing with isolated Pillow-SIMD >=12.3.0.post0,
  Linux x86/SSE4.1 compatibility checks and numerical-difference metadata.
- RF-DETR TensorRT models accept a typed or canonical mapping execution plan
  through the `execution_plan` loader argument, replacing
  `rfdetr_execution_plan`. The old name remains a deprecated alias until
  October 24, 2026, and emits a `FutureWarning` directing callers to
  `execution_plan`. Supplying the alias together with a non-`None`
  `execution_plan` raises a `TypeError` to avoid silently discarding either
  argument. Execution plans support canonical
  parsing and strict profiling validation, while versioned `optimization_runtime_metadata`
  reports requested, effective, and request-time stage selections together
  with fallback details.

### Changed

- Reference RF-DETR NumPy preprocessing swaps BGR/RGB channels after resizing,
  preserving pixel values while avoiding a full-resolution channel copy.
- Removed the unused `threaded-exact-v1` RF-DETR preprocessor and its worker-count options.

### Fixed

- RF-DETR Triton preprocessing no longer falls back for dataset-version resize
  metadata on stretch inputs, auto-orient metadata on decoded inputs, or request
  flags disabling already-inactive crop, contrast, and grayscale transforms.

---

## `0.38.0`

### Added

- Python 3.13 support (`requires-python` is now `>=3.10,<3.14`). The Jetson
  JetPack 6 extras (`torch-jp6-cu126`, `onnx-jp6-cu126`) keep `numpy<2.0.0` on
  Python 3.10–3.12 and require `numpy>=2.1.0` on Python 3.13.

### Fixed

- RF-DETR Triton preprocessing now rejects request shapes that would create
  unbounded pinned-host and CUDA staging buffers, falling back to the base
  preprocessor when compatibility fallback is enabled.

---

## `0.37.4`

### Fixed

- Bumped `anyio` to version above `4.14.2`

---

## `0.37.3`

### Added

- PatchCore and FoundAD anomaly detection models trained on Roboflow
  (`patchcore` and `foundad` architectures, `classification` task, `torch`
  backend). Predictions are `ClassificationPrediction` over `normal` and
  `anomalous`; the raw score, the saved threshold, the decision and an
  optional heatmap (`include_anomaly_map=True`) are returned in
  `images_metadata`. Both models run on the base dependencies: PatchCore
  nearest-neighbour search is done in PyTorch, so FAISS is not needed.

---

## `0.37.2`

### Added

- `AutoModel.from_pretrained` exposes `resolved_model` metadata for the loaded
  package: canonical model ID, package ID, backend, and quantization. The public
  `ResolvedModelMetadata` entity describes this metadata.

- `Cosmos3EdgeActionRecognition` wrapped over an already loaded reasoner
  (`from_reasoner`) exposes that reasoner's `resolved_model`.

### Fixed

- `YOLONasForObjectDetectionTRT` concatenated TRT outputs on the default CUDA stream without ordering against the post-processing stream, which could yield phantom detections under GPU contention. Concatenation now runs on the inference stream and is synchronised before post-processing.

---

## `0.37.1`

### Fixed

- `GitPython` lower-bound got updated to `3.1.59` to mitigate security risks.

---

## `0.37.0`

### Added

- New task `action-recognition`: class-labeled frame ranges, which can overlap.
  Ships `ActionRecognitionModel`, `ActionRecognitionPrediction`, and a
  `VideoSampling` contract that travels with the model, so a caller never
  states how to cut a video. `plan_windows` and `merge_segment` apply it.

- `Cosmos3EdgeReasoner.from_pretrained` loads Roboflow fine-tunes: a LoRA
  adapter at the package root over the base checkpoint under `base/`, the
  layout the other fine-tuned VLMs use. A video fine-tune adds one class
  token per class; its tokenizer and chat template are read from the package
  root, and the embedding table grows before the adapter attaches. The
  registry resolves the architecture under the platform's model type,
  `cosmos3-edge`, and the loader names the `transformers>=5.15` floor the
  `cosmos3_edge` model type needs.

- `Cosmos3EdgeReasoner` gained `enable_thinking`, which a fine-tune turns
  off, and constrained decoding on the video path. It passes real
  `VideoMetadata`, so the model's frame timestamps match the clip.

- NVIDIA Cosmos 3 Edge action recognition (`cosmos3-edge`, task
  `action-recognition`, backend `hugging-face`). A fine-tune registered under
  that task carries a class list that resolves to `<|cls:...|>` tokens, and
  answers in the training span format under a decoding constraint. The hosted
  base runs zero-shot, in its own words.

- `InferenceConfig` accepts a package with no
  `network_input.training_input_size` when the model accepts any input size
  (`dynamic_spatial_size_supported` with an any-size mode), which is what
  roboflow-train ships for a VLM fine-tuned on a version without a resize.
  Such packages failed to load with `CorruptedModelPackageError`. They load
  now, and the shared preprocessing keeps each image at its own size, or the
  size requested, while still applying the version's photometric steps.

- RF-DETR keypoint TensorRT backend (`RFDetrForKeyPointsTRT`).

### Fixed

- Any-size VLM preprocessing returns independently sized images to Cosmos 3,
  SmolVLM, PaliGemma, Qwen2.5-VL, Gemma 4, and Florence 2. Before, it
  distorted a tensor batch to its first image, or failed to concatenate
  NumPy inputs of different sizes. A caller that needs a dense batch still
  gets one for uniform images, and gets a clear `ModelInputError` for mixed
  sizes. A dense 4D tensor input keeps its vectorized preprocessing. An
  invalid Cosmos package configuration is no longer ignored, and an
  input-size restriction rejects a package that omits the size needed to
  enforce it.
- Bumped required dependencies versions for security reasons.

---

## `0.36.0`

### Fixed

- TensorRT CUDA graphs are now captured in thread-local capture mode and serialized behind a
  process-wide lock. Capturing in the default global mode made every other thread in the process
  fail with `CUDA error 906` (`cudaErrorStreamCaptureImplicit`, "operation would make the legacy
  stream depend on a capturing blocking stream") whenever a graph was captured for a newly seen
  input shape, which broke concurrent inference on devices running several pipelines in one process.
  On torch builds whose `torch.cuda.graph` does not accept `capture_error_mode` (pre-`2.1`), the
  capture transparently falls back to the legacy global mode.

### Added

- Optional S3-compatible shared caching for content-hashed model files. Cache
  misses, errors, corrupt objects, and timeouts fail open to the original model
  source.
- `get_shared_model_blob_cache()` returns the process-wide blob cache instance
  (one S3 client, one upload queue, one circuit-breaker view). The model
  manager and model preloading consume it automatically;
  `create_model_blob_cache()` still builds a private instance per call.

---

## `0.36.0`


### Changed

- The SAM3 Video workflow block now converts NumPy concept frames from BGR to RGB.
- Point-prompted outputs from the SAM3 Interactive and SAM3 Video workflow blocks
  now use `class_id=-1` and `class_name="foreground"`. SAM3 Interactive previously
  used `class_id=0`. If a downstream step filters for `class_id == 0`, update the
  filter

#### Offline mode rebuilt

- **Model package directories are no longer allow-listed.** The layout-inventory and
  artifact-identity validation introduced in `0.32.0` is removed. Undeclared files in a
  package directory (TensorRT engine caches, bytecode, tooling droppings) no longer
  invalidate the package. This fixes the defect where the first inference under the
  ONNX Runtime TensorRT execution provider permanently poisoned the model package.
- **TensorRT engine caching is unconditional again**, including `OFFLINE_MODE` — warm
  restarts on air-gapped devices reuse the cached engine instead of recompiling.
- **`OFFLINE_MODE` now serves the offline-weights registry.** The `roboflow` provider is
  transparently swapped for the new `roboflow-offline-weights` provider, which replays
  the provider metadata recorded during warm-up; package auto-negotiation (backend /
  quantization / batch / TensorRT-CUDA environment filtering) runs offline exactly as it
  does online. Artefact verification offline is presence-only.
- **The v1 offline fallback tiers are removed** (compatible-entry scan, raw cache scan,
  `RetryError` cache fallback). An unreachable API in online mode is an error; raise
  `AUTO_LOADER_CACHE_EXPIRATION_MINUTES` for outage tolerance.
- `model_provider_requires_network` is removed. `OFFLINE_MODE` with a custom weights
  provider is the operator's responsibility. The `ROBOFLOW_API_KEY` env fallback now
  applies only to the `roboflow` / `roboflow-offline-weights` providers.
- Caches warmed by `<= 0.35` contain no registry records: run once with
  `OFFLINE_MODE_WARM_UP=True` before flipping to `OFFLINE_MODE`. Existing v4
  `model_config.json` manifests remain on disk and are tolerated.
- Rollback caveat: package directories used by this release may accumulate TensorRT
  engine files that `<= 0.35` validators reject; delete `*.engine` files before
  downgrading.
- **Model cache paths are deduced, not discovered.** `model_cache_paths` is reduced to
  the collision-resistant `v2-…` slug plus simple path joins;
  `resolve_existing_model_package_cache_path` now only checks that the deduced
  directory exists. The legacy 32-bit-digest (`pre-0.32.0`) cache directories are no
  longer read anywhere — including the air-gapped builder scan — and need one online
  run (or `OFFLINE_MODE_WARM_UP`) to re-materialize under current paths. Attribution
  and content validation belong to the layers that read directory contents, not to
  path resolution.
- Removed the public `ModelAccessManager.retrieve_model_storage_path` method along
  with the package-path attribution it read (`_inference_models_package_path` stamped
  on cached instances). It had no callers left: the auto-loader now hands the package
  directory to the model explicitly during initialization. Custom managers overriding
  the method must drop the override.

### Added

- `OFFLINE_MODE_WARM_UP` env flag: online behavior plus offline-cache building. Every
  requested model gets a metadata pre-fetch (cache hits included); packages that
  negotiation selected and that initialized successfully are recorded in
  `$INFERENCE_HOME/offline-weights-registry/` (one JSON per canonical model, atomic
  file-locked writes, versioned tolerant format). Recorded artefact identities are
  provider-attested only — the registry never computes identities from local files;
  packages loaded with `download_files_without_hash=True` are not registered.
  Mutually exclusive with `OFFLINE_MODE` — enabling both fails at model load.
- `AutoModel.list_offline_models()` and `AutoModel.verify_offline_model(model_id,
  check_hashes=False)` maintenance classmethods over the
  registry. Listing/verification results are structured dataclasses
  (`OfflineModelStatus` / `OfflinePackageStatus` / `OfflineArtefactVerification`
  in `inference_models.weights_providers.offline_registry`).
- Locally compiled TensorRT packages (`inference-compiler`) are installed as regular
  files (previously symlinks that post-`0.32.0` discovery silently rejected) and are
  appended to the offline-weights registry, so they load in `OFFLINE_MODE` without a
  prior online load. Loading them still requires
  `ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES=True`.
- SAM2 Video and SAM3 Tracker Video models now accept labeled point prompts.
  They can also combine point and box prompts in one conditioning frame.
- `Qwen38HF` model class for the Qwen3.8 family (registered as `("qwen3_8", "vlm", BackendType.HF)`).
  Qwen3.8 reuses the `qwen3_5` architecture (`Qwen3_5ForConditionalGeneration`), so the class is a
  thin subclass of `Qwen35HF` with its own generation defaults
  (`INFERENCE_MODELS_QWEN3_8_DEFAULT_MAX_NEW_TOKENS` / `INFERENCE_MODELS_QWEN3_8_DEFAULT_DO_SAMPLE`).
  Requires `transformers>=5.8.0` at runtime.
- Mage-VL (`mage-vl`, VLM task, HF backend). Microsoft's codec-native streaming VLM
  (Mage-ViT encoder + Qwen3-4B backbone). Prompts over images like the other VLMs
  here, and additionally over a video file: rather than sampling frames uniformly,
  the codec's per-macroblock bitcost selects the informative patches and packs them
  into canvases. Two engines are supported: `hevc` (default, CPU, via the
  `cv-preinfer` binary from `codec-video-prep`) and `dcvc-rt` (the neural codec
  bundled in the model package). On a 30s 960x540 h264 clip, `hevc` prepares 16
  canvases in ~1.8s against ~25s for `dcvc-rt` on its pytorch fallback path.
  Video prompting's extra dependencies are not wired into the extras. See
  `requirements/requirements.magevl.txt` for why they need `--no-deps`.

### Changed

- The SAM3 Video workflow block now converts NumPy concept frames from BGR to RGB.
- Point-prompted outputs from the SAM3 Interactive and SAM3 Video workflow blocks
  now use `class_id=-1` and `class_name="foreground"`. SAM3 Interactive previously
  used `class_id=0`. If a downstream step filters for `class_id == 0`, update the
  filter.

### Fixed

- RF-DETR TensorRT execution plans now fall back from Triton preprocessing and
  postprocessing to their reference implementations when recoverable JIT
  compilation or launch failures occur. Runtime diagnostics include a categorized,
  conservative suggested action. Runtime recovery requires both
  `allow_compatibility_fallback=True` and `allow_runtime_failure_fallback=True`;
  disabling either flag surfaces a `ModelRuntimeError` instead of applying runtime
  fallback.
- NumPy and tensor visualization blocks now wrap negative class IDs during
  palette lookup instead of failing.
- Raise the `bitsandbytes` ceiling to `<0.51.0` and move the lock to `0.50.1`.
  Versions below `0.48` ship no `libbitsandbytes_cuda130.so`, so every 4-bit load
  fails with `Configured CUDA binary not found` against a CUDA 13 torch build.
  That is what both the plain PyPI wheel and the `torch-cu130` extra resolve to
  (that extra has no `[tool.uv.sources]` index mapping, so it does not pin a
  CUDA-specific torch). Five models quantize to 4-bit by default on CUDA, so this
  took out Qwen2.5-VL, SmolVLM, PaliGemma, Gemma 4 and Florence-2 alike. The GPU
  image was unaffected. It syncs `--extra torch-cu124`. `0.50.1` adds cuda130/132
  and retains every CUDA version this repo targets.

- SAM2 Video and SAM3 Tracker Video models now accept labeled point prompts.
  They can also combine point and box prompts in one conditioning frame.
- `Qwen38HF` model class for the Qwen3.8 family (registered as `("qwen3_8", "vlm", BackendType.HF)`).
  Qwen3.8 reuses the `qwen3_5` architecture (`Qwen3_5ForConditionalGeneration`), so the class is a
  thin subclass of `Qwen35HF` with its own generation defaults
  (`INFERENCE_MODELS_QWEN3_8_DEFAULT_MAX_NEW_TOKENS` / `INFERENCE_MODELS_QWEN3_8_DEFAULT_DO_SAMPLE`).
  Requires `transformers>=5.8.0` at runtime.

---
## `0.35.2`

### Fixed
- TROCR bug revealed after transformers bump from `0.35.1`


## `0.35.1` - *RETRACTED*

### Changed
- Dependencies regarding `transformers` and `diffusers` to make it possible to run Cosmos3 model by default.

---

## `0.35.0`

### Added

- Adjustment to `KeyPoints` interface to expose `__len__(...)` method.
- Adjustment to `InstanceDetections` interface to expose `__len__(...)` and `__iter__(...)` method.
- Adjustment to `Detections` interface to expose `__len__(...)` and `__iter__(...)` method.
- Iteration over `Detections` / `InstanceDetections` yields 7-tuples
  `(xyxy, mask, class_id, confidence, tracker_id, data, metadata)`, mirroring the positional
  iteration contract of `sv.Detections`. `xyxy` is a `(4, )` tensor and `class_id` / `confidence`
  are 0-dim tensors for a single detection; `mask` is always `None` for `Detections`, and for
  `InstanceDetections` it is either a per-instance dense `(H, W)` tensor or - when masks are held
  as `InstancesRLEMasks` - a COCO RLE mapping `{"size": [h, w], "counts": ...}`. `tracker_id` and
  `data` are taken from `bboxes_metadata[i]` (`data` defaults to `{}`, `tracker_id` to `None`) and
  `metadata` from `image_metadata` (defaults to `{}`).
  `len(...)` counts bounding boxes (`xyxy.shape[0]`) for `Detections` / `InstanceDetections`
  regardless of the mask representation, and counts **skeleton instances** (`xy.shape[0]`) for
  `KeyPoints` - not keypoints per instance. `KeyPoints` deliberately remains **non-iterable**, so
  that adding a positional iteration order for it later is an explicit, tested decision rather than
  a silent contract downstream code could come to depend on.

### Fixed

- `EasyOCRTorch` no longer emits a malformed `Detections.xyxy` when no text region passes the
  confidence threshold. The empty case previously produced `torch.tensor([])` with shape `(0, )`;
  an explicit `(0, 4)` empty tensor is now built instead, so empty results keep the declared
  bounding-box shape.
- Streaming video models based on `HFStreamingVideoBase` (SAM2 Video, SAM3 Tracker Video) now
  accept channels-first (`CHW`) `torch.Tensor` frames. `_ensure_numpy_image(...)` permutes such
  inputs to channels-last (`HWC`) before the host transfer, so the HuggingFace processor receives
  a correctly-shaped image instead of silently mis-interpreting the channel axis.


---

## `0.34.6`

### Fixed

- ONNX models no longer invoke CUDA stream context management on non-CUDA devices,
  preventing native inference failures on Apple Silicon.

---

## `0.34.5`

### Fixed

- Enforced `GitPython>=3.1.57` and `pymdown-extensions>=11.0.0` to mitigate security issues

---

## `0.34.4`

### Added

- RF-DETR TensorRT execution plans now resolve all five stage categories through the
  implementation registry. Buffer strategy, scheduling, and engine-adjacent execution
  have explicit `base` implementations with typed metadata and runtime selection
  records, while preserving the existing tensor ownership, CUDA stream/event behavior,
  and protected TensorRT forward path.

### Fixed

- Add `setuptools>=83.0.0` requirement for transitive dependencies to mitigate security risk.

---

## `0.34.3`

### Fixed

- Reverted Grounding Dino to 0.20.2

---

## `0.34.2`

### Fixed

- Dependencies bump due to security issues.

---

### Added

---

## `0.34.1`

- Package-local imports also avoid writing bytecode into model package directories.

---

## `0.34.0`

### Added

- Startup-only `OFFLINE_MODE` environment variable. When set to `True` before process startup,
  built-in Roboflow API and model artifact requests are blocked and models are loaded exclusively
  from local cache. The first `inference` or `inference_models` import latches the value for the
  process, using the current working directory's `.env` file only when the process environment
  does not declare the flag. Runtime changes and module reloads are ignored until the process
  restarts, and children inherit the latch when they inherit the parent environment with the
  trusted private marker intact. Models must be pre-cached by running once with network
  connectivity. In `OFFLINE_MODE`, auto-resolution
  cache entries never expire.
  If a compatible cached model is not found, a clear error is raised immediately with no retries
  or timeouts. Custom providers, local-code model packages, integrations, and child processes
  launched with sanitized environments remain separate trust boundaries, so deployments requiring
  a hard air gap must also enforce network isolation.
- Offline cache fallback on connectivity failures: when the weights-provider API is unreachable
  (`RetryError`), `AutoModel.from_pretrained(...)` now scans `{INFERENCE_HOME}/models-cache/` for a
  previously cached package of a credential-free request and loads it locally instead of failing.
  Keyed requests require their exact auto-resolution entry and never fall back through
  API-key-independent metadata. This applies even when `OFFLINE_MODE` is not set.
- New package-cache writes use a versioned model slug with a 128-bit digest. V1 32-bit paths are
  read only when a regular manifest proves the exact model owner; ownerless legacy packages must
  be re-warmed. Package manifests now record both the cache owner and the provider-resolved
  canonical model ID so an alias cannot silently reuse a package owned by a different canonical
  model.
- Offline package manifests now include a versioned trust, dependency, package-selection, and
  structured runtime-compatibility contract. Raw cache fallback rejects malformed, untrusted, or
  incompatible packages and safely skips bad candidates. Legacy manifests and auto-resolution
  entries cannot prove this metadata and are rejected by default; re-warm required caches online
  with the matching release before upgrading an air-gapped deployment.
- Auto-resolution metadata now stores an API-key-independent compatibility fingerprint together
  with canonical cache attribution. A credential-free offline restart may reuse it only when all
  matching current entries resolve to one canonical identity. Changed or rotated non-empty API
  keys fail closed and must re-resolve online.
- `find_cached_model_package_dir(...)` helper exposed from the auto-loaders module for downstream
  cache introspection.
- `INFERENCE_HOME` now falls back to `MODEL_CACHE_DIR` (when set) before the `/tmp/cache` default,
  so the `inference` server's mounted cache volume persists both cache layouts regardless of
  module import order.

### Fixed

- Offline mode now permits idempotent access to already-cached downloads and custom local weights
  providers while continuing to block missing-file downloads and the built-in network provider.

---

## `0.33.0`

### Added
- Added YOLO26 monocular depth estimation support (ONNX, TorchScript, and TensorRT backends).


### Fixed

- Dense instance-segmentation mask production no longer materializes the full
  `detections × H × W` float32 batch when upscaling masks to original resolution.
  `align_instance_segmentation_results` now resizes in fixed-size slices
  (`INFERENCE_MODELS_INSTANCE_SEG_MASK_PROCESSING_CHUNK_SIZE`, default 16), bounding the
  transient working set to `chunk × H × W` while only the boolean output is held whole.
  Measured on a 12MP image at 300 detections: CUDA peak 17.1 GiB → 4.2 GiB, host RSS
  transient +17.4 GiB → +4.1 GiB, with no wall-time regression. Outputs are bit-identical.
- RF-DETR instance segmentation now honours `max_detections` (new
  `INFERENCE_MODELS_RFDETR_DEFAULT_MAX_DETECTIONS`, inherits the global default of 300),
  applied by score after thresholding and BEFORE masks are upscaled to original
  resolution — previously the only bound on mask count was the confidence threshold, so
  low-threshold requests could produce up to `num_queries` full-resolution masks. Applies
  to dense, RLE, and Triton postprocess paths (pytorch/ONNX/TRT backends).
- Fine-tuned SAM3 model packages that ship without `sam_configuration.json` now load
  correctly — the file is treated as optional (only base packages carry it). A present
  but malformed `sam_configuration.json` (invalid JSON or missing `version` key) now
  raises a clear `CorruptedModelPackageError` instead of an unhandled exception.
- Preserve HTTP 402, 403, and 423 model-access failures as typed errors when the
  Roboflow weights provider retrieves model metadata or weights.

---

## `0.32.3`

### Fixed
- Bump of transitive dependency `gitpython`

---


## `0.32.2`

### Fixed
- Patch `triton-fused-v1` post-processor to use correctly current device alias for comparison.

---

## `0.32.1`

### Fixed
- Patch for security issues

---

## `0.32.0`

### Changed

- RF-DETR TensorRT object detection now selects `triton-universal-v1`
  preprocessing and `triton-fused-v1` postprocessing by default. Incompatible requests
  use the declared `base` implementation unless strict selection is requested through
  an explicit execution plan. The selected implementations can be controlled with an
  `RFDetrExecutionPlan` or the `INFERENCE_MODELS_RFDETR_PREPROCESSOR` and
  `INFERENCE_MODELS_RFDETR_POSTPROCESSOR` environment variables. No-op preprocessing
  override containers used by the inference server remain on the optimized path;
  active overrides use the declared fallback. Repeated occurrences of the same
  request-level fallback warning are logged only once per model instance.
- Direct RF-DETR TensorRT stage calls remain backward compatible: public
  `pre_process()` synchronizes before returning by default, so its output is ready for
  an independent `forward()` call. Composed `model(...)` and `infer()` calls explicitly
  use the asynchronous exact-tensor readiness handoff to avoid a host synchronization.
  The inference-server object-detection adapter also enables this handoff for models
  that explicitly declare the invocation-level preprocessing parameter.

### Fixed

- SAM3 concept-segmentation postprocessing no longer scales its memory working set with
  detection count × image resolution. `ChunkedPostProcessImage` applies the detection cap
  before mask interpolation and upscales/encodes masks in fixed-size slices
  (`INFERENCE_MODELS_SAM3_MASK_PROCESSING_CHUNK_SIZE`, default 8), eliminating a measured
  +14 GiB host-RAM transient (GPU-OOM CPU fallback) and reducing CUDA peak ~2.8x on
  many-instance images. Outputs are bit-identical to the previous implementation.

### Added

- Composable RF-DETR TensorRT execution plans, implementation contracts and registries,
  compatibility-aware implementation selection, and runtime metadata reporting the
  requested and effective preprocessing and postprocessing implementations.
- NVIDIA Cosmos 3 Edge reasoner (`cosmos-3-edge`, task `vlm`, backend `hugging-face`):
  image/video + text prompting via `prompt(...)` / `prompt_video(...)`, following the
  standard VLM contract. The generative world-model tower ships separately.
- NVIDIA Cosmos 3 Edge generator (`cosmos-3-edge-world`, task `world-model`, backend
  `custom`): image-to-video (`generate_video`), forward dynamics (`start_rollout` +
  `forward_dynamics` with explicit session-state threading), and inverse dynamics
  (`inverse_dynamics`). The step-wise robot policy mode is deferred. The denoising
  runtime ships inside the model package (loaded via `import_class_from_file`), keeping
  NVIDIA's cosmos stack out of `inference_models` dependencies.
- `segment_with_text_prompts` accepts `max_detections` (top-k by score, applied before mask
  interpolation; default `-1` = uncapped) and `mask_format` (`"dense"` default, or `"rle"`
  for COCO RLE at original resolution).

---

## `0.31.0`

### Fixed

- Synchronisation of pre-processing and forward-pass for models running with `onnxruntime` backend.
  Pre-processed input tensors could be consumed by the ONNX session before the CUDA stream that
  produced them finished writing, yielding phantom predictions (in particular under
  `TensorrtExecutionProvider`, where onnxruntime's own input synchronisation is a no-op). Forward
  pass now explicitly synchronises with pre-processing on the torch side. Additionally, CUDA
  streams are shared per `(thread, device, purpose)` instead of being created per model instance,
  which bounds the GPU memory segregated by the torch caching allocator across streams.

### Added

- `align_device_with_onnx_session(...)` exposed in developer tools (public dev API) - makes sure
  the `torch.device` declared for a model is in line with what the `onnxruntime` session can
  actually consume (avoiding runtime errors), with `resolution_mode` (`"fallback"` / `"fail"`)
  and optional `fallback_device` parameters. For now only CUDA primary devices are verified.

---

## `0.30.1`

### Fixed

- PP-OCRv6 pipeline assembles `text` by joining fragments detected on the same
  visual line with spaces; newlines now separate only distinct lines. Previously
  every detected fragment was joined with a newline, splitting single sentences
  the detector returned as multiple boxes.

---

## `0.30.0`

### Added

- Support for [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR),
  PaddlePaddle's ultra-lightweight OCR system: text detection
  (`pp-ocrv6-det`) and text recognition (`pp-ocrv6-rec`) models, plus the
  `pp-ocrv6` pipeline chaining both stages into end-to-end OCR. See the
  [model documentation](models/pp-ocrv6.md) for details.

---

## `0.29.7`

### Added

- Enriched `KeyPoints` representation to expose `covariance` and
`detection_confidence` to streamline changes in `supervision`

- Align changes in RF-DETR model to expose pixel-space `covariance`,
following up on https://github.com/roboflow/rf-detr/releases/tag/1.8.0.

---

## `0.29.6`

### Added

- Opt-in Triton RF-DETR instance-segmentation RLE post-processing. Set
  `INFERENCE_MODELS_RFDETR_TRITON_POSTPROC_ENABLED=True` to generate COCO RLE
  masks directly from sparse interpolated mask regions on supported CUDA
  inputs.
- Opt-in Triton RF-DETR instance-segmentation preprocessing for the TensorRT
  backend. Set `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_ENABLED=True` to run the
  supported resize and normalize path on CUDA.
- Opt-in Triton RF-DETR instance-segmentation pipelining. Set
  `RFDETR_PIPELINE_DEPTH=2`.

---

## `0.29.4`

### Fixed

- Security issues patch, 19.06.2026 - `bleach>=6.4.0` and `tornado>=6.5.7` in `docs` extras.

---

## `0.29.4`

### Fixed

- Fixed GLM-OCR dtype mismatch on Jetson by casting HuggingFace processor floating-point
inputs to the model dtype resolved for the target device (bfloat16 on supported CUDA hardware,
otherwise float16).

---

## `0.29.3`

### Fixed

- Incompatibility with `supervision==0.29.0` due to init param in `sv.KeyPoints(...)`

---

## `0.29.2`

### Fixed

- Transitive dependency vulnerability patched - `idna>=3.15` required by the package

---
## `0.29.1`

### Fixed

- SAM3 point-prompting feature

---
## `0.29.0`

### Added

- Added RF-DETR preview keypoint support (ONNX backend).
- Added support for fine-tuned YOLO26 semantic segmentation models.

---

## `0.28.7`

### Added
- Added YOLO26 semantic segmentation support (ONNX, TorchScript, and TensorRT backends).

---

## `0.28.6`

### Fixed

- torch.jit.load/script share a process-global which is not thread-safe, introduced lock to prevent race conditions when loading SAM3 and other torchscript models
- `0.28.5` yanked

---

## `0.28.4`

### Added
- Ported SAM3 to inference_models

### Fixed

- There were issues with dependencies while introducing SAM3 hence versions `0.28.2` and `0.28.3`

---

## `0.28.1`

### Fixed

- Detections at image edges are now clipped to the image dimensions.

---

## `0.28.0`

### Removed (BREAKING)

- **MediaPipe is no longer supported.** The `mediapipe` extra and every
  symbol coupled to it have been removed. Consumers comparing against
  `BackendType.MEDIAPIPE` will hit `AttributeError`. Roboflow Universe
  payloads of type `mediapipe-model-package-v1` are now silently filtered
  by `MODEL_PACKAGE_PARSERS.get(...)`. Removed symbols:
  - `inference_models.models.mediapipe_face_detection.MediaPipeFaceDetector`
  - `inference_models.model_pipelines.face_and_gaze_detection.FaceAndGazeDetectionMPAndL2CS`
  - `BackendType.MEDIAPIPE`
  - `mediapipe_package_matches_runtime_environment` and its entry in
    `MODEL_TO_RUNTIME_COMPATIBILITY_MATCHERS`
  - Models registry entry for
    `("mediapipe-face-detector", KEYPOINT_DETECTION_TASK, BackendType.MEDIAPIPE)`
  - `BACKEND_PRIORITY[BackendType.MEDIAPIPE]`
  - Pipelines registry's `face-and-gaze-detection` entry +
    `mediapipe/face-detector` default parameter
  - `MediapipeModelPackageV1`, `parse_mediapipe_model_package`, and the
    `"mediapipe-model-package-v1"` entry in `MODEL_PACKAGE_PARSERS`
  - `RuntimeXRayResult.mediapipe_available` and `is_mediapipe_available()`
  - `INFERENCE_MODELS_MEDIAPIPE_FACE_DETECTOR_DEFAULT_CONFIDENCE`
  - The `[project.optional-dependencies] mediapipe` extra in
    `pyproject.toml`

  The standalone `L2CSNetOnnx` (under `inference_models.models.l2cs`) is
  unaffected and remains supported.

### Fixed

- RFDetr pre- and post-processing aligned with training transforms. Pre-processing replaced with a dedicated `PIL → F.resize → F.to_tensor → F.normalize` chain matching the training pipeline. For model packages with non-stretch `dataset_version_resize_dimensions`, the dataset-version resize (cv2 letterbox / center-crop) runs first, then the PIL stretch to `training_input_size`. Post-processing uses topk-flat across (queries × classes) via shared `select_topk_predictions`. Fixes a cross-backend divergence at low confidence thresholds.
- Fixed a bug where 'best' and 'default' confidence modes were not correctly handled by `RoboflowInstantHF` models.

---

## `0.27.2`

### Fixed

- Temporarily disabled flash-attention in GLM-OCR for Jetsons, due to incompatibility detected
before release.

---

## `0.27.1`

### Added

- Improved logging for auto-negotiation of model packages.

---

## `0.27.0`

### Added

- COCO RLE masks format for all instance segmentation predictions and all models
supported in the library were patched. `InstanceDetections` mask can now be `InstancesRLEMasks` object
which follows the structure of `pycocotools` masks (providing memory-efficient alternative for dense
representation). Clients who want to use the format, should pass `mask_format="rle"` to `**kwargs` of model
forward pass.

### Changed

- The change with RLE masks format yielded change to base interface of Instance Segmentation models -
**new abstract property `supported_mask_formats` was added, which is a breaking change for local-code
instance-segmentation models.** We are not aware of anyone using the library in such mode currently, due
to the maturity of the library, so we are introducing this change, such that the interface does not
implicitly enforce supported format.

- Representation of `InstanceDetections` changed - new `InstancesRLEMasks` format is now an alternative for
`torch.Tensor` used for `dense` mask representation. This change is considered **non-breaking**, as alternative
representation must be requested by the caller.

---
## `0.26.1`

### Changed

- For Roboflow weights provider, Roboflow License Server proxy transitioned into
Roboflow Secure Gateway, altering naming conventions of all helper functions which are
considered private interface of weights provider (hence should not be considered breaking
for any clients). Along with this change, `LICENSE_SERVER` environmental variable controlling
the proxy address was replaced to be `SECURE_GATEWAY` - old variable will be deleted in the
release following after the end of Q3 2026.

---

## `0.26.0`

### Added

- Bringing back changes to filtering proposed in retracted release `0.25.0`
along with fixes for bugs which caused retraction.

---

## `0.25.2`

### Fixed

- OWLv2 compilation procedure clash with `transformers~=5.5` brought to dependencies along with `0.25.1` release and
Gemma 4.

---

## `0.25.1`

### Added

- Documentation for Gemma 4 multimodal models (`Gemma4HF` / `gemma4_hf.py`): dedicated [model page](models/gemma4.md),
  catalog and site navigation updates, home page pointer, and [environment variables](how-to/environment-variables.md#gemma-4)
  for `INFERENCE_MODELS_GEMMA4_*` defaults.

---

## `0.25.0` **(retracted)**

### Added

- `post_process(...)` on object detection, instance segmentation, keypoint detection, classification, and semantic
segmentation models now accepts `confidence` as `"best"` (use per-class or global thresholds from
`RecommendedParameters` when available), `"default"` (model's built-in default), or a float override. Shared NMS
helpers accept a per-class `torch.Tensor` for single-pass per-class filtering.

---

## `0.24.4`

### Changed

- Behavior of Roboflow weights provider was changed - instead of throwing error each time **any** known model
package is fetched with manifest not passing validation - it warns about this fact and skips the package.
This change is dictated by potential negative impact on stability which malformed manifests could have, in the face
of broader change on Roboflow platform making it possible tp externally register packages - sanitization and
validation is enabled on registry API side, but we introduce defensive change here to prevent potential instability.

### Added

- RF-DETR NAS capabilities for Instance Segmentation

## `0.24.3`

### Changed

- Added `sigmoid` smoothing for instance-segmentation masks in YOLOv8, YOLOv11, YOLOv12 models family.
Smoothing can be enabled / disabled via `masks_smoothing_enabled` parameter of `post_process(...)` method
(which can be passed as `**kwarg` to `forward(...)`) with default set with
`INFERENCE_MODELS_YOLO_ULTRALYTICS_DEFAULT_MASKS_SMOOTHING_ENABLED` (set to `True`). Additionally, the binarization
threshold for masks can be controlled via `masks_binarization_threshold` parameter - default to be
controlled with `INFERENCE_MODELS_YOLO_ULTRALYTICS_DEFAULT_MASKS_BINARIZATION_THRESHOLD` (set to `0.5` or `0.0`
depending on `INFERENCE_MODELS_YOLO_ULTRALYTICS_DEFAULT_MASKS_SMOOTHING_ENABLED`).

!!! warning "Instance-segmentation masks will change"

    Due to smoothing, there is slight change to segmentation masks expected - mainly regarding edges
    of predictions which should be smoother now. Change is dictated by alignment to old `inference` versions
    behaviour, effectively drifting from `ultralytics` post-processing.

---

## `0.24.2`

### Fixed

- Issue with `INFERENCE_HOME` derived paths issues when running on Windows (lack `/tmp/cache` dereference to
Windows path).

---

## `0.24.1`

### Changed

- Added optional field `alternatives_errors` to `ModelPackageAlternativesExhaustedError`, making it possible
to report to the caller what types of errors happened during the load - making it possible to deduce if
problem with loading is recoverable.

---

## `0.24.0`

### Added

- Support for Roboflow License Server proxy in Roboflow weights provider

---

## `0.23.0`

### Added

- Support for CUDA 13.0 on x86 architecture - as a result of `torch 2.11` release which makes CUDA 13.0 default version

---

## `0.22.1`

### Added

- Ability to restrict maximum input resolution for models

- Restriction of input resolution for RF-DETR - providing ability for caller to avoid OOM when loading models
with large input resolutions

- New type of error `ModelPackageRestrictedError` - to manifest restrictions of runtime environment with package

---

## `0.22.0`

### Added

- GLM-OCR model added to models zoo

---

## `0.21.1`

### Fixed

- Lack of model package features denoted in auto-negotiation cache entries was causing errors while re-initialization
of models which had `required_features` denoted in model registry.

---

## `0.21.0`
### Added

- Support for CUDA Graphs in TRT backend - all TRT models got upgraded - added ability to run with CUDA graphs, at
the expense of additional VRAM allocation, but with caller control on how many execution contexts for different
input shapes should be allowed.

---

## `0.20.2`
### Added

- Ability to override certain aspects of model pre-processing (like center-crop, contrast enhancement or grayscale
which may be performed by caller).

---


## `0.20.1`
### Fixed

- `AnyModel` typing regarding semantic segmentation model

---

## `0.20.0`
### Added

- Support for `transformers>=5`

- Model registry feature allowing to treat specific model features as required during auto-negotiation

---

## `0.19.4`
### Fixed

- CUDA stream synchronization issues in TRT models.

---

## `0.19.3`

### Fixed
- Post-processing for RF-DETR segmentation model - missing remapping for class ids regarding masks.

---

## `0.19.2`

### Fixed
- Changed the default ranking for model packages in `AutoLoader` - ONNX to be preferred over Torch.

---

## `0.19.1`

### Fixed
- Fixed issue with RF-DETR model post-processing causing all results to be empty (TRT implementation)

---

## `0.19.0`

First **stable release** of `inference-models` library.

### Added
- Locks for thread safety of torch models

### Maintenance
- Established documentation hosting
- Provided documentation links to error messages
- Fixed bugs spotted during tests

---

## `0.18.5` and earlier versions

### Added
- Initial releases of `inference-models` library
- Support for 50+ computer vision models
- Multi-backend support (ONNX, PyTorch, TensorRT)
- AutoModel API for automatic model loading
- AutoModelPipeline for multi-model workflows
- Comprehensive model package system
- Automatic backend negotiation
- Model caching and optimization
- Support for object detection, instance segmentation, classification, OCR, keypoint detection, and more
- Vision-language models (Florence-2, PaliGemma, Qwen2.5-VL, etc.)
- Interactive segmentation (SAM, SAM2)
- Depth estimation models
- Gaze detection
- Open-vocabulary object detection
- Embeddings models (CLIP, Perception Encoder)

### Documentation
- Complete API reference documentation
- Getting started guides
- Model-specific documentation for all supported models
- How-to guides for common tasks
- Contributors guide
- Error reference documentation

### Backends
- ONNX Runtime support (CPU and GPU)
- PyTorch support (CPU, CUDA, MPS)
- TensorRT support for NVIDIA GPUs
- Automatic backend selection based on hardware

### Features
- Automatic model package negotiation
- Multi-device support (CPU, CUDA, MPS)
- Batch processing support
- Quantization support (FP32, FP16, INT8)
- Model dependency resolution
- Custom weights provider support
- Local model loading
- Docker support with pre-built images

---
