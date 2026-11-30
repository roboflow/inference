# Compact root-coordinate conversion

This change builds on inference #3099. Only compact inputs retain compact outputs;
existing dense predictions and tensor-native execution keep their representations.
Translation changes compact offsets. Resizing processes one full mask at a time
with the existing OpenCV `INTER_NEAREST` operation: independently resizing a tight
crop changes its sampling grid and does not preserve pixels at fractional scales.

The conversion retains existing metadata and RLE serialization behavior. It does
not change the wire format or fix unrelated coordinate/RLE semantics. Invalid
crop placement retains the existing dense fallback/error behavior. Consumers
that explicitly request a dense array can still allocate an entire mask stack.

## Reproduce

From each checkout root, with identical dependencies (Python 3.12.12, NumPy 2.3.5,
Supervision 0.30.6, torch 2.6.0), run the **same** benchmark file:

```sh
PYTHONPATH=.:workflows:inference_models python /absolute/path/to/benchmark.py
```

The measurements below compare historical baseline
`5c10a74ea34761fe205f52a767b7ede918ce7972` with this optimization before the main
integration; they are not fresh measurements against the current PR base.
The fixture has 300 compact masks from a 320x320 crop in a 1920x1080 image,
including holes, and tests translation alone and translation with 1.5x scaling.
The fixture has no cached `rle_mask`, so it excludes RLE refresh. SAM3 RLE
predictions need additional full-frame decoding and encoding one instance at a
time after geometry changes. No model, GPU, network or video is involved.
Each checkout runs in a fresh
process. `tracemalloc` measures peak allocations during conversion; peak RSS
includes imports and fixture setup, and is a process high-water mark.

Local macOS / Apple Silicon measurements:

| Conversion | Baseline traced peak | Updated traced peak | Baseline process peak RSS | Updated process peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Translation | 1,246,416,546 B | 245,200 B | 1,617,084,416 B | 366,968,832 B |
| Translation + 1.5x resize | 1,315,466,487 B | 1,264,378 B | 1,688,715,264 B | 370,589,696 B |

These numbers measure the conversion seam, not a ten-minute video or an 8-GiB
worker's safe concurrency. Fragmented masks can require more RLE storage.
Unit tests compare every mask pixel, geometry, metadata, input immutability and
serialized RLE/polygon outputs against the dense path, including fractional and
anisotropic resizing, holes, empty masks and crop edges. Translation tests
without cached RLE reject full-frame materialization. With RLE refresh or
resizing, dense temporaries are per instance rather than an N-instance stack.
