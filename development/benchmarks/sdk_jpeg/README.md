# SDK JPEG input preparation

From the repository root, run the benchmark with the SDK HTTP dependencies installed. It loads all inputs once, checks exact strings and scale metadata, and alternates the encoder order. Each CSV row gives mean wall time over eight calls and peak traced allocation from a separate call. OpenCV uses one thread.

```sh
PYTHONPATH=. python development/benchmarks/sdk_jpeg/benchmark.py tests/inference/models_predictions_tests/assets/*.jpg
```

## Optional uint16 research comparison

The native experiment uses the Nytro 3.1.0 CLI, Python development headers, the matching Nytro runtime archive and Z3. It requires a supported little-endian CPU and a contiguous uint16 input. Build outside the checkout. Set NYTRO_RUNTIME_LIB to the path of the installed libnytro_runtime.a. Review the [Nytro license](https://github.com/openlumeo/nytro/blob/879933a449b1d5db22bd08824f1b6cab3a78bb39/LICENSE) before use.

```sh
work=$(mktemp -d)
nytro build development/benchmarks/sdk_jpeg/native/rf_nytro_uint16.py --backend c --out-dir "$work" --runtime-lib "$NYTRO_RUNTIME_LIB" --python-include "$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
nytro-check "$work/rf_nytro_uint16.pyrcert" --pyvir "$work/rf_nytro_uint16.pyvir" --smt "$work/rf_nytro_uint16.smt2" --smt-solver "$(command -v z3)" --require-external
curl -fsSL https://raw.githubusercontent.com/opencv/opencv_extra/ebb4b9942af3e7ba064cc0b357e40baf9cc9ec37/testdata/cv/rgbd/depth.png -o "$work/depth.png"
PYTHONPATH=".:$work" python development/benchmarks/sdk_jpeg/benchmark.py --nytro "$work/depth.png"
```

Expected depth PNG SHA-256: `0b870cf0a8a9929a8abdf0be3c7c9e74b34776f2e29239b4900119ee5ce2853c`. The SDK uses its ordinary encoder outside this benchmark. Compilation, input decoding, network transport and model execution are outside the timing boundary.
