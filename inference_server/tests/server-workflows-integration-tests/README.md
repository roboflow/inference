# server-workflows-integration-tests

These tests exercise a live self-hosted server using equivalent workflow graphs on
both engines. Enable `ENABLE_WORKFLOWS_V2=true` and install the matching Workflows
checkout on both sides. Use a disposable server with access to Roboflow weights.
Model downloads and authorization can contact Roboflow. The graphs contain no
external API blocks, platform writes or sinks.

Run from the public repo root with pytest, requests, NumPy, OpenCV, Workflows
and the inference SDK installed. Mount the Roboflow key read-only **in the client**
at `/run/secrets/rf_api_key`. Override the mount path with
`WORKFLOWS_TEST_KEY_FILE`. The client sends the key in the request body.
Only target a trusted server and use TLS outside loopback.

```bash
export WORKFLOWS_TEST_URL=http://127.0.0.1:19076
suite=inference_server/tests/server-workflows-integration-tests
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" "$suite/v1" "$suite/v2"
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" -s "$suite/load"
```

### CI selection

Use the same commands against Community direct, Enterprise direct and
Enterprise MMP. The functional run includes 223 checks. The load directory
adds five more and can run on a separate schedule. To run just the original
13 scenarios per engine, select the smoke marker.

```bash
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" -m smoke "$suite/v1" "$suite/v2"
```

Keep `tests/workflows/integration_tests/execution/assets/{dogs,car,crowd}.jpg`
available. The smoke and load tests use `yolov8n-640`, `yolov8n-seg-640`,
`yolov8n-pose-640` and `dog-breed-xpaq6/1`. The full suite also needs
`deepfashion2-1000-items/1` for multi-label classification.

### Find a workflow

Each test contains its complete workflow dictionary, runtime inputs and assertions.
Matching V1 and V2 tests have the same function name. To compare one pair, run
both files with the same pytest selector.

```bash
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" \
  "$suite/v1/test_v1_crops.py::test_replace_classes" \
  "$suite/v2/test_v2_crops.py::test_replace_classes"
```

| Workflows | V1 | V2 | Cases per engine |
| --- | --- | --- | ---: |
| Smoke tests | [V1](v1/test_v1_execution.py) | [V2](v2/test_v2_execution.py) | 13 |
| Preprocessing and classical CV | [V1](v1/test_v1_preprocessing.py) | [V2](v2/test_v2_preprocessing.py) | 16 |
| Static and dynamic crops, class replacement, stitching | [V1](v1/test_v1_crops.py) | [V2](v2/test_v2_crops.py) | 10 |
| Filtering, sorting, offsets, merging and consensus | [V1](v1/test_v1_detections.py) | [V2](v2/test_v2_detections.py) | 15 |
| Overlays and classification labels | [V1](v1/test_v1_visualizations.py) | [V2](v2/test_v2_visualizations.py) | 16 |
| Switches, properties, templates and runtime parameters | [V1](v1/test_v1_routing.py) | [V2](v2/test_v2_routing.py) | 8 |
| Multiple inputs, ordered batches and output exclusions | [V1](v1/test_v1_inputs_outputs.py) | [V2](v2/test_v2_inputs_outputs.py) | 7 |
| Slicing, SAHI, measurements, matching, formatters and more | [V1](v1/test_v1_catalogue.py) | [V2](v2/test_v2_catalogue.py) | 15 paired, 5 additional V2 |
| Total | 100 | 105 | 205 combined |

The V2 directory also includes six [direct comparisons](v2/test_contract.py)
and one [SDK compatibility test](v2/test_sdk_compatibility.py) that run both
versions. The [schema test](v2/test_definition_schema.py) checks structural schema, catalogue, configured outputs, validation and interface discovery.
The [V1](v1/test_v1_workload.py) and [V2](v2/test_v2_workload.py) workload
tests check the shared graph, operations, dimensions and model inventory.
Six [rejection tests](v2/test_rejections.py) check for HTTP 422.
To run V2 alone, select `"$suite"/v2/test_v2_*.py`.

### Coverage and compatibility

The graphs adapt cases from `tests/workflows/integration_tests/execution`
to real HTTP inputs. [scenarios.py](scenarios.py) provides the HTTP client,
image fixtures and common response checks.

| Source graph difference | How the suite handles it |
| --- | --- |
| Custom model confidence | V1 uses `confidence_mode` and `custom_confidence`. V2 uses `confidence` on detection. |
| Bounding rectangle selector | V1 selects `detections_with_rect`. V2 selects `predictions`. Both return four corners and an angle. |
| Contour detection | V1 also accepts the original image as `raw_image`. |
| Relative crop | Both engines use the published spelling `relative_statoic_crop@v1`. |
| Execution-specific IDs and timings | Check relationships within a response and compare semantic values across requests. |

The V2-only graphs cover brightness gates, inversion, resizing, mosaics,
an inline child workflow and a disabled file sink. The suite does not contact
external integrations, enable file writes or run stateful video sessions.

### Mixed workflow traffic

The load suite has its own [V1](load/v1_workflows.py) and [V2](load/v2_workflows.py)
workflow definitions. Adding functional cases leaves the load budget unchanged.
The mixed load test warms all 34 version/case pairs, then sends eight rounds with
six synchronous clients. Change `WORKFLOWS_LOAD_ROUNDS` (1–100) or
`WORKFLOWS_LOAD_CONCURRENCY` (1–16) for a different GPU budget. Every response
must pass the same checks as the functional suite. Measured throughput and
p50/p95 include client decoding and assertions. They exclude warm-up and
serve as diagnostics without a hardware-specific performance threshold.

### Concurrent V1 and V2 requests for the same model

The load directory also includes a separate test for shared models. To run
only that test, use the same environment and suite path as above.

```bash
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" -s "$suite/load/test_shared_models.py"
```

Each of the four models receives eight synchronized waves of six clients by
default (192 measured requests total). Each wave targets one model, splits
clients between engines and requires overlapping V1 and V2 HTTP calls.
The test validates all responses and reports HTTP p95 separately per engine
and model. The same rounds and concurrency settings apply. One client skips
these concurrent cases.

Enable the server's standard `GET /model/registry` endpoint for this test.
After warming both versions and again after each model's waves, the test
expects exactly one matching logical registration. This checks the server's
view of the model. It cannot count physical replicas inside the manager or
prove simultaneous GPU execution.
