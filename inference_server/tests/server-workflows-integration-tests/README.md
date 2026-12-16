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
Enterprise MMP. The functional run includes 183 checks. The load directory
adds five more and can run on a separate schedule. To run just the original
13 scenarios per engine, select the smoke marker.

```bash
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" -m smoke "$suite/v1" "$suite/v2"
```

Keep `tests/workflows/integration_tests/execution/assets/{dogs,car,crowd}.jpg`
available. The smoke and load tests use `yolov8n-640`, `yolov8n-seg-640`,
`yolov8n-pose-640` and `dog-breed-xpaq6/1`. The full suite also needs
`deepfashion2-1000-items/1` for multi-label classification.

| Selection | Checks | Scope |
| --- | ---: | --- |
| `v1/test_v1_execution.py` | 85 | V1 graphs with V1 HTTP assertions |
| `v2/test_v2_execution.py` | 85 | V2 graphs with the same HTTP assertions |
| `v2/test_contract.py` | 12 | Six direct comparisons and six V2 rejection cases |
| `v2/test_sdk_compatibility.py` | 1 | Unchanged SDK consuming both versions |

Run the execution files separately to isolate an engine. The full `v2`
directory also calls V1 for comparisons. The negative cases check missing
images, invalid selectors, duplicate steps, unknown blocks, explicit model
packages and profiling. They must return HTTP 422.

### Coverage and compatibility

The graphs in `scenarios.py` and `acceptance.py` adapt cases from
`tests/workflows/integration_tests/execution` to real HTTP inputs.
The counts include parameterized variants. The shared assertions cover
preprocessing, classical CV, overlays, crops and origins, classification,
detection, pose, segmentation, sorting, filtering, renaming, consensus,
difference, merging, stitching, switch branches, templates, multi-input
graphs, ordered batches, empty results, prediction lineage and exclusions.

| Source graph difference | How the suite handles it |
| --- | --- |
| Custom model confidence | V1 uses `confidence_mode` and `custom_confidence`. V2 uses `confidence` on detection. |
| Bounding rectangle selector | V1 selects `detections_with_rect`. V2 selects `predictions`. Both return four corners and an angle. |
| Contour detection | V1 also accepts the original image as `raw_image`. |
| Relative crop | Both engines use the published spelling `relative_statoic_crop@v1`. |
| Execution-specific IDs and timings | Check relationships within a response and compare semantic values across requests. |

The suite exercises the server's selected local blocks. It does not cover
every execution-engine test. SAHI slicing, nested workflows, custom code,
external integrations and stateful video sessions are outside this HTTP
matrix. Keep new functional cases in `Acceptance` so they do not increase
the load budget.

### Mixed workflow traffic

The mixed load test warms all 26 version/case pairs, then sends eight rounds with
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
