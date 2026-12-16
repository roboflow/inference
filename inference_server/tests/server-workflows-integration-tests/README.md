# server-workflows-integration-tests

These tests exercise a live self-hosted server using the same workflow graphs on
both engines. Enable `ENABLE_WORKFLOWS_V2=true` and install the matching Workflows
checkout on both sides. Use a disposable server with access to Roboflow weights.
Model downloads and authorization can contact Roboflow. The graphs contain no
external API blocks, platform writes or sinks.

Run from the public repo root with pytest, requests, NumPy, OpenCV and the
Workflows package installed. Mount the Roboflow key read-only **in the client**
at `/run/secrets/rf_api_key`. Override the mount path with
`WORKFLOWS_TEST_KEY_FILE`. The client sends the key in the request body.
Only target a trusted server and use TLS outside loopback.

```bash
export WORKFLOWS_TEST_URL=http://127.0.0.1:19076
suite=inference_server/tests/server-workflows-integration-tests
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" "$suite/v1" "$suite/v2"
python -m pytest -c "$suite/pytest.ini" --confcutdir="$suite" -s "$suite/load"
```

Either version directory can run independently. Keep the public checkout's
`tests/workflows/integration_tests/execution/assets/{dogs,car,crowd}.jpg` available.
The cases cover detection, empty results, ordered batches, classification,
crop-to-classifier fan-out, instance masks, pose, visualizations, focus,
grayscale, blur and contours. They use `yolov8n-640`, `yolov8n-seg-640`,
`yolov8n-pose-640` and `dog-breed-xpaq6/1`. V2 assertions decode native tensors.

The load test warms all 26 version/case pairs, then sends eight rounds with
six synchronous clients. Change `WORKFLOWS_LOAD_ROUNDS` (1–100) or
`WORKFLOWS_LOAD_CONCURRENCY` (1–16) for a different GPU budget. Every response
must pass the same checks as the functional suite. Measured throughput and
p50/p95 include client decoding and assertions. They exclude warm-up and
serve as diagnostics without a hardware-specific performance threshold.
