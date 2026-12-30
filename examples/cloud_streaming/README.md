# Live inference with Cloud Streaming

The base package supports WebSocket and HTTP polling for predictions from a connected camera. Install the `webrtc` extra to publish a webcam or receive processed video.

```bash
# Connected camera, predictions only
pip install --upgrade inference-sdk

# Local webcam input or processed video playback
pip install --upgrade "inference-sdk[webrtc]"
```

For direct requests without the SDK, see the [HTTP quickstart](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/quickstart#http-api).

Set `ROBOFLOW_API_KEY` and `ROBOFLOW_WORKSPACE` on a trusted machine. For the EU platform, set `ROBOFLOW_REGION=eu` before importing the SDK.

## Run a Workflow on a connected camera

Set `SOURCE_ID` to a connected camera's ID. Open the stream in the Roboflow dashboard and copy the ID from the end of its stream URL. You can also read the `id` from [GET /{workspace}/video-sources/v1](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source#list-registered-sources) or use `workspace.cloud_streaming.list_cloud_video_sources()` in the [Roboflow Python SDK](https://roboflow.github.io/roboflow-python/core/cloud-streaming/).

Set `WORKFLOW_SLUG` to a saved Workflow with an image input. Choose a Workflow without external sinks for testing. Previews consume credits and Workflow steps can have side effects.

```python
import os

from inference_sdk import CloudStreamingClient

cloud = CloudStreamingClient(
    workspace=os.environ["ROBOFLOW_WORKSPACE"],
    api_key=os.environ["ROBOFLOW_API_KEY"],
)
session = cloud.stream(
    os.environ["SOURCE_ID"],
    workflow=os.environ["WORKFLOW_SLUG"],
)

@session.on_data()
def handle_outputs(outputs, event):
    print(event["seq"], list(outputs))
    session.close()

session.run()
```

This example uses a WebSocket by default and closes the preview after the first result. Remove `session.close()` to keep reading. Choose one of a saved Workflow slug, an inline specification passed as `workflow`, or a trained model passed as `model_id="project-slug/3"`. Use `@session.on_data("predictions")` to select a specific output field.

## Choose a results transport and run asynchronously

Use `ResultsTransport.WEBSOCKET` (`"websocket"`) for results as they arrive. Choose `ResultsTransport.POLLING` (`"polling"`) for networks that cannot keep a WebSocket open. Polling reads batches of results and waits one second between pages. Calling `session.close()` in a handler stops delivery even if the batch contains more results. Either transport works with `session.run()` and `await session.run_async()`. Both accept synchronous or asynchronous callbacks. Transport selection only affects predictions.

Reuse `cloud` from above. In an application with a running event loop, call `await main()` directly.

```python
import asyncio

from inference_sdk import ResultsTransport

async def main():
    session = cloud.stream(
        os.environ["SOURCE_ID"],
        workflow=os.environ["WORKFLOW_SLUG"],
        results_transport=ResultsTransport.POLLING,
    )

    @session.on_data()
    async def handle_outputs(outputs, event):
        print(event["seq"], list(outputs))
        session.close()

    await session.run_async()

asyncio.run(main())
```

For an existing job, both `cloud.iter_live_results(job_id)` and `cloud.iter_live_results_async(job_id)` accept the same `results_transport` option. WebSocket starts with new results. Polling can include recent results. Pass `after` with the last sequence you processed to resume within the same execution. Watch for `gap` events when results have expired from the replay window. Closing a reader leaves the job running.

## Publish a local webcam and display processed video

Reuse `cloud` from above. The default camera is OpenCV device index `0`. To use another camera, pass its local index, for example `WebcamSource(device_id=1)`. Device order depends on your computer. Replace `"output_image"` with the name of your Workflow’s visualization output. The camera opens and sends frames to Roboflow when you call `run()`. Press q to stop.

```python
import cv2

from inference_sdk.webrtc import WebcamSource

session = cloud.stream(
    WebcamSource(),
    workflow=os.environ["WORKFLOW_SLUG"],
    video_output="output_image",
)

@session.on_frame
def show(frame, metadata):
    cv2.imshow("Cloud Streaming", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        session.close()

try:
    session.run()
finally:
    cv2.destroyAllWindows()
```

The SDK allocates a temporary source, publishes webcam video directly to the assigned media relay over WebRTC (WHIP), and starts a preview on that source. Registering a frame callback opens a separate WebRTC connection (WHEP) for processed video. Predictions and decoded BGR frames arrive independently. While a frame callback runs, only the newest pending frame is kept. Keep synchronous callbacks short. For blocking work, use `await asyncio.to_thread(...)` inside an async callback. Video metadata contains playback time in seconds when available. Do not assume a frame matches the latest prediction.

If playback ends or no frame arrives for 30 seconds while the preview is active, the SDK tries to reconnect up to twice per session. Predictions can continue during recovery. If playback cannot recover, the SDK raises `CloudStreamingError` and cleans up the preview. You can also call `session.close()` from another thread while frames are unavailable.

A webcam session requires a workspace credential eligible for temporary sources. Folder-scoped keys cannot allocate them. The SDK renews the preview lease while running. Sessions end after at most one hour. Closing a session cancels its preview and releases its temporary source. A connected camera and its other deployments remain in place. If cancellation still fails after retries, check the job ID in the error and stop the preview in the web app.

The SDK retries temporary connection errors and rate limits. On an uncertain start it retries once with the same idempotency key. Results readers stop after five consecutive failures. A lost preview lease ends the session. Catch `CloudStreamingError` around `run()` or `await session.run_async()` to handle these failures.

HTTP and WebSocket requests respect `HTTPS_PROXY` and `NO_PROXY`. WebRTC media still needs a direct connection to the relay.

## Migrating from hosted WebRTC

Use `cloud.stream(WebcamSource(), workflow=...)` in place of hosted `client.webrtc.stream`. Pass the workspace when constructing the cloud client. Use a connected camera ID for RTSP. For `MJPEGSource`, `ManualSource` and `LocalStreamSource`, use `InferenceHTTPClient.webrtc` with a self-hosted Inference Server. For stored files use [Cloud Jobs](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-jobs).

To manage cameras, groups, schedules or continuous deployments, use the [Roboflow Python SDK](https://roboflow.github.io/roboflow-python/core/cloud-streaming/).
