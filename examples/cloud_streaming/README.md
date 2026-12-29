# Live inference with Cloud Streaming

Use this branch's `inference-sdk` build. Install the `webrtc` extra for webcam input or processed video. Set `ROBOFLOW_API_KEY` and `ROBOFLOW_WORKSPACE` on a trusted machine. For the EU platform, set `ROBOFLOW_REGION=eu` before importing the SDK.

## Run a Workflow on a connected camera

Set `SOURCE_ID` to an existing [Cloud Streaming source](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source) and `WORKFLOW_SLUG` to a saved Workflow with an image input. Choose a Workflow without external sinks for testing. Previews consume credits and Workflow steps can have side effects.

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

Use `await session.run_async()` instead of `session.run()` in an async application. Both accept sync or async callbacks. Choose one of a saved Workflow slug, an inline specification passed as `workflow`, or a trained model passed as `model_id="project-slug/3"`. Use `@session.on_data("predictions")` to select a specific output field.

## Publish a local webcam and display processed video

Reuse `cloud` from above. Choose the correct OpenCV device index and set `IMAGE_OUTPUT` to the name of a visualization output. The camera opens and sends frames to Roboflow when you call `run()`. Press q to stop.

```python
import cv2

from inference_sdk.webrtc import WebcamSource

session = cloud.stream(
    WebcamSource(device_id=int(os.environ["CAMERA_INDEX"])),
    workflow=os.environ["WORKFLOW_SLUG"],
    video_output=os.environ["IMAGE_OUTPUT"],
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

The publisher uses WHIP and the annotated video uses WHEP. Predictions and decoded BGR frames arrive independently. Video metadata contains playback time in seconds when available. Do not assume a frame matches the latest prediction.

A webcam session requires a workspace credential eligible for temporary sources. Folder-scoped keys cannot allocate them. The SDK renews the preview lease while running. Sessions end after at most one hour. Closing a session cancels its preview and releases its temporary source. A connected camera and its other deployments remain in place. If network access fails during cleanup, verify the job in the web app.

## Migrating from hosted WebRTC

Use `cloud.stream(WebcamSource(), workflow=...)` in place of hosted `client.webrtc.stream`. Pass the workspace when constructing the cloud client. Use a connected camera ID for RTSP. Keep using `InferenceHTTPClient.webrtc` for self-hosted Inference Servers.

To read an existing job, use `cloud.iter_live_results(job_id)` or `cloud.iter_live_results_async(job_id)`. Closing these iterators leaves the job running. To manage cameras, groups, schedules or continuous deployments, use the [Roboflow Python SDK](https://roboflow.github.io/roboflow-python/core/cloud-streaming/).
