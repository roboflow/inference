# Cloud Streaming with inference-sdk

Use a registered camera to run a Workflow on Roboflow-managed compute. This example uses the SDK in this checkout. For published versions that lack `CloudStreamingClient`, follow the [HTTP quickstart](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/quickstart).

## Connect

Install `inference-sdk` from a build containing the client. [Connect a camera](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source), then set `ROBOFLOW_WORKSPACE` to the workspace slug and `ROBOFLOW_API_KEY` to a workspace credential with `video-inference-job:read`, `video-inference-job:create`, `workflow:read` and `model:infer`. Keep the key server-side. For the EU platform, set `ROBOFLOW_REGION=eu` before importing the SDK.

Run the connection snippet first. Then choose either the synchronous or the asynchronous preview below. Each preview starts a separate metered job.

```python
import os

from inference_sdk import CloudStreamingClient

cloud = CloudStreamingClient(
    workspace=os.environ["ROBOFLOW_WORKSPACE"],
    api_key=os.environ["ROBOFLOW_API_KEY"],
)
for source in cloud.list_cloud_video_sources()["sources"]:
    print(source["id"], source["name"], source["status"])
```

## Preview a Workflow synchronously

Set `SOURCE_ID` to the ID of a connected camera and `WORKFLOW_SLUG` to a published Workflow that accepts one image input. Preview consumes credits. The example requests one live result and cancels the job on exit. Interrupt with Ctrl+C if no results arrive. Check active jobs after an interrupted request or failed cancellation.

```python
from uuid import uuid4

source_id = os.environ["SOURCE_ID"]
workflow = os.environ["WORKFLOW_SLUG"]
cloud.get_cloud_workflow_interface(workflow)
start_key = str(uuid4())
job = cloud.create_cloud_video_job(
    source_id,
    {"workflowUrl": workflow, "purpose": "preview", "autoSize": True},
    idempotency_key=start_key,
)["job"]

try:
    for event in cloud.iter_live_results(job["id"]):
        if event["type"] == "gap":
            print("Skipped sequence range", event["fromSeq"], event["toSeq"])
            continue
        print(event["seq"], event["result"]["outputs"].keys())
        break
finally:
    cloud.cancel_cloud_video_job(job["id"])
```

Send only one of `workflowUrl`, `workflowSpecification`, or `modelId`. For a trained model, replace the body with `{"modelId": "your-project/1", "purpose": "preview"}`. For multiple cameras, follow the [multi-camera quickstart](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/multi-camera-quickstart). Use a deployment with automatic sizing disabled for multiple cameras. Read each non-null entry in `result["sources"]` for per-camera outputs. Closing a viewer leaves a deployment running.

## Preview a Workflow asynchronously

Each operation has an `_async` method with the same arguments and response fields. Use `async for` to read live results. In a running event loop, use `await preview()` in place of `asyncio.run(preview())`.

```python
import asyncio
from contextlib import aclosing
from uuid import uuid4


async def preview():
    start_key = str(uuid4())
    started = await cloud.create_cloud_video_job_async(
        os.environ["SOURCE_ID"],
        {
            "workflowUrl": os.environ["WORKFLOW_SLUG"],
            "purpose": "preview",
            "autoSize": True,
        },
        idempotency_key=start_key,
    )
    job_id = started["job"]["id"]
    try:
        async with asyncio.timeout(60), aclosing(cloud.iter_live_results_async(job_id)) as events:
            async for event in events:
                if event["type"] == "gap":
                    print("Skipped sequence range", event["fromSeq"], event["toSeq"])
                    continue
                print(event["seq"], event["result"]["outputs"].keys())
                break
    finally:
        await cloud.cancel_cloud_video_job_async(job_id)


asyncio.run(preview())
```

Cancelling the reader stops waiting for results. The explicit cancellation in `finally` requests that processing stop. Check the job state and any `successorJobId` to confirm shutdown.

## Results and retries

- A failed request raises `CloudStreamingError`. Check `status_code` for HTTP errors. The SDK shows recognized validation messages and safe status hints. It omits arbitrary server text that could contain secrets. After a lost creation response, reuse the same key, body and credential to avoid a second start. Omit the key only if a fresh attempt is appropriate.
- `iter_live_results(job_id, after=last_sequence)` polls finite pages with a short-lived results grant. It reports gaps, refreshes the grant and follows successor jobs. Keep your own history if needed. Sequence numbers restart with each execution. Use `jobId`, `executionGeneration` and `seq` together. Older jobs may report `None` for the generation. Resume with `after` only within the same execution.
- Both readers raise `CloudStreamingError` after five consecutive retryable poll failures. A successful page resets the count. A subscription that explicitly asks the reader to wait with `retryAfterSeconds` can continue waiting. Set an application timeout for a bounded wait.
- For direct WebSocket consumption, call `subscribe_cloud_video_job_results(job_id)` and follow [Live Results](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/live-results). Treat URLs and tokens as private. For annotated video use `watch_cloud_video_job(job_id, {})` for a [watch grant](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/consume-results).
- See [Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) for the API request and response fields. The SDK preserves camelCase JSON fields. Import request and response types such as `CloudCreateJobRequest` and `CloudStartResponse` from `inference_sdk.cloud_streaming_types` for static checking. Method names follow the OpenAPI operation IDs in snake_case.

## Migration

For managed live cameras, create a source and start a job. Changing the URL of a peer session cannot create one. For processing recorded files, use [Cloud Jobs](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-jobs). The hosted Serverless Video Streaming API is deprecated. [Self-hosted WebRTC examples](../webrtc_sdk/) still work against a compatible local Inference Server.
