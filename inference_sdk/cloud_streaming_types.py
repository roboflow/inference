"""Cloud Streaming wire types from roboflow/docs a784deb8, cloud-streaming.yaml.

These annotations preserve the JSON keys and do not filter extra server fields.
"""

from typing import Any, Literal, Required, TypedDict


class CloudVideoSource(TypedDict):
    """Camera identity in a temporary publishing grant."""

    id: str


class CloudVideoJob(TypedDict):
    """Fields needed to start and monitor a preview."""

    id: str
    state: str


class CloudTemporarySourceRequest(TypedDict, total=False):
    """Cloud temporary source request fields."""

    name: str
    cell: str


class CloudTemporarySourceGrant(TypedDict):
    """Cloud temporary source grant fields."""

    source: CloudVideoSource
    sourceId: str
    grantExpiresAt: int
    whipUrl: str


class CloudWatchRequest(TypedDict, total=False):
    """Cloud watch request fields."""

    output: str | None
    sourceIds: list[str] | None


class CloudWatchGrant(TypedDict, total=False):
    """Cloud watch grant fields."""

    watch: Required[dict[str, Any]]
    executionGeneration: int
    whepUrl: Required[str]
    rtspsUrl: Required[str | None]
    processorAccessToken: Required[str]
    cameras: list[dict[str, Any]]


class CloudResultSubscription(TypedDict, total=False):
    """Cloud result subscription fields."""

    jobId: Required[str]
    state: Required[str]
    ended: Required[bool]
    successorJobId: str
    retryAfterSeconds: int
    executionGeneration: int
    eventsUrl: str
    pollUrl: str
    accessToken: str
    accessTokenExpiresAt: int


class CloudCreateJobRequest(TypedDict, total=False):
    """Arguments for one preview owned by a session."""

    workflowUrl: str
    workflowSpecification: dict[str, Any]
    modelId: str
    workflowParameters: dict[str, Any]
    imageOutput: str
    purpose: Required[Literal["preview"]]
    autoSize: bool


class CloudStopSession(TypedDict):
    """Cloud stop session fields."""

    source: CloudVideoSource
    stopRequested: Literal[True]


class CloudStartResponse(TypedDict, total=False):
    """Cloud start response fields."""

    job: Required[CloudVideoJob]


class CloudJobResponse(TypedDict):
    """Cloud job response fields."""

    job: CloudVideoJob


class CloudPreviewHold(TypedDict):
    """Cloud preview hold fields."""

    held: bool


class _EventIdentity(TypedDict):
    jobId: str
    executionGeneration: int | None


class CloudResult(_EventIdentity):
    """One prediction and its sequence within an execution."""

    type: Literal["result"]
    seq: int
    result: dict[str, Any]


class CloudGap(_EventIdentity):
    """Inclusive range of results no longer available for replay."""

    type: Literal["gap"]
    fromSeq: int
    toSeq: int


CloudEvent = CloudResult | CloudGap
