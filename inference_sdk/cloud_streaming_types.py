"""Cloud Streaming wire types from roboflow/docs a784deb8, cloud-streaming.yaml.

These annotations preserve the JSON keys and do not filter extra server fields.
"""

from typing import Any, Literal, Required, TypedDict


class CloudStreamGroup(TypedDict):
    """Cloud stream group fields."""

    id: str
    name: str
    sourceIds: list[str]
    created_at: int
    updated_at: int


class CloudCreateStreamGroupRequest(TypedDict):
    """Cloud create stream group request fields."""

    name: str
    sourceIds: list[str]


class CloudStreamGroupSourcesRequest(TypedDict):
    """Cloud stream group sources request fields."""

    sourceIds: list[str]


class CloudRenameStreamGroupRequest(TypedDict):
    """Cloud rename stream group request fields."""

    name: str


class CloudVideoSource(TypedDict, total=False):
    """Cloud video source fields."""

    id: Required[str]
    workspace: str
    name: Required[str]
    kind: Required[str]
    status: Required[str]
    created_at: int
    origin: dict[str, Any]
    connectorId: str
    localId: str
    videoUploadId: str
    lastSeen: int
    lastVideoAt: int | None
    streamUrl: str
    streamState: str | None
    streamError: dict[str, Any] | None
    availableProcessorSizes: list[str]
    persistentWorkflowsAvailable: bool
    public: bool
    canPublish: bool
    shared: bool
    connectionType: str
    publisher: str
    temporary: dict[str, Any]


class CloudProcessingSchedule(TypedDict):
    """Cloud processing schedule fields."""

    timezone: str
    windows: list[dict[str, Any]]


class CloudVideoJob(TypedDict, total=False):
    """Cloud video job fields."""

    id: Required[str]
    workspace: str
    sourceId: Required[str]
    sourceName: str
    state: Required[
        Literal[
            "queued",
            "claimed",
            "running",
            "waiting",
            "blocked",
            "stopped",
            "completed",
            "cancelled",
            "error",
        ]
    ]
    purpose: Required[Literal["preview", "deployment"]]
    mode: Literal["batch", "stream"]
    tier: str
    processorSize: str
    workflowUrl: str | None
    managedWorkflow: Literal[True]
    modelId: str | None
    workflowSpecification: dict[str, Any] | None
    workflowParameterKeys: list[str]
    imageOutput: str | None
    maxFps: float | None
    captureOptions: str | None
    captureBufferSize: int | None
    recoveryPolicy: Literal["none", "always"]
    desiredState: Literal["enabled", "stopped"]
    waitingReason: str | None
    schedule: CloudProcessingSchedule | None
    cancelRequested: bool
    executionGeneration: int
    executionCell: str
    processorId: str | None
    processorUrl: str | None
    stats: dict[str, Any] | None
    attempts: int
    created_at: int
    updated_at: int
    queuedAt: int
    heartbeatAt: int | None
    temporarySessionId: str
    sharedSource: bool
    previewWorkflowId: str | None
    previewExpiresAt: int
    previewOwnerUntil: int
    disabledSinkCount: int
    promotedAt: int
    promotionUnavailableReason: str | None
    predecessorJobId: str
    successorJobId: str
    stopReason: str
    error: str | None
    lastError: dict[str, Any] | None
    resultsUploadedAt: int
    resultsFiles: list[str]
    priceAvailable: bool
    processingPrice: dict[str, Any]
    activity: list[dict[str, Any]]
    additionalSourceIds: list[str]
    batchWaitMs: int
    unavailableSourceIds: list[str] | None


class CloudWorkflowInterface(TypedDict):
    """Cloud workflow interface fields."""

    outputs: list[dict[str, Any]]
    degraded: bool
    parameters: list[dict[str, Any]]


class CloudSourcePreviewFile(TypedDict):
    """Cloud source preview file fields."""

    kind: Literal["file"]
    playbackUrl: str


class CloudSourcePreviewLive(TypedDict, total=False):
    """Cloud source preview live fields."""

    kind: Required[Literal["live"]]
    whepUrl: Required[str]
    cell: Required[str]
    hlsUrl: str
    placementGeneration: int
    expiresAt: int


CloudSourcePreview = CloudSourcePreviewFile | CloudSourcePreviewLive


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


class CloudPullCapabilities(TypedDict):
    """Cloud pull capabilities fields."""

    available: bool
    maxSources: int
    schemes: list[str]
    providers: list[str]


class CloudPullSourceRequest(TypedDict, total=False):
    """Cloud pull source request fields."""

    name: Required[str]
    url: Required[str]
    username: str
    password: str
    acceptTerms: Required[Literal[True]]


class CloudPullSourceUpdate(TypedDict, total=False):
    """Cloud pull source update fields."""

    name: str
    url: str
    username: str
    password: str
    trustCertificate: bool
    retest: bool
    restartWorkflows: bool


class CloudPullSource(TypedDict, total=False):
    """Cloud pull source fields."""

    id: Required[str]
    workspace: str
    name: Required[str]
    kind: Required[Literal["pull"]]
    connectionType: Literal["pull"]
    portability: str
    created_at: int
    origin: dict[str, Any]
    thumbnailUpdatedAt: int | None
    status: Required[
        Literal["testing", "failed", "ready", "connected", "offline", "blocked"]
    ]
    streamState: str
    pull: Required[dict[str, Any]]


class CloudSourceRecordingRequest(TypedDict):
    """Cloud source recording request fields."""

    durationSeconds: int


class CloudSourceRecording(TypedDict):
    """Cloud source recording fields."""

    id: str
    sourceId: str
    state: Literal[
        "queued", "starting", "recording", "saving", "completed", "failed", "cancelled"
    ]
    durationSeconds: int
    createdAt: int
    startedAt: int | None
    finishedAt: int | None
    progress: dict[str, Any]
    result: dict[str, Any] | None
    failureReason: Literal[
        "source_unavailable",
        "unsupported_codec",
        "no_video",
        "upload_failed",
        "upload_refused",
        "recorder_busy",
        "recorder_stopped",
        "invalid_request",
        "internal",
        "recorder_unavailable",
        "recorder_lost",
        "save_failed",
        None,
    ]
    requestedBy: str | None


class CloudSourceRecordingList(TypedDict):
    """Cloud source recording list fields."""

    recordings: list[CloudSourceRecording]
    available: bool
    maxDurationSeconds: int
    unavailableReason: str | None


class CloudBatchResults(TypedDict):
    """Cloud batch results fields."""

    files: dict[str, str]


class CloudCreateGroupJobRequest(TypedDict, total=False):
    """Cloud create group job request fields."""

    workflowUrl: str
    workflowSpecification: dict[str, Any]
    modelId: str
    includeDefaultVisualizations: bool
    workflowParameters: dict[str, Any] | None
    imageOutput: str | None
    mode: Literal["batch", "stream"]
    purpose: Literal["preview", "deployment"]
    replaceDeployments: bool
    previewWorkflowId: str | None
    recoveryPolicy: Literal["none", "always"]
    tier: Literal["gpu"]
    processorSize: Literal["gpu-s-v1", "gpu-m-v1", "gpu-l-v1"]
    autoSize: bool
    maxFps: float | None
    captureOptions: str | None
    captureBufferSize: int | None
    cell: str | None
    batchWaitMs: int
    moveCameras: bool
    processingEntrySurface: Literal["cloud_streams_ui", "workflow_preview", "unknown"]


class CloudCreateJobRequest(CloudCreateGroupJobRequest, total=False):
    """Cloud create job request fields."""

    additionalSourceIds: list[str]


class CloudSources(TypedDict):
    """Cloud sources fields."""

    sources: list[CloudVideoSource]


class CloudStopSession(TypedDict):
    """Cloud stop session fields."""

    source: CloudVideoSource
    stopRequested: Literal[True]


class CloudPreviewRequest(TypedDict, total=False):
    """Cloud preview request fields."""

    cell: str | None


class CloudRecordingResponse(TypedDict):
    """Cloud recording response fields."""

    recording: CloudSourceRecording


class CloudGroups(TypedDict):
    """Cloud groups fields."""

    groups: list[CloudStreamGroup]


class CloudDeletedGroup(TypedDict):
    """Cloud deleted group fields."""

    id: str
    deleted: Literal[True]


class CloudAddedSources(CloudStreamGroup):
    """Group after updating camera membership."""

    added: list[str]


class CloudRemovedSources(CloudStreamGroup):
    """Group after updating camera membership."""

    removed: list[str]


class CloudStartResponse(TypedDict, total=False):
    """Cloud start response fields."""

    job: Required[CloudVideoJob]
    replacedJobIds: list[str]
    stillRunningJobIds: list[str]
    replacementIncomplete: bool
    otherDeploymentJobIds: list[str] | None
    warnings: list[str]


class CloudJobs(TypedDict):
    """Cloud jobs fields."""

    jobs: list[CloudVideoJob]


class CloudJobResponse(TypedDict):
    """Cloud job response fields."""

    job: CloudVideoJob


class CloudScheduleRequest(TypedDict):
    """Cloud schedule request fields."""

    schedule: CloudProcessingSchedule | None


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
