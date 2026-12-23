"""Reusable declarations for built-in blocks. Individual hooks refine these defaults."""

from roboflow_workflows.execution_engine.entities.workload import (
    Runtime,
    RuntimeInputMode,
    RuntimeRestriction,
    Severity,
    WorkOperation,
)
from roboflow_workflows.v2.engine.declaration import StaticWorkload

_STATELESS = [Runtime.HOSTED_SERVERLESS, Runtime.DEDICATED_DEPLOYMENT]
_CACHE = (
    RuntimeRestriction(
        code="in_process_cache_not_shared_across_workers",
        severity=Severity.SOFT,
        note="An in-process cache is local to its worker.",
        applies_to_runtimes=_STATELESS,
    ),
)
_TEMPORAL = (
    RuntimeRestriction(
        code="stateful_video_state_resets_on_stateless_http",
        severity=Severity.SOFT,
        note="Independent workflow sessions do not share frame history.",
        applies_to_runtimes=_STATELESS,
        applies_to_input_modes=[RuntimeInputMode.VIDEO],
    ),
    RuntimeRestriction(
        code="temporal_block_no_benefit_on_still_image",
        severity=Severity.SOFT,
        note="A still image supplies no temporal history.",
        applies_to_input_modes=[RuntimeInputMode.IMAGE],
    ),
)
_COOLDOWN = (
    RuntimeRestriction(
        code="cooldown_timer_resets_on_stateless_http",
        severity=Severity.SOFT,
        note="A new session starts with a fresh cooldown timer.",
        applies_to_runtimes=_STATELESS,
    ),
)
_LOCAL_FILE = (
    RuntimeRestriction(
        code="local_storage_access_disabled",
        severity=Severity.HARD,
        note="The host must explicitly permit writing local files.",
        applies_to_configuration={"allow_access_to_file_system": False},
    ),
    RuntimeRestriction(
        code="ephemeral_container_disk_loses_writes",
        severity=Severity.SOFT,
        note="Files on ephemeral storage disappear with the container.",
        applies_to_runtimes=[Runtime.HOSTED_SERVERLESS],
    ),
    RuntimeRestriction(
        code="writes_to_deployment_volume_not_retrievable",
        severity=Severity.SOFT,
        note="Files on the deployment volume cannot be fetched through the API.",
        applies_to_runtimes=[Runtime.DEDICATED_DEPLOYMENT],
    ),
)
_ENVIRONMENT = (
    RuntimeRestriction(
        code="environment_variable_access_disabled",
        severity=Severity.HARD,
        note="The host must grant access to environment variables.",
        applies_to_configuration={
            "ALLOW_WORKFLOW_BLOCKS_ACCESSING_ENVIRONMENTAL_VARIABLES": False
        },
    ),
)

ACTION_RECOGNITION = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.MODEL_INFERENCE),
    restrictions=_TEMPORAL,
)

CACHE_READ = StaticWorkload((WorkOperation.CACHE_READ,), restrictions=_CACHE)

CACHE_READ_AND_CACHE_WRITE = StaticWorkload(
    (
        WorkOperation.CACHE_READ,
        WorkOperation.CACHE_WRITE,
    ),
    restrictions=_CACHE,
)

CACHE_WRITE = StaticWorkload((WorkOperation.CACHE_WRITE,), restrictions=_CACHE)

COMPOSITE_VISUALIZATION = StaticWorkload(
    (WorkOperation.VISUALIZATION, WorkOperation.IMAGE_COMPOSITION)
)

CONDITIONAL_CONTROL = StaticWorkload(
    (
        WorkOperation.FLOW_CONTROL,
        WorkOperation.EXPRESSION_EVALUATION,
    )
)

COOLDOWN_FLOW_CONTROL = StaticWorkload(
    (WorkOperation.FLOW_CONTROL,), restrictions=_COOLDOWN
)

DATA_TRANSFORMATION = StaticWorkload((WorkOperation.DATA_TRANSFORMATION,))

DETECTION_MATCHING = StaticWorkload((WorkOperation.DETECTION_MATCHING,))

DETECTION_PROCESSING = StaticWorkload((WorkOperation.DETECTION_PROCESSING,))

DETECTION_QUERY = StaticWorkload(
    (
        WorkOperation.DETECTION_PROCESSING,
        WorkOperation.EXPRESSION_EVALUATION,
    )
)

ENVIRONMENT_READ = StaticWorkload(
    (WorkOperation.ENVIRONMENT_READ,), restrictions=_ENVIRONMENT
)

EVENT_BUNDLE = StaticWorkload(
    (WorkOperation.IMAGE_ENCODING, WorkOperation.STORAGE_WRITE)
)

EXPRESSION_EVALUATION = StaticWorkload(
    (WorkOperation.EXPRESSION_EVALUATION, WorkOperation.DATA_TRANSFORMATION)
)

EXTERNAL_REQUEST = StaticWorkload((WorkOperation.EXTERNAL_REQUEST,))

EXTERNAL_REQUEST_AND_STORAGE_WRITE = StaticWorkload(
    (
        WorkOperation.EXTERNAL_REQUEST,
        WorkOperation.STORAGE_WRITE,
    )
)

FLOW_CONTROL = StaticWorkload((WorkOperation.FLOW_CONTROL,))

FLOW_CONTROL_AND_CACHE_WRITE = StaticWorkload(
    (
        WorkOperation.FLOW_CONTROL,
        WorkOperation.CACHE_WRITE,
    )
)

FOCUS_ANALYSIS = StaticWorkload(
    (WorkOperation.IMAGE_ANALYSIS, WorkOperation.VISUALIZATION)
)

FRAME_DELAY = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING,), restrictions=_TEMPORAL
)

FRAME_SELECTION = StaticWorkload(
    (
        WorkOperation.TEMPORAL_BUFFERING,
        WorkOperation.IMAGE_ANALYSIS,
    )
)

FRAME_STACK = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.IMAGE_ENCODING),
    restrictions=_TEMPORAL,
)

IMAGE_ANALYSIS = StaticWorkload((WorkOperation.IMAGE_ANALYSIS,))

IMAGE_ANALYSIS_AND_DETECTION_MATCHING = StaticWorkload(
    (
        WorkOperation.IMAGE_ANALYSIS,
        WorkOperation.DETECTION_MATCHING,
    )
)

IMAGE_ANALYSIS_AND_IMAGE_TRANSFORM = StaticWorkload(
    (
        WorkOperation.IMAGE_ANALYSIS,
        WorkOperation.IMAGE_TRANSFORM,
    )
)

IMAGE_COMPOSITION = StaticWorkload((WorkOperation.IMAGE_COMPOSITION,))

IMAGE_CROP = StaticWorkload((WorkOperation.IMAGE_CROP,))

IMAGE_FILTERING = StaticWorkload((WorkOperation.IMAGE_FILTERING,))

IMAGE_PREPROCESSING = StaticWorkload(
    (WorkOperation.IMAGE_TRANSFORM, WorkOperation.IMAGE_RESIZE)
)

IMAGE_REQUEST = StaticWorkload(
    (
        WorkOperation.EXTERNAL_REQUEST,
        WorkOperation.IMAGE_ENCODING,
    )
)

IMAGE_RESIZE = StaticWorkload((WorkOperation.IMAGE_RESIZE,))

IMAGE_TRANSFORM = StaticWorkload((WorkOperation.IMAGE_TRANSFORM,))

LOCAL_FILE_STORAGE_WRITE = StaticWorkload(
    (WorkOperation.STORAGE_WRITE,), restrictions=_LOCAL_FILE
)

MASK_REFINEMENT = StaticWorkload(
    (WorkOperation.IMAGE_FILTERING, WorkOperation.DETECTION_PROCESSING)
)

MEASUREMENTS = StaticWorkload(
    (WorkOperation.DETECTION_PROCESSING, WorkOperation.NUMERICAL_COMPUTATION)
)

MODEL_INFERENCE = StaticWorkload((WorkOperation.MODEL_INFERENCE,))

MOTION_ANALYSIS = StaticWorkload(
    (
        WorkOperation.IMAGE_ANALYSIS,
        WorkOperation.TEMPORAL_BUFFERING,
    ),
    restrictions=_TEMPORAL,
)

NUMERICAL_COMPUTATION = StaticWorkload((WorkOperation.NUMERICAL_COMPUTATION,))

REMOTE_IMAGE_MODEL = StaticWorkload(
    (
        WorkOperation.MODEL_INFERENCE,
        WorkOperation.EXTERNAL_REQUEST,
        WorkOperation.IMAGE_ENCODING,
    )
)

REPORTING = StaticWorkload(
    (
        WorkOperation.TEMPORAL_BUFFERING,
        WorkOperation.EXTERNAL_REQUEST,
        WorkOperation.DATA_AGGREGATION,
    ),
    restrictions=(
        RuntimeRestriction(
            code="aggregation_buffer_resets_on_stateless_http",
            severity=Severity.SOFT,
            note="A new session starts with an empty aggregation buffer.",
            applies_to_runtimes=_STATELESS,
        ),
    ),
)

STITCH_IMAGES = StaticWorkload(
    (WorkOperation.IMAGE_TRANSFORM, WorkOperation.IMAGE_COMPOSITION)
)

STITCH_TEXT = StaticWorkload(
    (WorkOperation.DATA_TRANSFORMATION, WorkOperation.DETECTION_PROCESSING)
)

TEMPORAL_DATA_AGGREGATION = StaticWorkload(
    (WorkOperation.DATA_AGGREGATION,), restrictions=_TEMPORAL
)

TEMPORAL_DETECTIONS = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.DETECTION_PROCESSING),
    restrictions=_TEMPORAL,
)

TEMPORAL_FLOW_CONTROL = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.FLOW_CONTROL),
    restrictions=_TEMPORAL,
)

TEMPORAL_STATISTICS = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.NUMERICAL_COMPUTATION),
    restrictions=_TEMPORAL,
)

TEMPORAL_TRACKING = StaticWorkload((WorkOperation.TRACKING,), restrictions=_TEMPORAL)

TEMPORAL_VISUALIZATION = StaticWorkload(
    (WorkOperation.TEMPORAL_BUFFERING, WorkOperation.VISUALIZATION),
    restrictions=_TEMPORAL,
)

VIDEO_MODEL = StaticWorkload(
    (WorkOperation.TRACKING, WorkOperation.MODEL_INFERENCE), restrictions=_TEMPORAL
)

VISUALIZATION = StaticWorkload((WorkOperation.VISUALIZATION,))


def cooldown_restrictions(seconds):
    """Describe possible cooldown state loss across requests.

    Args:
        seconds: Configured duration or a runtime selector.

    Returns:
        The cooldown caveat unless explicitly disabled.
    """
    return [] if seconds == 0 else list(_COOLDOWN)


def append_restrictions(mode):
    """Describe buffering in the S3 append mode.

    Args:
        mode: Configured delivery mode.

    Returns:
        The state loss caveat for append mode.
    """
    if mode != "append_log":
        return []

    return [
        RuntimeRestriction(
            code="s3_append_buffer_resets_on_stateless_http",
            severity=Severity.SOFT,
            note="Independent sessions cannot share the in-memory append buffer.",
            applies_to_runtimes=_STATELESS,
        )
    ]
