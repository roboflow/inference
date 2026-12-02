import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from threading import Lock
from time import monotonic, sleep
from typing import Any, List, Literal, Optional, Tuple, Type, Union
from weakref import finalize

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import ConfigDict, Field, NonNegativeInt, PositiveInt
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.workload_presets import (
    S3_APPEND_BUFFER_RESTRICTION,
)
from roboflow_workflows.core_steps.sinks.noop import disabled_sink_response
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    INTEGER_KIND,
    SECRET_KIND,
    STRING_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    Runtime,
    Severity,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
)

CONTENT_TYPES = {
    "csv": "text/csv",
    "json": "application/json",
    "jsonl": "application/x-ndjson",
    "txt": "text/plain",
}

# Errors that indicate a configuration or auth problem — retrying will not help.
NON_RETRYABLE_CLIENT_ERROR_CODES = {
    "InvalidAccessKeyId",
    "AccessDenied",
    "NoSuchBucket",
    "InvalidBucketName",
    "SignatureDoesNotMatch",
    "AuthFailure",
}

MAX_UPLOAD_RETRIES = 3  # additional attempts after the initial try
UPLOAD_RETRY_INITIAL_DELAY = 1.0  # seconds; doubles on each subsequent retry

DEFAULT_UPLOAD_INTERVAL_SECONDS = 0
MAX_CACHED_S3_CLIENTS = 32
_client_lock = Lock()

LONG_DESCRIPTION = """
Save workflow data directly to an AWS S3 bucket, supporting CSV, JSON, and text file formats with configurable output modes for aggregating multiple entries into single objects or saving each entry as a separate S3 object.

## How This Block Works

This block uploads string content from workflow steps to S3 objects. The block:

1. Takes string content (from formatters, predictions, or other string-producing blocks) and S3 configuration as input
2. Connects to AWS S3 using the credentials supplied by the workflow
3. Selects the appropriate upload strategy based on `output_mode`:
   - **Separate Files Mode**: Creates a new S3 object for each input, generating unique keys with timestamps
   - **Append Log Mode**: Adds each entry to the current object and uploads it immediately by default
4. For **separate files mode**: Generates a unique S3 key from the prefix, file name prefix, file type, and a timestamp, then uploads the content directly
5. For **append log mode**:
   - Buffers content entries in memory under a single S3 key
   - Applies format-specific handling for appending:
     - **CSV**: Removes the header row from subsequent appends (CSV content must include headers on first write)
     - **JSON**: Converts to JSONL (JSON Lines) format, parsing and re-serializing each JSON document to fit on a single line
     - **TXT**: Appends content directly with newlines
   - Starts a new object when the destination changes or the previous object reaches `max_entries_per_file`
6. Returns error status and messages indicating save success or failure

The block supports two storage strategies: separate files mode creates individual timestamped S3 objects per input (useful for organizing outputs by execution), while append log mode groups entries under one key and optionally batches uploads. S3 key names include timestamps (format: `YYYY_MM_DD_HH_MM_SS_microseconds`) for unique keys and chronological ordering.

## AWS Credentials

Credentials can be supplied in two ways:
1. **Workflow inputs** — declare `aws_access_key_id` and `aws_secret_access_key` as workflow inputs of kind `parameter` and connect them to the corresponding fields. This keeps credentials out of the workflow definition and allows them to be supplied at runtime.
2. **Secrets provider block** — connect the credential fields to the output of an `Environment Secrets Store` block, which reads values from server-side environment variables without embedding them in the workflow. Note: this is only available on self-hosted `inference` servers and cannot be used on the Roboflow hosted platform.

## S3 Key Structure

The final S3 key is composed of:
```
{s3_prefix}/{file_name_prefix}_{timestamp}.{extension}
```
For example, with `s3_prefix="logs/detections"`, `file_name_prefix="run"`, and `file_type="csv"`:
```
logs/detections/run_2024_10_18_14_09_57_622297.csv
```
If `s3_prefix` is empty, the key starts directly with the file name.

## Note on Append Log Mode

The default interval of zero uploads every entry before returning success. Set `upload_interval_seconds` to a positive value to buffer entries between writes. The first entry is uploaded immediately. Later entries are uploaded by the first run that reaches the interval, when the object fills, on a change of destination, or when the engine closes. A buffered result identifies the pending S3 location. An idle workflow waits for another run or teardown. A process crash can lose entries since the last successful upload.

If a previous object fails to upload during rotation, the block keeps it and returns its error before accepting the new entry. The next valid append retries. Teardown failures are logged.

## Common Use Cases

- **Cloud Data Logging**: Upload detection results, metrics, or workflow outputs directly to S3 for durable cloud storage and downstream processing
- **Data Pipeline Integration**: Export formatted CSV or JSONL files to S3 for consumption by data pipelines, analytics tools, or ML training jobs
- **Batch Result Archival**: Store individual inference results as separate S3 objects organized by timestamp and prefix
- **Time-Series Collection**: Aggregate workflow outputs into batched JSONL or CSV files in S3 for cost-efficient log storage
- **Cross-Service Integration**: Write data to S3 to trigger Lambda functions, feed SQS queues, or integrate with other AWS services
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "S3 Sink",
            "version": "v1",
            "short_description": "Upload data to an AWS S3 bucket.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "sink",
            "ui_manifest": {
                "section": "data_storage",
                "icon": "fal fa-cloud-upload",
                "blockPriority": 4,
            },
        }
    )
    type: Literal["roboflow_core/s3_sink@v1"]
    content: Selector(kind=[STRING_KIND]) = Field(
        description="String content to upload to S3. This should be formatted data from other workflow blocks (e.g., CSV content from CSV Formatter, JSON strings, or plain text). The content format should match the specified file_type. For CSV files in append_log mode, content must include header rows on the first write.",
        examples=["$steps.csv_formatter.csv_content"],
    )
    file_type: Literal["csv", "json", "txt"] = Field(
        default="csv",
        description="Type of file to create: 'csv' (CSV format), 'json' (JSON format, or JSONL in append_log mode), or 'txt' (plain text). In append_log mode, JSON files are stored as .jsonl (JSON Lines) format with one JSON object per line.",
        examples=["csv"],
    )
    output_mode: Literal["append_log", "separate_files"] = Field(
        description="Use 'append_log' to group entries under one S3 key or 'separate_files' to upload each input to its own timestamped key.",
        examples=["append_log"],
        json_schema_extra={
            "values_metadata": {
                "append_log": {
                    "name": "Append Log",
                    "description": "Groups multiple entries under one S3 object key",
                },
                "separate_files": {
                    "name": "Separate File",
                    "description": "Uploads a new S3 object for each input",
                },
            }
        },
    )
    bucket_name: Union[Selector(kind=[STRING_KIND]), str] = Field(
        description="Name of the target S3 bucket. Can be a static string or a selector resolving to a string at runtime.",
        examples=["my-inference-results"],
    )
    s3_prefix: Union[Selector(kind=[STRING_KIND]), str] = Field(
        default="",
        description="S3 key prefix (folder path) where objects will be stored. Trailing slashes are normalized automatically. Combined with file_name_prefix and a timestamp to form the full object key. Example: 'logs/detections' produces keys like 'logs/detections/workflow_output_2024_10_18_14_09_57_622297.csv'.",
        examples=["logs/detections"],
        json_schema_extra={
            "always_visible": True,
        },
    )
    file_name_prefix: Union[Selector(kind=[STRING_KIND]), str] = Field(
        default="workflow_output",
        description="Prefix used to generate S3 object names. Combined with a timestamp (format: YYYY_MM_DD_HH_MM_SS_microseconds) and file extension to create unique keys like 'workflow_output_2024_10_18_14_09_57_622297.csv'.",
        examples=["my_output"],
        json_schema_extra={
            "always_visible": True,
        },
    )
    max_entries_per_file: Union[
        PositiveInt, Selector(kind=[STRING_KIND, INTEGER_KIND])
    ] = Field(
        default=1024,
        description="Maximum entries per append-log object. The run that fills the object uploads it, and the next entry starts a new key.",
        examples=[1024],
        json_schema_extra={
            "relevant_for": {
                "output_mode": {
                    "values": ["append_log"],
                    "required": True,
                },
            }
        },
    )
    upload_interval_seconds: Union[NonNegativeInt, Selector(kind=[INTEGER_KIND])] = (
        Field(
            default=DEFAULT_UPLOAD_INTERVAL_SECONDS,
            description="Seconds between append-log uploads. Zero (the default) writes every entry immediately. A positive interval also uploads the first entry, a full object, and pending entries on destination change or teardown.",
            examples=[30, "$inputs.upload_interval"],
            json_schema_extra={
                "relevant_for": {
                    "output_mode": {"values": ["append_log"], "required": False}
                }
            },
        )
    )
    aws_access_key_id: Optional[
        Union[Selector(kind=[SECRET_KIND, STRING_KIND]), str]
    ] = Field(
        default=None,
        description="AWS access key ID for authentication. Required, and must be set together with `aws_secret_access_key`. Recommended: connect this to an Environment Secrets Store block rather than hardcoding.",
        examples=["$steps.secrets.aws_access_key_id"],
        json_schema_extra={"private": True},
    )
    aws_secret_access_key: Optional[
        Union[Selector(kind=[SECRET_KIND, STRING_KIND]), str]
    ] = Field(
        default=None,
        description="AWS secret access key for authentication. Required, and must be set together with `aws_access_key_id`. Recommended: connect this to an Environment Secrets Store block rather than hardcoding.",
        examples=["$steps.secrets.aws_secret_access_key"],
        json_schema_extra={"private": True},
    )
    aws_region: Optional[Union[Selector(kind=[STRING_KIND]), str]] = Field(
        default=None,
        description="AWS region where the bucket is located (e.g., 'us-east-1'). If not provided, boto3's default region is used (AWS_DEFAULT_REGION environment variable or ~/.aws/config).",
        examples=["us-east-1"],
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="message", kind=[STRING_KIND]),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the legacy editor restrictions of this block.

        Returns:
            Restrictions for the workflow editor. Each shares its code with
            the same caveat in ``get_actual_restrictions()``.
        """
        restriction = RuntimeRestriction(
            code="s3_append_buffer_resets_on_stateless_http",
            severity=Severity.SOFT,
            note=(
                "Append-log mode buffers entries in process memory before "
                "uploading the accumulated object to S3. With remote step "
                "execution on stateless or multi-replica HTTP runtimes, "
                "successive requests may be served by different worker "
                "processes, so append-log objects can reset or split across "
                "workers. Use separate_files mode, or local step execution in "
                "an InferencePipeline when each entry must be captured in a "
                "single ordered log."
            ),
            applies_to_runtimes=[
                Runtime.HOSTED_SERVERLESS,
                Runtime.DEDICATED_DEPLOYMENT,
            ],
            applies_to_step_execution_modes=[StepExecutionMode.REMOTE],
        )
        return [restriction]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.STORAGE_WRITE, WorkOperation.EXTERNAL_REQUEST]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        # The append-log buffer only exists in append_log mode; separate_files
        # uploads each entry on its own and carries no such caveat.
        # `output_mode` is a plain Literal (no Selector in its union), so it is
        # always known here - `test_output_mode_cannot_hold_a_selector` pins
        # that, and turns a future widening of the field into a failure rather
        # than a silent wrong answer.
        declared: List[RuntimeRestriction] = []
        if self.output_mode == "append_log":
            declared = [S3_APPEND_BUFFER_RESTRICTION]
        return actual_restrictions_of(
            declared=declared,
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


@dataclass(frozen=True)
class _S3Destination:
    bucket_name: str
    s3_prefix: str
    file_name_prefix: str
    file_type: str
    # A cache eviction can replace the client without changing the destination.
    credentials_and_region: Tuple[Optional[str], Optional[str], Optional[str]] = field(
        repr=False
    )
    client: Any = field(compare=False, repr=False)

    @property
    def log_extension(self) -> str:
        return "jsonl" if self.file_type == "json" else self.file_type


@dataclass
class _LogObject:
    destination: _S3Destination
    key: str
    entries: List[str] = field(default_factory=list)
    pending: bool = False
    full: bool = False
    last_upload: Optional[float] = None

    def upload(self) -> BlockResult:
        result = upload_content_to_s3(
            s3_client=self.destination.client,
            bucket_name=self.destination.bucket_name,
            s3_key=self.key,
            content="".join(self.entries),
            content_type=CONTENT_TYPES[self.destination.log_extension],
        )
        self.pending = result["error_status"]
        # A failed PUT is due on the next run even if the interval selector changes.
        self.last_upload = None if self.pending else monotonic()
        return result

    def append(self, content: str, limit: int, interval: int) -> BlockResult:
        if self.entries and self.destination.file_type == "csv":
            content = deduct_csv_header(content)
        if not content.endswith("\n"):
            content += "\n"
        self.entries.append(content)
        self.pending = True
        self.full = len(self.entries) >= limit

        if (
            self.last_upload is None
            or self.full
            or monotonic() - self.last_upload >= interval
        ):
            return self.upload()

        return {
            "error_status": False,
            "message": f"Data buffered for upload to s3://{self.destination.bucket_name}/{self.key}",
        }


class _AppendLog:
    def __init__(self) -> None:
        self.current: Optional[_LogObject] = None
        self.lock = Lock()

    def _finish_current(self) -> Optional[BlockResult]:
        if self.current is not None and self.current.pending:
            result = self.current.upload()
            if result["error_status"]:
                location = (
                    f"s3://{self.current.destination.bucket_name}/{self.current.key}"
                )
                return {
                    "error_status": True,
                    "message": f"Could not finish {location}: {result['message']}",
                }

        self.current = None
        return None

    def append(
        self, destination: _S3Destination, content: str, limit: int, interval: int
    ) -> BlockResult:
        with self.lock:
            if (
                self.current is None
                or self.current.destination != destination
                or self.current.full
                or len(self.current.entries) >= limit
            ):
                error = self._finish_current()
                if error is not None:
                    return error

                self.current = _LogObject(
                    destination=destination,
                    key=generate_s3_key(
                        s3_prefix=destination.s3_prefix,
                        file_name_prefix=destination.file_name_prefix,
                        file_type=destination.log_extension,
                    ),
                )
            result = self.current.append(
                content=content, limit=limit, interval=interval
            )
            if self.current.full and not self.current.pending:
                self.current = None
            return result

    def close(self) -> None:
        with self.lock:
            error = self._finish_current()
            if error is not None:
                logging.warning("Could not flush S3 append log: %s", error["message"])


class S3SinkBlockV1(WorkflowBlock):
    """Upload separate files or append entries to a single S3 object."""

    def __init__(self, disable_sinks: bool = False):
        self._disable_sinks = disable_sinks
        self._log = _AppendLog()
        # Hosts that release the block without closing the engine still get a flush.
        # The callback owns the log state and has no reference back to this block.
        finalize(self, self._log.close)

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["disable_sinks"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def close(self) -> None:
        """Flush buffered entries when the execution engine closes."""
        self._log.close()

    def run(
        self,
        content: str,
        file_type: Literal["csv", "json", "txt"],
        output_mode: Literal["append_log", "separate_files"],
        bucket_name: str,
        s3_prefix: str,
        file_name_prefix: str,
        max_entries_per_file: Union[int, str],
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region: Optional[str] = None,
        upload_interval_seconds: int = DEFAULT_UPLOAD_INTERVAL_SECONDS,
    ) -> BlockResult:
        """Write workflow content to S3 or buffer it for a later append-log upload.

        Args:
            content: Formatted workflow output.
            file_type: Format of the incoming content.
            output_mode: Write a separate file or grow the current log object.
            bucket_name: Name of the destination bucket.
            s3_prefix: Prefix for the S3 key.
            file_name_prefix: Prefix of the timestamped filename.
            max_entries_per_file: Maximum entries under one append-log key.
            aws_access_key_id: Access key provided by the workflow.
            aws_secret_access_key: Secret key paired with the access key.
            aws_region: AWS region for this destination.
            upload_interval_seconds: Time between append-log uploads. Zero writes
                every entry immediately.

        Returns:
            An error status and a message identifying a saved or pending upload.

        Raises:
            ValueError: Credentials are missing or an append-log limit is invalid.
        """
        if self._disable_sinks:
            return disabled_sink_response()

        client = create_s3_client(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_region=aws_region,
        )
        if output_mode == "separate_files":
            key = generate_s3_key(
                s3_prefix=s3_prefix,
                file_name_prefix=file_name_prefix,
                file_type=file_type,
            )
            return upload_content_to_s3(
                s3_client=client,
                bucket_name=bucket_name,
                s3_key=key,
                content=content,
                content_type=CONTENT_TYPES[file_type],
            )

        # Older manifests allow an entry limit supplied by a string selector.
        if isinstance(max_entries_per_file, str):
            max_entries_per_file = int(max_entries_per_file)
        if upload_interval_seconds < 0 or max_entries_per_file < 1:
            raise ValueError(
                "append_log requires a nonnegative upload interval and a positive entry limit."
            )
        if file_type == "json":
            try:
                content = dump_json_inline(content)
            except (TypeError, ValueError, RecursionError):
                return {"error_status": True, "message": "Invalid JSON content"}

        destination = _S3Destination(
            bucket_name=bucket_name,
            s3_prefix=f"{s3_prefix.rstrip('/')}/" if s3_prefix else "",
            file_name_prefix=file_name_prefix.rstrip("/"),
            file_type=file_type,
            credentials_and_region=(
                aws_access_key_id,
                aws_secret_access_key,
                aws_region or None,
            ),
            client=client,
        )
        return self._log.append(
            destination=destination,
            content=content,
            limit=max_entries_per_file,
            interval=upload_interval_seconds,
        )


def create_s3_client(
    aws_access_key_id: Optional[str],
    aws_secret_access_key: Optional[str],
    aws_region: Optional[str],
):
    """Reuse the S3 client for workflow-supplied credentials and region.

    Raises:
        ValueError: Either credential is missing.
    """
    if not aws_access_key_id or not aws_secret_access_key:
        raise ValueError(
            "S3 sink requires `aws_access_key_id` and `aws_secret_access_key` to be "
            "provided by the workflow. The server's ambient AWS credentials are not used."
        )

    # The default boto3 session must construct clients serially, including
    # concurrent misses for the same credentials.
    with _client_lock:
        return _cached_s3_client(
            aws_access_key_id, aws_secret_access_key, aws_region or None
        )


@lru_cache(maxsize=MAX_CACHED_S3_CLIENTS)
def _cached_s3_client(
    aws_access_key_id: str, aws_secret_access_key: str, aws_region: Optional[str]
):
    kwargs = {
        "aws_access_key_id": aws_access_key_id,
        "aws_secret_access_key": aws_secret_access_key,
    }
    if aws_region:
        kwargs["region_name"] = aws_region
    return boto3.client("s3", **kwargs)


def generate_s3_key(s3_prefix: str, file_name_prefix: str, file_type: str) -> str:
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    file_name = f"{file_name_prefix.rstrip('/')}_{timestamp}.{file_type}"
    if s3_prefix:
        prefix = s3_prefix.rstrip("/")
        return f"{prefix}/{file_name}"
    return file_name


def upload_content_to_s3(
    s3_client,
    bucket_name: str,
    s3_key: str,
    content: str,
    content_type: str,
) -> dict:
    content_bytes = content.encode("utf-8")
    last_error: Optional[Exception] = None
    for attempt in range(1 + MAX_UPLOAD_RETRIES):
        if attempt > 0:
            delay = UPLOAD_RETRY_INITIAL_DELAY * (2 ** (attempt - 1))
            logging.warning(
                f"Retrying S3 upload to s3://{bucket_name}/{s3_key} "
                f"(attempt {attempt + 1}/{1 + MAX_UPLOAD_RETRIES}) after {delay:.1f}s..."
            )
            sleep(delay)
        try:
            s3_client.put_object(
                Bucket=bucket_name,
                Key=s3_key,
                Body=content_bytes,
                ContentType=content_type,
            )
            return {
                "error_status": False,
                "message": f"Data saved successfully to s3://{bucket_name}/{s3_key}",
            }
        except ClientError as error:
            error_code = error.response["Error"]["Code"]
            if error_code in NON_RETRYABLE_CLIENT_ERROR_CODES:
                logging.warning(f"Non-retryable S3 error ({error_code}): {error}")
                return {"error_status": True, "message": str(error)}
            logging.warning(
                f"Retryable S3 error on attempt {attempt + 1}/{1 + MAX_UPLOAD_RETRIES} "
                f"({error_code}): {error}"
            )
            last_error = error
        except BotoCoreError as error:
            logging.warning(
                f"S3 connection error on attempt {attempt + 1}/{1 + MAX_UPLOAD_RETRIES}: {error}"
            )
            last_error = error
        except Exception as error:
            logging.warning(f"Unexpected error uploading to S3: {error}")
            return {"error_status": True, "message": str(error)}
    return {"error_status": True, "message": str(last_error)}


def deduct_csv_header(content: str) -> str:
    return "\n".join(list(content.split("\n"))[1:])


def dump_json_inline(content: str) -> str:
    parsed_content = json.loads(content)
    return json.dumps(parsed_content)
