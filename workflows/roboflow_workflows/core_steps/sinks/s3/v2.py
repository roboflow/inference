"""S3 sink with periodic uploads of an append log."""

import logging
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import List, Literal, Optional, Type, Union
from weakref import finalize

from pydantic import ConfigDict, Field, NonNegativeInt, PositiveInt
from roboflow_workflows.core_steps.sinks.noop import disabled_sink_response
from roboflow_workflows.core_steps.sinks.s3.v1 import CONTENT_TYPES
from roboflow_workflows.core_steps.sinks.s3.v1 import BlockManifest as V1Manifest
from roboflow_workflows.core_steps.sinks.s3.v1 import (
    S3Destination,
    deduct_csv_header,
    dump_json_inline,
    resolve_destination,
    upload_content_to_s3,
)
from roboflow_workflows.execution_engine.entities.types import INTEGER_KIND, Selector
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
)

DEFAULT_UPLOAD_INTERVAL_SECONDS = 30

LONG_DESCRIPTION = """
Save text, CSV or JSON from a workflow to an S3 bucket using explicit AWS credentials.
In `separate_files` mode, every run writes its own timestamped object.

In `append_log` mode, the first entry is uploaded immediately. Later runs buffer
entries under the same key until a run reaches the upload interval or the entry
limit. Each upload rewrites the accumulated object. CSV keeps the first header,
and JSON is stored as JSON Lines. Changing the bucket, key prefix, file format,
region or credentials finishes the previous object before starting another.

A buffered result has `error_status=False` and a message identifying its pending
S3 location. Set `upload_interval_seconds` to zero for immediate writes. While
the workflow is idle, entries wait for the next run or for the engine to close.
A process crash can lose entries buffered since the last successful upload.

If an upload fails, the next valid append retries. If a previous object still cannot be
finished during rotation, that run returns its error before accepting the new
entry. Closing the engine flushes remaining data. A failed upload during
teardown is logged.
"""


class BlockManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": LONG_DESCRIPTION,
        }
    )
    type: Literal["roboflow_core/s3_sink@v2"]
    max_entries_per_file: Union[PositiveInt, Selector(kind=[INTEGER_KIND])] = Field(
        default=1024,
        description="Maximum entries per append-log object. The run that fills the object uploads it.",
        examples=[1024, "$inputs.max_entries"],
        json_schema_extra={
            "relevant_for": {
                "output_mode": {"values": ["append_log"], "required": True}
            }
        },
    )
    upload_interval_seconds: Union[NonNegativeInt, Selector(kind=[INTEGER_KIND])] = (
        Field(
            default=DEFAULT_UPLOAD_INTERVAL_SECONDS,
            description="Minimum seconds between periodic uploads in append_log mode. The first entry, rotation and teardown also trigger uploads. Set to zero to write every entry immediately.",
            examples=[30, "$inputs.upload_interval"],
            json_schema_extra={
                "relevant_for": {
                    "output_mode": {"values": ["append_log"], "required": False}
                }
            },
        )
    )

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.STORAGE_WRITE, WorkOperation.EXTERNAL_REQUEST]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return super().get_actual_restrictions(
            ignore_environment_restrictions=ignore_environment_restrictions
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


@dataclass
class _LogObject:
    destination: S3Destination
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
        self, destination: S3Destination, content: str, limit: int, interval: int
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
                    key=destination.new_key(destination.log_extension),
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


class S3SinkBlockV2(WorkflowBlock):
    """Upload individual files or periodically publish a buffered S3 log."""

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
        max_entries_per_file: int,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region: Optional[str] = None,
        upload_interval_seconds: int = DEFAULT_UPLOAD_INTERVAL_SECONDS,
    ) -> BlockResult:
        if self._disable_sinks:
            return disabled_sink_response()

        destination = resolve_destination(
            bucket_name=bucket_name,
            s3_prefix=s3_prefix,
            file_name_prefix=file_name_prefix,
            file_type=file_type,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_region=aws_region,
        )
        if output_mode == "separate_files":
            return destination.upload_separate_file(content)

        if upload_interval_seconds < 0 or max_entries_per_file < 1:
            raise ValueError(
                "append_log requires a nonnegative upload interval and a positive entry limit."
            )
        if file_type == "json":
            try:
                content = dump_json_inline(content)
            except (TypeError, ValueError, RecursionError):
                return {"error_status": True, "message": "Invalid JSON content"}

        return self._log.append(
            destination=destination,
            content=content,
            limit=max_entries_per_file,
            interval=upload_interval_seconds,
        )
