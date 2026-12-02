"""Compare S3 append-log PUT counts and payload bytes for a 1,024-entry object.

From the repository root, run
`workflows/.venv/bin/python development/benchmarks/s3_sink/benchmark.py`.
Compare immediate uploads (the default) with a 30-second interval on S3 Sink v1.
Entry arrivals use a virtual clock and an in-memory S3 client records uploads.
The check covers payload volume and final contents.
"""

import json
from contextlib import ExitStack
from unittest.mock import patch

from roboflow_workflows.core_steps.sinks.s3 import v1

ENTRY_COUNT = 1024
ENTRY_BYTES = 200


class RecordingS3:
    """Record the most recent PUT and count the bytes sent for one object."""

    def __init__(self):
        self.puts = 0
        self.bytes_uploaded = 0
        self.final_body = b""
        self.keys = set()

    def put_object(self, *, Bucket, Key, Body, ContentType):
        self.puts += 1
        self.bytes_uploaded += len(Body)
        self.final_body = Body
        self.keys.add((Bucket, Key))


def make_entry(index):
    record = {"frame": index, "padding": ""}
    record["padding"] = "x" * (ENTRY_BYTES - len(json.dumps(record)) - 1)
    return json.dumps(record)


def measure(entries, *, rate, interval):
    s3 = RecordingS3()
    now = 0.0
    with ExitStack() as stack:
        stack.enter_context(patch.object(v1, "create_s3_client", return_value=s3))
        stack.enter_context(patch.object(v1, "monotonic", lambda: now))
        block = v1.S3SinkBlockV1()
        stack.callback(block.close)
        for index, content in enumerate(entries):
            now = index / rate if rate else 0.0
            result = block.run(
                content=content,
                file_type="json",
                output_mode="append_log",
                bucket_name="benchmark",
                s3_prefix="",
                file_name_prefix="log",
                max_entries_per_file=ENTRY_COUNT,
                upload_interval_seconds=interval,
                aws_access_key_id="benchmark",
                aws_secret_access_key="benchmark",
            )
            if result["error_status"]:
                raise RuntimeError(result["message"])

    expected = "".join(entry + "\n" for entry in entries).encode()
    if len(s3.keys) != 1 or s3.final_body != expected:
        raise AssertionError("Expected one complete, byte-identical S3 object")
    return s3.puts, s3.bytes_uploaded


def main():
    entries = [make_entry(index) for index in range(ENTRY_COUNT)]
    print(
        "| Arrivals | Immediate PUTs | 30s PUTs | Immediate payload bytes | 30s payload bytes |"
    )
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, rate in (("Back-to-back", None), ("30/s", 30), ("1/s", 1)):
        immediate_puts, immediate_bytes = measure(entries, rate=rate, interval=0)
        buffered_puts, buffered_bytes = measure(entries, rate=rate, interval=30)
        print(
            f"| {name} | {immediate_puts:,} | {buffered_puts:,} | {immediate_bytes:,} | {buffered_bytes:,} |"
        )


if __name__ == "__main__":
    main()
