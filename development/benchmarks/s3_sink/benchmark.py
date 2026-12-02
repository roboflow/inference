"""Compare S3 append-log PUT counts and payload bytes for a 1,024-entry object.

From the repository root, run
`workflows/.venv/bin/python development/benchmarks/s3_sink/benchmark.py`.
Both block versions use their defaults. Entry arrivals use a virtual clock and
an in-memory S3 client records uploads. The check covers payload volume and
final contents. The historical HTTPS timings are linked in PR #3220.
"""

import json
from contextlib import ExitStack
from unittest.mock import patch

from roboflow_workflows.core_steps.sinks.s3 import v1, v2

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


def measure(block_class, entries, rate):
    s3 = RecordingS3()
    now = 0.0
    with ExitStack() as stack:
        stack.enter_context(patch.object(v1, "create_s3_client", return_value=s3))
        stack.enter_context(patch.object(v2, "monotonic", lambda: now))
        block = block_class()
        if isinstance(block, v2.S3SinkBlockV2):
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
    print("| Arrivals | v1 PUTs | v2 PUTs | v1 payload bytes | v2 payload bytes |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, rate in (("Back-to-back", None), ("30/s", 30), ("1/s", 1)):
        v1_puts, v1_bytes = measure(v1.S3SinkBlockV1, entries, rate)
        v2_puts, v2_bytes = measure(v2.S3SinkBlockV2, entries, rate)
        print(f"| {name} | {v1_puts:,} | {v2_puts:,} | {v1_bytes:,} | {v2_bytes:,} |")


if __name__ == "__main__":
    main()
