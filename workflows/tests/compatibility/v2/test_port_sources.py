"""Flag V1 edits for a parity review of blocks with the same V2 identifier.

A source snapshot records a review baseline, not a claim of behavioral parity.
After reviewing a change, add a differential regression where appropriate and
update only the affected rows in port_sources.json. The assertion prints the
replacement digests. Optional V1 blocks can be unavailable in a given host.
"""

import hashlib
import inspect
import json
from pathlib import Path
from typing import get_args

from roboflow_workflows.core_steps.loader import load_blocks
from roboflow_workflows.v2.blocks import create_catalogue

from tests.v2.support.paths import WORKFLOWS_ROOT

BASELINE = Path(__file__).with_name("port_sources.json")


def _sources() -> dict[str, str]:
    ports = set(create_catalogue().block_types)
    sources = {}
    for block in load_blocks():
        identities = get_args(block.get_manifest().model_fields["type"].annotation)
        for identity in ports.intersection(identities):
            source = Path(inspect.getfile(block)).relative_to(WORKFLOWS_ROOT)
            sources[identity] = source.as_posix()

    return sources


def _digest(path: str) -> str:
    text = (WORKFLOWS_ROOT / path).read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return digest


def test_v1_port_sources_match_review_baseline() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    changed = {}
    for identity, path in _sources().items():
        digest = _digest(path)
        if baseline.get(identity, {}).get(path) != digest:
            changed[identity] = [path, digest]

    assert not changed, f"Review V1 edits against their V2 ports: {changed}"
