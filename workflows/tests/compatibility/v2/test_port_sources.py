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


# A difference in declared names can be a rename, a removed feature or a
# compatibility translation. This checks the public Params surface only.
PARAMETER_NOTES = {
    "active_learning_target_dataset": "No per-step active learning target in V2.",
    "box": "Use the boxes prompt collection.",
    "clip_upload_timeout_seconds": "V2 event sinks do not upload video clips.",
    "confidence": "The action classifier has no confidence parameter.",
    "confidence_mode": "Use confidence directly on platform models.",
    "confirm_ingestion": "No per-step ingestion confirmation option.",
    "cooldown_session_key": "The V2 Slack step exposes cooldown_seconds only.",
    "copy_image": "V2 annotation outputs are new images.",
    "custom_confidence": "Supply a numeric confidence instead.",
    "detections": "The V2 parameter is predictions.",
    "disable_active_learning": "No per-step active learning switch in V2.",
    "extra_images": "Use the named input_image and output_image slots.",
    "images": "Use image, or frames for action recognition.",
    "keypoint_schema": "No keypoint schema on the V2 vendor VLM ports.",
    "mask": "SAM3 video exposes box and point prompts.",
    "mask_decode_mode": "No per-step mask decode setting.",
    "max_candidates": "No pre-NMS candidate cap. max_detections limits results.",
    "metadata": "No separate metadata argument to the V2 heatmap.",
    "model_version": "Select the model through model_id or model_package_id.",
    "output_format": "V2 segmentation returns native prediction carriers.",
    "quantize": "EasyOCR has no per-step quantization toggle.",
    "reference_examples": "No reference example collection on V2 vendor ports.",
    "reference_timestamp": "No separate timestamp parameter in the event logger.",
    "stride_seconds": "Supply sampled frames and source_fps to action recognition.",
    "threshold": "Use confidence on the V2 SAM ports.",
    "tradeoff_factor": "No per-step mask decoding tradeoff.",
    "use_compact_masks": "The mask representation is carried by predictions.",
    "value_base_units": "Event sinks no longer declare a units parameter.",
    "version": "Select the model through model_id or model_package_id.",
    "video_clips": "No video clip inputs on the V2 event sink.",
    "video_label": "No video label parameter on the V2 event sink.",
}


def test_missing_v1_parameters_have_per_port_migration_notes() -> None:
    path = BASELINE.with_name("port_parameter_changes.json")
    reviewed = json.loads(path.read_text(encoding="utf-8"))
    catalogue = create_catalogue()
    ports = set(catalogue.block_types)
    changed = {}
    for block in load_blocks():
        fields = block.get_manifest().model_fields
        for identity in ports.intersection(get_args(fields["type"].annotation)):
            params = catalogue.entry(identity).spec.params_model
            missing = sorted(set(fields) - set(params.model_fields) - {"name", "type"})
            if missing != reviewed.get(identity, []):
                changed[identity] = missing

    assert not changed, f"Review V1 parameters missing on V2 ports in {path}: {changed}"
    names = {field for fields in reviewed.values() for field in fields}
    assert names == set(PARAMETER_NOTES)
    assert all(note.strip() for note in PARAMETER_NOTES.values())
