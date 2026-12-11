"""The JSON schema a block version publishes for its oriented reference examples.

Clients such as the app validate a workflow against the schema of each manifest
before it runs. An annotation that the block reads must pass that check too.
"""

from typing import Any, Dict, List

import pytest
from roboflow_workflows.core_steps.models.foundation.google_gemini.v8 import (
    BlockManifest as GeminiV8Manifest,
)
from roboflow_workflows.core_steps.models.foundation.openai.v9 import (
    BlockManifest as OpenAIV9Manifest,
)

ORIENTED_MANIFESTS = [
    (OpenAIV9Manifest, "roboflow_core/open_ai@v9"),
    (GeminiV8Manifest, "roboflow_core/google_gemini@v8"),
]

JSON_TYPES = {
    "string": str,
    "array": list,
    "object": dict,
    "boolean": bool,
    "null": type(None),
}


def _schema_accepts(schema: Dict[str, Any], value: Any, root: Dict[str, Any]) -> bool:
    """Check the geometry tests' subset of JSON Schema keywords.

    Handles ``$ref``, ``anyOf``, ``type``, ``required``, ``properties``, ``items``,
    ``minItems``, ``maxItems``, ``prefixItems``, and ``exclusiveMinimum``.
    The helper ignores all other keywords, so they cannot cause a rejection.
    """
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]

        return _schema_accepts(target, value, root)

    options = schema.get("anyOf")
    if options is not None and not any(
        _schema_accepts(option, value, root) for option in options
    ):
        return False

    json_type = schema.get("type")
    if json_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
    elif json_type is not None and not isinstance(value, JSON_TYPES[json_type]):
        return False

    if isinstance(value, (int, float)) and "exclusiveMinimum" in schema:
        if value <= schema["exclusiveMinimum"]:
            return False

    if isinstance(value, dict):
        if any(name not in value for name in schema.get("required", [])):
            return False

        for name, property_schema in schema.get("properties", {}).items():
            if name in value and not _schema_accepts(
                property_schema, value[name], root
            ):
                return False

    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            return False

        if len(value) > schema.get("maxItems", len(value)):
            return False

        prefix = schema.get("prefixItems", [])
        for item, item_schema in zip(value, prefix):
            if not _schema_accepts(item_schema, item, root):
                return False

        if "items" in schema:
            return all(
                _schema_accepts(schema["items"], item, root)
                for item in value[len(prefix) :]
            )

    return True


def _example(annotations: List[dict]) -> dict:
    return {
        "image": {"type": "url", "value": "https://example.com/labeled.jpg"},
        "annotations": annotations,
    }


def _manifest_input(
    block_type: str, annotations: List[dict], task_type: str
) -> Dict[str, Any]:
    return {
        "type": block_type,
        "name": "vlm",
        "images": "$inputs.image",
        "task_type": task_type,
        "classes": ["boat"],
        "reference_examples": [_example(annotations)],
    }


def _manifest_accepts(
    manifest, block_type: str, annotations: List[dict], task_type: str
):
    try:
        manifest.model_validate(_manifest_input(block_type, annotations, task_type))
    except ValueError:
        return False

    return True


OBB_ONLY = {"class": "boat", "obb": [100, 50, 60, 20, 0.5]}
HORIZONTAL_ONLY = {"class": "boat", "x": 100, "y": 50, "width": 60, "height": 20}
BOTH = {**HORIZONTAL_ONLY, "obb": [100, 50, 60, 20, 0.5]}


@pytest.mark.parametrize("manifest, block_type", ORIENTED_MANIFESTS)
@pytest.mark.parametrize(
    "annotation, accepted",
    [
        (OBB_ONLY, True),
        (HORIZONTAL_ONLY, True),
        (BOTH, True),
        ({**HORIZONTAL_ONLY, "obb": None}, True),
        ({"class": "boat", "obb": [-10, 0, 0.1, 0.2, -0.5]}, True),
        ({"class": "boat", "obb": None}, False),
        ({"class": "boat", "obb": [100, 50, 0, 20, 0.5]}, False),
        ({"class": "boat", "obb": [100, 50, 60, -1, 0.5]}, False),
        ({**HORIZONTAL_ONLY, "obb": [100, 50, -1, 20, 0.5]}, False),
        ({**HORIZONTAL_ONLY, "obb": [100, 50, 60, 0, 0.5]}, False),
        ({"class": "boat"}, False),
        ({"class": "boat", "x": 100, "y": 50}, False),
        ({"class": "boat", "x": 100, "y": 50, "width": 60}, False),
        ({"class": "boat", "obb": [100, 50, 60, 20]}, False),
        ({"class": "boat", "obb": [100, 50, 60, 20, 0.5, 1]}, False),
        ({"class": "boat", "obb": [100, 50, 60, 20, "wide"]}, False),
        ({"obb": [100, 50, 60, 20, 0.5]}, False),
        ({"x": 100, "y": 50, "width": 60, "height": 20}, False),
    ],
)
def test_published_schema_accepts_the_annotations_the_manifest_accepts(
    manifest, block_type, annotation, accepted
) -> None:
    # given: the task that reads every geometry, so the manifest has no other say
    schema = manifest.model_json_schema()
    reference_examples = schema["properties"]["reference_examples"]

    # when
    by_the_schema = _schema_accepts(
        reference_examples, [_example([annotation])], root=schema
    )
    by_the_manifest = _manifest_accepts(
        manifest, block_type, [annotation], task_type="object-detection"
    )

    # then: the schema and the manifest agree, and agree with the expectation
    assert by_the_schema is accepted
    assert by_the_manifest is accepted


@pytest.mark.parametrize("manifest, block_type", ORIENTED_MANIFESTS)
@pytest.mark.parametrize("annotation", [OBB_ONLY, BOTH])
def test_published_schema_accepts_the_oriented_example_of_the_oriented_task(
    manifest, block_type, annotation
) -> None:
    # given
    schema = manifest.model_json_schema()
    reference_examples = schema["properties"]["reference_examples"]

    # when
    by_the_schema = _schema_accepts(
        reference_examples, [_example([annotation])], root=schema
    )
    by_the_manifest = _manifest_accepts(
        manifest, block_type, [annotation], task_type="oriented-object-detection"
    )

    # then
    assert by_the_schema is True
    assert by_the_manifest is True


@pytest.mark.parametrize("manifest, block_type", ORIENTED_MANIFESTS)
def test_published_schema_does_not_ask_for_the_horizontal_box_in_every_case(
    manifest, block_type
) -> None:
    # when
    schema = manifest.model_json_schema()

    # then: the box comes as `x`, `y`, `width` and `height`, or as `obb`
    annotation = schema["$defs"]["OrientedReferenceAnnotation"]
    assert annotation["required"] == ["class"]
    assert annotation["anyOf"] == [
        {"required": ["x", "y", "width", "height"]},
        {"required": ["obb"], "properties": {"obb": {"type": "array"}}},
    ]
    assert {"x", "y", "width", "height", "obb"} <= set(annotation["properties"])


@pytest.mark.parametrize("manifest, block_type", ORIENTED_MANIFESTS)
def test_published_schema_names_the_oriented_definitions(manifest, block_type) -> None:
    # when
    schema = manifest.model_json_schema()

    # then: the shipped definitions belong to the versions that shipped them
    options = schema["properties"]["reference_examples"]["anyOf"]
    literal = next(option for option in options if option.get("type") == "array")
    assert literal["items"] == {"$ref": "#/$defs/OrientedReferenceExample"}
    assert "ReferenceExample" not in schema["$defs"]
    assert "ReferenceAnnotation" not in schema["$defs"]
