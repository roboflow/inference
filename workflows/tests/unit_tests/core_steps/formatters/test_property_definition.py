import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.formatters.property_definition.v1 import (
    BlockManifest,
)
from roboflow_workflows.errors import InvalidReferenceTargetError
from roboflow_workflows.execution_engine.core import ExecutionEngine


def _step(name, *, data, operations):
    return {
        "type": "roboflow_core/property_definition@v1",
        "name": name,
        "data": data,
        "operations": operations,
    }


def test_property_definition_preserves_selector_shape_and_batch_order():
    width = "$steps.width.output"
    height = "$steps.height.output"
    aggregate = [{"type": "NumericSequenceAggregate", "function": "sum"}]
    steps = [
        _step(
            dimension,
            data="$inputs.image",
            operations=[{"type": "ExtractImageProperty", "property_name": dimension}],
        )
        for dimension in ("width", "height")
    ]
    steps.extend(
        [
            _step("pair", data=[height, width], operations=[]),
            _step("scalar", data=width, operations=[]),
            _step("nested", data=["$steps.pair.output"], operations=[]),
            _step("direct", data=[width, height], operations=aggregate),
            _step("existing", data="$steps.pair.output", operations=aggregate),
        ]
    )
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": steps,
        "outputs": [
            {"type": "JsonField", "name": name, "selector": f"$steps.{name}.output"}
            for name in ("pair", "scalar", "nested", "direct", "existing")
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow, init_parameters={})
    sizes = [(11, 17), (23, 13)]
    images = [np.zeros((h, w, 3), dtype=np.uint8) for h, w in sizes]

    try:
        results = engine.run(runtime_parameters={"image": images})
    finally:
        engine.close()

    assert results == [
        {
            "pair": [h, w],
            "scalar": w,
            "nested": [[h, w]],
            "direct": w + h,
            "existing": w + h,
        }
        for h, w in sizes
    ]


@pytest.mark.parametrize("block_type", ["PropertyDefinition", "PropertyExtraction"])
def test_legacy_property_definition_json_preserves_single_selector(block_type):
    step = _step("count", data="$steps.model.predictions", operations=[])
    step["type"] = block_type

    assert (
        BlockManifest.model_validate(step).model_dump(mode="json")["data"]
        == step["data"]
    )


@pytest.mark.parametrize(
    "data", [[], ["literal"], ["$inputs.image", 1], [["$inputs.image"]]]
)
def test_property_definition_rejects_invalid_selector_lists(data):
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_step("invalid", data=data, operations=[]))


def test_property_definition_rejects_unknown_step_in_selector_list():
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            _step(
                "pair", data=["$inputs.image", "$steps.missing.output"], operations=[]
            )
        ],
        "outputs": [
            {"type": "JsonField", "name": "pair", "selector": "$steps.pair.output"}
        ],
    }

    with pytest.raises(InvalidReferenceTargetError):
        ExecutionEngine.init(workflow_definition=workflow, init_parameters={})
