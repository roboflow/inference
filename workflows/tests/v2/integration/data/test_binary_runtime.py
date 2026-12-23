"""Binary workflow inputs retain their native backing until serialization."""

import torch
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.engine.compilation import compile_workflow


def test_binary_and_mixed_list_wire_formats():
    plan = compile_workflow(
        {
            "version": "2.0",
            "inputs": [
                {"type": "WorkflowParameter", "name": "raw", "kind": ["bytes"]},
                {
                    "type": "WorkflowParameter",
                    "name": "messages",
                    "kind": ["serialised_payloads"],
                },
            ],
            "steps": [],
            "outputs": [
                {"type": "JsonField", "name": key, "selector": f"$inputs.{key}"}
                for key in ("raw", "messages")
            ],
        },
        catalogue=create_catalogue(),
    )
    data = torch.tensor([0, 255], dtype=torch.uint8)
    with plan.create_session() as session:
        result = session.run({"raw": data, "messages": ["AA==", data]})
        assert result.rows()[0]["raw"] is data
        wire = result.rows(serialize=True)[0]
        assert wire == {"raw": "AP8=", "messages": ["AA==", "AP8="]}
        decoded = session.run(wire).rows()[0]
        assert decoded == {"raw": b"\x00\xff", "messages": ["AA==", "AP8="]}
