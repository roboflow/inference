"""Additional discovery fields for V2 workflows."""

from pydantic import Field
from roboflow_workflows.http_contract.entities import DescribeInterfaceResponse


class V2Interface(DescribeInterfaceResponse):
    """Compiler-resolved graph information for the workflow editor."""

    step_outputs: dict[str, dict] = Field(
        description="Resolved ports by scoped step path, including batch axes and kinds."
    )
    output_groups: dict[str, dict] = Field(
        description="Output kinds by group and field name."
    )
    connections: list[dict] = Field(
        description="Compiler-resolved edges, selectors and accepted and produced kinds."
    )
    warnings: list[str] = Field(description="Non-fatal compiler diagnostics.")
