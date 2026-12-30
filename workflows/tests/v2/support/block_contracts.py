"""Generate the shipped contract fixture with python -m tests.v2.support.block_contracts.

Inspect the diff before accepting an intentional contract change. A changed
digest can also require rebuilding contributions targeting the old digest.
"""

import json
from pathlib import Path

from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.engine.contributions import contract_digest

SNAPSHOT = Path(__file__).with_name("block_contracts.json")


def shipped_contracts() -> dict[str, str]:
    catalogue = create_catalogue()
    contracts = {
        identity: contract_digest(catalogue.entry(identity).spec)
        for identity in catalogue.block_types
    }

    return contracts


if __name__ == "__main__":
    SNAPSHOT.write_text(
        json.dumps(shipped_contracts(), indent=2) + "\n",
        encoding="utf-8",
    )
