import json
import os
import subprocess
import sys

MARKER = "INCOMPLETE_MODELS="

# A new process is needed: in this one, an earlier test may have built the schemas.
LIST_INCOMPLETE_MODELS = f"""
import inspect
import json
from pydantic import BaseModel
from roboflow_workflows.core_steps.common.query_language.entities import operations

incomplete = [
    name
    for name, model in vars(operations).items()
    if inspect.isclass(model)
    and issubclass(model, BaseModel)
    and model.__module__ == operations.__name__
    and not model.__pydantic_complete__
]
print("{MARKER}" + json.dumps(incomplete))
"""


def test_import_builds_the_schema_of_every_operations_model() -> None:
    # given
    child_env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}

    # when
    result = subprocess.run(
        [sys.executable, "-c", LIST_INCOMPLETE_MODELS],
        capture_output=True,
        text=True,
        timeout=300,
        env=child_env,
    )

    # then
    assert result.returncode == 0, result.stderr
    reports = [line for line in result.stdout.splitlines() if line.startswith(MARKER)]
    assert len(reports) == 1, result.stdout
    incomplete_models = json.loads(reports[0][len(MARKER) :])
    assert incomplete_models == [], (
        "a schema that is built on first use can fail when two threads need it: "
        f"{incomplete_models}"
    )
