import subprocess
import sys

# A new process is needed: in this one, an earlier test may have built the schemas.
LIST_INCOMPLETE_MODELS = """
import inspect
from pydantic import BaseModel
from roboflow_workflows.core_steps.common.query_language.entities import operations

print(",".join(
    name
    for name, model in vars(operations).items()
    if inspect.isclass(model)
    and issubclass(model, BaseModel)
    and model.__module__ == operations.__name__
    and not model.__pydantic_complete__
))
"""


def test_import_builds_the_schema_of_every_operations_model() -> None:
    # when
    result = subprocess.run(
        [sys.executable, "-c", LIST_INCOMPLETE_MODELS],
        capture_output=True,
        text=True,
        check=True,
    )

    # then
    incomplete_models = result.stdout.strip().splitlines()[-1:]
    assert incomplete_models in ([], [""]), (
        "a schema that is built on first use can fail when two threads need it: "
        f"{incomplete_models}"
    )
