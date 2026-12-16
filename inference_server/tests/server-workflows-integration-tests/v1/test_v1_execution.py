"""Exercise V1 through the server HTTP interface."""

import pytest
from scenarios import CASES, execute


@pytest.mark.parametrize("case", CASES)
def test_execution(case):
    execute(case, version="1.0")
