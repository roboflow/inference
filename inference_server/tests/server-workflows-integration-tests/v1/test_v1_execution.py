"""Exercise V1 through the server HTTP interface."""

import pytest
from acceptance import Acceptance
from scenarios import SMOKE_CASES, execute


@pytest.mark.smoke
@pytest.mark.parametrize("case", SMOKE_CASES)
def test_execution(case):
    execute(case, version="1.0")


class TestAcceptance(Acceptance):
    version = "1.0"
