"""Exercise V2 through the server HTTP interface."""

import pytest
from acceptance import Acceptance
from scenarios import SMOKE_CASES, execute


@pytest.mark.smoke
@pytest.mark.parametrize("case", SMOKE_CASES)
def test_execution(case):
    execute(case, version="2.0")


class TestAcceptance(Acceptance):
    version = "2.0"
