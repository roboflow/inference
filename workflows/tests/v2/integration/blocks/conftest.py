"""Run representative workflows against focused and shipped catalogues."""

import pytest


@pytest.fixture(params=["focused", "shipped"])
def scenario_catalogue(request):
    if request.param == "focused":
        return None

    from roboflow_workflows.v2.blocks import create_catalogue

    return create_catalogue()
