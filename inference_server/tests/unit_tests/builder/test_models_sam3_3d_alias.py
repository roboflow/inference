import sys
import types

from starlette.testclient import TestClient

from inference_server.legacy.router import get_bridge

from .conftest import FakeBridge, make_route

_BLOCKS_LOADER_MODULE = (
    "roboflow_workflows.execution_engine.introspection.blocks_loader"
)


def test_models_route_lists_sam3_3d_objects_alias(
    builder_app, builder_env, monkeypatch
):
    module = types.ModuleType(_BLOCKS_LOADER_MODULE)
    module.load_workflow_blocks = lambda: []
    monkeypatch.setitem(sys.modules, _BLOCKS_LOADER_MODULE, module)
    builder_app.dependency_overrides[get_bridge] = lambda: FakeBridge(
        [make_route("captoin-t38zo/1", "object-detection")]
    )
    client = TestClient(builder_app)

    response = client.get("/build/api/models", headers={"X-CSRF": builder_env.csrf})

    assert response.status_code == 200
    listed = [
        entry
        for entry in response.json()["models"]
        if entry["model_id"] == "captoin-t38zo/1"
    ]
    assert len(listed) == 1
    assert listed[0]["aliases"] == ["sam3-3d-objects"]
    assert listed[0]["name"] == "sam3-3d-objects"
