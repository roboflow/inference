"""Fetch the V2 catalogue over the same HTTP interface as the execution tests."""

import os

import requests


def test_definition_schema():
    server = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    response = requests.get(
        f"{server}/workflows/definition/schema",
        params={"execution_engine_version": "2.0"},
        headers={"Accept-Encoding": "gzip"},
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 200
    assert response.headers["Content-Encoding"] == "gzip"
    schema = response.json()["schema"]
    assert schema["engine_version"].startswith("2.")
    assert schema["kinds"]
    assert schema["selector_grammar"]
    blocks = {block["type"]: block for block in schema["blocks"]}
    assert len(blocks) == len(schema["blocks"])
    assert "roboflow_core/image_slicer@v2" in blocks
    assert "roboflow_core/roboflow_object_detection_model@v3" in blocks
    assert "roboflow_core/local_file_sink@v1" in blocks
    invert = "roboflow_core/invert@v1"
    assert "image" in blocks[invert]["params_schema"]["properties"]
    assert "image" in schema["connections"][invert]
