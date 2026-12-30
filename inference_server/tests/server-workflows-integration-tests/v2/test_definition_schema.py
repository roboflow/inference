"""Check V2 schema and discovery over the same HTTP interface as the execution tests."""

import os
from pathlib import Path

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
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["properties"]["version"] == {"const": "2.0"}
    assert "steps" in schema["properties"]
    assert "blocks" not in schema


def test_catalogue():
    server = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    response = requests.post(
        f"{server}/workflows/blocks/describe",
        json={"execution_engine_version": "2.0"},
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 200
    schema = response.json()
    assert schema["catalogue_version"] == "1.0"
    assert "models" in schema["deployment"]["resources"]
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

    assert blocks[invert]["resources_satisfied"]
    assert not blocks["roboflow_core/webhook_sink@v1"]["resources_satisfied"]


def test_configured_output_discovery():
    server = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    graph = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowParameter", "name": "config"}],
        "steps": [
            {
                "name": "parse",
                "type": "roboflow_core/json_parser@v1",
                "raw_json": "$inputs.config",
                "expected_fields": ["label", "score"],
            }
        ],
        "outputs": [{"name": "label", "selector": "$steps.parse.label"}],
    }
    response = requests.post(
        f"{server}/workflows/blocks/dynamic_outputs",
        params={"execution_engine_version": "2.0"},
        json=graph["steps"][0],
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 200
    assert set(response.json()) == {"score", "label", "error_status"}
    key = (
        Path(os.getenv("WORKFLOWS_TEST_KEY_FILE", "/run/secrets/rf_api_key"))
        .read_text()
        .strip()
    )
    response = requests.post(
        f"{server}/workflows/describe_interface",
        json={"api_key": key, "specification": graph},
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 200
    interface = response.json()
    assert set(interface["step_outputs"]["parse"]) == {"score", "label", "error_status"}
    assert interface["outputs"] == {"label": ["*"]}
    assert any(
        edge["selector"] == "$steps.parse.label" for edge in interface["connections"]
    )
    graph["outputs"][0]["selector"] = "$steps.parse.missing"
    response = requests.post(
        f"{server}/workflows/validate",
        json=graph,
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 422
