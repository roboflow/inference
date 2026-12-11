import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_SERVER_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _SERVER_ROOT.parent
_ENTRYPOINTS_ROOT = _SERVER_ROOT / "inference_server" / "entrypoints"
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "docker.inference_server.yml"
_ENTRY_MODULES = ("cpu_http", "gpu_http")
_DOCKERFILE_ENTRY_MODULES = {
    "Dockerfile.cpu": "cpu_http",
    "Dockerfile.gpu": "gpu_http",
    "Dockerfile.jetson.5.1.1": "gpu_http",
    "Dockerfile.jetson.6.2.0": "gpu_http",
}
_SCRIPT_PATH = "/usr/local/bin/run_uvicorn.sh"
_LEGACY_DOCKERFILES_ROOT = _REPO_ROOT / "docker" / "dockerfiles"
_LEGACY_DOCKERFILES = {
    "Dockerfile.cpu": "Dockerfile.onnx.cpu",
    "Dockerfile.gpu": "Dockerfile.onnx.gpu",
    "Dockerfile.jetson.5.1.1": "Dockerfile.onnx.jetson.5.1.1",
}
_STREAM_API_ENVIRONMENTS = {
    "Dockerfile.cpu": {
        "ENABLE_STREAM_API": "True",
        "STREAM_API_PRELOADED_PROCESSES": None,
    },
    "Dockerfile.gpu": {
        "ENABLE_STREAM_API": "True",
        "STREAM_API_PRELOADED_PROCESSES": "2",
    },
    "Dockerfile.jetson.5.1.1": {
        "ENABLE_STREAM_API": "True",
        "STREAM_API_PRELOADED_PROCESSES": "2",
    },
}
_JETSON_ENVIRONMENTS = {
    "Dockerfile.jetson.5.1.1": {
        "L4T_VERSION": "35.2.1",
        "LD_PRELOAD": (
            "/usr/lib/aarch64-linux-gnu/libgomp.so.1:"
            "/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0"
        ),
        "ORT_TENSORRT_FP16_ENABLE": "1",
        "ORT_TENSORRT_ENGINE_CACHE_ENABLE": "1",
    },
}
_GPU_ENVIRONMENTS = {
    "Dockerfile.gpu": {
        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,video",
        "TRITON_CACHE_DIR": "/tmp/triton-cache",
    },
}
_REPLACED_PATH_ENTRY_POINTS = ("Dockerfile.gpu",)
_JETSON_BASE_IMAGES = {
    "Dockerfile.jetson.5.1.1": (
        "roboflow/l4t-ml:r35.2.1-py3.12-cu118-trt-10-v0.0.4-experimental"
    ),
}
_JETSON_TENSOR_BRIDGE_BUILDER = "jetson-tensor-bridge-builder"
_JETSON_TENSOR_BRIDGE_COPY = (
    f"COPY --from={_JETSON_TENSOR_BRIDGE_BUILDER} /opt/roboflow/lib /opt/roboflow/lib"
)
_TRANSFORMERS_PINS = {
    "Dockerfile.jetson.5.1.1": 'RUN python -m pip install "transformers==5.7.0"',
}
_INFERENCE_MODELS_INSTALL_MARKERS = ("./inference_models", "roboflow_workflows-")


def _stage_instructions(dockerfile_path: Path) -> list:
    lines = [
        line
        for line in dockerfile_path.read_text().splitlines()
        if not line.strip().startswith("#")
    ]
    instructions = "\n".join(lines).replace("\\\n", " ").splitlines()
    stages = []
    for instruction in instructions:
        if instruction.strip().startswith("FROM"):
            stages.append([])
        if stages and instruction.strip():
            stages[-1].append(instruction.strip())

    return stages


def _final_stage_environment(dockerfile_path: Path) -> dict:
    final_stage = _stage_instructions(dockerfile_path)[-1]

    environment = {}
    for instruction in final_stage:
        if not instruction.startswith("ENV"):
            continue
        for token in instruction.split()[1:]:
            name, separator, value = token.partition("=")
            if separator:
                environment[name] = value

    return environment


def _instructions(dockerfile_name: str) -> list:
    text = (_SERVER_ROOT / "docker" / dockerfile_name).read_text()
    joined = text.replace("\\\n", " ")
    instructions = [
        line.strip()
        for line in joined.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    return instructions


def _shell_commands(instructions: list) -> list:
    commands = []
    for instruction in instructions:
        if instruction.startswith("RUN "):
            commands.extend(
                command.strip() for command in instruction[len("RUN ") :].split("&&")
            )

    return commands


def _is_apply_legacy_env_call(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "apply_legacy_env"
    )


def _imports_inference_server(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        names = [node.module or ""]
    else:
        return False
    return any(
        name == "inference_server" or name.startswith("inference_server.")
        for name in names
        if name != "inference_server.legacy_env"
    )


@pytest.mark.parametrize("module_name", _ENTRY_MODULES)
def test_entry_module_exposes_the_application(module_name):
    import inference_server.app as app_mod

    entry_module = importlib.import_module(
        f"inference_server.entrypoints.{module_name}"
    )
    entry_module = importlib.reload(entry_module)

    assert entry_module.app is app_mod.app


@pytest.mark.parametrize("module_name", _ENTRY_MODULES)
def test_entry_module_applies_legacy_env_before_other_imports(module_name):
    tree = ast.parse((_ENTRYPOINTS_ROOT / f"{module_name}.py").read_text())

    applied = False
    for node in tree.body:
        if _is_apply_legacy_env_call(node):
            applied = True
        if _imports_inference_server(node):
            assert applied, f"{module_name}: import before apply_legacy_env()"
    assert applied, f"{module_name}: apply_legacy_env() never called"


def test_main_passes_configured_host_to_uvicorn(monkeypatch):
    import uvicorn

    import inference_server.app as app_mod
    from inference_server import configuration

    calls = []
    monkeypatch.setattr(
        uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(configuration, "HOST", "203.0.113.7")

    app_mod.main()

    assert len(calls) == 1
    assert calls[0][1]["host"] == "203.0.113.7"


def _configured_host(env: dict) -> str:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from inference_server import configuration as c; print(c.HOST)",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    host = result.stdout.strip().splitlines()[-1]

    return host


def test_host_defaults_to_all_interfaces():
    env = {name: value for name, value in os.environ.items() if name != "HOST"}

    assert _configured_host(env) == "0.0.0.0"


def test_host_is_read_from_the_environment():
    env = {**os.environ, "HOST": "127.0.0.1"}

    assert _configured_host(env) == "127.0.0.1"


@pytest.mark.parametrize(
    "dockerfile_name,entry_module", sorted(_DOCKERFILE_ENTRY_MODULES.items())
)
def test_dockerfile_starts_through_the_legacy_entry_command(
    dockerfile_name, entry_module
):
    instructions = _instructions(dockerfile_name)

    entrypoints = [line for line in instructions if line.startswith("ENTRYPOINT")]
    assert entrypoints[-1] == f'ENTRYPOINT ["{_SCRIPT_PATH}", "{entry_module}:app"]'
    assert len(entrypoints) == 1
    assert not [line for line in instructions if line.startswith("CMD")]


@pytest.mark.parametrize("dockerfile_name", sorted(_DOCKERFILE_ENTRY_MODULES))
def test_dockerfile_copies_the_script_and_both_entry_modules(dockerfile_name):
    instructions = _instructions(dockerfile_name)
    copies = [line for line in instructions if line.startswith("COPY")]

    assert f"COPY docker/entrypoint/run_uvicorn.sh {_SCRIPT_PATH}" in copies
    assert f"RUN chmod +x {_SCRIPT_PATH}" in instructions
    workdirs = [line for line in instructions if line.startswith("WORKDIR")]
    assert workdirs[-1] == "WORKDIR /app/inference_server"
    for module_name in _ENTRY_MODULES:
        source = f"inference_server/inference_server/entrypoints/{module_name}.py"
        matching = [
            line
            for line in copies
            if source in line.split() and line.split()[-1] == "/app/inference_server/"
        ]
        assert matching, f"{dockerfile_name}: {module_name}.py is not copied"


@pytest.mark.parametrize(
    "dockerfile_name", ["Dockerfile.cpu", "Dockerfile.gpu", "Dockerfile.jetson.6.2.0"]
)
def test_dockerfile_reads_the_dotenv_file_of_the_legacy_working_directory(
    dockerfile_name,
):
    instructions = _instructions(dockerfile_name)

    assert "RUN ln -sf /app/.env /app/inference_server/.env" in instructions


@pytest.mark.parametrize("dockerfile_name", sorted(_DOCKERFILE_ENTRY_MODULES))
def test_dockerfile_sets_the_script_environment_defaults(dockerfile_name):
    environment = " ".join(
        line for line in _instructions(dockerfile_name) if line.startswith("ENV")
    ).split()

    assert "HOST=0.0.0.0" in environment
    assert "PORT=9001" in environment
    assert "NUM_WORKERS=1" in environment
    if dockerfile_name == "Dockerfile.jetson.6.2.0":
        assert "ENABLE_STREAM_API=False" in environment


@pytest.mark.parametrize("dockerfile_name", sorted(_LEGACY_DOCKERFILES))
def test_dockerfile_sets_the_stream_api_defaults_of_the_legacy_image(dockerfile_name):
    legacy_environment = _final_stage_environment(
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name]
    )
    environment = _final_stage_environment(_SERVER_ROOT / "docker" / dockerfile_name)

    for name, expected in _STREAM_API_ENVIRONMENTS[dockerfile_name].items():
        assert environment.get(name) == expected, name
        assert legacy_environment.get(name) == expected, name


@pytest.mark.parametrize("dockerfile_name", sorted(_JETSON_ENVIRONMENTS))
def test_jetson_dockerfile_sets_the_runtime_environment_of_the_legacy_image(
    dockerfile_name,
):
    legacy_environment = _final_stage_environment(
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name]
    )
    environment = _final_stage_environment(_SERVER_ROOT / "docker" / dockerfile_name)

    for name, expected in _JETSON_ENVIRONMENTS[dockerfile_name].items():
        assert environment.get(name) == expected, name
        assert legacy_environment.get(name) == expected, name


@pytest.mark.parametrize("dockerfile_name", sorted(_GPU_ENVIRONMENTS))
def test_gpu_dockerfile_sets_the_runtime_environment_of_the_legacy_image(
    dockerfile_name,
):
    legacy_environment = _final_stage_environment(
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name]
    )
    environment = _final_stage_environment(_SERVER_ROOT / "docker" / dockerfile_name)

    for name, expected in _GPU_ENVIRONMENTS[dockerfile_name].items():
        assert environment.get(name) == expected, name
        assert legacy_environment.get(name) == expected, name


@pytest.mark.parametrize("dockerfile_name", _REPLACED_PATH_ENTRY_POINTS)
def test_dockerfile_keeps_the_venv_entry_points_on_a_replaced_path(dockerfile_name):
    dockerfile_path = _SERVER_ROOT / "docker" / dockerfile_name
    final_stage = _stage_instructions(dockerfile_path)[-1]
    legacy_final_stage = _stage_instructions(
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name]
    )[-1]
    environment = _final_stage_environment(dockerfile_path)
    venv = environment["VIRTUAL_ENV"]
    wrapper_commands = [
        f"ln -s {venv}/bin/uvicorn /usr/local/bin/uvicorn",
        (
            f"printf '#!/bin/sh\\nexec {venv}/bin/python \"$@\"\\n'"
            " > /usr/local/bin/python"
        ),
        "chmod +x /usr/local/bin/python",
        "ln -s python /usr/local/bin/python3",
    ]

    assert environment["PATH"].split(":")[0] == f"{venv}/bin"
    assert f"COPY --from=builder {venv} {venv}" in final_stage
    for stage in (final_stage, legacy_final_stage):
        commands = _shell_commands(stage)
        for command in wrapper_commands:
            assert command in commands, command


@pytest.mark.parametrize("dockerfile_name", sorted(_JETSON_BASE_IMAGES))
def test_jetson_dockerfile_builds_the_tensor_bridge_of_the_legacy_image(
    dockerfile_name,
):
    legacy_stages = _stage_instructions(
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name]
    )
    stages = _stage_instructions(_SERVER_ROOT / "docker" / dockerfile_name)
    builder_header = f" AS {_JETSON_TENSOR_BRIDGE_BUILDER}"
    legacy_builders = [s for s in legacy_stages if s[0].endswith(builder_header)]
    builders = [s for s in stages if s[0].endswith(builder_header)]

    for stages_of_image in (stages, legacy_stages):
        base_images = {stage[0].split()[1] for stage in stages_of_image}
        assert base_images == {_JETSON_BASE_IMAGES[dockerfile_name]}
        assert _JETSON_TENSOR_BRIDGE_COPY in stages_of_image[-1]
    assert len(builders) == 1
    assert builders == legacy_builders


@pytest.mark.parametrize("dockerfile_name", sorted(_TRANSFORMERS_PINS))
def test_jetson_dockerfile_pins_transformers_after_the_packages_like_the_legacy_image(
    dockerfile_name,
):
    pin = _TRANSFORMERS_PINS[dockerfile_name]

    for dockerfile_path in (
        _SERVER_ROOT / "docker" / dockerfile_name,
        _LEGACY_DOCKERFILES_ROOT / _LEGACY_DOCKERFILES[dockerfile_name],
    ):
        instructions = _stage_instructions(dockerfile_path)[-1]
        package_installs = [
            index
            for index, instruction in enumerate(instructions)
            if "pip install" in instruction
            and any(
                marker in instruction for marker in _INFERENCE_MODELS_INSTALL_MARKERS
            )
        ]
        assert package_installs, dockerfile_path.name
        assert instructions.count(pin) == 1, dockerfile_path.name
        assert instructions.index(pin) > max(package_installs), dockerfile_path.name


def test_workflow_cannot_publish_under_legacy_image_names():
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text())
    triggers = workflow["on"] if "on" in workflow else workflow[True]

    inputs = triggers["workflow_dispatch"]["inputs"]

    assert "swap" not in inputs


@pytest.mark.parametrize("dockerfile_name", sorted(_DOCKERFILE_ENTRY_MODULES))
def test_dockerfile_installs_inference_server_with_workflows_and_otel(
    dockerfile_name,
):
    instructions = _instructions(dockerfile_name)

    pip_install_lines = [
        line
        for line in instructions
        if "uv pip install" in line or "pip install" in line
    ]
    install_lines = []
    for line in pip_install_lines:
        if "inference_server[" in line:
            install_lines.append(line)

    assert install_lines, f"{dockerfile_name}: no inference_server[ install found"

    for line in install_lines:
        match = re.search(r"inference_server\[([^\]]+)\]", line)
        assert (
            match
        ), f"{dockerfile_name}: could not parse inference_server[ extras in {line}"
        extras_str = match.group(1)
        extras = {extra.strip() for extra in extras_str.split(",")}
        assert (
            "workflows" in extras
        ), f"{dockerfile_name}: workflows extra not found in {extras}"
        assert "otel" in extras, f"{dockerfile_name}: otel extra not found in {extras}"
