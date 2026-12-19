"""Lint, render and schema-validate the Roboflow Inference Server Helm chart.

Requires ``helm`` and ``kubeconform`` on ``PATH``. The Kubernetes schema version
is read from the ``KUBERNETES_VERSION`` environment variable.

Usage: ``python3 .github/scripts/validate_helm_chart.py [chart_dir]``
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHART_DIR = (
    REPOSITORY_ROOT / "inference/enterprise/helm-chart/roboflow-inference-server"
)
DEFAULT_KUBERNETES_VERSION = "1.33.0"
OVERLAY_RELATIVE_PATH = Path("ci") / "full-values.yaml"
REQUIRED_TOOLS = ("helm", "kubeconform")
RELEASE_NAME = "ci-release"
NAMESPACE = "ci"


def _values_arguments(values_files: list[Path]) -> list[str]:
    arguments: list[str] = []
    for values_file in values_files:
        arguments.extend(["-f", str(values_file)])

    return arguments


def _lint(chart_dir: Path, *, values_files: list[Path]) -> bool:
    command = ["helm", "lint", "--strict", str(chart_dir)]
    command.extend(_values_arguments(values_files))

    completed = subprocess.run(command, check=False)
    passed = completed.returncode == 0

    return passed


def _render(
    chart_dir: Path,
    *,
    values_files: list[Path],
    kubernetes_version: str,
) -> str | None:
    command = [
        "helm",
        "template",
        RELEASE_NAME,
        str(chart_dir),
        "--namespace",
        NAMESPACE,
        "--kube-version",
        kubernetes_version,
    ]
    command.extend(_values_arguments(values_files))

    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        return None

    return completed.stdout


def _validate_schema(manifests: str, *, kubernetes_version: str) -> bool:
    command = [
        "kubeconform",
        "-strict",
        "-summary",
        "-kubernetes-version",
        kubernetes_version,
    ]

    completed = subprocess.run(command, check=False, input=manifests, text=True)
    passed = completed.returncode == 0

    return passed


def _validate_combination(
    chart_dir: Path,
    *,
    values_files: list[Path],
    kubernetes_version: str,
) -> str | None:
    if not _lint(chart_dir, values_files=values_files):
        return "helm lint"

    manifests = _render(
        chart_dir,
        values_files=values_files,
        kubernetes_version=kubernetes_version,
    )
    if manifests is None:
        return "helm template"

    if not manifests.strip():
        return "helm template (rendered no manifests)"

    if not _validate_schema(manifests, kubernetes_version=kubernetes_version):
        return "kubeconform"

    return None


def find_failures(chart_dir: Path, *, kubernetes_version: str) -> list[str]:
    missing_tools = [tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing_tools:
        return [f"required tool not found on PATH: {tool}" for tool in missing_tools]

    values_files = sorted(chart_dir.glob("values*.yaml"))
    if not values_files:
        return [f"no values*.yaml files found in {chart_dir}"]

    overlay = chart_dir / OVERLAY_RELATIVE_PATH
    if not overlay.is_file():
        return [f"{overlay} does not exist"]

    failures: list[str] = []
    for values_file in values_files:
        combinations = {
            f"{values_file.name} (as shipped)": [values_file],
            f"{values_file.name} + {OVERLAY_RELATIVE_PATH}": [values_file, overlay],
        }
        for label, combination in combinations.items():
            print(f"::group::{label}", flush=True)
            failed_stage = _validate_combination(
                chart_dir,
                values_files=combination,
                kubernetes_version=kubernetes_version,
            )
            print("::endgroup::", flush=True)

            if failed_stage is not None:
                failures.append(f"{label}: {failed_stage} failed")

    return failures


def main(argv: list[str]) -> int:
    chart_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_CHART_DIR
    kubernetes_version = os.environ.get(
        "KUBERNETES_VERSION",
        DEFAULT_KUBERNETES_VERSION,
    )

    failures = find_failures(chart_dir, kubernetes_version=kubernetes_version)
    if failures:
        print("Helm chart validation failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)

        return 1

    print(f"OK: Helm chart {chart_dir} passed every check")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
