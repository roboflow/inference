import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[6]
SCRIPT_PATH = REPO_ROOT / "docker" / "entrypoint" / "run_uvicorn.sh"


def _fake_uvicorn_dir(tmp_path: Path) -> Path:
    """Create a directory containing a fake `uvicorn` that just echoes its args."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "uvicorn"
    fake.write_text('#!/bin/sh\nfor arg in "$@"; do printf \'%s\\n\' "$arg"; done\n')
    fake.chmod(0o755)
    return bin_dir


def _run(env: dict, args: list, tmp_path: Path) -> subprocess.CompletedProcess:
    bin_dir = _fake_uvicorn_dir(tmp_path)
    full_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "TMPDIR": str(tmp_path),
        **env,
    }
    return subprocess.run(
        ["/bin/sh", str(SCRIPT_PATH), *args],
        env=full_env,
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(not SCRIPT_PATH.exists(), reason="entrypoint script not present")
def test_script_invokes_uvicorn_without_ssl_when_disabled(tmp_path: Path) -> None:
    result = _run({}, ["cpu_http:app"], tmp_path)
    assert result.returncode == 0, result.stderr
    forwarded = result.stdout.splitlines()
    assert forwarded[0] == "cpu_http:app"
    assert "--workers" in forwarded
    assert "--host" in forwarded
    assert "--port" in forwarded
    assert "--ssl-certfile" not in forwarded
    assert "--ssl-keyfile" not in forwarded


@pytest.mark.skipif(not SCRIPT_PATH.exists(), reason="entrypoint script not present")
def test_script_appends_ssl_flags_when_enabled(tmp_path: Path) -> None:
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    cert.write_text("dummy")
    key.write_text("dummy")
    env = {
        "ENABLE_HTTPS": "true",
        "SSL_CERTFILE": str(cert),
        "SSL_KEYFILE": str(key),
    }
    result = _run(env, ["cpu_http:app"], tmp_path)
    assert result.returncode == 0, result.stderr
    forwarded = result.stdout.splitlines()
    assert "--ssl-certfile" in forwarded
    assert str(cert) in forwarded
    assert "--ssl-keyfile" in forwarded
    assert str(key) in forwarded


@pytest.mark.skipif(not SCRIPT_PATH.exists(), reason="entrypoint script not present")
def test_script_fails_when_ssl_files_missing(tmp_path: Path) -> None:
    env = {
        "ENABLE_HTTPS": "1",
        "SSL_CERTFILE": str(tmp_path / "missing-cert.pem"),
        "SSL_KEYFILE": str(tmp_path / "missing-key.pem"),
    }
    result = _run(env, ["cpu_http:app"], tmp_path)
    assert result.returncode != 0
    assert "ENABLE_HTTPS" in result.stderr


@pytest.mark.skipif(not SCRIPT_PATH.exists(), reason="entrypoint script not present")
def test_script_requires_app_argument(tmp_path: Path) -> None:
    result = _run({}, [], tmp_path)
    assert result.returncode != 0
    assert "missing required app module" in result.stderr


@pytest.mark.skipif(
    not SCRIPT_PATH.exists() or shutil.which("/bin/sh") is None,
    reason="entrypoint script or /bin/sh not available",
)
def test_script_passes_through_extra_args(tmp_path: Path) -> None:
    result = _run({}, ["gpu_http:app", "--proxy-headers"], tmp_path)
    assert result.returncode == 0, result.stderr
    forwarded = result.stdout.splitlines()
    assert "--proxy-headers" in forwarded


def test_script_requires_client_certificates_with_ca_bundle(tmp_path):
    cert, key, ca = [tmp_path / name for name in ["cert.pem", "key.pem", "ca.pem"]]
    for path in [cert, key, ca]:
        path.write_text("test fixture")
    result = _run(
        {
            "ENABLE_HTTPS": "true",
            "SSL_CERTFILE": str(cert),
            "SSL_KEYFILE": str(key),
            "SSL_CA_CERTS": str(ca),
        },
        ["cpu_http:app"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[args.index("--ssl-cert-reqs") + 1] == "2"


def test_tls_arguments_preserve_spaces_and_literal_metacharacters(tmp_path):
    cert, key, ca = [
        tmp_path / name
        for name in ["server cert.pem", "server key.pem", "client ca.pem"]
    ]
    for path in [cert, key, ca]:
        path.write_text("test fixture")
    password = "literal $value; words"
    result = _run(
        {
            "ENABLE_HTTPS": "true",
            "SSL_CERTFILE": str(cert),
            "SSL_KEYFILE": str(key),
            "SSL_CA_CERTS": str(ca),
            "SSL_KEYFILE_PASSWORD": password,
        },
        ["cpu_http:app"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    for option, value in [
        ("--ssl-certfile", str(cert)),
        ("--ssl-keyfile", str(key)),
        ("--ssl-ca-certs", str(ca)),
        ("--ssl-keyfile-password", password),
        ("--ssl-cert-reqs", "2"),
    ]:
        assert args[args.index(option) + 1] == value


def _multiprocess_dir_seen_by_uvicorn(env: dict, tmp_path: Path) -> str:
    """Run the script with a fake `uvicorn` that prints PROMETHEUS_MULTIPROC_DIR."""
    bin_dir = tmp_path / "env-bin"
    bin_dir.mkdir(parents=True)
    fake = bin_dir / "uvicorn"
    fake.write_text('#!/bin/sh\necho "${PROMETHEUS_MULTIPROC_DIR-<unset>}"\n')
    fake.chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", str(SCRIPT_PATH), "cpu_http:app"],
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "TMPDIR": str(tmp_path),
            **env,
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    return result.stdout.strip()


def test_script_creates_and_exports_multiprocess_dir(tmp_path: Path) -> None:
    multiprocess_dir = tmp_path / "metrics" / "nested"

    seen = _multiprocess_dir_seen_by_uvicorn(
        {"PROMETHEUS_MULTIPROC_DIR": str(multiprocess_dir)}, tmp_path
    )

    assert seen == str(multiprocess_dir)
    assert multiprocess_dir.is_dir()


def test_script_deletes_every_db_file_in_multiprocess_dir(tmp_path: Path) -> None:
    multiprocess_dir = tmp_path / "metrics"
    multiprocess_dir.mkdir()
    db_files = ["counter_101.db", "gauge_livesum_102.db", "service.db", "empty.db"]
    for name in db_files:
        (multiprocess_dir / name).write_text("data" if name != "empty.db" else "")
    (multiprocess_dir / "notes.txt").write_text("data")

    result = _run(
        {"PROMETHEUS_MULTIPROC_DIR": str(multiprocess_dir)}, ["cpu_http:app"], tmp_path
    )

    assert result.returncode == 0, result.stderr
    remaining = sorted(path.name for path in multiprocess_dir.iterdir())
    assert remaining == ["notes.txt"]


def test_script_leaves_multiprocess_mode_off_with_one_worker(tmp_path: Path) -> None:
    seen = _multiprocess_dir_seen_by_uvicorn({"NUM_WORKERS": "1"}, tmp_path)

    assert seen == "<unset>"


def test_script_creates_a_new_default_folder_per_launch(tmp_path: Path) -> None:
    first = _multiprocess_dir_seen_by_uvicorn({"NUM_WORKERS": "2"}, tmp_path / "a")
    second = _multiprocess_dir_seen_by_uvicorn({"NUM_WORKERS": "2"}, tmp_path / "b")

    assert Path(first).parent == tmp_path / "a"
    assert Path(first).name.startswith("inference-prometheus-multiproc.")
    assert Path(first).is_dir()
    assert Path(second).is_dir()
    assert first != second


def test_script_turns_multiprocess_mode_off_when_dir_is_not_writable(
    tmp_path: Path,
) -> None:
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("data")

    result = _run(
        {"PROMETHEUS_MULTIPROC_DIR": str(not_a_dir / "metrics")},
        ["cpu_http:app"],
        tmp_path,
    )
    seen = _multiprocess_dir_seen_by_uvicorn(
        {"PROMETHEUS_MULTIPROC_DIR": str(not_a_dir / "metrics")}, tmp_path
    )

    assert result.returncode == 0, result.stderr
    assert "is not writable" in result.stderr
    assert seen == "<unset>"


def test_script_empty_multiprocess_dir_turns_multiprocess_mode_off(
    tmp_path: Path,
) -> None:
    seen = _multiprocess_dir_seen_by_uvicorn({"PROMETHEUS_MULTIPROC_DIR": ""}, tmp_path)

    assert seen == "<unset>"
