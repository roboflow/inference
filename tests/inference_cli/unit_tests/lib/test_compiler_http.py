import pytest
import requests

from inference_cli.lib.enterprise.inference_compiler.errors import (
    RequestError,
    RetryError,
)
from inference_cli.lib.enterprise.inference_compiler.utils import http


@pytest.mark.parametrize("status", [200, 403, 503, "timeout"])
def test_upload_bounds_waits_and_reopens_artifact(monkeypatch, tmp_path, status):
    artifact = tmp_path / "engine.plan"
    artifact.write_bytes(b"complete-engine")
    attempts = []

    def put(url, *, headers, data, timeout):
        assert url == "https://storage.example/upload"
        assert headers == {"Content-Type": "application/octet-stream"}
        assert timeout == (10, 60)
        attempts.append(data.read())
        if status == "timeout":
            raise requests.Timeout("stalled upload")

        response = requests.Response()
        response.status_code = status
        response._content = b"storage response"
        return response

    monkeypatch.setattr(http.requests, "put", put)
    monkeypatch.setattr("backoff._sync.time.sleep", lambda _: None)

    def upload():
        http.upload_file_to_cloud(
            file_path=str(artifact),
            url="https://storage.example/upload",
            headers={"Content-Type": "application/octet-stream"},
        )

    if status in (503, "timeout"):
        with pytest.raises(RetryError):
            upload()
        assert attempts == [b"complete-engine"] * 3
    elif status == 403:
        with pytest.raises(RequestError) as error:
            upload()
        assert error.value.status_code == 403
        assert attempts == [b"complete-engine"]
    else:
        upload()
        assert attempts == [b"complete-engine"]
