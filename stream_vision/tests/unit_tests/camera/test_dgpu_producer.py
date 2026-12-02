import builtins
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from streamvision.camera.dgpu_producer import PyNvVideoCodecFrameProducer


def test_constructor_raises_import_error_naming_the_nvdec_extra_when_package_missing(
    monkeypatch,
) -> None:
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", None)

    with pytest.raises(ImportError, match=r"streamvision\[nvdec\]"):
        PyNvVideoCodecFrameProducer("video.mp4")


def test_constructor_keeps_original_message_for_non_missing_import_failures(
    monkeypatch,
) -> None:
    real_import = builtins.__import__

    def _raise_for_pynvvideocodec(name, *args, **kwargs):
        if name == "PyNvVideoCodec":
            raise OSError("libnvidia-encode.so.1: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _raise_for_pynvvideocodec)

    with pytest.raises(ImportError) as exc_info:
        PyNvVideoCodecFrameProducer("video.mp4")

    assert "streamvision[nvdec]" not in str(exc_info.value)


def test_camera_modules_import_cleanly_when_pynvvideocodec_is_missing() -> None:
    script = (
        "import sys\n"
        "sys.modules['PyNvVideoCodec'] = None\n"
        "import streamvision.camera.dgpu_producer\n"
        "import streamvision.camera.discoverability\n"
        "import streamvision.camera.video_source\n"
        "print('ok')\n"
    )
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


class _FakeSimpleDecoder:
    """Stands in for ``PyNvVideoCodec.SimpleDecoder``: yields CHW frames stored 4 wide, 2 high."""

    frames = None

    def __init__(self, video, gpu_id, use_device_memory, output_color_type):
        import torch

        _FakeSimpleDecoder.frames = [
            torch.arange(24, dtype=torch.uint8).reshape(3, 2, 4) + index
            for index in range(2)
        ]

    def __iter__(self):
        return iter(self.frames)

    def get_stream_metadata(self):
        return SimpleNamespace(width=4, height=2, average_fps=30.0, num_frames=2)


def _producer_for(monkeypatch, rotation, **kwargs):
    from streamvision.camera import dgpu_producer

    fake = SimpleNamespace(
        SimpleDecoder=_FakeSimpleDecoder,
        OutputColorType=SimpleNamespace(RGBP="RGBP", NATIVE="NATIVE"),
    )
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake)
    monkeypatch.setattr(dgpu_producer, "read_display_rotation", lambda video: rotation)
    return PyNvVideoCodecFrameProducer("phone.mp4", **kwargs)


def _frames(producer):
    frames = []
    while producer.grab():
        ok, frame = producer.retrieve()
        assert ok
        frames.append(frame)
    return frames


@pytest.mark.parametrize("rotation,turns", [(-90, 3), (90, 1), (180, 2)])
def test_rotated_file_yields_upright_frames_and_properties(
    monkeypatch, rotation, turns
) -> None:
    torch = pytest.importorskip("torch")
    producer = _producer_for(monkeypatch, rotation)

    properties = producer.discover_source_properties()
    frames = _frames(producer)

    if turns % 2:
        assert (properties.width, properties.height) == (2, 4)
    else:
        assert (properties.width, properties.height) == (4, 2)
    assert len(frames) == 2
    for frame, stored in zip(frames, _FakeSimpleDecoder.frames):
        assert torch.equal(frame, torch.rot90(stored, turns, dims=(-2, -1)))
        assert frame.shape[-1] == properties.width
        assert frame.shape[-2] == properties.height
        assert frame.is_contiguous()
        assert frame.data_ptr() != stored.data_ptr()


@pytest.mark.parametrize(
    "rotation,kwargs",
    [(0, {}), (-90, {"output_color_type": "NATIVE"})],
    ids=["unrotated file", "rotated file, non-planar output"],
)
def test_frames_keep_the_stored_orientation(monkeypatch, rotation, kwargs) -> None:
    torch = pytest.importorskip("torch")
    producer = _producer_for(monkeypatch, rotation, **kwargs)

    properties = producer.discover_source_properties()
    frames = _frames(producer)

    assert (properties.width, properties.height) == (4, 2)
    for frame, stored in zip(frames, _FakeSimpleDecoder.frames):
        assert torch.equal(frame, stored)
        assert frame.data_ptr() != stored.data_ptr()
