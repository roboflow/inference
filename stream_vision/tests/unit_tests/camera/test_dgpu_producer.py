import builtins
import os
import subprocess
import sys
from pathlib import Path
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


def _install_decoder(monkeypatch, decoder_class):
    fake = SimpleNamespace(
        SimpleDecoder=decoder_class,
        OutputColorType=SimpleNamespace(RGBP="RGBP"),
    )
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake)


def _frames(producer):
    frames = []
    while producer.grab():
        ok, frame = producer.retrieve()
        assert ok
        frames.append(frame)
    return frames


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


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_frames_and_properties_follow_the_upright_orientation(
    monkeypatch, turns
) -> None:
    torch = pytest.importorskip("torch")
    from streamvision.camera import dgpu_producer

    _install_decoder(monkeypatch, _FakeSimpleDecoder)
    monkeypatch.setattr(dgpu_producer, "_upright_quarter_turns", lambda video: turns)
    producer = PyNvVideoCodecFrameProducer("phone.mp4")

    properties = producer.discover_source_properties()
    frames = _frames(producer)

    assert len(frames) == 2
    for frame, stored in zip(frames, _FakeSimpleDecoder.frames):
        assert torch.equal(frame, torch.rot90(stored, turns, dims=(-2, -1)))
        assert frame.shape[-2:] == (properties.height, properties.width)
        assert frame.is_contiguous()
        assert frame.data_ptr() != stored.data_ptr()


ASSETS = Path(__file__).parent / "assets" / "display_rotation"
# Three 96x64 frames each, tagged the way phones and ffmpeg's -display_rotation do.
ROTATED_FILES = ["rotation_minus_90.mp4", "rotation_90.mp4", "rotation_180.mp4"]
ALL_FILES = ["no_rotation.mp4", *ROTATED_FILES]


def _opencv_upright_frames(path: str) -> list:
    """Frames as cv2 decodes them, with its display rotation applied (RGB, CHW)."""
    import cv2
    import torch

    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
    capture.release()
    return frames


class _RawCv2Decoder:
    """Decodes like NVDEC on a CPU host: frames as stored, display rotation ignored."""

    def __init__(self, video, gpu_id, use_device_memory, output_color_type):
        self._video = video

    def __iter__(self):
        import cv2
        import torch

        capture = cv2.VideoCapture(self._video)
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        capture.release()

    def get_stream_metadata(self):
        return SimpleNamespace(width=96, height=64, average_fps=10.0, num_frames=3)


@pytest.mark.parametrize("file_name", ALL_FILES)
def test_rotated_file_matches_opencv_upright_frames(monkeypatch, file_name) -> None:
    torch = pytest.importorskip("torch")
    path = str(ASSETS / file_name)
    _install_decoder(monkeypatch, _RawCv2Decoder)
    producer = PyNvVideoCodecFrameProducer(path)

    properties = producer.discover_source_properties()
    frames = _frames(producer)

    expected = _opencv_upright_frames(path)
    assert len(frames) == len(expected) == 3
    for frame, upright in zip(frames, expected):
        assert torch.equal(frame, upright)
        assert frame.shape[-2:] == (properties.height, properties.width)


def _nvdec_unavailable_reason():
    from streamvision.camera.discoverability import check_pynvvideocodec

    availability = check_pynvvideocodec()
    return None if availability.available else availability.reason


@pytest.mark.parametrize("file_name", ALL_FILES)
def test_nvdec_yields_upright_frames_on_a_gpu(file_name) -> None:
    # Real PyNvVideoCodec through the factory VideoSource uses for local files;
    # skipped where the NVDEC producer is unavailable (no GPU, no driver video libs).
    reason = _nvdec_unavailable_reason()
    if reason:
        pytest.skip(reason)
    from streamvision.camera.discoverability import build_hw_producer

    path = str(ASSETS / file_name)
    producer = build_hw_producer(path, output_tensor=True)
    assert isinstance(producer, PyNvVideoCodecFrameProducer)

    properties = producer.discover_source_properties()
    frames = _frames(producer)

    expected = _opencv_upright_frames(path)
    assert len(frames) == len(expected) == 3
    for frame, upright in zip(frames, expected):
        assert frame.is_cuda and frame.is_contiguous()
        assert frame.shape == upright.shape
        assert frame.shape[-2:] == (properties.height, properties.width)
        # NVDEC and the CPU decoder convert colours slightly differently.
        difference = (frame.cpu().float() - upright.float()).abs().mean().item()
        assert difference < 8
