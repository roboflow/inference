import shutil
import subprocess

import cv2
import numpy as np
import pytest
from streamvision.camera import display_rotation
from streamvision.camera.display_rotation import (
    read_display_rotation,
    upright_quarter_turns,
)

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe are not on PATH",
)


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", *args],
        check=True,
    )


def _tagged_clip(directory, rotation: int) -> str:
    """A small clip with a display rotation, the way a phone stores portrait video."""
    stored = str(directory / "stored.mp4")
    tagged = str(directory / f"tagged{rotation}.mp4")
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=10",
        "-frames:v",
        "3",
        "-pix_fmt",
        "yuv420p",
        stored,
    )
    try:
        _ffmpeg(
            "-display_rotation:v:0", str(rotation), "-i", stored, "-c", "copy", tagged
        )
    except subprocess.CalledProcessError:
        # ffmpeg < 6 has no -display_rotation; its legacy "rotate" tag becomes the
        # display matrix, with a sign that differs between versions.
        for tag in {rotation % 360, (-rotation) % 360}:
            _ffmpeg(
                "-i", stored, "-c", "copy", "-metadata:s:v:0", f"rotate={tag}", tagged
            )
            if read_display_rotation(tagged) % 360 == rotation % 360:
                break
    if read_display_rotation(tagged) % 360 != rotation % 360:
        pytest.skip(f"this ffmpeg cannot write a {rotation} degree display rotation")
    return tagged


def _first_frame(path: str, auto_orient: bool) -> np.ndarray:
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1 if auto_orient else 0)
    ok, frame = capture.read()
    capture.release()
    assert ok
    return frame


@needs_ffmpeg
@pytest.mark.parametrize("rotation", [-90, 90, 180])
def test_quarter_turns_match_opencv_display_matrix_handling(tmp_path, rotation) -> None:
    tagged = _tagged_clip(tmp_path, rotation)

    turns = upright_quarter_turns(read_display_rotation(tagged))

    stored = _first_frame(tagged, auto_orient=False)
    upright = _first_frame(tagged, auto_orient=True)
    assert stored.shape != upright.shape or rotation == 180
    np.testing.assert_array_equal(np.rot90(stored, turns), upright)


@needs_ffmpeg
def test_untagged_video_has_no_rotation(tmp_path) -> None:
    path = str(tmp_path / "plain.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10", "-frames:v", "1", path)

    assert read_display_rotation(path) == 0


@needs_ffmpeg
def test_unreadable_file_has_no_rotation(tmp_path) -> None:
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")

    assert read_display_rotation(str(path)) == 0


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("ffprobe"), PermissionError(13, "Permission denied")],
    ids=["missing", "not executable"],
)
def test_unusable_ffprobe_means_no_rotation(monkeypatch, error) -> None:
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(display_rotation.subprocess, "run", run)

    assert read_display_rotation("video.mp4") == 0


@pytest.mark.parametrize("rotation", [-90, 270, 90, -270, 180, -180])
def test_quarter_turns_match_the_webrtc_worker_rotation(rotation) -> None:
    # The WebRTC worker turns uploaded videos with cv2.rotate; both readers must
    # agree. Runs without ffmpeg, so CI pins the direction of every angle.
    pytest.importorskip("av")
    from streamvision.webrtc_worker.utils import get_cv2_rotation_code

    stored = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)

    turned = np.rot90(stored, upright_quarter_turns(rotation))

    np.testing.assert_array_equal(
        turned, cv2.rotate(stored, get_cv2_rotation_code(rotation))
    )


@pytest.mark.parametrize(
    "rotation,turns",
    [(0, 0), (-90, 3), (270, 3), (90, 1), (-270, 1), (180, 2), (-180, 2), (45, 0)],
)
def test_upright_quarter_turns(rotation, turns) -> None:
    assert upright_quarter_turns(rotation) == turns
