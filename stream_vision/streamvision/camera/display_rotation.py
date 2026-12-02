"""Read the display rotation that phones store in a video file.

Phones record portrait video sideways and add a display-matrix rotation that
players apply. Decoders that hand out raw frames (NVDEC, PyAV) ignore it, so
their callers turn each frame upright themselves. Uses only the standard
library and ``ffprobe``, so the NVDEC producer can use it without the WebRTC extra.
"""

import json
import logging
import subprocess

logger = logging.getLogger(__name__)


def read_display_rotation(path: str, timeout: float = 5.0) -> int:
    """Return the first video stream's display rotation in degrees, as ffprobe reports it.

    ``-90`` is an iPhone portrait video. Returns 0 when the file has no rotation or
    ``ffprobe`` cannot read it, which leaves the frames as they are stored.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        logger.warning("ffprobe not available; video rotation not read")
        return 0
    except subprocess.TimeoutExpired:
        logger.warning("ffprobe timed out; video rotation not read")
        return 0
    if result.returncode != 0:
        logger.warning("ffprobe failed: %s", result.stderr.strip())
        return 0
    try:
        streams = json.loads(result.stdout).get("streams") or []
        if not streams:
            return 0
        stream = streams[0]
        # ffprobe 5+ reports only the display matrix; older versions also
        # copy it into a "rotate" tag.
        for side_data in stream.get("side_data_list") or []:
            if "rotation" in side_data:
                rotation = round(float(side_data["rotation"]))
                break
        else:
            rotation = round(float((stream.get("tags") or {}).get("rotate", 0)))
    except (ValueError, TypeError, AttributeError) as error:
        logger.warning("Could not parse the video rotation: %s", error)
        return 0
    if rotation:
        logger.info("Video rotation detected: %d°", rotation)
    return rotation


def upright_quarter_turns(rotation: int) -> int:
    """Counterclockwise quarter turns (``rot90`` ``k``) that make stored frames upright.

    Returns 0 for no rotation and for angles that are not quarter turns.
    """
    rotation = round(rotation) % 360
    return rotation // 90 if rotation % 90 == 0 else 0
