"""GPU-native ``VideoFrameProducer`` for discrete NVIDIA GPUs, backed by ``PyNvVideoCodec`` (NVDEC).

Decodes a video file through the NVIDIA Video Codec SDK and yields each frame as a
``torch.Tensor`` on CUDA. DLPack wraps the decoded surface, then ``clone()`` gives the
consumer independent storage. ``SimpleDecoder`` accepts file sources. Its runtime library
closure includes ``libnvidia-encode`` and requires the NVIDIA ``video`` driver capability.

NVDEC ignores a file's display-matrix rotation (portrait phone video). The producer reads
it once and turns each frame upright, as the cv2 file decoder does.
"""

import logging
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

from streamvision.camera.display_rotation import (
    read_display_rotation,
    upright_quarter_turns,
)
from streamvision.camera.entities import (
    FrameImage,
    SourceProperties,
    VideoFrameProducer,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_DEFAULT_OUTPUT_COLOR_TYPE = "RGBP"
NVDEC_INSTALL_HINT = 'Install it with: pip install "streamvision[nvdec]"'


class PyNvVideoCodecFrameProducer(VideoFrameProducer):
    """``VideoFrameProducer`` backed by dGPU NVDEC via ``PyNvVideoCodec.SimpleDecoder``."""

    def __init__(
        self,
        video: str,
        *,
        gpu_id: int = 0,
        output_color_type: str = _DEFAULT_OUTPUT_COLOR_TYPE,
    ):
        try:
            import PyNvVideoCodec as nvc
            import torch  # noqa: F401 - needed at retrieve() time; imported here to fail fast
        except Exception as error:  # noqa: BLE001
            message = (
                "PyNvVideoCodecFrameProducer requires `PyNvVideoCodec` + `torch` with a "
                "working CUDA/NVDEC stack (note: PyNvVideoCodec hard-links libnvidia-encode "
                "even for decode). Probe via "
                "streamvision.camera.discoverability.check_pynvvideocodec()."
            )
            if (
                isinstance(error, ModuleNotFoundError)
                and error.name == "PyNvVideoCodec"
            ):
                message = f"{message} {NVDEC_INSTALL_HINT}"
            raise ImportError(message) from error

        self._source_ref = video
        self._gpu_id = gpu_id
        self._decoder = nvc.SimpleDecoder(
            video,
            gpu_id=gpu_id,
            use_device_memory=True,
            output_color_type=getattr(nvc.OutputColorType, output_color_type),
        )
        self._iterator = iter(self._decoder)
        self._last_frame = None
        self._opened = True

        quarter_turns = upright_quarter_turns(read_display_rotation(video))
        if quarter_turns and output_color_type != _DEFAULT_OUTPUT_COLOR_TYPE:
            # Turning is only defined for planar CHW frames; NV12 and interleaved
            # RGB would be scrambled, so they keep the stored orientation.
            logger.warning(
                "Video rotation not applied: output color type %s is not planar RGB",
                output_color_type,
            )
            quarter_turns = 0
        self._quarter_turns = quarter_turns

    def isOpened(self) -> bool:
        return self._opened

    def grab(self) -> bool:
        try:
            self._last_frame = next(self._iterator)
            return True
        except StopIteration:
            self._last_frame = None
            self._opened = False
            return False

    def retrieve(self) -> Tuple[bool, Optional[FrameImage]]:
        import torch

        frame = self._last_frame
        self._last_frame = None
        if frame is None:
            return False, None
        tensor = torch.from_dlpack(frame)
        if not self._quarter_turns:
            frame_copy = tensor.clone()
            return True, frame_copy

        # Planar CHW: turn the height and width axes. rot90 copies, so the consumer
        # gets storage independent of the decoder's surface; contiguous() makes a
        # quarter turn's strided result dense.
        upright_frame = torch.rot90(
            tensor, self._quarter_turns, dims=(-2, -1)
        ).contiguous()
        return True, upright_frame

    def initialize_source_properties(
        self, properties: Dict[str, Union[float, str]]
    ) -> None:
        return None

    def discover_source_properties(self) -> SourceProperties:
        width, height, fps, total_frames = self._read_stream_metadata()
        if self._quarter_turns % 2:
            width, height = height, width
        return SourceProperties(
            width=width,
            height=height,
            total_frames=total_frames,
            is_file=True,
            fps=fps,
            is_reconnectable=False,
            timestamp_created=None,
        )

    def _read_stream_metadata(self) -> Tuple[int, int, float, int]:
        try:
            meta = self._decoder.get_stream_metadata()
            width = int(getattr(meta, "width", 0) or 0)
            height = int(getattr(meta, "height", 0) or 0)
            fps = float(getattr(meta, "average_fps", 0.0) or 0.0)
            total_frames = int(getattr(meta, "num_frames", 0) or 0)
        except Exception:  # noqa: BLE001 - metadata API differs across versions
            width = height = total_frames = 0
            fps = 0.0
        if not total_frames:
            try:
                total_frames = len(self._decoder)
            except Exception:  # noqa: BLE001
                total_frames = 0
        return width, height, fps, total_frames

    def release(self) -> None:
        self._last_frame = None
        self._iterator = None
        self._decoder = None
        self._opened = False
