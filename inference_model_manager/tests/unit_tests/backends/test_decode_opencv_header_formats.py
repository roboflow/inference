import struct

import cv2
import numpy as np
import pytest

from inference_model_manager.backends import decode as decode_mod
from inference_model_manager.backends.decode import (
    _decode_ic,
    header_pixels,
    opencv_image_dims,
)

RGB = bytes(range(4 * 3 * 3))
FLOATS = np.full((3, 4, 3), 0.5, dtype=np.float32).tobytes()
RADIANCE_PIXELS = bytes([128, 128, 128, 129]) * 12
PAM = b"WIDTH 4\nHEIGHT 3\nDEPTH 3\nMAXVAL 255\n"
READABLE_HEADERS = {
    "ppm": b"P6\n4 3\n255\n" + RGB,
    "ppm spaces": b"P6 4 3 255 " + RGB,
    "ppm tabs and vertical tabs": b"P6\t4\x0b3\t255\t" + RGB,
    "ppm comment ended by carriage return": b"P6\n#c\r4 3\n255\n" + RGB,
    "ppm number ended by hash": b"P6\n4#\n3\n255\n" + RGB,
    "pam": b"P7\n" + PAM + b"TUPLTYPE RGB\nENDHDR\n" + RGB,
    "pam carriage returns": b"P7\r" + PAM.replace(b"\n", b"\r") + b"ENDHDR\r" + RGB,
    "pam value on next line": b"P7\nWIDTH \n4\nHEIGHT 3\nDEPTH 3\nMAXVAL 255\nENDHDR\n"
    + RGB,
    "pam comments and blank lines": b"P7\n# c\n\n  " + PAM + b"\nENDHDR\n" + RGB,
    "pam padded values": b"P7\nWIDTH\t4  \n" + PAM[8:] + b"ENDHDR\n" + RGB,
    "pfm": b"PF\n4 3\n-1.0\n" + FLOATS,
    "pfm numbers on lines": b"PF\n4\n3\n-1.0\n" + FLOATS,
    "radiance rgbe": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 3 +X 4\n" + RADIANCE_PIXELS,
    "radiance unspaced size": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y3+X4\n"
    + RADIANCE_PIXELS,
    "radiance variables": b"#?RADIANCE\n# c\nEXPOSURE=1\nFORMAT=32-bit_rle_rgbe\n\n"
    b"-Y 3 +X 4\n" + RADIANCE_PIXELS,
    "radiance line over the fgets buffer": b"#?RADIANCE\n"
    + b"A" * 127
    + b"FORMAT=32-bit_rle_rgbe\n\n-Y 3 +X 4\n"
    + RADIANCE_PIXELS,
    "radiance size with trailing text": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n"
    b"-Y 3 +X 4 x\n" + RADIANCE_PIXELS,
    "sun raster": struct.pack(">8I", 0x59A66A95, 4, 3, 24, 36, 1, 0, 0) + RGB,
    "ppm leading zeros": b"P6\n000000000004 03\n0000255\n" + RGB,
    "pfm signed sizes": b"PF\n+4 +3\n-1.0\n" + FLOATS,
    "radiance variable after format": b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n"
    b"EXPOSURE=1\n\n-Y 3 +X 4\n" + RADIANCE_PIXELS,
}
UNREADABLE_HEADERS = {
    "ppm number over the token bound": b"P6\n" + b"0" * 32 + b"4 3\n255\n" + RGB,
    "pam number over the token bound": b"P7\nWIDTH "
    + b"0" * 32
    + b"4\n"
    + PAM[8:]
    + b"ENDHDR\n"
    + RGB,
    "pfm number over the token bound": b"PF\n"
    + b"0" * 2047
    + b"12 1\n-1.0\n"
    + bytes(144),
    "radiance number over the token bound": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n"
    b"-Y 3 +X " + b"0" * 32 + b"4\n" + RADIANCE_PIXELS,
    "ppm hash consumed as terminator": b"P6\n4#x\n3\n255\n" + RGB,
    "ppm zero width": b"P6\n0 3\n255\n" + RGB,
    "ppm digits up to the end": b"P6\n4 3\n255",
    "pam space after magic": b"P7 \n" + PAM + b"ENDHDR\n" + RGB,
    "pam signed width": b"P7\nWIDTH +4\nHEIGHT 3\nDEPTH 3\nMAXVAL 255\nENDHDR\n" + RGB,
    "pam repeated width": b"P7\nWIDTH 9\n" + PAM + b"ENDHDR\n" + RGB,
    "pam unknown field": b"P7\nFOO 1\n" + PAM + b"ENDHDR\n" + RGB,
    "pam without end": b"P7\n" + PAM,
    "pfm space after magic": b"PF 4 3\n-1.0\n" + FLOATS,
    "pfm empty height": b"PF\n4  3\n-1.0\n" + FLOATS,
    "radiance without format": b"#?RADIANCE\n\n-Y 3 +X 4\n" + RADIANCE_PIXELS,
    "radiance other orientation": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n+Y 3 +X 4\n"
    + RADIANCE_PIXELS,
    "radiance windows line ends": b"#?RADIANCE\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n"
    b"-Y 3 +X 4\r\n" + RADIANCE_PIXELS,
    "radiance size cut by the data end": b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 3 +X 4",
    "sun raster depth 16": struct.pack(">8I", 0x59A66A95, 4, 3, 16, 24, 1, 0, 0) + RGB,
    "sun raster negative width": struct.pack(
        ">8I", 0x59A66A95, 1 << 31, 3, 24, 0, 1, 0, 0
    )
    + RGB,
}


def _opencv_dims(data):
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if image is None:
        return None
    return image.shape[1], image.shape[0]


@pytest.mark.parametrize("name", list(READABLE_HEADERS))
def test_header_is_read_with_the_size_opencv_decodes(name):
    data = READABLE_HEADERS[name]

    dims = opencv_image_dims(data)

    assert dims == (4, 3) == _opencv_dims(data)
    assert header_pixels(data) == 12


@pytest.mark.parametrize("name", list(UNREADABLE_HEADERS))
def test_header_not_read_as_opencv_reads_it_is_refused(name, monkeypatch):
    data = UNREADABLE_HEADERS[name]
    calls = []
    monkeypatch.setattr(cv2, "imdecode", lambda *args: calls.append(args))

    with pytest.raises(ValueError):
        opencv_image_dims(data)
    with pytest.raises(ValueError, match="header could not be read"):
        _decode_ic(data)

    assert header_pixels(data) == 0
    assert calls == []


@pytest.mark.parametrize(
    "name",
    [
        "ppm hash consumed as terminator",
        "ppm zero width",
        "pam space after magic",
        "pam signed width",
        "pam repeated width",
        "pam unknown field",
        "pfm space after magic",
        "pfm empty height",
        "radiance without format",
        "radiance other orientation",
        "radiance windows line ends",
        "sun raster depth 16",
    ],
)
def test_opencv_refuses_the_header_too(name):
    assert _opencv_dims(UNREADABLE_HEADERS[name]) is None


@pytest.mark.parametrize(
    "header, sample_bytes",
    [
        (b"P6\n2000 1000\n255\n", 3),
        (b"P5\n2000 1000\n65535\n", 2),
        (b"P7\nWIDTH 2000\nHEIGHT 1000\nDEPTH 4\nMAXVAL 255\nENDHDR\n", 4),
        (b"Pf\n2000 1000\n-1.0\n", 4),
        (struct.pack(">8I", 0x59A66A95, 2000, 1000, 32, 0, 1, 0, 0), 4),
        (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1000 +X 2000\n", 12),
    ],
)
def test_direct_decode_checks_the_limits_before_opencv_allocates(
    header, sample_bytes, monkeypatch
):
    calls = []
    monkeypatch.setattr(cv2, "imdecode", lambda *args: calls.append(args))
    monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 1.0)

    with pytest.raises(ValueError, match="2.0 megapixels \\(header\\)"):
        _decode_ic(header)
    monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 2.0)
    if sample_bytes > 8:
        with pytest.raises(ValueError, match="decode limit"):
            _decode_ic(header)

    assert calls == []
    assert decode_mod._header_bytes(header) == 2000 * 1000 * sample_bytes


@pytest.mark.parametrize(
    "data", [b"P6#c\n4 3 255\n" + RGB, b"P8\n4 3\n255\n" + RGB, b"#?RGB\n"]
)
def test_data_without_an_opencv_signature_is_left_to_imagecodecs(data):
    assert opencv_image_dims(data) is None
    assert _opencv_dims(data) is None


@pytest.mark.parametrize(
    "header",
    [
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1048577\n",
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1048577 +X 1\n",
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1025 +X 1048576\n",
        b"P6\n1048577 1\n255\n",
        b"P6\n1 1048577\n255\n",
    ],
)
def test_size_opencv_refuses_after_writing_a_temporary_file_is_refused_first(
    header, monkeypatch
):
    calls = []
    monkeypatch.setattr(cv2, "imdecode", lambda *args: calls.append(args))
    monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.0)

    with pytest.raises(ValueError, match="header could not be read"):
        _decode_ic(header + bytes(16))

    assert calls == []


@pytest.mark.parametrize("name", ["ppm", "pam", "pfm", "radiance rgbe", "sun raster"])
def test_decoded_size_other_than_the_header_size_is_refused(name, monkeypatch):
    imdecode = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode", lambda *args: imdecode(*args)[:, 1:])

    with pytest.raises(ValueError, match="header could not be read"):
        _decode_ic(READABLE_HEADERS[name])
