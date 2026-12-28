"""Unit tests for decode.py — make_decoder and make_batch_decoder."""

from __future__ import annotations

import io
import os
import struct
import tempfile
import time
from contextlib import contextmanager

import numpy as np
import pytest

from inference_model_manager.backends.decode import (
    _decode_ic,
    _select_codec,
    apply_exif_orientation,
    decoded_dims,
    exif_orientation,
    make_decoder,
)


@contextmanager
def _capture_fd_stderr():
    """Capture OS-level fd 2 so C-library prints (OpenEXR) are seen, not just
    Python sys.stderr. Yields a dict whose 'text' key holds captured output
    after the context exits."""
    holder: dict[str, str] = {}
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile(mode="w+b")
    os.dup2(tmp.fileno(), 2)
    try:
        yield holder
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        tmp.flush()
        tmp.seek(0)
        holder["text"] = tmp.read().decode("utf-8", "replace")
        tmp.close()


# ---------------------------------------------------------------------------
# Fixtures — minimal valid JPEG and PNG bytes
# ---------------------------------------------------------------------------


def _make_rgb_array(h: int = 8, w: int = 8) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def jpeg_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    return bytes(imagecodecs.jpeg_encode(_make_rgb_array()))


@pytest.fixture(scope="module")
def png_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    return bytes(imagecodecs.png_encode(_make_rgb_array()))


@pytest.fixture(scope="module")
def webp_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    return bytes(imagecodecs.webp_encode(_make_rgb_array()))


@pytest.fixture(scope="module")
def qoi_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    return bytes(imagecodecs.qoi_encode(_make_rgb_array()))


@pytest.fixture(scope="module")
def gray_jpeg_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 255, (8, 8), dtype=np.uint8)
    return bytes(imagecodecs.jpeg_encode(gray))


@pytest.fixture(scope="module")
def rgba_png_bytes() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    rng = np.random.default_rng(42)
    rgba = rng.integers(0, 255, (8, 8, 4), dtype=np.uint8)
    return bytes(imagecodecs.png_encode(rgba))


# ---------------------------------------------------------------------------
# _select_codec / _decode_ic — explicit codec dispatch (no imread all-codec
# probe, which makes the bundled OpenEXR codec spam stderr on every image)
# ---------------------------------------------------------------------------


class TestSelectCodec:
    @pytest.mark.parametrize(
        "head,codec",
        [
            (b"\xff\xd8\xff\xe0", "jpeg"),
            (b"\xff\xd8\xff\xe1", "jpeg"),
            (b"\x89PNG\r\n\x1a\n", "png"),
            (b"RIFF\x00\x00\x00\x00WEBP", "webp"),
            (b"GIF89a", "gif"),
            (b"II*\x00", "tiff"),
            (b"MM\x00*", "tiff"),
            (b"BM\x00\x00", "bmp"),
            (b"\x00\x00\x00\x0cjP  ", "jpeg2k"),
            (b"\xff\x4f\xff\x51", "jpeg2k"),
            (b"\x00\x00\x00\x1cftypavif", "avif"),
            (b"\x00\x00\x00\x1cftypavis", "avif"),
        ],
    )
    def test_known_magic(self, head, codec):
        assert _select_codec(head) == codec

    def test_unknown_returns_none(self):
        assert _select_codec(bytes(range(12))) is None

    def test_heic_is_not_dispatched(self):
        assert _select_codec(b"\x00\x00\x00\x1cftypheic") is None


class TestDecodeIcNoExrProbe:
    """Regression: decoding must not invoke the OpenEXR codec on non-EXR images.

    imagecodecs.imread() probes every codec, so the bundled OpenEXR codec writes
    'EXR_ERR_FILE_BAD_HEADER' to C stderr on every JPEG/WebP. _decode_ic dispatches
    by magic and must stay silent.
    """

    @pytest.mark.parametrize("fixture", ["jpeg_bytes", "png_bytes", "webp_bytes"])
    def test_no_exr_stderr(self, fixture, request):
        data = request.getfixturevalue(fixture)
        with _capture_fd_stderr() as cap:
            out = _decode_ic(data)
        err = cap["text"]
        assert "EXR" not in err, f"EXR probe leaked to stderr: {err!r}"
        assert isinstance(out, np.ndarray)
        assert out.shape[2] == 3  # HWC RGB


class TestDecodeIcChannelNormalization:
    """_decode_ic promises RGB HWC — grayscale/alpha inputs must be normalized."""

    def test_gray_jpeg_returns_hwc_3(self, gray_jpeg_bytes):
        out = _decode_ic(gray_jpeg_bytes)
        assert out.ndim == 3
        assert out.shape[2] == 3
        assert out.dtype == np.uint8

    def test_rgba_png_returns_hwc_3(self, rgba_png_bytes):
        out = _decode_ic(rgba_png_bytes)
        assert out.ndim == 3
        assert out.shape[2] == 3
        assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# make_decoder — single-image
# ---------------------------------------------------------------------------


class TestMakeDecoder:
    def test_imagecodecs_returns_rgb_hwc_numpy(self, jpeg_bytes):
        decode = make_decoder("imagecodecs")
        result = decode(jpeg_bytes)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 3
        assert result.shape[2] == 3  # HWC

    def test_imagecodecs_uint8(self, jpeg_bytes):
        decode = make_decoder("imagecodecs")
        assert decode(jpeg_bytes).dtype == np.uint8

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown decoder"):
            make_decoder("cv2")


# ---------------------------------------------------------------------------
# EXIF orientation — the decoder must return upright pixels, like cv2.imdecode
# ---------------------------------------------------------------------------


def _upright_blocks(h: int = 32, w: int = 48) -> np.ndarray:
    """Four flat quadrants: survive JPEG and reveal any rotation or flip."""
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[: h // 2, : w // 2] = (255, 0, 0)
    image[: h // 2, w // 2 :] = (0, 255, 0)
    image[h // 2 :, : w // 2] = (0, 0, 255)
    image[h // 2 :, w // 2 :] = (255, 255, 0)
    return image


def _jpeg_with_orientation(pixels: np.ndarray, orientation: int) -> bytes:
    import io

    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=95, exif=exif)
    return buffer.getvalue()


def _assert_close(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert diff.mean() < 8, f"mean abs diff {diff.mean():.1f}"


class TestExifOrientation:
    @pytest.mark.parametrize(
        "orientation,stored",
        [
            # Pixels stored so that applying the tag restores the upright image.
            (3, lambda u: u[::-1, ::-1]),
            (6, lambda u: np.rot90(u, k=1)),
            (8, lambda u: np.rot90(u, k=-1)),
        ],
    )
    def test_decoder_returns_upright_bgr(self, orientation, stored):
        pytest.importorskip("imagecodecs")
        upright = _upright_blocks()
        pixels = np.ascontiguousarray(stored(upright))
        data = _jpeg_with_orientation(pixels, orientation)
        result = make_decoder("imagecodecs")(data)
        _assert_close(result, upright[..., ::-1])
        assert result.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("orientation", range(1, 9))
    def test_matches_pil_exif_transpose(self, orientation):
        pytest.importorskip("imagecodecs")
        import io

        from PIL import Image, ImageOps

        data = _jpeg_with_orientation(_upright_blocks(), orientation)
        with Image.open(io.BytesIO(data)) as image:
            expected = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        _assert_close(_decode_ic(data), expected)

    def test_reads_tag_from_pil_jpeg(self):
        for orientation in range(1, 9):
            data = _jpeg_with_orientation(_upright_blocks(), orientation)
            assert exif_orientation(data) == orientation

    def test_reads_big_endian_tiff_block(self):
        tiff = (
            b"MM\x00\x2a\x00\x00\x00\x08"  # header, IFD0 at offset 8
            + b"\x00\x01"  # one entry
            + b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00"
            + b"\x00\x00\x00\x00"
        )
        payload = b"Exif\x00\x00" + tiff
        app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
        assert exif_orientation(b"\xff\xd8" + app1 + b"\xff\xda\x00\x02") == 6

    def test_missing_or_malformed_exif_is_upright(self, jpeg_bytes, png_bytes):
        assert exif_orientation(jpeg_bytes) == 1
        assert exif_orientation(png_bytes) == 1
        assert exif_orientation(b"") == 1
        tagged = _jpeg_with_orientation(_upright_blocks(), 6)
        exif_at = tagged.index(b"Exif")
        # Truncated inside the TIFF block.
        assert exif_orientation(tagged[: exif_at + 12]) == 1
        # Out-of-range tag value.
        payload = b"Exif\x00\x00" + (
            b"II\x2a\x00\x08\x00\x00\x00\x01\x00"
            + b"\x12\x01\x03\x00\x01\x00\x00\x00\x09\x00\x00\x00"
        )
        app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
        assert exif_orientation(b"\xff\xd8" + app1 + b"\xff\xda\x00\x02") == 1


# ---------------------------------------------------------------------------
# EXIF orientation per format — exactly what cv2.imdecode(IMREAD_COLOR) does:
# JPEG, PNG and TIFF are oriented, WebP too from OpenCV 4.13.0 on.
# ---------------------------------------------------------------------------

_ORIENTED_FORMATS = {"JPEG": True, "PNG": True, "TIFF": True, "WEBP": True}


def _encode_with_orientation(fmt: str, orientation: int) -> bytes:
    import io

    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = orientation
    options = {"JPEG": {"quality": 95}, "WEBP": {"lossless": True}}.get(fmt, {})
    buffer = io.BytesIO()
    Image.fromarray(_upright_blocks()).save(buffer, fmt, exif=exif.tobytes(), **options)
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as image:
        assert image.getexif().get(0x0112) == orientation, "tag not written"
    return data


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    import zlib

    crc = zlib.crc32(chunk_type + payload)
    return (
        len(payload).to_bytes(4, "big") + chunk_type + payload + crc.to_bytes(4, "big")
    )


def _png_with_exif_chunk(payload: bytes, *, after_idat: bool = False) -> bytes:
    """PNG whose eXIf chunk carries ``payload``, before or after the IDAT."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(_upright_blocks()).save(buffer, "PNG")
    png = buffer.getvalue()
    iend = png.rindex(b"IEND") - 4
    exif_chunk = _png_chunk(b"eXIf", payload)
    if after_idat:
        return png[:iend] + exif_chunk + png[iend:]
    ihdr_end = 8 + 12 + 13
    return png[:ihdr_end] + exif_chunk + png[ihdr_end:]


def _riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
    size = len(payload).to_bytes(4, "little")
    return fourcc + size + payload + bytes(len(payload) & 1)


def _webp_with_exif_chunks(
    *payloads: bytes, vp8x_flags: int | None = 0x08, before_image: bool = False
) -> bytes:
    """WebP with one EXIF chunk per payload; simple format when no flags."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(_upright_blocks()).save(buffer, "WEBP", lossless=True)
    chunks = [buffer.getvalue()[12:]]
    exif_chunks = [_riff_chunk(b"EXIF", payload) for payload in payloads]
    chunks = exif_chunks + chunks if before_image else chunks + exif_chunks
    if vp8x_flags is not None:
        h, w = _upright_blocks().shape[:2]
        canvas = (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
        chunks.insert(0, _riff_chunk(b"VP8X", bytes((vp8x_flags, 0, 0, 0)) + canvas))
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def _orientation_6_tiff_block() -> bytes:
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6
    return exif.tobytes()[len(b"Exif\x00\x00") :]


class TestExifOrientationMatchesOpenCV:
    @pytest.mark.parametrize("orientation", [3, 6, 8])
    @pytest.mark.parametrize("fmt", sorted(_ORIENTED_FORMATS))
    def test_decoded_pixels_equal_cv2_imdecode(self, fmt, orientation):
        pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        data = _encode_with_orientation(fmt, orientation)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        result = make_decoder("imagecodecs")(data)
        if fmt == "JPEG":
            _assert_close(result, expected)
        else:
            np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("orientation", [3, 6, 8])
    @pytest.mark.parametrize("fmt", sorted(_ORIENTED_FORMATS))
    def test_orientation_is_format_aware(self, fmt, orientation):
        data = _encode_with_orientation(fmt, orientation)
        expected = orientation if _ORIENTED_FORMATS[fmt] else 1
        assert exif_orientation(data) == expected
        # Batch decoders hand over memoryviews.
        assert exif_orientation(memoryview(data)) == expected

    @pytest.mark.parametrize("orientation", [3, 6, 8])
    @pytest.mark.parametrize("fmt", sorted(_ORIENTED_FORMATS))
    def test_decoded_dims_match_decoded_pixels(self, fmt, orientation):
        import io

        from PIL import Image

        pytest.importorskip("imagecodecs")
        data = _encode_with_orientation(fmt, orientation)
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        result = make_decoder("imagecodecs")(data)
        assert decoded_dims(data, width, height) == (
            result.shape[1],
            result.shape[0],
        )

    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("fmt", ["PNG", "TIFF", "WEBP"])
    def test_every_orientation_is_pixel_exact(self, fmt, orientation):
        pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        data = _encode_with_orientation(fmt, orientation)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(make_decoder("imagecodecs")(data), expected)

    @pytest.mark.parametrize(
        "case,expected",
        [("before_idat", 6), ("after_idat", 6), ("exif_prefix", 1), ("bad_crc", 1)],
    )
    def test_png_exif_chunk_placement_and_validity(self, case, expected):
        """libpng reads eXIf anywhere, but rejects a prefixed or corrupt one."""
        tiff = _orientation_6_tiff_block()
        if case == "exif_prefix":
            data = _png_with_exif_chunk(b"Exif\x00\x00" + tiff)
        else:
            data = _png_with_exif_chunk(tiff, after_idat=case == "after_idat")
        if case == "bad_crc":
            at = data.index(b"eXIf") + 4 + len(tiff)
            data = data[:at] + bytes(4) + data[at + 4 :]
        assert exif_orientation(data) == expected
        cv2 = pytest.importorskip("cv2")
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        stored_shape = decoded.shape[:2] == _upright_blocks().shape[:2]
        assert stored_shape == (expected == 1)

    @pytest.mark.parametrize(
        "case,expected",
        [
            ("before_image", 6),
            ("first_of_two", 6),
            ("flag_cleared", 1),
            ("simple_format", 1),
            ("exif_prefix", 1),
            ("beyond_riff", 1),
        ],
    )
    def test_webp_exif_chunk_placement_and_validity(self, case, expected):
        """libwebp lists EXIF only in a flagged extended file, inside the RIFF."""
        pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        tiff = _orientation_6_tiff_block()
        if case == "before_image":
            data = _webp_with_exif_chunks(tiff, before_image=True)
        elif case == "first_of_two":
            data = _webp_with_exif_chunks(tiff, _orientation_tiff_block(3, "II"))
        elif case == "flag_cleared":
            data = _webp_with_exif_chunks(tiff, vp8x_flags=0)
        elif case == "simple_format":
            data = _webp_with_exif_chunks(tiff, vp8x_flags=None)
        elif case == "exif_prefix":
            data = _webp_with_exif_chunks(b"Exif\x00\x00" + tiff)
        else:
            data = _webp_with_exif_chunks() + _riff_chunk(b"EXIF", tiff)
        assert exif_orientation(data) == expected
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(make_decoder("imagecodecs")(data), decoded)

    def test_decoded_dims_ignores_pillow_tiff_swap(self):
        """Pillow reports TIFF size already swapped; the stored size is used."""
        data = _encode_with_orientation("TIFF", 6)
        h, w = _upright_blocks().shape[:2]
        # Same result whether the caller passes the stored or the swapped size.
        assert decoded_dims(data, w, h) == (h, w)
        assert decoded_dims(data, h, w) == (h, w)


# ---------------------------------------------------------------------------
# TIFFs that libtiff converts to RGB itself (CMYK, YCbCr) arrive already
# flipped by libtiff: the decoder must add only what is still missing.
# ---------------------------------------------------------------------------


def _tiff_variant(variant: str, orientation: int) -> bytes:
    import io

    from PIL import Image

    upright = _upright_blocks()
    if variant.startswith("ycbcr"):
        tifffile = pytest.importorskip("tifffile")
        buffer = io.BytesIO()
        tifffile.imwrite(
            buffer,
            upright,
            photometric="ycbcr",
            subsampling=(1, 1),
            compression="zlib" if variant == "ycbcr_deflate" else None,
            extratags=[(0x0112, 3, 1, orientation, True)],
        )
        return buffer.getvalue()
    options = {
        "cmyk": {},
        "cmyk_lzw": {"compression": "tiff_lzw"},
        "cmyk_jpeg": {"compression": "jpeg"},
    }[variant]
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    Image.fromarray(upright).convert("CMYK").save(
        buffer, "TIFF", exif=exif.tobytes(), **options
    )
    return buffer.getvalue()


# CMYK+JPEG is decoded by libjpeg, not by libtiff's RGBA reader: nothing is
# pre-flipped there, and imagecodecs' colours differ from OpenCV's.
_LIBTIFF_RGB_VARIANTS = ["cmyk", "cmyk_lzw", "ycbcr", "ycbcr_deflate"]
_TIFF_VARIANTS = _LIBTIFF_RGB_VARIANTS + ["cmyk_jpeg"]


class TestTiffPreOrientedByLibtiff:
    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("variant", _LIBTIFF_RGB_VARIANTS)
    def test_pixel_exact_vs_cv2_imdecode(self, variant, orientation):
        pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        data = _tiff_variant(variant, orientation)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(make_decoder("imagecodecs")(data), expected)

    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("variant", _TIFF_VARIANTS)
    def test_output_is_stored_image_oriented_once(self, variant, orientation):
        pytest.importorskip("imagecodecs")
        decode = make_decoder("imagecodecs")
        stored = decode(_tiff_variant(variant, 1))
        expected = apply_exif_orientation(stored, orientation)
        result = decode(_tiff_variant(variant, orientation))
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("bigtiff", [False, True])
    @pytest.mark.parametrize("byteorder", ["<", ">"])
    def test_imagecodecs_gets_orientation_1(self, byteorder, bigtiff, monkeypatch):
        imagecodecs = pytest.importorskip("imagecodecs")
        if bigtiff:
            data = _bigtiff_with_orientation(6, byteorder)
        else:
            data = _tiff_with_orientation(6, "II" if byteorder == "<" else "MM")
        tiff_decode = imagecodecs.tiff_decode
        seen = []

        def _spy(raw):
            seen.append(raw)
            return tiff_decode(raw)

        monkeypatch.setattr(imagecodecs, "tiff_decode", _spy)

        result = make_decoder("imagecodecs")(data)

        assert [exif_orientation(raw) for raw in seen] == [1]
        assert [len(raw) for raw in seen] == [len(data)]
        assert decoded_dims(data, 0, 0) == (result.shape[1], result.shape[0])

    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("variant", _TIFF_VARIANTS)
    def test_decoded_dims_match_decoded_pixels(self, variant, orientation):
        import io

        from PIL import Image

        pytest.importorskip("imagecodecs")
        data = _tiff_variant(variant, orientation)
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        result = make_decoder("imagecodecs")(data)
        assert decoded_dims(data, width, height) == (
            result.shape[1],
            result.shape[0],
        )


# ---------------------------------------------------------------------------
# Deeper than 8 bits — cv2.imdecode(IMREAD_COLOR) reduces samples to uint8
# ---------------------------------------------------------------------------

_DEEP_LAYOUTS = {"gray": 1, "gray_alpha": 2, "rgb": 3, "rgba": 4}


def _deep_samples(channels: int, dtype: str) -> np.ndarray:
    info = np.iinfo(dtype)
    rng = np.random.default_rng(7)
    samples = rng.integers(info.min, info.max, (256, 256, channels), endpoint=True)
    samples.reshape(-1)[: info.max - info.min + 1] = np.arange(info.min, info.max + 1)
    samples = samples.astype(dtype)
    if channels == 1:
        return samples[..., 0]
    return samples


def _deep_image(fmt: str, layout: str, dtype: str = "uint16") -> bytes:
    import io

    imagecodecs = pytest.importorskip("imagecodecs")
    channels = _DEEP_LAYOUTS[layout]
    samples = _deep_samples(channels, dtype)
    if fmt == "PNG":
        return bytes(imagecodecs.png_encode(samples))
    tifffile = pytest.importorskip("tifffile")
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        samples,
        photometric="rgb" if channels >= 3 else "minisblack",
        extrasamples=[1] if channels in (2, 4) else None,
    )
    return buffer.getvalue()


_DEEP_DECODERS = {
    "make_decoder": lambda data: make_decoder("imagecodecs")(data),
    "_decode_ic": lambda data: np.ascontiguousarray(_decode_ic(data)[..., ::-1]),
}


class TestDeepSamplesMatchOpenCV:
    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("layout", sorted(_DEEP_LAYOUTS))
    @pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
    def test_16_bit_pixels_equal_cv2_imdecode(self, fmt, layout, decoder):
        cv2 = pytest.importorskip("cv2")
        data = _deep_image(fmt, layout)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("layout", ["gray", "rgb"])
    @pytest.mark.parametrize("dtype", ["int8", "int16"])
    def test_signed_tiff_pixels_equal_cv2_imdecode(self, dtype, layout, decoder):
        cv2 = pytest.importorskip("cv2")
        data = _deep_image("TIFF", layout, dtype)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("layout", ["gray", "rgb", "rgba"])
    @pytest.mark.parametrize("bits", [9, 10, 12, 16])
    def test_jpeg2000_precision_equals_cv2_imdecode(self, bits, layout, decoder):
        imagecodecs = pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        samples = _deep_samples(_DEEP_LAYOUTS[layout], "uint16") >> (16 - bits)
        data = bytes(
            imagecodecs.jpeg2k_encode(
                samples, level=0, bitspersample=bits, codecformat="jp2"
            )
        )
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("layout", ["gray", "rgb", "rgba"])
    @pytest.mark.parametrize("bits", [10, 12])
    def test_lossless_avif_depth_equals_cv2_imdecode(self, bits, layout, decoder):
        expected, data = _deep_avif(bits, layout, quality=100)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("bits", [10, 12])
    def test_lossy_avif_colour_is_close_to_cv2_imdecode(self, bits, decoder):
        expected, data = _deep_avif(bits, "rgb", quality=80)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        difference = np.abs(result.astype(np.int16) - expected.astype(np.int16))
        # Allow build-dependent differences in the libraries' YUV-to-RGB conversion.
        assert difference.max() <= 8

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("layout", ["gray", "rgb"])
    @pytest.mark.parametrize("byteorder", ["<", ">"])
    def test_bigtiff_equals_cv2_imdecode(self, byteorder, layout, decoder):
        import io

        pytest.importorskip("imagecodecs")
        tifffile = pytest.importorskip("tifffile")
        cv2 = pytest.importorskip("cv2")
        buffer = io.BytesIO()
        tifffile.imwrite(
            buffer,
            _deep_samples(_DEEP_LAYOUTS[layout], "uint16"),
            bigtiff=True,
            byteorder=byteorder,
            photometric="rgb" if layout == "rgb" else "minisblack",
        )
        data = buffer.getvalue()
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)


def _deep_avif(bits: int, layout: str, *, quality: int) -> tuple[np.ndarray, bytes]:
    pytest.importorskip("imagecodecs")
    cv2 = pytest.importorskip("cv2")
    samples = _deep_samples(_DEEP_LAYOUTS[layout], "uint16") >> (16 - bits)
    params = [cv2.IMWRITE_AVIF_DEPTH, bits, cv2.IMWRITE_AVIF_QUALITY, quality]
    try:
        ok, encoded = cv2.imencode(".avif", samples, params)
    except cv2.error:
        ok = False
    if not ok:
        pytest.skip("cv2 has no AVIF encoder")
    expected = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return expected, encoded.tobytes()


def _jp2_with_decoy_siz() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    samples = _deep_samples(3, "uint16") >> 6
    data = bytes(
        imagecodecs.jpeg2k_encode(samples, level=0, bitspersample=10, codecformat="jp2")
    )
    ftyp_end = 12 + int.from_bytes(data[12:16], "big")
    decoy = b"\xff\x4f\xff\x51" + b"\x00" * 36 + b"\x00\x01\x01\x01\x01"
    free = (8 + len(decoy)).to_bytes(4, "big") + b"free" + decoy

    return data[:ftyp_end] + free + data[ftyp_end:]


def _avif_with_av1c_brand() -> tuple[np.ndarray, bytes]:
    cv2 = pytest.importorskip("cv2")
    expected, data = _deep_avif(10, "rgb", quality=100)
    ftyp_end = int.from_bytes(data[:4], "big")
    patched = data[: ftyp_end - 4] + b"av1C" + data[ftyp_end:]
    assert patched.find(b"av1C") < ftyp_end
    expected = cv2.imdecode(np.frombuffer(patched, np.uint8), cv2.IMREAD_COLOR)

    return expected, patched


class TestDepthHeadersAreParsedNotSearched:
    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    def test_jp2_decoy_siz_in_free_box_is_ignored(self, decoder):
        cv2 = pytest.importorskip("cv2")
        data = _jp2_with_decoy_siz()
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    def test_avif_av1c_compatible_brand_is_ignored(self, decoder):
        expected, data = _avif_with_av1c_brand()

        result = _DEEP_DECODERS[decoder](data)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"\x00\x00\x00\x0cjP  \r\n\x87\n",
            b"\x00\x00\x00\x0cjP  \r\n\x87\n\x00\x00\x00\x01jp2c",
            b"\x00\x00\x00\x0cjP  \r\n\x87\n\xff\xff\xff\xffjp2c",
            b"\xff\x4f\xff\x51\x00",
        ],
    )
    def test_malformed_jpeg2000_falls_back(self, data):
        from inference_model_manager.backends.decode import _jpeg2k_precision

        assert _jpeg2k_precision(data) == 16

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00av1Cmif1",
            b"\x00\x00\x00\x00meta",
            b"\x00\x00\x00\x10meta\x00\x00\x00\x00\x00\x00\x00\x01",
            b"\xff\xff\xff\xffmeta" + b"\x00" * 16,
        ],
    )
    def test_malformed_avif_falls_back(self, data):
        from inference_model_manager.backends.decode import _avif_depth

        assert _avif_depth(data) == 16


def _bigtiff_with_orientation(orientation: int, byteorder: str) -> bytes:
    import io

    tifffile = pytest.importorskip("tifffile")
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        _deep_samples(3, "uint16")[:2, :3],
        bigtiff=True,
        byteorder=byteorder,
        photometric="rgb",
        extratags=[(0x0112, 3, 1, orientation, True)],
    )

    return buffer.getvalue()


class TestBigTiffOrientation:
    @pytest.mark.parametrize("decoder", sorted(_DEEP_DECODERS))
    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("byteorder", ["<", ">"])
    def test_pixels_equal_cv2_imdecode(self, byteorder, orientation, decoder):
        pytest.importorskip("imagecodecs")
        cv2 = pytest.importorskip("cv2")
        data = _bigtiff_with_orientation(orientation, byteorder)
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        result = _DEEP_DECODERS[decoder](data)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("orientation", [1, 6])
    def test_helpers_read_bigtiff(self, orientation):
        from inference_model_manager.backends.decode import reset_exif_orientation

        data = _bigtiff_with_orientation(orientation, "<")

        assert exif_orientation(data) == orientation
        assert decoded_dims(data, 3, 2) == ((2, 3) if orientation == 6 else (3, 2))
        assert reset_exif_orientation(data) == data


_TIFF_TYPES = {3: ("H", 2), 4: ("I", 4), 16: ("Q", 8)}


def _tiff_header(tags: dict[int, tuple[int, list[int]]], *, big: bool = False) -> bytes:
    import struct

    count_format, entry_size, inline = ("Q", 20, 8) if big else ("H", 12, 4)
    head = (
        b"II+\x00\x08\x00\x00\x00" + struct.pack("<Q", 16)
        if big
        else (b"II*\x00" + struct.pack("<I", 8))
    )
    ifd_start = len(head)
    data_start = (
        ifd_start + struct.calcsize(count_format) + entry_size * len(tags) + inline
    )
    entries = b""
    extra = b""
    for tag in sorted(tags):
        value_type, values = tags[tag]
        code, size = _TIFF_TYPES[value_type]
        packed = struct.pack(f"<{len(values)}{code}", *values)
        if len(packed) > inline:
            field = struct.pack("<Q" if big else "<I", data_start + len(extra))
            extra += packed
        else:
            field = packed.ljust(inline, b"\x00")
        count = struct.pack("<Q" if big else "<I", len(values))
        entries += struct.pack("<HH", tag, value_type) + count + field
    ifd = struct.pack(f"<{count_format}", len(tags)) + entries + b"\x00" * inline

    return head + ifd + extra


def _scanline_tags(**overrides: tuple[int, list[int]] | None) -> dict:
    tags = {
        256: (4, [16384]),
        257: (4, [16384]),
        258: (3, [16, 16, 16]),
        262: (3, [2]),
        277: (3, [3]),
        278: (4, [16384]),
        284: (3, [1]),
    }
    names = {
        "width": 256,
        "height": 257,
        "bits": 258,
        "photometric": 262,
        "samples": 277,
        "rows": 278,
        "planar": 284,
        "tile_width": 322,
        "tile_length": 323,
        "extra": 338,
    }
    for name, value in overrides.items():
        if value is None:
            tags.pop(names[name], None)
        else:
            tags[names[name]] = value

    return tags


class TestOpenCVTiffScanlineDispatch:
    @pytest.mark.parametrize(
        "overrides, expected",
        [
            ({}, True),
            ({"rows": None}, True),
            ({"rows": (4, [0xFFFFFFFF])}, True),
            ({"rows": (4, [0])}, True),
            ({"rows": (4, [8192])}, False),
            ({"tile_width": (4, [256]), "tile_length": (4, [256])}, False),
            ({"planar": (3, [2])}, False),
            ({"photometric": (3, [1])}, True),
            ({"photometric": (3, [0])}, True),
            ({"photometric": (3, [6])}, False),
            ({"bits": (3, [12, 12, 12])}, False),
            ({"bits": (3, [8, 8, 8])}, True),
            ({"samples": (3, [2])}, False),
            ({"samples": (3, [4]), "bits": (3, [16] * 4)}, False),
            ({"samples": (3, [4]), "bits": (3, [16] * 4), "extra": (3, [1])}, True),
            ({"samples": (3, [4]), "bits": (3, [16] * 4), "extra": (3, [2])}, False),
            ({"height": (4, [15565]), "rows": (4, [15565])}, True),
            ({"height": (4, [15564]), "rows": (4, [15564])}, False),
        ],
    )
    def test_predicate_mirrors_opencv(self, overrides, expected):
        from inference_model_manager.backends.decode import (
            _opencv_reads_tiff_scanlines,
        )

        header = _tiff_header(_scanline_tags(**overrides))

        assert _opencv_reads_tiff_scanlines(header) is expected

    def test_predicate_reads_bigtiff(self):
        from inference_model_manager.backends.decode import (
            _opencv_reads_tiff_scanlines,
        )

        tags = _scanline_tags(width=(16, [16384]), rows=(16, [16384]))

        assert _opencv_reads_tiff_scanlines(_tiff_header(tags, big=True)) is True

    @pytest.mark.parametrize("big", [False, True])
    @pytest.mark.parametrize("rows, expected", [(16384, 0), (8192, 1)])
    def test_rgb_sample_rounds_only_off_the_scanline_path(self, rows, expected, big):
        from inference_model_manager.backends.decode import _to_uint8

        header = _tiff_header(_scanline_tags(rows=(4, [rows])), big=big)
        samples = np.full((1, 1, 3), 129, dtype=np.uint16)

        result = _to_uint8(samples, "tiff", header)

        np.testing.assert_array_equal(result, np.full((1, 1, 3), expected, np.uint8))


class TestDeepReductionMemory:
    def test_reduction_allocates_little_beyond_its_output(self):
        import tracemalloc

        from inference_model_manager.backends.decode import _to_uint8

        samples = np.full((1024, 1024, 3), 40000, dtype=np.uint16)
        header = _tiff_header(_scanline_tags(rows=(4, [8192])))
        tracemalloc.start()
        try:
            result = _to_uint8(samples, "tiff", header)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result.dtype == np.uint8
        assert peak < result.nbytes * 1.5

    def test_oversized_deep_image_rejected_before_reduction(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        def _explode(*args, **kwargs):
            raise AssertionError("reduced before the size gate")

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(
            decode_mod.imagecodecs,
            "webp_decode",
            lambda data, index=None: np.zeros((64, 64, 3), dtype=np.uint16),
        )
        monkeypatch.setattr(decode_mod, "_to_uint8", _explode)

        with pytest.raises(ValueError, match="megapixel"):
            decode_mod._decode_ic(b"RIFF\x00\x00\x00\x00WEBPVP8 ")


# ---------------------------------------------------------------------------
# Decompression-bomb gate
# ---------------------------------------------------------------------------


class TestDecodedPixelGate:
    def test_header_pixels_reads_jpeg_dimensions(self, jpeg_bytes):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(jpeg_bytes) == 8 * 8

    def test_header_pixels_reads_png_dimensions(self, png_bytes):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(png_bytes) == 8 * 8

    def test_header_pixels_unknown_format_is_zero(self, qoi_bytes):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(qoi_bytes) == 0
        assert header_pixels(b"") == 0
        assert header_pixels(b"not an image at all") == 0

    def test_header_pixels_sees_a_forged_giant_png_header(self):
        from inference_model_manager.backends.decode import header_pixels

        header = (
            b"\x89PNG\r\n\x1a\n"
            + (13).to_bytes(4, "big")
            + b"IHDR"
            + (60000).to_bytes(4, "big")
            + (60000).to_bytes(4, "big")
        )
        assert header_pixels(header) == 60000 * 60000

    def test_gate_is_nonzero_by_default(self):
        from inference_model_manager.backends.decode import max_decoded_pixels

        assert max_decoded_pixels() > 0

    def test_oversized_png_rejected_from_header_without_decoding(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)

        def _explode(_data):
            raise AssertionError("decode must not run for an oversized header")

        monkeypatch.setattr(decode_mod, "_decode_ic", _explode)
        decode = decode_mod.make_decoder("imagecodecs")
        header = (
            b"\x89PNG\r\n\x1a\n"
            + (13).to_bytes(4, "big")
            + b"IHDR"
            + (60000).to_bytes(4, "big")
            + (60000).to_bytes(4, "big")
        )
        with pytest.raises(ValueError, match="megapixel decode limit"):
            decode(header)

    def test_oversized_jpeg_rejected_from_header(self, monkeypatch, jpeg_bytes):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)
        decode = decode_mod.make_decoder("imagecodecs")
        with pytest.raises(ValueError, match="header"):
            decode(jpeg_bytes)

    def test_backstop_rejects_after_decode_when_header_is_unreadable(
        self, monkeypatch, qoi_bytes
    ):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)
        decode = decode_mod.make_decoder("imagecodecs")
        with pytest.raises(ValueError, match="decoded"):
            decode(qoi_bytes)

    def test_normal_image_passes_the_gate(self, jpeg_bytes, png_bytes, webp_bytes):
        from inference_model_manager.backends.decode import make_decoder

        decode = make_decoder("imagecodecs")
        for data in (jpeg_bytes, png_bytes, webp_bytes):
            assert decode(data).shape[:2] == (8, 8)

    def test_gate_can_be_disabled(self, monkeypatch, webp_bytes):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.0)
        decode = decode_mod.make_decoder("imagecodecs")
        assert decode(webp_bytes).shape[:2] == (8, 8)

    def test_decoded_pixels_reads_hwc_and_chw_alike(self):
        from inference_model_manager.backends.decode import decoded_pixels

        assert decoded_pixels(np.zeros((16, 32, 3), dtype=np.uint8)) == 16 * 32
        assert decoded_pixels(np.zeros((3, 16, 32), dtype=np.uint8)) == 16 * 32
        assert decoded_pixels(np.zeros((16, 32), dtype=np.uint8)) == 16 * 32
        assert decoded_pixels(b"not an array") == 0

    def test_decoded_pixels_counts_every_frame(self):
        from inference_model_manager.backends.decode import decoded_pixels

        assert decoded_pixels(np.zeros((4, 16, 32, 3), dtype=np.uint8)) == 4 * 16 * 32


def _animation(fmt: str) -> bytes:
    import io

    from PIL import Image

    frames = [Image.new("RGB", (40, 30), (60 * i, 0, 0)) for i in range(4)]
    buffer = io.BytesIO()
    frames[0].save(
        buffer, format=fmt, save_all=True, append_images=frames[1:], duration=100
    )

    return buffer.getvalue()


def _gif(frames: int, height: int = 30, width: int = 40) -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")

    return bytes(imagecodecs.gif_encode(np.zeros((frames, height, width), np.uint8)))


def _explode(*args, **kwargs):
    raise AssertionError("must not run past the gate")


def _no_image(*args, **kwargs):
    return None


class TestMultiFrameGate:
    @pytest.mark.parametrize("fmt", ["GIF", "WEBP", "AVIF"])
    def test_animation_decodes_to_its_first_frame(self, fmt):
        image = make_decoder("imagecodecs")(_animation(fmt))

        assert image.shape == (30, 40, 3)
        assert image.max() < 30

    def test_avif_skips_the_frame_index_on_imagecodecs_that_corrupt_it(
        self, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.cv2, "imdecode", _explode)

        image = decode_mod.make_decoder("imagecodecs")(_animation("AVIF"))

        assert image.shape == (30, 40, 3)
        assert image.max() < 30

    def test_avif_fallback_matches_imagecodecs_and_ignores_orientation(
        self, monkeypatch
    ):
        from PIL import Image

        import inference_model_manager.backends.decode as decode_mod

        if not decode_mod._AVIF_FRAME_INDEX_SAFE:
            pytest.skip("this imagecodecs cannot decode AVIF for the reference")
        pixels = np.zeros((30, 40, 3), np.uint8)
        pixels[..., 0] = np.arange(40, dtype=np.uint8) * 6
        pixels[..., 1] = np.arange(30, dtype=np.uint8)[:, None] * 8
        exif = Image.Exif()
        exif[0x0112] = 6
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="AVIF", exif=exif, quality=100)
        data = buffer.getvalue()
        expected = decode_mod.make_decoder("imagecodecs")(data)
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.cv2, "imdecode", _explode)

        image = decode_mod.make_decoder("imagecodecs")(data)

        assert image.shape == (30, 40, 3)
        np.testing.assert_array_equal(image, expected)

    def test_corrupt_avif_on_the_fallback_is_an_input_error(self, monkeypatch):
        from PIL import Image

        import inference_model_manager.backends.decode as decode_mod

        buffer = io.BytesIO()
        Image.new("RGB", (40, 30), (200, 0, 0)).save(buffer, format="AVIF")
        truncated = buffer.getvalue()[:-8]
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)

        with pytest.raises(ValueError, match="could not be decoded"):
            decode_mod.make_decoder("imagecodecs")(truncated)

    @pytest.mark.parametrize("quality", [80, 100])
    @pytest.mark.parametrize("bits", [10, 12])
    def test_deep_gray_avif_fallback_equals_cv2_imdecode(
        self, bits, quality, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        expected, data = _deep_avif(bits, "gray", quality=quality)
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)

        image = decode_mod.make_decoder("imagecodecs")(data)

        np.testing.assert_array_equal(image, expected)

    def test_deep_gray_avif_fallback_uses_pillow_where_opencv_reads_no_image(
        self, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        expected, data = _deep_avif(10, "gray", quality=100)
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.cv2, "imdecode", _no_image)

        image = decode_mod.make_decoder("imagecodecs")(data)

        assert image.shape == expected.shape
        difference = np.abs(image.astype(np.int16) - expected.astype(np.int16))
        assert difference.max() <= 1

    @pytest.mark.parametrize(
        "layout, quality, limit", [("rgb", 100, 0), ("rgba", 100, 0), ("rgb", 80, 8)]
    )
    @pytest.mark.parametrize("bits", [10, 12])
    def test_deep_colour_avif_fallback_is_decoded_without_opencv(
        self, bits, layout, quality, limit, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        expected, data = _deep_avif(bits, layout, quality=quality)
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.cv2, "imdecode", _explode)

        image = decode_mod.make_decoder("imagecodecs")(data)

        difference = np.abs(image.astype(np.int16) - expected.astype(np.int16))
        assert difference.max() <= limit

    def test_deep_gray_avif_refused_by_opencv_is_an_input_error(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        def _refuse(*args, **kwargs):
            raise decode_mod.cv2.error("refused")

        _, data = _deep_avif(10, "gray", quality=100)
        monkeypatch.setattr(decode_mod, "_AVIF_FRAME_INDEX_SAFE", False)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.cv2, "imdecode", _refuse)
        monkeypatch.setattr(decode_mod, "_decode_avif_with_pillow", _explode)

        with pytest.raises(ValueError, match="could not be decoded"):
            decode_mod.make_decoder("imagecodecs")(data)

    @pytest.mark.parametrize(
        "version, safe",
        [
            ("2025.3.30", False),
            ("2026.3.6", False),
            ("2026.5.10.dev0", False),
            ("2026.5.10rc1", False),
            ("not-a-version", False),
            ("2026.5.10", True),
            ("2026.5.10.post1", True),
            ("2026.10.10", True),
        ],
    )
    def test_avif_frame_index_is_trusted_from_imagecodecs_2026_5_10(
        self, version, safe
    ):
        from inference_model_manager.backends.decode import (
            _avif_frame_index_safe,
        )

        assert _avif_frame_index_safe(version) is safe

    def test_header_pixels_reads_the_largest_gif_image(self):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(_gif(5)) == 30 * 40

    def test_gif_frames_are_bounded_together_before_decoding(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.002)
        monkeypatch.setattr(decode_mod, "_decode_ic", _explode)
        decode = decode_mod.make_decoder("imagecodecs")

        with pytest.raises(ValueError, match="header"):
            decode(_gif(20))

    def test_gif_within_the_budget_decodes(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.002)
        decode = decode_mod.make_decoder("imagecodecs")

        assert decode(_gif(5)).shape == (30, 40, 3)

    def test_truncated_gif_reports_what_it_could_read(self):
        from inference_model_manager.backends.decode import header_pixels

        data = _gif(3)

        assert header_pixels(data[:13]) == 30 * 40
        assert header_pixels(data[:40]) == 30 * 40

    @pytest.mark.parametrize("version", [b"000", b"89b", b"\x00\x00\x00"])
    def test_any_gif_version_the_codec_accepts_is_bounded(self, monkeypatch, version):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.002)
        monkeypatch.setattr(decode_mod, "_decode_ic", _explode)
        decode = decode_mod.make_decoder("imagecodecs")

        with pytest.raises(ValueError, match="header"):
            decode(b"GIF" + version + _gif(20)[6:])


def _pil_encoded(fmt: str, **options) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (40, 30)).save(buffer, format=fmt, **options)

    return buffer.getvalue()


def _encoded(name: str) -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    image = np.zeros((30, 40, 3), np.uint8)
    encoders = {
        "tiff": lambda: _pil_encoded("TIFF"),
        "bmp": lambda: imagecodecs.bmp_encode(image),
        "webp-lossless": lambda: imagecodecs.webp_encode(image, lossless=True),
        "webp-lossy": lambda: _pil_encoded("WEBP", quality=80),
        "webp-extended": lambda: _animation("WEBP"),
        "jp2": lambda: imagecodecs.jpeg2k_encode(image),
        "j2k": lambda: _pil_encoded("JPEG2000", no_jp2=True),
        "avif": lambda: imagecodecs.avif_encode(image),
        "npy": lambda: _npy(image),
    }

    return bytes(encoders[name]())


def _with_extended_ftyp(data: bytes, brand: bytes) -> bytes:
    """``data`` with its ftyp box rewritten to a 16-byte header (size field 1,
    64-bit size), major brand mif1 and ``brand`` among the compatible ones;
    the box keeps its length so every absolute offset in the file still holds."""
    size = int.from_bytes(data[:4], "big")
    compatible = brand + b"mif1" * ((size - 28) // 4)
    box = (
        (1).to_bytes(4, "big")
        + b"ftyp"
        + size.to_bytes(8, "big")
        + b"mif1"
        + bytes(4)
        + compatible
    )
    assert len(box) == size

    return box + data[size:]


def _with_leading_box(data: bytes, kind: bytes = b"wide") -> bytes:
    """``data`` with an empty ``kind`` box ahead of an ftyp box shortened by
    its last two compatible brands, so every absolute offset still holds."""
    size = int.from_bytes(data[:4], "big")
    ftyp = (size - 8).to_bytes(4, "big") + data[4 : size - 8]

    return (8).to_bytes(4, "big") + kind + ftyp + data[size:]


def _with_wide_boxes(data: bytes, boxes: int) -> bytes:
    """A still AVIF behind ``boxes`` empty ``wide`` boxes, its iloc extent
    offsets (version 0/1, no base offset) moved by the inserted length."""
    from inference_model_manager.backends.decode import _child_box

    shift = 8 * boxes
    patched = bytearray(data)
    meta_start, meta_end = _child_box(data, 0, len(data), b"meta")
    start, _ = _child_box(data, meta_start + 4, meta_end, b"iloc")
    version = data[start]
    offset_size, length_size = data[start + 4] >> 4, data[start + 4] & 0x0F
    assert data[start + 5] >> 4 == 0
    index_size = data[start + 5] & 0x0F if version == 1 else 0
    position = start + 8
    for _ in range(int.from_bytes(data[start + 6 : start + 8], "big")):
        position += 2 + (2 if version == 1 else 0) + 2
        extents = int.from_bytes(data[position : position + 2], "big")
        position += 2
        for _ in range(extents):
            position += index_size
            value = int.from_bytes(data[position : position + offset_size], "big")
            patched[position : position + offset_size] = (value + shift).to_bytes(
                offset_size, "big"
            )
            position += offset_size + length_size

    return b"\x00\x00\x00\x08wide" * boxes + bytes(patched)


def _npy(array: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)

    return buffer.getvalue()


_HEADER_FORMATS = [
    "tiff",
    "bmp",
    "webp-lossless",
    "webp-lossy",
    "webp-extended",
    "jp2",
    "j2k",
    "avif",
    "npy",
]


class TestContainerHeaderGate:
    @pytest.mark.parametrize("name", _HEADER_FORMATS)
    def test_header_pixels_reads_the_declared_size(self, name):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(_encoded(name)) == 30 * 40

    @pytest.mark.parametrize("name", _HEADER_FORMATS)
    def test_oversized_image_is_refused_before_decoding(self, monkeypatch, name):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod, "_decode_ic", _explode)
        decode = decode_mod.make_decoder("imagecodecs")

        with pytest.raises(ValueError, match="header"):
            decode(_encoded(name))

    @pytest.mark.parametrize("name", _HEADER_FORMATS)
    def test_image_within_the_limit_decodes(self, monkeypatch, name):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.0012)
        decode = decode_mod.make_decoder("imagecodecs")

        assert decode(_encoded(name)).shape == (30, 40, 3)

    def test_wide_npy_is_refused_by_its_declared_bytes(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)
        data = _npy(np.zeros((30, 30, 4), np.float64))

        with pytest.raises(ValueError, match="MB decode limit"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_forged_tiff_header_is_refused_before_decoding(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.imagecodecs, "tiff_decode", _explode)
        header = _tiff_header({0x0100: (4, [60000]), 0x0101: (4, [60000])})

        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(header)

    def test_avif_recognised_by_a_compatible_brand(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        data = _encoded("avif")
        data = data[:8] + b"mif1" + data[12:]
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        assert decode_mod._select_codec(data) == "avif"
        assert decode_mod.header_pixels(data) == 30 * 40
        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_ftyp_with_too_many_compatible_brands_is_refused_quickly(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        brands = b"xavifxxx" * (8 * 1024 * 1024)
        payload = b"mif1" + b"\x00\x00\x00\x00" + brands
        data = struct.pack(">I", 8 + len(payload)) + b"ftyp" + payload
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        started = time.perf_counter()
        with pytest.raises(ValueError, match="compatible brands"):
            decode_mod.make_decoder("imagecodecs")(data)

        assert time.perf_counter() - started < 0.2

    def test_unaligned_avif_text_is_not_a_compatible_brand(self):
        import inference_model_manager.backends.decode as decode_mod

        payload = b"mif1" + b"\x00\x00\x00\x00" + b"xavifxxx"
        data = struct.pack(">I", 8 + len(payload)) + b"ftyp" + payload

        assert decode_mod._ftyp_names_avif(data) is False

    def test_avif_sequence_brand_decodes_its_first_frame(self):
        data = _animation("AVIF")
        data = data[:8] + b"mif1" + data[12:]

        assert make_decoder("imagecodecs")(data).shape == (30, 40, 3)

    def test_avif_with_an_extended_ftyp_header_is_refused_from_its_header(
        self, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        data = _with_extended_ftyp(_encoded("avif"), b"avif")
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        assert decode_mod._select_codec(data) == "avif"
        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_avif_sequence_with_an_extended_ftyp_header_decodes_its_first_frame(
        self,
    ):
        data = _with_extended_ftyp(_animation("AVIF"), b"avis")

        assert make_decoder("imagecodecs")(data).shape == (30, 40, 3)

    def test_avif_after_a_leading_box_is_refused_from_its_header(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        data = _with_leading_box(_encoded("avif"))
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        assert decode_mod._select_codec(data) == "avif"
        assert decode_mod.header_pixels(data) == 30 * 40
        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_avif_sequence_after_a_leading_box_decodes_its_first_frame(self):
        data = _with_leading_box(_animation("AVIF"))

        assert make_decoder("imagecodecs")(data).shape == (30, 40, 3)

    def test_avif_after_a_non_printable_box_is_refused_from_its_header(
        self, monkeypatch
    ):
        import inference_model_manager.backends.decode as decode_mod

        data = _with_leading_box(_encoded("avif"), b"\x00" * 4)
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        assert decode_mod._select_codec(data) == "avif"
        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_avif_sequence_after_a_non_printable_box_decodes_its_first_frame(self):
        data = _with_leading_box(_animation("AVIF"), b"\x00" * 4)

        assert make_decoder("imagecodecs")(data).shape == (30, 40, 3)

    @pytest.mark.parametrize("boxes", [17, 30])
    def test_avif_after_many_leading_boxes_decodes(self, boxes):
        data = _with_wide_boxes(_encoded("avif"), boxes)

        assert make_decoder("imagecodecs")(data).shape == (30, 40, 3)

    def test_long_box_chain_without_a_file_type_box_is_refused_quickly(
        self, monkeypatch
    ):
        import time

        import inference_model_manager.backends.decode as decode_mod

        data = b"\x00\x00\x00\x08wide" * (100 * 1024 * 1024 // 8)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)
        decode = decode_mod.make_decoder("imagecodecs")

        started = time.perf_counter()
        with pytest.raises(ValueError, match="boxes"):
            decode(data)

        assert time.perf_counter() - started < 0.2

    def test_long_box_chain_after_the_file_type_box_is_refused_quickly(
        self, monkeypatch
    ):
        import time

        import inference_model_manager.backends.decode as decode_mod

        avif = _encoded("avif")
        size = int.from_bytes(avif[:4], "big")
        chain = b"\x00\x00\x00\x08wide" * (64 * 1024 * 1024 // 8)
        data = avif[:size] + chain + avif[size:]
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)
        decode = decode_mod.make_decoder("imagecodecs")

        started = time.perf_counter()
        with pytest.raises(ValueError, match="boxes"):
            decode(data)

        assert time.perf_counter() - started < 0.2

    @pytest.mark.parametrize("boxes", [17, 30])
    def test_avif_after_many_leading_boxes_is_size_gated(self, monkeypatch, boxes):
        import inference_model_manager.backends.decode as decode_mod

        data = _with_wide_boxes(_encoded("avif"), boxes)
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(decode_mod.imagecodecs, "avif_decode", _explode)
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        with pytest.raises(ValueError, match="header"):
            decode_mod.make_decoder("imagecodecs")(data)

    @pytest.mark.parametrize("shape", [(), (7,)], ids=["scalar", "one-dimensional"])
    def test_npy_without_two_dimensions_is_an_input_error(self, shape):
        data = _npy(np.zeros(shape, np.uint8))

        with pytest.raises(ValueError, match="two dimensions"):
            make_decoder("imagecodecs")(data)

    @pytest.mark.parametrize(
        "data",
        [
            b"\x93NUMPY\x01\x00\x01\x00{",
            b"\x93NUMPY\x01\x00\x10\x00{'descr': <f8}   \n",
        ],
        ids=["truncated", "not-a-literal"],
    )
    def test_malformed_npy_header_is_an_input_error(self, monkeypatch, data):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        with pytest.raises(ValueError, match="NPY header"):
            decode_mod.make_decoder("imagecodecs")(data)

    def test_npy_with_a_huge_dimension_is_refused_from_its_header(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        header = "{'descr': '<f8', 'fortran_order': False, 'shape': (%s, 1), }" % (
            "9" * 400
        )
        header = header.ljust(64 * (len(header) // 64 + 1) - 1) + "\n"
        data = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little")
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        with pytest.raises(ValueError, match="megapixel decode limit"):
            decode_mod.make_decoder("imagecodecs")(data + header.encode("latin1"))


class TestMalformedInputIsAnInputError:
    @pytest.mark.parametrize("cut", ["half", "twenty-bytes"])
    @pytest.mark.parametrize("name", ["tiff", "bmp", "webp-lossless", "jp2", "avif"])
    def test_truncated_image_raises_value_error(self, name, cut):
        data = _encoded(name)
        data = data[: len(data) // 2] if cut == "half" else data[:20]

        with pytest.raises(ValueError):
            make_decoder("imagecodecs")(data)


class TestDecodedBytesGate:
    def test_wide_samples_are_rejected_by_their_bytes(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(
            decode_mod,
            "_decode_ic",
            lambda data: np.zeros((30, 30, 4), dtype=np.float64),
        )
        decode = decode_mod.make_decoder("imagecodecs")

        with pytest.raises(ValueError, match="MB decode limit"):
            decode(b"RIFF\x00\x00\x00\x00WEBPVP8 ")

    def test_plugin_decoder_output_is_bounded_by_bytes(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        decode = decode_mod.guard_decoder(
            lambda data: np.zeros((30, 30, 4), dtype=np.float64)
        )

        with pytest.raises(ValueError, match="decoded"):
            decode(b"anything")

    @pytest.mark.parametrize(
        "prefix",
        [b"", b"PK\x05\x06" + bytes(18), b"PK\x07\x08"],
        ids=["local-header", "end-record", "spanned"],
    )
    def test_npz_archive_is_refused_before_decoding(self, monkeypatch, prefix):
        import io

        import inference_model_manager.backends.decode as decode_mod

        buffer = io.BytesIO()
        np.savez_compressed(buffer, np.zeros((30, 30)))
        monkeypatch.setattr(decode_mod.imagecodecs, "imread", _explode)

        with pytest.raises(ValueError, match="not a supported image format"):
            decode_mod._decode_ic(prefix + buffer.getvalue())

    def test_wide_samples_are_rejected_before_channel_expansion(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.001)
        monkeypatch.setattr(
            decode_mod.imagecodecs, "imread", lambda data: np.zeros((30, 30))
        )
        monkeypatch.setattr(decode_mod, "_to_rgb_hwc", _explode)

        with pytest.raises(ValueError, match="MB decode limit"):
            decode_mod._decode_ic(b"unknown container")

    def test_deep_integer_image_at_the_pixel_limit_still_decodes(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        imagecodecs = pytest.importorskip("imagecodecs")
        data = bytes(imagecodecs.png_encode(np.zeros((30, 30, 4), np.uint16)))
        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.0009)

        assert make_decoder("imagecodecs")(data).shape == (30, 30, 3)


def jpeg_with_sof_past(width: int, height: int, pad_segments: int = 2) -> bytes:
    """A valid JPEG whose SOF marker sits behind fat APP segments."""
    out = bytearray(b"\xff\xd8")
    payload = b"\x00" * 65533  # the largest a length-prefixed segment can carry
    for marker in (b"\xff\xe1", b"\xff\xe2")[:pad_segments]:
        out += marker + (len(payload) + 2).to_bytes(2, "big") + payload
    out += b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08"
    out += height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x03"
    out += b"\x00" * 9
    out += b"\xff\xd9"
    return bytes(out)


class TestHeaderWalkIsNotTruncated:
    """A fat EXIF/ICC chain can push SOF well past any fixed prefix."""

    def test_sof_behind_64kib_of_app_segments_is_found(self):
        from inference_model_manager.backends.decode import header_pixels

        data = jpeg_with_sof_past(40000, 40000)
        assert len(data) > 65536
        assert header_pixels(data) == 40000 * 40000

    def test_header_walk_accepts_a_memoryview(self, jpeg_bytes, png_bytes):
        from inference_model_manager.backends.decode import header_pixels

        assert header_pixels(memoryview(jpeg_bytes)) == 8 * 8
        assert header_pixels(memoryview(png_bytes)) == 8 * 8
        assert header_pixels(memoryview(jpeg_with_sof_past(40000, 40000))) == 40000**2

    def test_oversized_padded_jpeg_rejected_without_decoding(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 100.0)

        def _explode(_data):
            raise AssertionError("decode must not run for an oversized header")

        monkeypatch.setattr(decode_mod, "_decode_ic", _explode)
        decode = decode_mod.make_decoder("imagecodecs")
        with pytest.raises(ValueError, match="header"):
            decode(jpeg_with_sof_past(40000, 40000))


class TestImagecodecsRejectsBeforeTheCopy:
    """Headerless formats reach the backstop; it must fire before the BGR copy
    so an oversized decode is never allocated twice."""

    _WEBP_LIKE = b"RIFF\x00\x00\x00\x00WEBPVP8 "

    def test_factory_itself_raises(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)
        monkeypatch.setattr(
            decode_mod, "_decode_ic", lambda data: np.zeros((8, 8, 3), dtype=np.uint8)
        )
        # The factory, not make_decoder — the wrapper is not involved here.
        decode = decode_mod._imagecodecs_factory("cpu")
        with pytest.raises(ValueError, match="decoded"):
            decode(self._WEBP_LIKE)

    def test_error_shape_matches_the_wrapper(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)
        oversized = np.zeros((8, 8, 3), dtype=np.uint8)
        monkeypatch.setattr(decode_mod, "_decode_ic", lambda data: oversized)

        with pytest.raises(ValueError) as from_factory:
            decode_mod._imagecodecs_factory("cpu")(self._WEBP_LIKE)
        with pytest.raises(ValueError) as from_wrapper:
            decode_mod._guarded(lambda data: oversized)(self._WEBP_LIKE)

        assert str(from_factory.value) == str(from_wrapper.value)

    def test_normal_image_still_returns_bgr(self, webp_bytes):
        import inference_model_manager.backends.decode as decode_mod

        out = decode_mod._imagecodecs_factory("cpu")(webp_bytes)
        assert out.shape == (8, 8, 3)


class TestImagecodecsMatchesOpenCV:
    @pytest.mark.parametrize("fmt", ["jpeg", "png"])
    def test_output_is_contiguous_bgr_equal_to_cv2_imdecode(
        self, fmt, jpeg_bytes, png_bytes
    ):
        import inference_model_manager.backends.decode as decode_mod

        cv2 = pytest.importorskip("cv2")
        data = {"jpeg": jpeg_bytes, "png": png_bytes}[fmt]
        expected = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        out = decode_mod._imagecodecs_factory("cpu")(data)

        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]
        if fmt == "png":
            np.testing.assert_array_equal(out, expected)
        else:
            _assert_close(out, expected)

    @pytest.mark.parametrize(
        "shape", [(5, 7, 3), (1, 1, 3), (4, 6)], ids=["hwc", "pixel", "gray"]
    )
    def test_matches_reversed_channel_copy(self, monkeypatch, shape):
        import inference_model_manager.backends.decode as decode_mod

        rgb = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
        monkeypatch.setattr(decode_mod, "_decode_ic", lambda data: rgb)

        out = decode_mod._imagecodecs_factory("cpu")(b"")

        expected = rgb[..., ::-1].copy()
        np.testing.assert_array_equal(out, expected)
        assert out.shape == expected.shape
        assert out.flags["C_CONTIGUOUS"]

    def test_non_contiguous_input_is_handled(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        base = np.random.default_rng(1).integers(0, 256, (6, 8, 3), dtype=np.uint8)
        view = base.transpose(1, 0, 2)
        monkeypatch.setattr(decode_mod, "_decode_ic", lambda data: view)

        out = decode_mod._imagecodecs_factory("cpu")(b"")

        np.testing.assert_array_equal(out, view[..., ::-1])
        assert out.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("shape", [(0, 4, 3), (4, 0, 3)])
    def test_empty_npy_matches_reversed_channel_copy(self, shape):
        import inference_model_manager.backends.decode as decode_mod

        arr = np.zeros(shape, dtype=np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, arr)

        out = decode_mod._imagecodecs_factory("cpu")(buffer.getvalue())

        expected = arr[..., ::-1].copy()
        assert out.shape == expected.shape
        assert out.dtype == expected.dtype
        assert out.flags["C_CONTIGUOUS"]


class TestPluginDecoderGate:
    """Entry-point decoders (nvjpeg/nvimgcodec) go through the same gate."""

    _GIANT_PNG_HEADER = (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + (60000).to_bytes(4, "big")
        + (60000).to_bytes(4, "big")
    )

    @contextmanager
    def _registered(self, decode):
        import inference_model_manager.backends.decode as decode_mod

        decode_mod.register_decoder("fake-gpu", lambda device: decode)
        try:
            yield decode_mod.make_decoder("fake-gpu", device="cpu")
        finally:
            decode_mod.DECODER_FACTORIES.pop("fake-gpu", None)

    def test_rejected_on_oversized_header_without_decoding(self, monkeypatch):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)

        def _explode(_data):
            raise AssertionError("plugin decode must not run for an oversized header")

        with self._registered(_explode) as decode:
            with pytest.raises(ValueError, match="megapixel decode limit"):
                decode(self._GIANT_PNG_HEADER)

    def test_rejected_on_oversized_decoded_output(self, monkeypatch, qoi_bytes):
        import inference_model_manager.backends.decode as decode_mod

        monkeypatch.setattr(decode_mod.cfg, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.00001)
        # CHW, the layout the GPU plugin decoders emit.
        chw = np.zeros((3, 8, 8), dtype=np.uint8)

        with self._registered(lambda data: chw) as decode:
            with pytest.raises(ValueError, match="decoded"):
                decode(qoi_bytes)

    def test_normal_output_passes(self, webp_bytes):
        chw = np.zeros((3, 8, 8), dtype=np.uint8)
        with self._registered(lambda data: chw) as decode:
            assert decode(webp_bytes) is chw


# ---------------------------------------------------------------------------
# Truncated JPEG — cv2.imdecode refuses one, the decoder must too
# ---------------------------------------------------------------------------


def _complete_jpeg() -> bytes:
    imagecodecs = pytest.importorskip("imagecodecs")
    return bytes(imagecodecs.jpeg_encode(_make_rgb_array(64, 64)))


def _scan_start(data: bytes) -> int:
    return data.index(b"\xff\xda")


def _with_thumbnail_segment(data: bytes) -> bytes:
    """Main JPEG preceded by an APP1 Exif segment embedding a complete JPEG."""
    imagecodecs = pytest.importorskip("imagecodecs")
    thumbnail = bytes(imagecodecs.jpeg_encode(_make_rgb_array(8, 8)))
    payload = b"Exif\x00\x00II\x2a\x00\x08\x00\x00\x00\x00\x00" + thumbnail
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    return data[:2] + app1 + data[2:]


def _progressive_jpeg() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(_make_rgb_array(64, 64)).save(
        buffer, format="JPEG", progressive=True
    )
    return buffer.getvalue()


def _restart_marker_jpeg() -> bytes:
    cv2 = pytest.importorskip("cv2")
    _, encoded = cv2.imencode(
        ".jpg", _make_rgb_array(64, 64), [cv2.IMWRITE_JPEG_RST_INTERVAL, 1]
    )
    return encoded.tobytes()


def _segment(marker: bytes, payload: bytes) -> bytes:
    return marker + (len(payload) + 2).to_bytes(2, "big") + payload


def _scan_cases() -> dict[str, tuple[bytes, bool]]:
    progressive = _progressive_jpeg()
    scans = [
        i for i in range(len(progressive)) if progressive[i : i + 2] == b"\xff\xda"
    ]
    restart = _restart_marker_jpeg()
    app1_with_eoi = _segment(b"\xff\xe1", b"Exif\x00\x00junk\xff\xd9junk")
    comment_with_eoi = _segment(b"\xff\xfe", b"note \xff\xd9 note")
    cases = {
        "progressive_complete": (progressive, False),
        "progressive_missing_eoi": (progressive[:-2], True),
        "progressive_cut_before_second_scan": (progressive[: scans[1]], True),
        "progressive_cut_in_second_scan": (progressive[: scans[1] + 30], True),
        "missing_eoi_then_app1_holding_eoi": (progressive[:-2] + app1_with_eoi, True),
        "missing_eoi_then_comment_holding_eoi": (
            progressive[:-2] + comment_with_eoi,
            True,
        ),
        "app1_after_scan_then_eoi": (
            progressive[:-2] + app1_with_eoi + b"\xff\xd9",
            False,
        ),
        "restart_markers_complete": (restart, False),
        "restart_markers_missing_eoi": (restart[:-2], True),
        "fill_bytes_before_eoi": (progressive[:-2] + b"\xff\xff\xff\xd9", False),
        "progressive_trailing_bytes_after_eoi": (progressive + b"\xff\xd8junk", False),
    }
    return cases


def _truncation_cases() -> dict[str, tuple[bytes, bool]]:
    data = _complete_jpeg()
    scan = _scan_start(data)
    with_thumbnail = _with_thumbnail_segment(data)
    cases = {
        "complete": (data, False),
        "cut_in_scan": (data[: scan + (len(data) - scan) // 2], True),
        "cut_after_scan_header": (data[: scan + 20], True),
        "cut_before_scan": (data[:scan], True),
        "missing_eoi": (data[:-2], True),
        "trailing_bytes_after_eoi": (data + b"\x00trailing", False),
        "thumbnail_complete": (with_thumbnail, False),
        "thumbnail_main_missing_eoi": (with_thumbnail[:-2], True),
        "thumbnail_main_cut_in_scan": (
            with_thumbnail[: len(with_thumbnail) - 40],
            True,
        ),
        **_scan_cases(),
    }
    return cases


class TestJpegIsTruncated:
    @pytest.mark.parametrize("case", sorted(_truncation_cases()))
    def test_detects_truncation(self, case):
        from inference_model_manager.backends.decode import jpeg_is_truncated

        data, truncated = _truncation_cases()[case]
        assert jpeg_is_truncated(data) is truncated
        assert jpeg_is_truncated(memoryview(data)) is truncated

    @pytest.mark.parametrize("case", sorted(_truncation_cases()))
    def test_agrees_with_cv2_imdecode(self, case):
        from inference_model_manager.backends.decode import jpeg_is_truncated

        cv2 = pytest.importorskip("cv2")
        data, _ = _truncation_cases()[case]
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert jpeg_is_truncated(data) is (decoded is None)

    def test_non_jpeg_is_never_truncated(self, png_bytes, webp_bytes):
        from inference_model_manager.backends.decode import jpeg_is_truncated

        assert jpeg_is_truncated(png_bytes) is False
        assert jpeg_is_truncated(png_bytes[: len(png_bytes) // 2]) is False
        assert jpeg_is_truncated(webp_bytes) is False
        assert jpeg_is_truncated(b"") is False

    @pytest.mark.parametrize("case", ["cut_in_scan", "missing_eoi"])
    def test_decoder_rejects_truncated_jpeg_as_input_error(self, case):
        data, _ = _truncation_cases()[case]
        with pytest.raises(ValueError, match="truncated"):
            make_decoder("imagecodecs")(data)

    def test_plugin_decoder_never_sees_truncated_jpeg(self):
        import inference_model_manager.backends.decode as decode_mod

        data = _complete_jpeg()

        def _explode(_data):
            raise AssertionError("plugin decode must not run for a truncated JPEG")

        decode_mod.register_decoder("fake-truncation", lambda device: _explode)
        try:
            decode = decode_mod.make_decoder("fake-truncation", device="cpu")
            with pytest.raises(ValueError, match="truncated"):
                decode(data[:-2])
        finally:
            decode_mod.DECODER_FACTORIES.pop("fake-truncation", None)

    @pytest.mark.parametrize(
        "case,truncated",
        [
            ("before_restart_marker", False),
            ("before_end_of_data", True),
            ("before_eoi", False),
            ("before_comment_holding_eoi", True),
            ("before_comment_then_eoi", False),
        ],
    )
    def test_long_fill_runs_are_scanned_in_linear_time(self, case, truncated):
        import time

        from inference_model_manager.backends.decode import jpeg_is_truncated

        fill = b"\xff" * (64 * 1024)
        progressive = _progressive_jpeg()[:-2]
        comment = _segment(b"\xff\xfe", b"note \xff\xd9 note")
        restart = _restart_marker_jpeg()
        first_restart = restart.index(b"\xff\xd0")
        data = {
            "before_restart_marker": (
                restart[:first_restart] + fill + restart[first_restart:]
            ),
            "before_end_of_data": progressive + fill,
            "before_eoi": progressive + fill + b"\xd9",
            "before_comment_holding_eoi": progressive + fill + comment,
            "before_comment_then_eoi": progressive + fill + comment + b"\xff\xd9",
        }[case]

        started = time.perf_counter()
        result = jpeg_is_truncated(data)
        elapsed = time.perf_counter() - started

        assert result is truncated
        assert elapsed < 0.1, f"{elapsed:.3f}s"

    @pytest.mark.parametrize("complete", [False, True])
    def test_large_view_is_scanned_without_copying(self, complete):
        import tracemalloc

        from inference_model_manager.backends.decode import jpeg_is_truncated

        size = 16 * 1024 * 1024
        head = _complete_jpeg()[:-2]
        buffer = bytearray(head + bytes(size) + (b"\xff\xd9" if complete else b""))
        view = memoryview(buffer)

        tracemalloc.start()
        try:
            truncated = jpeg_is_truncated(view)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert truncated is not complete
        assert peak < 1024 * 1024

    def test_complete_jpeg_with_trailing_bytes_still_decodes(self):
        data = _complete_jpeg() + b"\x00trailing"
        assert make_decoder("imagecodecs")(data).shape == (64, 64, 3)


# ---------------------------------------------------------------------------
# Resetting the EXIF orientation — cv2.IMREAD_IGNORE_ORIENTATION as bytes
# ---------------------------------------------------------------------------


def _orientation_tiff_block(orientation: int, byte_order: str) -> bytes:
    order = "little" if byte_order == "II" else "big"
    return (
        byte_order.encode()
        + (42).to_bytes(2, order)
        + (8).to_bytes(4, order)
        + (1).to_bytes(2, order)
        + (0x0112).to_bytes(2, order)
        + (3).to_bytes(2, order)
        + (1).to_bytes(4, order)
        + orientation.to_bytes(2, order)
        + b"\x00\x00"
        + b"\x00\x00\x00\x00"
    )


def _jpeg_with_tiff_block(tiff: bytes) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(_upright_blocks()).save(buffer, format="JPEG", quality=95)
    data = buffer.getvalue()
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    return data[:2] + app1 + data[2:]


def _tiff_with_orientation(orientation: int, byte_order: str) -> bytes:
    import io

    tifffile = pytest.importorskip("tifffile")
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        _upright_blocks(),
        byteorder="<" if byte_order == "II" else ">",
        extratags=[(0x0112, 3, 1, orientation, True)],
    )
    return buffer.getvalue()


def _oriented(fmt: str, orientation: int, byte_order: str) -> bytes:
    if fmt == "JPEG":
        return _jpeg_with_tiff_block(_orientation_tiff_block(orientation, byte_order))
    if fmt == "PNG":
        return _png_with_exif_chunk(_orientation_tiff_block(orientation, byte_order))
    return _tiff_with_orientation(orientation, byte_order)


def _png_crcs_valid(data: bytes) -> bool:
    import zlib

    offset = 8
    while offset < len(data):
        length = int.from_bytes(data[offset : offset + 4], "big")
        end = offset + 8 + length
        crc = int.from_bytes(data[end : end + 4], "big")
        if zlib.crc32(data[offset + 4 : end]) != crc:
            return False
        offset = end + 4
    return True


class TestResetExifOrientation:
    @pytest.mark.parametrize("byte_order", ["II", "MM"])
    @pytest.mark.parametrize("orientation", [6, 8])
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_result_is_upright_tagged_and_decodes_as_stored(
        self, fmt, orientation, byte_order
    ):
        from inference_model_manager.backends.decode import reset_exif_orientation

        cv2 = pytest.importorskip("cv2")
        data = _oriented(fmt, orientation, byte_order)
        assert exif_orientation(data) == orientation

        result = reset_exif_orientation(data)

        assert exif_orientation(result) == 1
        decoded = make_decoder("imagecodecs")(result)
        as_stored = cv2.imdecode(
            np.frombuffer(data, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if fmt == "JPEG":
            _assert_close(decoded, as_stored)
        else:
            np.testing.assert_array_equal(decoded, as_stored)
            np.testing.assert_array_equal(decoded, _upright_blocks()[..., ::-1])

    @pytest.mark.parametrize("byte_order", ["II", "MM"])
    @pytest.mark.parametrize("orientation", [6, 8])
    def test_tiff_stays_oriented_like_cv2(self, orientation, byte_order):
        from inference_model_manager.backends.decode import reset_exif_orientation

        cv2 = pytest.importorskip("cv2")
        data = _oriented("TIFF", orientation, byte_order)

        result = reset_exif_orientation(data)

        assert result == data
        as_stored = cv2.imdecode(
            np.frombuffer(data, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        np.testing.assert_array_equal(make_decoder("imagecodecs")(result), as_stored)

    @pytest.mark.parametrize("byte_order", ["II", "MM"])
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_only_the_tag_value_changes(self, fmt, byte_order):
        from inference_model_manager.backends.decode import reset_exif_orientation

        data = _oriented(fmt, 6, byte_order)

        result = reset_exif_orientation(data)

        assert len(result) == len(data)
        changed = [i for i, (a, b) in enumerate(zip(data, result)) if a != b]
        assert len(changed) >= 1
        if fmt == "PNG":
            assert _png_crcs_valid(result)
            tag_byte, *crc_bytes = changed
            crc_at = data.index(b"eXIf") + 4 + len(_orientation_tiff_block(6, "II"))
            assert all(crc_at <= i < crc_at + 4 for i in crc_bytes)
            changed = [tag_byte]
        assert len(changed) == 1
        assert data[changed[0]] == 6 and result[changed[0]] == 1

    def test_pil_written_jpeg_exif_is_reset(self):
        from inference_model_manager.backends.decode import reset_exif_orientation

        data = _jpeg_with_orientation(_upright_blocks(), 6)

        result = reset_exif_orientation(data)

        assert exif_orientation(result) == 1
        assert sum(a != b for a, b in zip(data, result)) == 1

    def test_webp_is_reset_and_decodes_as_stored(self):
        from inference_model_manager.backends.decode import reset_exif_orientation

        cv2 = pytest.importorskip("cv2")
        data = _encode_with_orientation("WEBP", 6)
        assert exif_orientation(data) == 6

        result = reset_exif_orientation(data)

        assert exif_orientation(result) == 1
        as_stored = cv2.imdecode(
            np.frombuffer(data, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        np.testing.assert_array_equal(make_decoder("imagecodecs")(result), as_stored)

    def test_unoriented_inputs_are_returned_unchanged(self, jpeg_bytes, png_bytes):
        from inference_model_manager.backends.decode import reset_exif_orientation

        tiff = _orientation_tiff_block(6, "II")
        bad_crc = _png_with_exif_chunk(tiff)
        at = bad_crc.index(b"eXIf") + 4 + len(tiff)
        bad_crc = bad_crc[:at] + bytes(4) + bad_crc[at + 4 :]
        unchanged = [
            jpeg_bytes,
            png_bytes,
            b"",
            b"not an image",
            _jpeg_with_orientation(_upright_blocks(), 1),
            _png_with_exif_chunk(b"Exif\x00\x00" + tiff),
            bad_crc,
            _jpeg_with_tiff_block(_orientation_tiff_block(9, "MM")),
        ]
        for data in unchanged:
            assert reset_exif_orientation(data) == data
            assert reset_exif_orientation(memoryview(data)) == data
