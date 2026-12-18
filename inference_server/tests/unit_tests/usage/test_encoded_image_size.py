import io

import numpy as np
import pytest
from PIL import Image, ImageCms

from inference_server.usage import model_calls
from inference_server.usage.rows import MEGAPIXEL_BUCKET_UNKNOWN, megapixel_bucket

COMMENT_SEGMENT = b"\xff\xfe\x00\x02"
FRAME_HEADER = b"\xff\xc0\x00\x11\x08\x02\x58\x03\x20\x03" + bytes(9)
EMPTY_PNG_CHUNK = b"\x00\x00\x00\x00juNk\xde\xa5\x12\x39"


class CountedBytes(bytes):
    def __getitem__(self, key):
        self.reads = getattr(self, "reads", 0) + 1
        item = super().__getitem__(key)

        return item


def _encoded(image_format: str, width: int, height: int, **options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format=image_format, **options)
    encoded = buffer.getvalue()

    return encoded


def _jpeg_with_segments(segments: bytes, width: int = 800, height: int = 600) -> bytes:
    jpeg = _encoded("JPEG", width, height)

    return jpeg[:2] + segments + jpeg[2:]


def _bucket(data: bytes) -> str:
    bucket = megapixel_bucket(*model_calls._encoded_image_size(data))

    return bucket


@pytest.mark.parametrize(
    "image_format", ["JPEG", "PNG", "GIF", "BMP", "WEBP", "PPM", "TIFF"]
)
def test_ordinary_image_lands_in_the_bucket_of_its_size(image_format):
    assert _bucket(_encoded(image_format, 1600, 1200)) == megapixel_bucket(1200, 1600)


@pytest.mark.parametrize("shape", [(600, 800, 3), (600, 800), (1, 100000, 3)])
def test_numpy_array_lands_in_the_bucket_of_its_height_and_width(shape):
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(shape, dtype=np.uint8))

    assert _bucket(buffer.getvalue()) == megapixel_bucket(shape[0], shape[1])


def test_numpy_header_is_read_from_its_first_bytes_only(monkeypatch):
    given = []
    image_dims = model_calls.image_dims

    def _spied(data):
        given.append(len(data))
        dims = image_dims(data)

        return dims

    monkeypatch.setattr(model_calls, "image_dims", _spied)
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((600, 800, 3), dtype=np.uint8))

    assert _bucket(buffer.getvalue()) == megapixel_bucket(600, 800)
    assert given == [256]


def test_jpeg_behind_large_metadata_segments_is_sized():
    exif = Image.Exif()
    exif[0x0110] = "x" * 60000
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    jpeg = _encoded(
        "JPEG",
        4000,
        3000,
        exif=exif.tobytes(),
        icc_profile=profile + bytes(600 * 1024),
    )

    assert jpeg.index(b"\xff\xc0") > 600 * 1024
    assert _bucket(jpeg) == megapixel_bucket(3000, 4000)


@pytest.mark.parametrize(
    "before_the_frame_header, pixels",
    [
        (b"", 480000),
        (b"\xff\xff\xff", 480000),
        (b"\x00\x00", 480000),
        (b"\xff\x01\xff\xd0", 480000),
        (b"\xff\xe0\x00\x04ab", 480000),
        (b"\xff\xc4\x00\x02", 480000),
        (b"\xff\xe0\x00\x01", 0),
    ],
    ids=[
        "nothing",
        "fill bytes",
        "stray bytes",
        "markers without a length",
        "a segment",
        "a huffman table",
        "a segment shorter than its length field",
    ],
)
def test_jpeg_frame_header_is_read_behind(before_the_frame_header, pixels):
    jpeg = b"\xff\xd8" + before_the_frame_header + FRAME_HEADER

    assert model_calls._jpeg_frame_pixels(jpeg) == pixels


def test_jpeg_frame_header_cut_short_is_not_read():
    assert model_calls._jpeg_frame_pixels(b"\xff\xd8" + FRAME_HEADER[:8]) == 0


def test_jpeg_frame_header_is_found_at_the_256th_step_and_not_after():
    last = b"\xff\xd8" + COMMENT_SEGMENT * 255 + FRAME_HEADER
    late = b"\xff\xd8" + COMMENT_SEGMENT * 256 + FRAME_HEADER

    assert model_calls._jpeg_frame_pixels(last) == 480000
    assert model_calls._jpeg_frame_pixels(late) == 0


def test_work_on_a_jpeg_does_not_grow_with_its_segment_count():
    crafted = CountedBytes(_jpeg_with_segments(COMMENT_SEGMENT * 1_000_000))

    size = model_calls._encoded_image_size(crafted)

    assert size == (None, None)
    assert crafted.reads <= 1024


def test_other_formats_are_read_from_their_first_bytes_only(monkeypatch):
    given = []
    header_pixels = model_calls.header_pixels

    def _spied(data):
        given.append(len(data))
        pixels = header_pixels(data)

        return pixels

    monkeypatch.setattr(model_calls, "header_pixels", _spied)
    png = _encoded("PNG", 800, 600)
    crafted = png[:33] + EMPTY_PNG_CHUNK * 100_000 + png[33:]

    assert _bucket(crafted) == megapixel_bucket(600, 800)
    assert given == [4096]


@pytest.mark.parametrize(
    "data", [b"", b"not an image", b"\xff\xd8\xff", b"\xff\xd8\xff\xe0\x00", None]
)
def test_image_without_a_readable_header_lands_in_the_unknown_bucket(data):
    assert model_calls._encoded_image_size(data) == (None, None)
    assert _bucket(data) == MEGAPIXEL_BUCKET_UNKNOWN
