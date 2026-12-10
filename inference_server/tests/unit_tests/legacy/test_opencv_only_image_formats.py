import base64
import hashlib
import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from inference_model_manager import configuration as manager_configuration
from inference_model_manager.backends.decode import make_decoder
from inference_server.legacy.common import decode_inline_image, keep_image_orientation
from tests.unit_tests.legacy.conftest import FakeGateway

PREFIX = "Could not load input image. Cause: "
WIDTH, HEIGHT = 20, 10
PIXELS = np.random.default_rng(7).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
PINNED_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsN"
    "DhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAIABADASIAAhEBAxEB/8QA"
    "HwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIh"
    "MUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAV"
    "YnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDyLwn+xz9z/Qf/AB2vZ/Cf7HP3P9B/8door5ngXi3Nvc/ef195"
    "8zw7n+P933z/2Q=="
)
PINNED_JPEG_SHA256 = "f0227fb01aaba1d359f5082bd4d9a571961fe35a17ab133d47391359579b7553"
PINNED_PNG_SHA256 = "fa3404a2348a502d38168f04311859a6c73ca9d9265241e6bb51d05fd5dc7f11"


def _encoded(extension, image, params=()):
    _, encoded = cv2.imencode(extension, image, list(params))

    return encoded.tobytes()


GRAY = PIXELS[..., 0]
ENCODED_FORMATS = {
    "ppm": lambda: _encoded(".ppm", PIXELS),
    "ascii ppm": lambda: _encoded(".ppm", PIXELS, (cv2.IMWRITE_PXM_BINARY, 0)),
    "pgm": lambda: _encoded(".pgm", GRAY),
    "ascii pgm": lambda: _encoded(".pgm", GRAY, (cv2.IMWRITE_PXM_BINARY, 0)),
    "16-bit pgm": lambda: _encoded(".pgm", GRAY.astype(np.uint16) * 257),
    "pbm": lambda: _encoded(".pbm", GRAY),
    "ascii pbm": lambda: _encoded(".pbm", GRAY, (cv2.IMWRITE_PXM_BINARY, 0)),
    "pam": lambda: _encoded(".pam", PIXELS),
    "grayscale pam": lambda: _encoded(".pam", GRAY),
    "grayscale alpha pam": lambda: (
        b"P7\nWIDTH 20\nHEIGHT 10\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\n"
        b"ENDHDR\n" + PIXELS[..., :2].tobytes()
    ),
    "rgb alpha pam": lambda: (
        b"P7\nWIDTH 20\nHEIGHT 10\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\n"
        b"ENDHDR\n" + np.dstack((PIXELS, GRAY)).tobytes()
    ),
    "pfm": lambda: _encoded(".pfm", PIXELS.astype(np.float32) / 64),
    "grayscale pfm": lambda: _encoded(".pfm", GRAY.astype(np.float32) / 64),
    "sun raster": lambda: _encoded(".ras", PIXELS),
    "8-bit sun raster": lambda: _encoded(".ras", GRAY),
    "1-bit sun raster": lambda: (
        struct.pack(">8I", 0x59A66A95, 20, 10, 1, 40, 1, 0, 0) + GRAY[:, :4].tobytes()
    ),
    "radiance hdr": lambda: _encoded(".hdr", PIXELS.astype(np.float32) / 64),
}


def _forged_header(image_format, width, height):
    headers = {
        "ppm": b"P6\n%d %d\n255\n" % (width, height),
        "pgm": b"P5\n%d %d\n255\n" % (width, height),
        "pbm": b"P4\n%d %d\n" % (width, height),
        "pam": (
            b"P7\nWIDTH %d\nHEIGHT %d\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n"
            % (width, height)
        ),
        "pfm": b"PF\n%d %d\n-1.0\n" % (width, height),
        "sun raster": struct.pack(">8I", 0x59A66A95, width, height, 24, 0, 1, 0, 0),
        "radiance hdr": (
            b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (height, width)
        ),
    }

    return headers[image_format] + bytes(16)


FORGED_FORMATS = ["ppm", "pgm", "pbm", "pam", "pfm", "sun raster", "radiance hdr"]


def _legacy_decode(data):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is not None and (len(image.shape) == 2 or image.shape[2] == 1):
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return image


def _png(width=WIDTH, height=HEIGHT):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[: min(height, HEIGHT), : min(width, WIDTH)] = PIXELS[:height, :width]

    return _encoded(".png", image)


def _decoding_gateway():
    decode = make_decoder("imagecodecs", device="cpu")
    decoded = []
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )

    def _infer(image, params):
        array = image if isinstance(image, np.ndarray) else decode(image)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError(f"model input is {array.shape} {array.dtype}")
        decoded.append(array)
        return detections

    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _infer},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway, decoded


def _client(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway, decoded = _decoding_gateway()

    return legacy_client(gateway), decoded


def _post_image(client, image):
    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": image},
    )

    return response


def _send(kind, data, client, monkeypatch, tmp_path):
    encoded = base64.b64encode(data).decode()
    if kind == "base64":
        return _post_image(client, {"type": "base64", "value": encoded})
    if kind == "base64 as stored":
        return client.post(
            "/infer/object_detection",
            json={
                "model_id": "ds/1",
                "api_key": "k",
                "image": {"type": "base64", "value": encoded},
                "disable_preproc_auto_orient": True,
            },
        )
    if kind == "url":

        async def _fetch(urls, destination_policy=None):
            return [data for _ in urls], None

        monkeypatch.setattr(
            "inference_server.legacy.common.fetch_images_from_urls", _fetch
        )
        return _post_image(client, {"type": "url", "value": "https://example.com/a"})
    if kind == "file":
        monkeypatch.setattr(
            "inference_server.legacy.common.ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM",
            True,
        )
        image_path = tmp_path / "image"
        image_path.write_bytes(data)
        return _post_image(client, {"type": "file", "value": str(image_path)})
    if kind == "multipart":
        return client.post(
            "/ds/1?api_key=k", files={"file": ("image", data, "image/x-netpbm")}
        )
    return client.post(
        "/ds/1?api_key=k",
        content=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )


@pytest.fixture
def opencv_decode_calls(monkeypatch):
    calls = []
    imdecode = cv2.imdecode

    def _imdecode(*args, **kwargs):
        calls.append(args)
        return imdecode(*args, **kwargs)

    monkeypatch.setattr(cv2, "imdecode", _imdecode)

    return calls


@pytest.mark.parametrize(
    "image_format", [name for name in ENCODED_FORMATS if "alpha" not in name]
)
def test_format_reaches_the_model_as_the_legacy_decoder_reads_it(
    legacy_client, fake_stat, image_format
):
    client, decoded = _client(legacy_client, fake_stat)
    data = ENCODED_FORMATS[image_format]()
    expected = _legacy_decode(data)

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(data).decode()}
    )

    assert response.status_code == 200, response.text
    assert response.json()["image"] == {"width": WIDTH, "height": HEIGHT}
    assert len(decoded) == 1
    assert decoded[0].shape == (HEIGHT, WIDTH, 3)
    assert decoded[0].dtype == expected.dtype == np.uint8
    assert np.array_equal(decoded[0], expected)


@pytest.mark.parametrize(
    "image_format, without_alpha",
    [("grayscale alpha pam", "grayscale pam"), ("rgb alpha pam", "pam")],
)
def test_alpha_pam_decodes_to_the_full_image_without_uninitialised_pixels(
    legacy_client, fake_stat, image_format, without_alpha
):
    """A PAM with an alpha channel decodes to every pixel of the image.

    OpenCV's IMREAD_COLOR leaves part of such an image uninitialised, which
    would hand arbitrary process memory to the model; the decoder reads it with
    IMREAD_UNCHANGED, so the result is the same image without its alpha channel.
    """
    client, decoded = _client(legacy_client, fake_stat)
    data = ENCODED_FORMATS[image_format]()
    expected = _legacy_decode(ENCODED_FORMATS[without_alpha]())

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(data).decode()}
    )

    assert response.status_code == 200, response.text
    assert response.json()["image"] == {"width": WIDTH, "height": HEIGHT}
    assert len(decoded) == 1
    assert decoded[0].shape == (HEIGHT, WIDTH, 3)
    assert decoded[0].dtype == np.uint8
    assert np.array_equal(decoded[0], expected)


@pytest.mark.parametrize(
    "kind", ["base64", "base64 as stored", "url", "file", "multipart", "raw body"]
)
@pytest.mark.parametrize(
    "image_format", ["ppm", "pam", "grayscale pfm", "radiance hdr"]
)
def test_format_is_accepted_from_every_image_source(
    legacy_client, fake_stat, monkeypatch, tmp_path, kind, image_format
):
    client, decoded = _client(legacy_client, fake_stat)
    data = ENCODED_FORMATS[image_format]()

    response = _send(kind, data, client, monkeypatch, tmp_path)

    assert response.status_code == 200, response.text
    assert response.json()["image"] == {"width": WIDTH, "height": HEIGHT}
    assert len(decoded) == 1
    assert np.array_equal(decoded[0], _legacy_decode(data))


@pytest.mark.parametrize("encoding", ["bytes", "base64"])
@pytest.mark.parametrize("image_format", ["ppm", "pam", "radiance hdr"])
def test_untyped_image_value_is_loaded_as_the_legacy_decoder_reads_it(
    encoding, image_format
):
    data = ENCODED_FORMATS[image_format]()
    value = data if encoding == "bytes" else base64.b64encode(data).decode()

    payload = decode_inline_image(value, ndarray_ok=False)

    assert (payload.width, payload.height) == (WIDTH, HEIGHT)
    decoded = make_decoder("imagecodecs", device="cpu")(payload.data)
    assert np.array_equal(decoded, _legacy_decode(data))


@pytest.mark.parametrize("kind", ["base64", "file"])
@pytest.mark.parametrize("image_format", FORGED_FORMATS)
def test_forged_header_over_the_decode_limit_is_refused_like_an_oversized_png(
    legacy_client,
    fake_stat,
    monkeypatch,
    tmp_path,
    opencv_decode_calls,
    kind,
    image_format,
):
    monkeypatch.setattr(manager_configuration, "INFERENCE_DECODE_MAX_MEGAPIXELS", 1.0)
    client, decoded = _client(legacy_client, fake_stat)
    png_response = _send(kind, _png(2000, 1000), client, monkeypatch, tmp_path)

    response = _send(
        kind, _forged_header(image_format, 2000, 1000), client, monkeypatch, tmp_path
    )

    assert png_response.status_code == 400, png_response.text
    assert response.status_code == png_response.status_code
    assert response.json() == png_response.json()
    assert decoded == []
    assert opencv_decode_calls == []


@pytest.mark.parametrize(
    "kind, message",
    [
        ("base64", "Malformed base64 input image."),
        ("file", "Could not load image from the local file."),
    ],
)
@pytest.mark.parametrize("image_format", FORGED_FORMATS)
def test_forged_header_over_the_pillow_ceiling_is_refused_like_an_oversized_png(
    legacy_client,
    fake_stat,
    monkeypatch,
    tmp_path,
    opencv_decode_calls,
    kind,
    message,
    image_format,
):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100_000)
    client, decoded = _client(legacy_client, fake_stat)
    png_response = _send(kind, _png(500, 500), client, monkeypatch, tmp_path)

    response = _send(
        kind, _forged_header(image_format, 500, 500), client, monkeypatch, tmp_path
    )

    assert png_response.status_code == 400
    assert png_response.json() == {"message": PREFIX + message}
    assert response.status_code == 400
    assert response.json() == png_response.json()
    assert decoded == []
    assert opencv_decode_calls == []


@pytest.mark.parametrize("image_format", ["pfm", "radiance hdr"])
def test_forged_float_header_over_the_decoded_byte_limit_is_refused(
    legacy_client, fake_stat, monkeypatch, opencv_decode_calls, image_format
):
    monkeypatch.setattr(manager_configuration, "INFERENCE_DECODE_MAX_MEGAPIXELS", 1.0)
    client, decoded = _client(legacy_client, fake_stat)
    forged = _forged_header(image_format, 1000, 900)

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(forged).decode()}
    )

    assert response.status_code == 400
    assert response.json() == {
        "message": (
            "Error with model input. Cause: image decodes to 10.8 MB (header), "
            "over the 8 MB decode limit"
        ),
        "help_url": None,
    }
    assert decoded == []
    assert opencv_decode_calls == []


def test_header_the_legacy_decoder_cannot_read_is_refused_as_malformed(
    legacy_client, fake_stat, opencv_decode_calls
):
    client, decoded = _client(legacy_client, fake_stat)
    data = b"P6\n20#x\n10\n255\n" + PIXELS.tobytes()

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(data).decode()}
    )

    assert _legacy_decode(data) is None
    assert response.status_code == 400
    assert response.json() == {"message": PREFIX + "Malformed base64 input image."}
    assert decoded == []


@pytest.mark.parametrize(
    "data, expected_sha256",
    [
        (_encoded(".png", PIXELS[:8, :16]), PINNED_PNG_SHA256),
        (PINNED_JPEG, PINNED_JPEG_SHA256),
    ],
    ids=["png", "jpeg"],
)
def test_png_and_jpeg_decode_to_the_same_pixels_as_before(
    legacy_client, fake_stat, opencv_decode_calls, data, expected_sha256
):
    client, decoded = _client(legacy_client, fake_stat)

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(data).decode()}
    )

    assert response.status_code == 200, response.text
    assert len(decoded) == 1
    digest = hashlib.sha256(np.ascontiguousarray(decoded[0]).tobytes()).hexdigest()
    assert digest == expected_sha256
    assert opencv_decode_calls == []


@pytest.mark.parametrize("image_format", ["pbm", "pfm", "radiance hdr"])
@pytest.mark.parametrize("width, height", [(1 << 20 | 1, 1), (1, 1 << 20 | 1)])
def test_side_longer_than_opencv_reads_is_refused_before_opencv(
    legacy_client,
    fake_stat,
    monkeypatch,
    opencv_decode_calls,
    image_format,
    width,
    height,
):
    monkeypatch.setattr(manager_configuration, "INFERENCE_DECODE_MAX_MEGAPIXELS", 0.0)
    client, decoded = _client(legacy_client, fake_stat)
    forged = _forged_header(image_format, width, height)

    response = _post_image(
        client, {"type": "base64", "value": base64.b64encode(forged).decode()}
    )

    assert response.status_code == 400
    assert response.json() == {"message": PREFIX + "Malformed base64 input image."}
    assert decoded == []
    assert opencv_decode_calls == []


def test_grayscale_image_kept_as_stored_has_three_channels():
    data = ENCODED_FORMATS["grayscale pfm"]()
    payload = decode_inline_image(
        {"type": "base64", "value": base64.b64encode(data).decode()},
        ndarray_ok=True,
    )

    kept = keep_image_orientation(payload, ndarray_ok=True)

    assert kept.data.shape == (HEIGHT, WIDTH, 3)
    assert np.array_equal(kept.data, _legacy_decode(data))


@pytest.mark.parametrize(
    "kind, message, model_called",
    [
        ("file", PREFIX + "Could not load image from the local file.", False),
        (
            "base64",
            "Error with model input. Cause: image header could not be read",
            True,
        ),
    ],
)
@pytest.mark.parametrize("image_format", ["ppm", "pfm", "radiance hdr"])
def test_decoded_size_other_than_the_header_size_is_refused(
    legacy_client,
    fake_stat,
    monkeypatch,
    tmp_path,
    kind,
    message,
    model_called,
    image_format,
):
    imdecode = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode", lambda *args: imdecode(*args)[:, 1:])
    gateway, decoded = _decoding_gateway()
    fake_stat["ds/1"] = ("object-detection", "infer")
    client = legacy_client(gateway)

    response = _send(
        kind, ENCODED_FORMATS[image_format](), client, monkeypatch, tmp_path
    )

    assert response.status_code == 400
    assert response.json()["message"] == message
    assert decoded == []
    assert any(call[0] == "infer" for call in gateway.calls) is model_called
