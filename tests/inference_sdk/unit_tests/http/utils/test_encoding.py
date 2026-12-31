import base64
from io import BytesIO
from typing import Optional, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image, ImageChops

from inference_sdk.http.errors import EncodingError
from inference_sdk.http.utils.encoding import (
    bytes_to_opencv_image,
    bytes_to_pillow_image,
    encode_base_64,
    numpy_array_to_base64_jpeg,
    pillow_image_to_base64_jpeg,
)


def test_numpy_array_to_base64_jpeg() -> None:
    # given
    image = np.zeros((128, 128, 3), dtype=np.uint8)

    # when
    encoded_image = numpy_array_to_base64_jpeg(image=image)
    decoded_image = base64.b64decode(encoded_image)
    bytes_array = np.frombuffer(decoded_image, dtype=np.uint8)
    recovered_image = cv2.imdecode(bytes_array, cv2.IMREAD_UNCHANGED)

    # then
    assert image.shape == recovered_image.shape
    assert (image == recovered_image).all()


def test_numpy_array_to_base64_jpeg_preserves_encoded_bytes() -> None:
    image = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)[:, ::2]
    image.setflags(write=False)
    _, jpeg = cv2.imencode(".jpg", image)

    assert numpy_array_to_base64_jpeg(image) == base64.b64encode(jpeg.tobytes()).decode(
        "utf-8"
    )


@pytest.mark.parametrize("shape", [(16, 16), (16, 16, 3)])
def test_numpy_array_to_base64_jpeg_scales_unsigned_16_bit_images(
    shape: Tuple[int, ...],
) -> None:
    # given
    image = np.full(shape, 40000, dtype=np.uint16)

    # when
    encoded_image = numpy_array_to_base64_jpeg(image=image)
    bytes_array = np.frombuffer(base64.b64decode(encoded_image), dtype=np.uint8)
    recovered_image = cv2.imdecode(bytes_array, cv2.IMREAD_UNCHANGED)

    # then
    assert recovered_image.dtype == np.uint8
    assert recovered_image.shape == shape
    assert abs(int(recovered_image.mean()) - (40000 >> 8)) <= 2


def test_pillow_image_to_base64_jpeg() -> None:
    # given
    image = Image.new(mode="RGB", size=(128, 128), color=(0, 0, 0))

    # when
    encoded_image = pillow_image_to_base64_jpeg(image=image)
    decoded_image = base64.b64decode(encoded_image)
    recovered_image = Image.open(BytesIO(decoded_image))

    # then
    assert image.size == recovered_image.size
    difference = ImageChops.difference(image, recovered_image)
    assert difference.getbbox() is None


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "PA"])
def test_pillow_image_to_base64_jpeg_when_mode_not_supported_by_jpeg(
    mode: str,
) -> None:
    # given
    image = Image.new(mode="RGB", size=(128, 128), color=(255, 0, 0)).convert(mode)

    # when
    encoded_image = pillow_image_to_base64_jpeg(image=image)
    decoded_image = base64.b64decode(encoded_image)
    recovered_image = Image.open(BytesIO(decoded_image))

    # then
    assert recovered_image.format == "JPEG"
    assert recovered_image.mode == "RGB"
    assert image.size == recovered_image.size


def test_pillow_image_to_base64_jpeg_scales_unsigned_16_bit_images() -> None:
    # given
    array = np.full((16, 16), 40000, dtype=np.uint16)
    image = Image.fromarray(array)
    assert image.mode == "I;16"

    # when
    encoded_image = pillow_image_to_base64_jpeg(image=image)
    recovered_image = Image.open(BytesIO(base64.b64decode(encoded_image)))

    # then
    assert recovered_image.format == "JPEG"
    assert recovered_image.mode == "L"
    assert abs(int(np.asarray(recovered_image).mean()) - (40000 >> 8)) <= 2


def test_encode_base_64() -> None:
    # given
    payload = b"""
    My name is Maximus Decimus Meridius, commander of the Armies of the North, General of the Felix Legions
    and loyal servant to the true emperor, Marcus Aurelius. Father to a murdered son. Husband to a 
    murdered wife. And I will have my vengeance, in this life or the next.
    """

    # when
    encoded_payload = encode_base_64(payload=payload)
    decoded_payload = base64.b64decode(encoded_payload)

    # then
    assert decoded_payload == payload


@pytest.mark.parametrize("encoding", [".jpg", ".png"])
def test_bytes_to_opencv_image_when_bytes_represent_image(encoding: str) -> None:
    # given
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    _, encoded_image = cv2.imencode(encoding, image)

    # when
    recovered_image = bytes_to_opencv_image(payload=np.array(encoded_image).tobytes())

    # then
    assert image.shape == recovered_image.shape
    assert (image == recovered_image).all()


def test_bytes_to_opencv_image_when_bytes_do_not_represent_image() -> None:
    # given
    payload = b"For sure not an image :)"

    # when
    with pytest.raises(EncodingError):
        _ = bytes_to_opencv_image(payload=payload)


@pytest.mark.parametrize("encoding", ["PNG", "JPEG"])
def test_bytes_to_pillow_image_when_bytes_represent_image(
    encoding: Optional[str],
) -> None:
    # given
    image = Image.new(mode="RGB", size=(128, 128), color=(0, 0, 0))
    with BytesIO() as buffer:
        image.save(buffer, format=encoding)
        payload = buffer.getvalue()

    # when
    recovered_image = bytes_to_pillow_image(payload=payload)

    # then
    assert image.size == recovered_image.size
    difference = ImageChops.difference(image, recovered_image)
    assert difference.getbbox() is None


def test_bytes_to_pillow_image_when_bytes_do_not_represent_image() -> None:
    # given
    payload = b"For sure not an image :)"

    # when
    with pytest.raises(EncodingError):
        _ = bytes_to_pillow_image(payload=payload)
