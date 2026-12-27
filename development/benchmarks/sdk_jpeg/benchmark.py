"""Measure SDK request preparation for local images, optionally with Nytro."""

import argparse
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import cv2
import numpy as np

from inference_sdk.http.utils import encoding, loaders


def copying_encoder(image: np.ndarray) -> str:
    """Reproduce the original SDK's JPEG handoff before the buffer change."""
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    _, jpeg = cv2.imencode(".jpg", image)
    return encoding.encode_base_64(np.array(jpeg).tobytes())


def prepare(images: list, encoder: Callable) -> list:
    """Prepare the images through the SDK loader with the selected encoder."""
    with patch.object(loaders, "numpy_array_to_base64_jpeg", encoder):
        return loaders.load_static_inference_input(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--nytro", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    images = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in args.images]
    if any(image is None for image in images):
        parser.error("Could not decode one or more images")

    encoders = {
        "copies": copying_encoder,
        "direct": encoding.numpy_array_to_base64_jpeg,
    }
    if args.nytro:
        from rf_nytro_uint16 import high_bytes

        if sys.byteorder != "little" or any(
            im.dtype != np.uint16 or not im.flags.c_contiguous or im.size > 100_000_000
            for im in images
        ):
            parser.error(
                "Native comparison requires contiguous little-endian uint16 inputs up to 100M samples"
            )

        def native_encoder(image: np.ndarray) -> str:
            converted = np.empty(image.shape, dtype=np.uint8)
            high_bytes(image.reshape(-1).view(np.uint8), converted.reshape(-1))
            return encoding.numpy_array_to_base64_jpeg(converted)

        encoders = {
            "direct": encoding.numpy_array_to_base64_jpeg,
            "nytro": native_encoder,
        }

    expected = prepare(images, copying_encoder)
    print("pair,variant,ms_per_batch,peak_traced_bytes")
    for pair in range(-2, 20):
        names = list(encoders)
        if pair % 2:
            names.reverse()
        for name in names:
            with patch.object(loaders, "numpy_array_to_base64_jpeg", encoders[name]):
                assert loaders.load_static_inference_input(images) == expected
                start = time.perf_counter_ns()
                for _ in range(8):
                    loaders.load_static_inference_input(images)
                elapsed_ms = (time.perf_counter_ns() - start) / 8e6
                if pair >= 0:
                    tracemalloc.start()
                    loaders.load_static_inference_input(images)
                    peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                    print(f"{pair},{name},{elapsed_ms:.6f},{peak}")


if __name__ == "__main__":
    main()
