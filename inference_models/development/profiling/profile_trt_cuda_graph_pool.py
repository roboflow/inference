"""Profile one call with several images on a TensorRT model with pooled CUDA graphs.

Loads the model once per ``--graphs-per-shape`` value, sends ``--images`` images
in a single call and reports for each value:

- the median time of the forward pass and of the whole ``infer`` call,
- the time of the first forward pass, which captures the graphs,
- the GPU memory taken by the captured graphs,
- whether the forward outputs are bit-identical to those of the first value.

The first row runs the same forward pass with CUDA graphs disabled.

Example invocation:
    python profile_trt_cuda_graph_pool.py \
        --model-id-or-path rfdetr-nano \
        --images 24 \
        --graphs-per-shape 1 \
        --graphs-per-shape 4 \
        --graphs-per-shape 8
"""

import gc
import statistics
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import click
import cv2
import numpy as np
import torch

from inference_models import AutoModel
from inference_models.models.common.trt import TRTCudaGraphCache

MB = 1024**2


def gpu_used_bytes(device: torch.device) -> int:
    free, total = torch.cuda.mem_get_info(device)
    used = total - free

    return used


def load_images(
    image_path: Optional[Path],
    *,
    count: int,
    size: int,
    seed: int,
) -> List[np.ndarray]:
    """Build distinct images: shifted copies of a photo, or random noise.

    Args:
        image_path: Optional photo to derive every image from.
        count: Number of images to return.
        size: Height and width of each image.
        seed: Seed of the random images used when no photo is given.

    Returns:
        ``count`` different HWC ``uint8`` images.
    """
    if image_path is None:
        rng = np.random.default_rng(seed)
        images = [
            rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            for _ in range(count)
        ]
        return images

    photo = cv2.imread(str(image_path))
    if photo is None:
        raise click.ClickException(f"Could not read image: {image_path}")

    photo = cv2.resize(photo, (size, size))
    step = max(size // count, 1)
    images = [
        np.ascontiguousarray(np.roll(photo, shift=(i * step, i * step), axis=(0, 1)))
        for i in range(count)
    ]

    return images


def median_ms(operation: Callable[[], object], *, cycles: int, warmup: int) -> float:
    for _ in range(warmup):
        operation()
    timings = []
    for _ in range(cycles):
        torch.cuda.synchronize()
        start = time.perf_counter()
        operation()
        timings.append((time.perf_counter() - start) * 1e3)
    median = statistics.median(timings)

    return median


def as_tuple(model_results: object) -> Tuple[torch.Tensor, ...]:
    if isinstance(model_results, torch.Tensor):
        return (model_results,)

    results = tuple(model_results)

    return results


def profile_setting(
    model_id_or_path: str,
    *,
    device: torch.device,
    images: List[np.ndarray],
    graphs_per_shape: int,
    with_graphs_disabled: bool,
    cycles: int,
    warmup: int,
) -> Tuple[List[tuple], Tuple[torch.Tensor, ...]]:
    """Measure one ``graphs_per_shape`` value on a freshly loaded model.

    Args:
        model_id_or_path: Model id or TensorRT model package directory.
        device: CUDA device to load the model on.
        images: Images sent together in each call.
        graphs_per_shape: Number of CUDA graphs the cache keeps per shape.
        with_graphs_disabled: Whether to also time the forward pass without graphs.
        cycles: Number of timed calls.
        warmup: Number of calls made before timing.

    Returns:
        Report rows (name, forward ms, infer ms, first forward ms, graphs MiB,
        identical) and the forward outputs of the model.
    """
    cache = TRTCudaGraphCache(capacity=16, graphs_per_shape=graphs_per_shape)
    model = AutoModel.from_pretrained(
        model_id_or_path=model_id_or_path,
        device=device,
        trt_cuda_graph_cache=cache,
    )
    pre_processed, _ = model.pre_process(images)
    torch.cuda.synchronize()
    rows = []

    if with_graphs_disabled:
        no_graphs_ms = median_ms(
            lambda: model.forward(pre_processed, disable_cuda_graphs=True),
            cycles=cycles,
            warmup=warmup,
        )
        rows.append(("no CUDA graphs", no_graphs_ms, None, None, None, None))

    gc.collect()
    torch.cuda.synchronize()
    gpu_before = gpu_used_bytes(device)
    start = time.perf_counter()
    model.forward(pre_processed)
    first_forward_ms = (time.perf_counter() - start) * 1e3
    graphs_mb = (gpu_used_bytes(device) - gpu_before) / MB

    forward_ms = median_ms(
        lambda: model.forward(pre_processed),
        cycles=cycles,
        warmup=warmup,
    )
    infer_ms = median_ms(
        lambda: model.infer(images),
        cycles=cycles,
        warmup=warmup,
    )
    results = as_tuple(model.forward(pre_processed))
    rows.append(
        (
            f"{graphs_per_shape} graph(s) per shape",
            forward_ms,
            infer_ms,
            first_forward_ms,
            graphs_mb,
            None,
        )
    )

    return rows, results


@click.command()
@click.option(
    "--model-id-or-path",
    type=str,
    default="rfdetr-nano",
    show_default=True,
    help="Model id or TensorRT model package directory.",
)
@click.option(
    "--device",
    type=str,
    default="cuda:0",
    show_default=True,
)
@click.option(
    "--images",
    "images_count",
    type=click.IntRange(
        min=1,
    ),
    default=24,
    show_default=True,
    help="Number of images sent in one call.",
)
@click.option(
    "--image-size",
    type=click.IntRange(
        min=1,
    ),
    default=768,
    show_default=True,
)
@click.option(
    "--image-path",
    type=click.Path(
        exists=True,
        dir_okay=False,
        path_type=Path,
    ),
    default=None,
    help="Photo to derive the images from. Random noise when omitted.",
)
@click.option(
    "--graphs-per-shape",
    "graphs_per_shape_values",
    type=click.IntRange(
        min=1,
    ),
    multiple=True,
    default=(1, 2, 4, 8),
    show_default=True,
)
@click.option(
    "--cycles",
    type=click.IntRange(
        min=1,
    ),
    default=200,
    show_default=True,
)
@click.option(
    "--warmup",
    type=click.IntRange(
        min=0,
    ),
    default=30,
    show_default=True,
)
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
)
def main(
    model_id_or_path: str,
    device: str,
    images_count: int,
    image_size: int,
    image_path: Optional[Path],
    graphs_per_shape_values: Tuple[int, ...],
    cycles: int,
    warmup: int,
    seed: int,
) -> None:
    torch_device = torch.device(device)
    images = load_images(image_path, count=images_count, size=image_size, seed=seed)
    reference_results = None
    rows = []

    for graphs_per_shape in graphs_per_shape_values:
        setting_rows, results = profile_setting(
            model_id_or_path,
            device=torch_device,
            images=images,
            graphs_per_shape=graphs_per_shape,
            with_graphs_disabled=not rows,
            cycles=cycles,
            warmup=warmup,
        )
        if reference_results is None:
            reference_results = results
        identical = all(
            torch.equal(result, reference)
            for result, reference in zip(results, reference_results)
        )
        rows.extend(setting_rows[:-1])
        rows.append((*setting_rows[-1][:-1], identical))

        gc.collect()
        torch.cuda.empty_cache()

    click.echo(f"GPU: {torch.cuda.get_device_name(torch_device)}")
    click.echo(f"Images per call: {images_count} ({image_size}x{image_size})")
    click.echo(
        f"{'setting':<24}{'forward ms':>12}{'infer ms':>10}"
        f"{'first ms':>10}{'graphs MiB':>12}{'identical':>11}"
    )
    for name, forward_ms, infer_ms, first_forward_ms, graphs_mb, identical in rows:
        click.echo(
            f"{name:<24}{forward_ms:>12.2f}{_cell(infer_ms, 10)}"
            f"{_cell(first_forward_ms, 10)}{_cell(graphs_mb, 12)}"
            f"{'-' if identical is None else str(identical):>11}"
        )


def _cell(value: Optional[float], width: int) -> str:
    text = "-" if value is None else f"{value:.2f}"
    cell = f"{text:>{width}}"

    return cell


if __name__ == "__main__":
    main()
