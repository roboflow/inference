"""Transfers of owned, immutable host-side drawing data."""

import numpy as np
import torch


def upload_array(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Upload a host array on the current stream using bounded pinned staging.

    PyTorch owns the pinned copy and tracks its asynchronous transfer before
    reusing the underlying allocation. The caller can reuse the NumPy array.
    """
    host = torch.from_numpy(array)
    if (
        torch.device(device).type != "cuda"
        or not host.numel()
        or array.nbytes > 32 * 1024 * 1024
    ):
        return host.to(device)

    pinned = host.pin_memory()
    result = pinned.to(device, non_blocking=True)

    return result
