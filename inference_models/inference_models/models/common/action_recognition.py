"""Frame storage transforms shared by action models and workflow proxies."""

from dataclasses import dataclass
from functools import cached_property
from typing import Union

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from inference_models.errors import ModelInputError


@dataclass(frozen=True)
class DirectSquareResize:
    """Resize RGB frames before storage using the model's recorded parameters.

    Only the parameters travel in model-manager metadata. The torchvision
    transform is built once where the frames are buffered.
    """

    side: int
    antialias: bool

    @cached_property
    def _resize(self) -> v2.Resize:
        return v2.Resize((self.side, self.side), antialias=self.antialias)

    def __call__(self, frame: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        if isinstance(frame, torch.Tensor):
            if frame.dtype != torch.uint8 or frame.ndim != 3 or frame.shape[0] != 3:
                raise ModelInputError("V-JEPA expects RGB uint8 frames")
            frame = frame.detach().cpu().permute(1, 2, 0).numpy()
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ModelInputError("V-JEPA expects RGB uint8 frames")

        if frame.shape[:2] == (self.side, self.side):
            prepared = frame
        else:
            prepared = np.array(self._resize(Image.fromarray(frame)))

        return prepared
