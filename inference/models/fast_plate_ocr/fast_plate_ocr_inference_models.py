"""Legacy model-manager adapter for FastPlateOCR license plate readers."""

from time import perf_counter
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch

from inference.core.entities.responses.ocr import OCRInferenceResponse
from inference.core.env import (
    ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
    ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
    API_KEY,
    DISABLED_INFERENCE_MODELS_BACKENDS,
    VALID_INFERENCE_MODELS_BACKENDS,
)
from inference.core.models.auto_model import AutoModel
from inference.core.models.base import Model, PreprocessReturnMetadata
from inference.core.roboflow_api import get_extra_weights_provider_headers
from inference.core.utils.image_utils import load_image_bgr


class InferenceModelsFastPlateOCRAdapter(Model):
    """Serve an ``inference_models`` FastPlateOCR reader in the legacy server.

    Workflows call ``run_tensor_native_inference`` for structured reads; the
    request path returns the plate text only, like the other text-only OCR
    adapters.
    """

    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY

        self.task_type = "ocr"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = list(
            VALID_INFERENCE_MODELS_BACKENDS.difference(
                DISABLED_INFERENCE_MODELS_BACKENDS
            )
        )
        self._model = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            **kwargs,
        )

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Read plate crops with the structured FastPlateOCR output.

        Args:
            images: Plate crops; NumPy crops are BGR and tensors RGB unless
                ``input_color_format`` says otherwise.
            **kwargs: ``recognize_plates`` options, e.g. ``return_region``,
                ``return_confidence``, ``remove_pad_char`` and
                ``input_color_format``.

        Returns:
            One dict per crop with ``result``, ``char_probs``, ``region`` and
            ``region_prob``.
        """
        reads = self._model.recognize_plates(images, **kwargs)

        return reads

    def preprocess(
        self, image: Any, **kwargs
    ) -> Tuple[np.ndarray, PreprocessReturnMetadata]:
        return load_image_bgr(image), PreprocessReturnMetadata({})

    def postprocess(
        self,
        predictions: Tuple[str],
        preprocess_return_metadata: PreprocessReturnMetadata,
        **kwargs,
    ) -> Any:
        return predictions[0]

    def predict(self, image_in: np.ndarray, **kwargs):
        results = self._model.infer(images=image_in, input_color_format="bgr")[0]
        return (results,)

    def infer_from_request(self, request: Any) -> OCRInferenceResponse:
        t1 = perf_counter()
        text = self.infer(**request.model_dump())
        t2 = perf_counter()
        response = OCRInferenceResponse(result=text, time=t2 - t1)
        self._attach_resolved_model_metadata(response)
        return response
