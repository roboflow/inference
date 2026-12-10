from threading import Lock
from typing import List, Optional, Union

import torch

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.errors import (
    CorruptedModelPackageError,
    EnvironmentConfigurationError,
    MissingDependencyError,
)
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.onnx import (
    align_device_with_onnx_session,
    create_onnx_inference_session,
    run_onnx_session_with_batch_size_limit,
    set_onnx_execution_provider_defaults,
)
from inference_models.models.fast_plate_ocr import DEFAULT_QUANTIZATION
from inference_models.models.fast_plate_ocr.fast_plate_ocr_common import (
    PLATE_CONFIG_FILE,
    FastPlateOCRConfig,
    FastPlateOCRModel,
    FastPlateOCRRawOutput,
    empty_raw_output,
    load_plate_config,
    select_output_names,
    validate_io_shapes,
)
from inference_models.utils.onnx_introspection import (
    get_selected_onnx_execution_providers,
)
from inference_models.weights_providers.entities import Quantization

try:
    import onnxruntime
except ImportError as import_error:
    raise MissingDependencyError(
        message=(
            "Running FastPlateOCR with ONNX backend requires onnxruntime installation, "
            "which is brought with `onnx-*` extras of `inference-models` library."
        ),
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error

FAST_PLATE_OCR_ONNX_MODEL_FILE = "weights.onnx"
DEFAULT_MAX_BATCH_SIZE = 32


class FastPlateOCROnnx(FastPlateOCRModel):
    """FastPlateOCR license plate recognizer running through ONNX Runtime.

    Inputs are cropped plates; the model does not localize plates by itself.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        onnx_execution_providers: Optional[List[Union[str, tuple]]] = None,
        default_onnx_trt_options: bool = True,
        device: torch.device = DEFAULT_DEVICE,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        **kwargs,
    ) -> "FastPlateOCROnnx":
        """Load ``weights.onnx`` and ``plate_config.yaml`` from a model package.

        Args:
            model_name_or_path: Directory holding the flat model package.
            onnx_execution_providers: ONNX Runtime providers in priority order.
                Defaults to ``ONNXRUNTIME_EXECUTION_PROVIDERS``.
            default_onnx_trt_options: Apply default TensorRT provider options,
                which keep the model's FP32 default (``trt_fp16_enable=False``).
                Options passed with a provider tuple are used unchanged.
            device: Device for model inputs and outputs.
            max_batch_size: Largest batch sent to ONNX Runtime in one run.
            **kwargs: Ignored.

        Returns:
            Loaded model.

        Raises:
            EnvironmentConfigurationError: If no execution provider is selected.
            CorruptedModelPackageError: If package files are missing or inconsistent.
        """
        if onnx_execution_providers is None:
            onnx_execution_providers = get_selected_onnx_execution_providers()
        if not onnx_execution_providers:
            raise EnvironmentConfigurationError(
                message=(
                    "Could not initialize FastPlateOCR - ONNX backend requires an "
                    "execution provider, either explicitly in `from_pretrained(...)` "
                    "or via `ONNXRUNTIME_EXECUTION_PROVIDERS`."
                ),
                help_url="https://inference-models.roboflow.com/errors/runtime-environment/#environmentconfigurationerror",
            )
        onnx_execution_providers = set_onnx_execution_provider_defaults(
            providers=onnx_execution_providers,
            model_package_path=model_name_or_path,
            device=device,
            enable_fp16=DEFAULT_QUANTIZATION is Quantization.FP16,
            default_onnx_trt_options=default_onnx_trt_options,
        )
        model_package_content = get_model_package_contents(
            model_package_dir=model_name_or_path,
            elements=[FAST_PLATE_OCR_ONNX_MODEL_FILE, PLATE_CONFIG_FILE],
        )
        config = load_plate_config(model_package_content[PLATE_CONFIG_FILE])
        session = create_onnx_inference_session(
            model_path=model_package_content[FAST_PLATE_OCR_ONNX_MODEL_FILE],
            providers=onnx_execution_providers,
        )
        device = align_device_with_onnx_session(session=session, device=device)
        model = cls(
            session=session,
            config=config,
            device=device,
            max_batch_size=max_batch_size,
        )
        return model

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        config: FastPlateOCRConfig,
        device: torch.device,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ):
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise CorruptedModelPackageError(
                message=f"FastPlateOCR expects a single model input, found {len(inputs)}.",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
            )
        outputs = {output.name: output for output in session.get_outputs()}
        output_names = list(outputs)
        plate_output_name, region_output_name = select_output_names(
            output_names, config=config
        )
        validate_io_shapes(
            inputs[0].shape,
            outputs[plate_output_name].shape,
            outputs[region_output_name].shape if region_output_name else None,
            config=config,
        )
        self._session = session
        self._input_name = inputs[0].name
        self._output_names = output_names
        self._plate_output_name = plate_output_name
        self._region_output_name = region_output_name
        self._config = config
        self._device = device
        self._max_batch_size = max_batch_size
        self._session_thread_lock = Lock()

    def forward(
        self, pre_processed_images: torch.Tensor, **kwargs
    ) -> FastPlateOCRRawOutput:
        """Run the graph and select the plate and region heads by name.

        Args:
            pre_processed_images: ``uint8`` NHWC batch from ``pre_process``.
            **kwargs: Ignored.

        Returns:
            Raw plate and region heads.
        """
        if pre_processed_images.shape[0] == 0:
            return empty_raw_output(
                self._config, has_region=self.has_region_head, device=self._device
            )

        with self._session_thread_lock:
            results = run_onnx_session_with_batch_size_limit(
                session=self._session,
                inputs={self._input_name: pre_processed_images},
                max_batch_size=self._max_batch_size,
            )
        named_results = dict(zip(self._output_names, results))
        raw_output = FastPlateOCRRawOutput(
            plate=named_results[self._plate_output_name],
            region=(
                named_results[self._region_output_name]
                if self._region_output_name
                else None
            ),
        )
        return raw_output
