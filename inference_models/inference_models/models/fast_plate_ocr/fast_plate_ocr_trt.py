import threading
from pathlib import Path
from threading import Lock
from typing import List, Optional

import numpy as np
import torch

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.errors import (
    CorruptedModelPackageError,
    MissingDependencyError,
    ModelRuntimeError,
)
from inference_models.models.common.cuda import (
    use_cuda_context,
    use_primary_cuda_context,
)
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.roboflow.model_packages import (
    TRTConfig,
    parse_trt_config,
)
from inference_models.models.common.trt import (
    TRTCudaGraphCache,
    establish_trt_cuda_graph_cache,
    get_trt_engine_inputs_and_outputs,
    infer_from_trt_engine,
    load_trt_model,
)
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

try:
    try:
        import tensorrt as trt
    except ImportError:
        import tensorrt_lean as trt
except ImportError as import_error:
    raise MissingDependencyError(
        message="Running FastPlateOCR with TRT backend requires tensorrt installation, which is brought with "
        "`trt-*` extras of `inference-models` library. If you see this error running locally, "
        "please follow our installation guide: https://inference-models.roboflow.com/getting-started/installation/",
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error

try:
    import pycuda.driver as cuda
except ImportError as import_error:
    raise MissingDependencyError(
        message="Running FastPlateOCR with TRT backend requires pycuda installation, which is brought with "
        "`trt-*` extras of `inference-models` library. If you see this error running locally, "
        "please follow our installation guide: https://inference-models.roboflow.com/getting-started/installation/",
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error

FAST_PLATE_OCR_TRT_ENGINE_FILE = "engine.plan"
FAST_PLATE_OCR_TRT_CONFIG_FILE = "trt_config.json"
_CORRUPTED_PACKAGE_URL = "https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror"


class FastPlateOCRTRT(FastPlateOCRModel):
    """FastPlateOCR license plate recognizer running a native TensorRT engine.

    Pre-processing and decoding are shared with ``FastPlateOCROnnx``; only the
    forward pass differs. Inputs are cropped plates.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: torch.device = DEFAULT_DEVICE,
        engine_host_code_allowed: bool = False,
        trt_cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
        default_trt_cuda_graph_cache_size: int = 8,
        **kwargs,
    ) -> "FastPlateOCRTRT":
        """Load ``engine.plan`` and ``plate_config.yaml`` from a model package.

        Batch limits come from an optional ``trt_config.json``; without it they
        are read from the engine's first optimization profile.

        Args:
            model_name_or_path: Directory holding the flat model package.
            device: CUDA device to run on.
            engine_host_code_allowed: Allow engines that execute host code.
            trt_cuda_graph_cache: Shared CUDA graph cache, if any.
            default_trt_cuda_graph_cache_size: Size of the cache created when
                ``trt_cuda_graph_cache`` is not given.
            **kwargs: Ignored.

        Returns:
            Loaded model.

        Raises:
            ModelRuntimeError: If ``device`` is not a CUDA device.
            CorruptedModelPackageError: If package files are missing or inconsistent.
        """
        if device.type != "cuda":
            raise ModelRuntimeError(
                message=f"TRT engine only runs on CUDA device - {device} device detected.",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        model_package_content = get_model_package_contents(
            model_package_dir=model_name_or_path,
            elements=[FAST_PLATE_OCR_TRT_ENGINE_FILE, PLATE_CONFIG_FILE],
        )
        config = load_plate_config(model_package_content[PLATE_CONFIG_FILE])
        trt_config_path = Path(model_name_or_path) / FAST_PLATE_OCR_TRT_CONFIG_FILE
        cuda.init()
        cuda_device = cuda.Device(device.index or 0)
        with use_primary_cuda_context(cuda_device=cuda_device) as cuda_context:
            engine = load_trt_model(
                model_path=model_package_content[FAST_PLATE_OCR_TRT_ENGINE_FILE],
                engine_host_code_allowed=engine_host_code_allowed,
            )
            execution_context = engine.create_execution_context()
        inputs, outputs = get_trt_engine_inputs_and_outputs(engine=engine)
        if len(inputs) != 1:
            raise CorruptedModelPackageError(
                message=f"FastPlateOCR expects a single model input, found {len(inputs)}.",
                help_url=_CORRUPTED_PACKAGE_URL,
            )
        input_name = inputs[0]
        plate_output_name, region_output_name = select_output_names(
            outputs, config=config
        )
        validate_io_shapes(
            tuple(engine.get_tensor_shape(input_name)),
            tuple(engine.get_tensor_shape(plate_output_name)),
            (
                tuple(engine.get_tensor_shape(region_output_name))
                if region_output_name
                else None
            ),
            config=config,
        )
        if trt_config_path.is_file():
            trt_config = parse_trt_config(config_path=str(trt_config_path))
        else:
            trt_config = trt_config_from_engine_profile(engine, input_name=input_name)
        trt_cuda_graph_cache = establish_trt_cuda_graph_cache(
            default_cuda_graph_cache_size=default_trt_cuda_graph_cache_size,
            cuda_graph_cache=trt_cuda_graph_cache,
        )
        model = cls(
            engine=engine,
            input_name=input_name,
            input_dtype=trt_input_dtype_to_torch(engine.get_tensor_dtype(input_name)),
            output_names=outputs,
            plate_output_name=plate_output_name,
            region_output_name=region_output_name,
            config=config,
            trt_config=trt_config,
            device=device,
            cuda_context=cuda_context,
            execution_context=execution_context,
            trt_cuda_graph_cache=trt_cuda_graph_cache,
        )
        return model

    def __init__(
        self,
        engine: trt.ICudaEngine,
        input_name: str,
        input_dtype: torch.dtype,
        output_names: List[str],
        plate_output_name: str,
        region_output_name: Optional[str],
        config: FastPlateOCRConfig,
        trt_config: TRTConfig,
        device: torch.device,
        cuda_context: cuda.Context,
        execution_context: trt.IExecutionContext,
        trt_cuda_graph_cache: Optional[TRTCudaGraphCache],
    ):
        self._engine = engine
        self._input_name = input_name
        self._input_dtype = input_dtype
        # TensorRT needs an address for every engine output, including a region
        # head that is not decoded because the plate config has no labels.
        self._output_names = list(output_names)
        self._plate_output_name = plate_output_name
        self._region_output_name = region_output_name
        self._config = config
        self._trt_config = trt_config
        self._device = device
        self._cuda_context = cuda_context
        self._execution_context = execution_context
        self._trt_cuda_graph_cache = trt_cuda_graph_cache
        self._lock = Lock()
        self._inference_stream = torch.cuda.Stream(device=self._device)
        self._thread_local_storage = threading.local()

    def _batch_to_device(self, batch: np.ndarray) -> torch.Tensor:
        stream = self._pre_process_stream
        with torch.cuda.stream(stream):
            model_input = torch.from_numpy(batch).to(self._device)
            model_input = model_input.to(dtype=self._input_dtype).contiguous()
        stream.synchronize()
        return model_input

    def forward(
        self,
        pre_processed_images: torch.Tensor,
        disable_cuda_graphs: bool = False,
        **kwargs,
    ) -> FastPlateOCRRawOutput:
        """Run the engine and select the plate and region heads by name.

        Args:
            pre_processed_images: NHWC batch from ``pre_process``.
            disable_cuda_graphs: Run without the CUDA graph cache.
            **kwargs: Ignored.

        Returns:
            Raw plate and region heads, synchronized and safe to read on any stream.
        """
        if pre_processed_images.shape[0] == 0:
            return empty_raw_output(
                self._config, has_region=self.has_region_head, device=self._device
            )

        cache = self._trt_cuda_graph_cache if not disable_cuda_graphs else None
        with self._lock:
            with use_cuda_context(context=self._cuda_context):
                results = infer_from_trt_engine(
                    pre_processed_images=pre_processed_images,
                    trt_config=self._trt_config,
                    engine=self._engine,
                    context=self._execution_context,
                    device=self._device,
                    input_name=self._input_name,
                    outputs=self._output_names,
                    stream=self._inference_stream,
                    trt_cuda_graph_cache=cache,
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

    @property
    def _pre_process_stream(self) -> torch.cuda.Stream:
        if not hasattr(self._thread_local_storage, "pre_process_stream"):
            self._thread_local_storage.pre_process_stream = torch.cuda.Stream(
                device=self._device
            )
        return self._thread_local_storage.pre_process_stream


def trt_config_from_engine_profile(
    engine: trt.ICudaEngine,
    *,
    input_name: str,
) -> TRTConfig:
    """Derive batch limits from the engine when no ``trt_config.json`` is shipped.

    Args:
        engine: Deserialized TensorRT engine.
        input_name: Name of the engine's image input.

    Returns:
        Static batch size for static engines, otherwise the min/opt/max batch
        sizes of optimization profile 0.

    Raises:
        CorruptedModelPackageError: If the engine reports no usable batch limits.
    """
    input_shape = tuple(engine.get_tensor_shape(input_name))
    if input_shape and input_shape[0] > 0:
        static_config = TRTConfig(
            static_batch_size=int(input_shape[0]),
            dynamic_batch_size_min=None,
            dynamic_batch_size_opt=None,
            dynamic_batch_size_max=None,
        )
        return static_config

    try:
        min_shape, opt_shape, max_shape = engine.get_tensor_profile_shape(input_name, 0)
        dynamic_config = TRTConfig(
            static_batch_size=None,
            dynamic_batch_size_min=int(min_shape[0]),
            dynamic_batch_size_opt=int(opt_shape[0]),
            dynamic_batch_size_max=int(max_shape[0]),
        )
    except Exception as error:
        raise CorruptedModelPackageError(
            message="FastPlateOCR TRT package has no trt_config.json and the engine "
            f"does not report a batch optimization profile: {error}",
            help_url=_CORRUPTED_PACKAGE_URL,
        ) from error
    if (
        not 0
        < dynamic_config.dynamic_batch_size_min
        <= (dynamic_config.dynamic_batch_size_max)
    ):
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR TRT engine reports invalid batch limits {dynamic_config}.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    return dynamic_config


def trt_input_dtype_to_torch(trt_dtype: "trt.DataType") -> torch.dtype:
    """Map the engine's image input dtype to the torch dtype fed to it.

    The stock graph takes ``uint8`` and normalizes inside the network; engines
    built with a float input receive the same pixel values cast to float.

    Args:
        trt_dtype: TensorRT dtype of the engine input.

    Returns:
        Matching torch dtype.

    Raises:
        CorruptedModelPackageError: If the dtype cannot carry pixel values.
    """
    supported_dtypes = {
        getattr(trt.DataType, "UINT8", None): torch.uint8,
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
    }
    if trt_dtype is None or trt_dtype not in supported_dtypes:
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR TRT engine input has unsupported dtype {trt_dtype}.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    return supported_dtypes[trt_dtype]
