"""Native RF-DETR OBB ONNX consumer. Angles are clockwise image-space radians."""

from typing import Dict, List, Tuple

import numpy as np

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.models.base.object_detection import (
    ObjectDetectionModelWithOrientedBoxes,
    OrientedDetections,
)
from inference_models.models.common.onnx import (
    create_onnx_inference_session,
    set_onnx_execution_provider_defaults,
)
from inference_models.models.common.roboflow.model_packages import (
    ImagePreProcessing,
    NetworkInputDefinition,
)
from inference_models.models.rfdetr.rfdetr_oriented_object_detection_common import (
    OUTPUT_NAMES,
    OrientedPreprocessingMetadata,
    check_model_input,
    check_output_shapes,
    load_oriented_package,
    post_process_predictions,
    pre_process_images,
)
from inference_models.utils.onnx_introspection import (
    get_selected_onnx_execution_providers,
)

# Execution providers the native OBB graph runs on. OpenVINO and CoreML have not been validated with it.
SUPPORTED_EXECUTION_PROVIDERS = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)


class RFDetrForOrientedObjectDetectionONNX(
    ObjectDetectionModelWithOrientedBoxes[
        np.ndarray,
        List[OrientedPreprocessingMetadata],
        Tuple[np.ndarray, np.ndarray, np.ndarray],
    ]
):
    """Run the three-output native OBB artifact with ONNX Runtime on TensorRT, CUDA or CPU."""

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **kwargs):
        """Load a standard RF-DETR package with its frozen class heading policy.

        Args:
            model_name_or_path: Local package directory with standard RF-DETR ONNX files.
            **kwargs: Shared loader options. onnx_execution_providers (TensorRT, CUDA and/or CPU; default: the
                environment's ONNXRUNTIME_EXECUTION_PROVIDERS among those), device and default_onnx_trt_options
                as for other ONNX models.

        Returns:
            Initialized native model.

        Raises:
            ValueError: For unsupported backend, malformed outputs or a missing class heading policy.
        """
        maximum = kwargs.get("rf_detr_max_input_resolution")
        package = load_oriented_package(
            model_name_or_path,
            weights_files=["weights.onnx"],
            max_input_resolution=maximum,
        )
        providers = kwargs.get("onnx_execution_providers")
        if providers is None:
            providers = get_selected_onnx_execution_providers()
        providers = [
            provider
            for provider in providers
            if (provider[0] if isinstance(provider, tuple) else provider)
            in SUPPORTED_EXECUTION_PROVIDERS
        ]
        if not providers:
            raise ValueError(
                "Native OBB runs on TensorrtExecutionProvider, CUDAExecutionProvider or CPUExecutionProvider; "
                "none of them is selected"
            )
        providers = set_onnx_execution_provider_defaults(
            providers=providers,
            model_package_path=model_name_or_path,
            device=kwargs.get("device") or DEFAULT_DEVICE,
            default_onnx_trt_options=kwargs.get("default_onnx_trt_options", True),
        )
        session = create_onnx_inference_session(
            model_path=package.files["weights.onnx"], providers=providers
        )
        model = cls(
            session=session,
            class_heading=package.class_heading,
            class_names=package.class_names,
            output_indices=package.output_indices,
            image_pre_processing=package.inference_config.image_pre_processing,
            network_input=package.inference_config.network_input,
        )
        check_model_input(package, model.resolution, maximum)
        return model

    def __init__(
        self,
        *,
        session,
        class_heading: Dict[str, bool],
        class_names: List[str],
        output_indices: List[int],
        image_pre_processing: ImagePreProcessing,
        network_input: NetworkInputDefinition,
    ):
        inputs = session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError("OBB ONNX must have one BCHW image input")
        shape = inputs[0].shape
        if not isinstance(shape[2], int) or shape[2] != shape[3]:
            raise ValueError("OBB ONNX requires a static square input size")
        check_output_shapes(
            {o.name: tuple(o.shape) for o in session.get_outputs()}, output_indices
        )
        self._class_heading = class_heading
        self._class_names = class_names
        self._output_indices = output_indices
        self._image_pre_processing = image_pre_processing
        self._resize_mode = network_input.resize_mode
        self._padding_value = network_input.padding_value
        self.resolution = shape[2]
        self._session = session
        self._input_name = inputs[0].name
        self._input_batch_size = shape[0]

    @property
    def class_names(self) -> List[str]:
        """Class names after the package's class remapping."""
        return self._class_names

    @property
    def class_heading(self) -> Dict[str, bool]:
        """Class name -> whether the class has a front; frozen at training.

        Specific to this model family, so not part of the base class. Every result carries the same table in
        ``image_metadata["class_heading"]``.
        """
        return self._class_heading

    def pre_process(
        self, images, **kwargs
    ) -> Tuple[np.ndarray, List[OrientedPreprocessingMetadata]]:
        """Resize and normalize images as in training.

        Args:
            images: uint8 HWC NumPy images (BGR, as cv2 reads them) or CHW tensors (RGB); lists/batches accepted.
            **kwargs: input_color_format ("rgb" or "bgr") overrides that default channel order;
                pre_processing_overrides.

        Returns:
            Float32 BCHW array and per-image inverse transform metadata.
        """
        return pre_process_images(
            images=images,
            image_pre_processing=self._image_pre_processing,
            resize_mode=self._resize_mode,
            padding_value=self._padding_value,
            resolution=self.resolution,
            input_color_format=kwargs.get("input_color_format"),
            pre_processing_overrides=kwargs.get("pre_processing_overrides"),
        )

    def post_process(
        self,
        model_results,
        pre_processing_meta: List[OrientedPreprocessingMetadata],
        **kwargs,
    ) -> List[OrientedDetections]:
        """Decode raw outputs into rotated boxes in original-image pixels.

        Args:
            model_results: Raw dets, labels and heading outputs of ``forward``.
            pre_processing_meta: Metadata returned by ``pre_process``.
            **kwargs: confidence (default .5), max_detections (default 300).

        Returns:
            One ``OrientedDetections`` per image.
        """
        return post_process_predictions(
            model_results=model_results,
            pre_processing_meta=pre_processing_meta,
            class_names=self._class_names,
            class_heading=self._class_heading,
            output_indices=self._output_indices,
            resolution=self.resolution,
            confidence=kwargs.get("confidence"),
            max_detections=kwargs.get("max_detections"),
        )

    def forward(self, pre_processed_images, **kwargs):
        """Execute the exported graph, respecting a fixed model batch dimension.

        Args:
            pre_processed_images: Normalized float32 BCHW array.
            **kwargs: Reserved shared inference options.

        Returns:
            Named raw dets, labels and heading arrays before selection.
        """
        batch_limit = (
            self._input_batch_size
            if isinstance(self._input_batch_size, int)
            else len(pre_processed_images)
        )
        outputs = []
        for start in range(0, len(pre_processed_images), batch_limit):
            batch = pre_processed_images[start : start + batch_limit]
            count = len(batch)
            if count < batch_limit:
                batch = np.concatenate(
                    [batch, np.repeat(batch[-1:], batch_limit - count, axis=0)]
                )
            values = self._session.run(list(OUTPUT_NAMES), {self._input_name: batch})
            outputs.append([v[:count] for v in values])
        result = tuple(np.concatenate([o[i] for o in outputs]) for i in range(3))
        return result
