from io import BytesIO
from time import perf_counter
from typing import Any, List, Tuple, Union

import numpy as np

from inference.core.env import (
    MAX_BATCH_SIZE,
    USE_INFERENCE_MODELS,
    USE_PYTORCH_FOR_PREPROCESSING,
)

if USE_PYTORCH_FOR_PREPROCESSING:
    import torch

from PIL import Image, ImageDraw, ImageFont

from inference.core.entities.requests.embeddings import ImageEmbeddingRequest
from inference.core.entities.requests.inference import ClassificationInferenceRequest
from inference.core.entities.responses.embeddings import ImageEmbeddingResponse
from inference.core.entities.responses.inference import (
    ClassificationInferenceResponse,
    InferenceResponse,
    InferenceResponseImage,
    MultiLabelClassificationInferenceResponse,
)
from inference.core.exceptions import ModelDeploymentNotSupportedError
from inference.core.models.embeddings import make_embedding_info
from inference.core.models.roboflow import OnnxRoboflowInferenceModel
from inference.core.models.types import PreprocessReturnMetadata
from inference.core.models.utils.batching import create_batches
from inference.core.utils.image_utils import load_image_rgb
from inference.core.utils.onnx import run_session_via_iobinding
from inference.usage_tracking.collector import usage_collector
from inference.usage_tracking.decorator_helpers import (
    record_fixed_model_input_for_request,
)


class ClassificationBaseOnnxRoboflowInferenceModel(OnnxRoboflowInferenceModel):
    """Base class for ONNX models for Roboflow classification inference.

    Attributes:
        multiclass (bool): Whether the classification is multi-class or not.

    Methods:
        get_infer_bucket_file_list() -> list: Get the list of required files for inference.
        softmax(x): Compute softmax values for a given set of scores.
        infer(request: ClassificationInferenceRequest) -> Union[List[Union[ClassificationInferenceResponse, MultiLabelClassificationInferenceResponse]], Union[ClassificationInferenceResponse, MultiLabelClassificationInferenceResponse]]: Perform inference on a given request and return the response.
        draw_predictions(inference_request, inference_response): Draw prediction visuals on an image.
    """

    task_type = "classification"

    preprocess_means = [0.5, 0.5, 0.5]
    preprocess_stds = [0.5, 0.5, 0.5]

    def __init__(self, *args, **kwargs):
        """Initialize the model, setting whether it is multiclass or not."""
        super().__init__(*args, **kwargs)
        self.multiclass = self.environment.get("MULTICLASS", False)
        if "image_embeddings" in kwargs.get("required_capabilities", []):
            self.prepare_image_embeddings(kwargs.get("output_type", "feature_vector"))

    def prepare_image_embeddings(self, output_type="feature_vector"):
        import onnxruntime

        from inference_models.utils.onnx_embeddings import prepare_classifier_embedding

        with self._session_lock:
            if not hasattr(self, "_embedding_sessions"):
                self._embedding_sessions = {}
            if output_type in self._embedding_sessions:
                return self._embedding_sessions[output_type]
            try:
                path, info = prepare_classifier_embedding(
                    self.cache_file(self.weights_file), output_type=output_type
                )
            except ValueError as error:
                raise ModelDeploymentNotSupportedError(str(error)) from error
            providers = [
                (name, options)
                for name, options in self.onnx_session.get_provider_options().items()
            ]
            for name, options in providers:
                if name == "TensorrtExecutionProvider":
                    from pathlib import Path

                    options["trt_engine_cache_path"] = str(Path(path).parent)
            session = onnxruntime.InferenceSession(
                path,
                providers=providers,
                sess_options=self.onnx_session.get_session_options(),
            )
            self._embedding_sessions[output_type] = (session, info)
            return session, info

    @usage_collector("model")
    def infer_embeddings_from_request(self, request):
        """Generate bounded-batch embeddings and serialize the HTTP response.

        Args:
            request: Images, output representation and preprocessing overrides.

        Returns:
            ImageEmbeddingResponse: Ordered vectors and compatibility metadata.

        Raises:
            ModelDeploymentNotSupportedError: If the embedding boundary cannot
                be recovered from the model's ONNX artifact.
        """
        record_fixed_model_input_for_request(self, request)
        started = perf_counter()
        features, info = self._infer_embedding_arrays(request)
        response = ImageEmbeddingResponse(
            embeddings=features.tolist(),
            embedding_info=info,
            time=perf_counter() - started,
            inference_id=request.id,
        )

        return response

    def _infer_embedding_arrays(self, request):
        session, feature_info = self.prepare_image_embeddings(request.output_type)
        request_kwargs = request.model_dump()
        image_input = request_kwargs.pop("image")
        images = image_input if isinstance(image_input, list) else [image_input]
        required_batch_size = session.get_inputs()[0].shape[0]
        fixed_batch = isinstance(required_batch_size, int)
        batch_size = required_batch_size if fixed_batch else MAX_BATCH_SIZE
        features = []
        for image_batch in create_batches(sequence=images, batch_size=batch_size):
            inputs, _ = self.preprocess(image=image_batch, **request_kwargs)
            if hasattr(inputs, "detach"):
                inputs = inputs.detach().cpu().numpy()

            size = len(image_batch)
            if fixed_batch and size < batch_size:
                inputs = np.concatenate(
                    [inputs, np.repeat(inputs[-1:], batch_size - size, axis=0)]
                )

            with self._session_lock:
                features.append(session.run(None, {self.input_name: inputs})[0][:size])

        features = np.concatenate(features)
        preprocessing = {
            "image_pre_processing": self.preproc,
            "means": self.preprocess_means,
            "stds": self.preprocess_stds,
            "overrides": {
                key: value
                for key, value in request.model_dump().items()
                if key.startswith("disable_preproc_")
            },
        }
        if self.uses_antialiased_stretch:
            # Only when it applies, so the space_id of existing vectors stays the same.
            preprocessing["stretch_shrink"] = "pil-bilinear"
        info = make_embedding_info(
            model_id=self.endpoint,
            feature_info=feature_info,
            preprocessing=preprocessing,
            backend="onnx",
            precision=str(features.dtype),
            dimension=features.shape[1],
        )
        return features, info

    def run_tensor_native_embeddings(
        self,
        images: List[Any],
        *,
        input_color_format: str = "bgr",
        output_type: str = "feature_vector",
        **kwargs,
    ) -> dict:
        """Return legacy ONNX embedding arrays as tensors without Python vectors.

        The legacy preprocessor and session produce CPU NumPy arrays. Device
        preprocessing and outputs are supported by the inference-models adapter.

        Args:
            images: Materialized CHW tensors or HWC NumPy images.
            input_color_format: RGB for tensor images or BGR for NumPy images.
            output_type: Feature vector or pre-activation logits.
            **kwargs: Preprocessing overrides for the legacy classifier.

        Returns:
            CPU embedding tensor and compatibility metadata.

        Raises:
            ModelDeploymentNotSupportedError: If no extraction boundary exists.
        """
        import torch

        request_images = []
        for image in images:
            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().permute(1, 2, 0).numpy()
            if input_color_format == "rgb":
                image = image[:, :, ::-1].copy()

            request_images.append({"type": "numpy_object", "value": image})

        request = ImageEmbeddingRequest(
            model_id=self.endpoint,
            image=request_images,
            output_type=output_type,
            **kwargs,
        )
        features, info = self._infer_embedding_arrays(request)
        result = {
            "embeddings": torch.from_numpy(features),
            "embedding_info": info.model_dump(exclude_none=True),
        }

        return result

    def draw_predictions(self, inference_request, inference_response):
        """Draw prediction visuals on an image.

        This method overlays the predictions on the input image, including drawing rectangles and text to visualize the predicted classes.

        Args:
            inference_request: The request object containing the image and parameters.
            inference_response: The response object containing the predictions and other details.

        Returns:
            bytes: The bytes of the visualized image in JPEG format.
        """
        image = load_image_rgb(inference_request.image)
        image = Image.fromarray(image)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        if isinstance(inference_response.predictions, list):
            prediction = inference_response.predictions[0]
            color = self.colors.get(prediction.class_name, "#4892EA")
            draw.rectangle(
                [0, 0, image.size[1], image.size[0]],
                outline=color,
                width=inference_request.visualization_stroke_width,
            )
            text = f"{prediction.class_id} - {prediction.class_name} {prediction.confidence:.2f}"
            text_size = font.getbbox(text)

            # set button size + 10px margins
            button_size = (text_size[2] + 20, text_size[3] + 20)
            button_img = Image.new("RGBA", button_size, color)
            # put text on button with 10px margins
            button_draw = ImageDraw.Draw(button_img)
            button_draw.text((10, 10), text, font=font, fill=(255, 255, 255, 255))

            # put button on source image in position (0, 0)
            image.paste(button_img, (0, 0))
        else:
            if len(inference_response.predictions) > 0:
                box_color = "#4892EA"
                draw.rectangle(
                    [0, 0, image.size[1], image.size[0]],
                    outline=box_color,
                    width=inference_request.visualization_stroke_width,
                )
            row = 0
            predictions = [
                (cls_name, pred)
                for cls_name, pred in inference_response.predictions.items()
            ]
            predictions = sorted(
                predictions, key=lambda x: x[1].confidence, reverse=True
            )
            for i, (cls_name, pred) in enumerate(predictions):
                color = self.colors.get(cls_name, "#4892EA")
                text = f"{cls_name} {pred.confidence:.2f}"
                text_size = font.getbbox(text)

                # set button size + 10px margins
                button_size = (text_size[2] + 20, text_size[3] + 20)
                button_img = Image.new("RGBA", button_size, color)
                # put text on button with 10px margins
                button_draw = ImageDraw.Draw(button_img)
                button_draw.text((10, 10), text, font=font, fill=(255, 255, 255, 255))

                # put button on source image in position (0, 0)
                image.paste(button_img, (0, row))
                row += button_size[1]

        buffered = BytesIO()
        image = image.convert("RGB")
        image.save(buffered, format="JPEG")
        return buffered.getvalue()

    def get_infer_bucket_file_list(self) -> list:
        """Get the list of required files for inference.

        Returns:
            list: A list of required files for inference, e.g., ["environment.json"].
        """
        return ["environment.json"]

    def infer(
        self,
        image: Any,
        disable_preproc_auto_orient: bool = False,
        disable_preproc_contrast: bool = False,
        disable_preproc_grayscale: bool = False,
        disable_preproc_static_crop: bool = False,
        return_image_dims: bool = False,
        **kwargs,
    ):
        """
        Perform inference on the provided image(s) and return the predictions.

        Args:
            image (Any): The image or list of images to be processed.
                - can be a BGR numpy array, filepath, InferenceRequestImage, PIL Image, byte-string, etc.
            disable_preproc_auto_orient (bool, optional): If true, the auto orient preprocessing step is disabled for this call. Default is False.
            disable_preproc_contrast (bool, optional): If true, the auto contrast preprocessing step is disabled for this call. Default is False.
            disable_preproc_grayscale (bool, optional): If true, the grayscale preprocessing step is disabled for this call. Default is False.
            disable_preproc_static_crop (bool, optional): If true, the static crop preprocessing step is disabled for this call. Default is False.
            return_image_dims (bool, optional): If set to True, the function will also return the dimensions of the image. Defaults to False.
            **kwargs: Additional parameters to customize the inference process.

        Returns:
            Union[List[np.array], np.array, Tuple[List[np.array], List[Tuple[int, int]]], Tuple[np.array, Tuple[int, int]]]:
            If `return_image_dims` is True and a list of images is provided, a tuple containing a list of prediction arrays and a list of image dimensions (width, height) is returned.
            If `return_image_dims` is True and a single image is provided, a tuple containing the prediction array and image dimensions (width, height) is returned.
            If `return_image_dims` is False and a list of images is provided, only the list of prediction arrays is returned.
            If `return_image_dims` is False and a single image is provided, only the prediction array is returned.

        Notes:
            - The input image(s) will be preprocessed (normalized and reshaped) before inference.
            - This function uses an ONNX session to perform inference on the input image(s).
        """
        return super().infer(
            image,
            disable_preproc_auto_orient=disable_preproc_auto_orient,
            disable_preproc_contrast=disable_preproc_contrast,
            disable_preproc_grayscale=disable_preproc_grayscale,
            disable_preproc_static_crop=disable_preproc_static_crop,
            return_image_dims=return_image_dims,
            **kwargs,
        )

    def postprocess(
        self,
        predictions: Tuple[np.ndarray],
        preprocess_return_metadata: PreprocessReturnMetadata,
        return_image_dims=False,
        **kwargs,
    ) -> Union[ClassificationInferenceResponse, List[ClassificationInferenceResponse]]:
        predictions = predictions[0]
        return self.make_response(
            predictions, preprocess_return_metadata["img_dims"], **kwargs
        )

    def predict(self, img_in: np.ndarray, **kwargs) -> Tuple[np.ndarray]:
        with self._session_lock:
            predictions = run_session_via_iobinding(
                self.onnx_session, self.input_name, img_in
            )
        return (predictions,)

    def preprocess(
        self, image: Any, **kwargs
    ) -> Tuple[np.ndarray, PreprocessReturnMetadata]:
        if isinstance(image, list):
            imgs_with_dims = [
                self.preproc_image(
                    i,
                    disable_preproc_auto_orient=kwargs.get(
                        "disable_preproc_auto_orient", False
                    ),
                    disable_preproc_contrast=kwargs.get(
                        "disable_preproc_contrast", False
                    ),
                    disable_preproc_grayscale=kwargs.get(
                        "disable_preproc_grayscale", False
                    ),
                    disable_preproc_static_crop=kwargs.get(
                        "disable_preproc_static_crop", False
                    ),
                )
                for i in image
            ]
            imgs, img_dims = zip(*imgs_with_dims)
            if isinstance(imgs[0], np.ndarray):
                img_in = np.concatenate(imgs, axis=0)
            elif USE_PYTORCH_FOR_PREPROCESSING:
                img_in = torch.cat(imgs, dim=0)
            else:
                raise ValueError(
                    f"Received a list of images of unknown type, {type(imgs[0])}; "
                    "This is most likely a bug. Contact Roboflow team through github issues "
                    "(https://github.com/roboflow/inference/issues) providing full context of the problem"
                )
        else:
            img_in, img_dims = self.preproc_image(
                image,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
                disable_preproc_contrast=kwargs.get("disable_preproc_contrast", False),
                disable_preproc_grayscale=kwargs.get(
                    "disable_preproc_grayscale", False
                ),
                disable_preproc_static_crop=kwargs.get(
                    "disable_preproc_static_crop", False
                ),
            )
            img_dims = [img_dims]

        img_in /= 255.0

        mean = self.preprocess_means
        std = self.preprocess_stds
        if isinstance(img_in, np.ndarray):
            img_in = img_in.astype(np.float32)
        elif USE_PYTORCH_FOR_PREPROCESSING:
            img_in = img_in.float()
        else:
            raise ValueError(
                f"Received an image of unknown type, {type(img_in)}; "
                "This is most likely a bug. Contact Roboflow team through github issues "
                "(https://github.com/roboflow/inference/issues) providing full context of the problem"
            )

        img_in[:, 0, :, :] = (img_in[:, 0, :, :] - mean[0]) / std[0]
        img_in[:, 1, :, :] = (img_in[:, 1, :, :] - mean[1]) / std[1]
        img_in[:, 2, :, :] = (img_in[:, 2, :, :] - mean[2]) / std[2]
        return img_in, PreprocessReturnMetadata({"img_dims": img_dims})

    def infer_from_request(
        self,
        request: ClassificationInferenceRequest,
    ) -> Union[List[InferenceResponse], InferenceResponse]:
        """
        Handle an inference request to produce an appropriate response.

        Args:
            request (ClassificationInferenceRequest): The request object encapsulating the image(s) and relevant parameters.

        Returns:
            Union[List[InferenceResponse], InferenceResponse]: The response object(s) containing the predictions, visualization, and other pertinent details. If a list of images was provided, a list of responses is returned. Otherwise, a single response is returned.

        Notes:
            - Starts a timer at the beginning to calculate inference time.
            - Processes the image(s) through the `infer` method.
            - Generates the appropriate response object(s) using `make_response`.
            - Calculates and sets the time taken for inference.
            - If visualization is requested, the predictions are drawn on the image.
        """
        t1 = perf_counter()
        kwargs = request.dict()
        confidence = kwargs.get("confidence")
        if isinstance(confidence, str) and not USE_INFERENCE_MODELS:
            kwargs.pop("confidence")
        responses = self.infer(**kwargs, return_image_dims=True)
        for response in responses:
            response.time = perf_counter() - t1
            response.inference_id = getattr(request, "id", None)

        if request.visualize_predictions:
            for response in responses:
                response.visualization = self.draw_predictions(request, response)

        if not isinstance(request.image, list):
            responses = responses[0]

        self._attach_resolved_model_metadata(responses)
        return responses

    def make_response(
        self,
        predictions,
        img_dims,
        confidence: float = 0.5,
        **kwargs,
    ) -> Union[ClassificationInferenceResponse, List[ClassificationInferenceResponse]]:
        """
        Create response objects for the given predictions and image dimensions.

        Args:
            predictions (list): List of prediction arrays from the inference process.
            img_dims (list): List of tuples indicating the dimensions (width, height) of each image.
            confidence (float, optional): Confidence threshold for filtering predictions. Defaults to 0.5.
            **kwargs: Additional parameters to influence the response creation process.

        Returns:
            Union[ClassificationInferenceResponse, List[ClassificationInferenceResponse]]: A response object or a list of response objects encapsulating the prediction details.

        Notes:
            - If the model is multiclass, a `MultiLabelClassificationInferenceResponse` is generated for each image.
            - If the model is not multiclass, a `ClassificationInferenceResponse` is generated for each image.
            - Predictions below the confidence threshold are filtered out.
        """
        responses = []
        confidence_threshold = float(confidence)
        for ind, prediction in enumerate(predictions):
            if self.multiclass:
                preds = prediction[0]
                results = dict()
                predicted_classes = []
                for i, o in enumerate(preds):
                    cls_name = self.class_names[i]
                    score = float(o)
                    results[cls_name] = {"confidence": score, "class_id": i}
                    if score > confidence_threshold:
                        predicted_classes.append(cls_name)
                response = MultiLabelClassificationInferenceResponse(
                    image=InferenceResponseImage(
                        width=img_dims[ind][0], height=img_dims[ind][1]
                    ),
                    predicted_classes=predicted_classes,
                    predictions=results,
                )
            else:
                preds = prediction[0]
                preds = self.softmax(preds)
                results = []
                for i, cls_name in enumerate(self.class_names):
                    score = float(preds[i])
                    if score < confidence_threshold:
                        continue
                    pred = {
                        "class_id": i,
                        "class": cls_name,
                        "confidence": round(score, 4),
                    }
                    results.append(pred)
                results = sorted(results, key=lambda x: x["confidence"], reverse=True)

                response = ClassificationInferenceResponse(
                    image=InferenceResponseImage(
                        width=img_dims[ind][1], height=img_dims[ind][0]
                    ),
                    predictions=results,
                    top=results[0]["class"] if results else "",
                    confidence=results[0]["confidence"] if results else 0.0,
                )
            responses.append(response)

        return responses

    @staticmethod
    def softmax(x):
        """Compute softmax values for each set of scores in x.

        Args:
            x (np.array): The input array containing the scores.

        Returns:
            np.array: The softmax values for each set of scores.
        """
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def get_model_output_shape(self) -> Tuple[int, int, int]:
        test_image = (np.random.rand(1024, 1024, 3) * 255).astype(np.uint8)
        test_image, _ = self.preprocess(test_image)
        output = np.array(self.predict(test_image))
        return output.shape

    def validate_model_classes(self) -> None:
        output_shape = self.get_model_output_shape()
        num_classes = output_shape[3]
        try:
            assert num_classes == self.num_classes
        except AssertionError:
            raise ValueError(
                f"Number of classes in model ({num_classes}) does not match the number of classes in the environment ({self.num_classes})"
            )
