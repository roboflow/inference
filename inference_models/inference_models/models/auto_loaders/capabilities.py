"""Operation requirements are separate from exported package model features."""

from inference_models.errors import InvalidParameterError, NoModelPackagesAvailableError
from inference_models.models.base.image_embeddings import ImageEmbeddingModel

IMAGE_EMBEDDINGS = "image_embeddings"
SUPPORTED_IMAGE_EMBEDDING_BACKENDS = {
    "resnet": {"onnx", "torch"},
    "convnext": {"onnx", "torch"},
    "vit": {"onnx", "hugging-face"},
    "dinov3_probe": {"onnx", "torch"},
}
SUPPORTED_PRETRAINED_IMAGE_EMBEDDING_BACKENDS = {
    "dinov2": {"onnx"},
    "dinov3": {"onnx"},
    "siglip2": {"onnx"},
}


def validate_capabilities(required_capabilities):
    unknown = set(required_capabilities or ()) - {IMAGE_EMBEDDINGS}
    if unknown:
        raise InvalidParameterError(f"Unknown model capabilities: {sorted(unknown)}")


def supports_capabilities(architecture, task, backend, required_capabilities):
    """Tell whether a package can serve the required capabilities.

    Args:
        architecture: Model architecture of the package.
        task: Task type of the package.
        backend: Backend of the package.
        required_capabilities: Capabilities the caller needs, or None.

    Returns:
        True when no capability is required, or when the package's architecture,
        task and backend support every required one.

    Raises:
        InvalidParameterError: If a required capability is unknown.
    """
    validate_capabilities(required_capabilities)
    if IMAGE_EMBEDDINGS not in (required_capabilities or ()):
        return True

    if task == "embedding":
        supported = backend in SUPPORTED_PRETRAINED_IMAGE_EMBEDDING_BACKENDS.get(
            architecture, set()
        )

        return supported

    supported = task in {
        "classification",
        "multi-label-classification",
    } and backend in SUPPORTED_IMAGE_EMBEDDING_BACKENDS.get(architecture, set())

    return supported


def prepare_required_capabilities(
    model, required_capabilities, output_type="feature_vector"
):
    validate_capabilities(required_capabilities)
    if IMAGE_EMBEDDINGS in (required_capabilities or ()):
        if not isinstance(model, ImageEmbeddingModel):
            raise NoModelPackagesAvailableError(
                "This package cannot produce image embeddings. Select a ResNet, ConvNeXt, "
                "ViT or DINOv3 classifier with an ONNX, PyTorch or Hugging Face package. "
                "A classification-only TensorRT engine needs an alternative package "
                "for the same model version."
            )
        model.prepare_image_embeddings(output_type=output_type)
    return model
