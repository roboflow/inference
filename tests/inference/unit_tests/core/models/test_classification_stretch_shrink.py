"""The "Stretch to" resize of the classification models against the resize of their trainers.

The classification trainers resize a PIL image with PIL bilinear (torchvision Resize, the
transformers ViT image processor). PIL bilinear widens its filter on a shrink. cv2 INTER_LINEAR
reads only the four nearest pixels, so a large shrink drops thin lines. A ViT classifier of
large images with thin lines lost 13 of 23 right answers to that difference.

The PIL resize is opt-in: CLASSIFICATION_STRETCH_ANTIALIAS=True. With the default the
resize stays cv2 INTER_LINEAR for every model.
"""

from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from inference.core.entities.requests.embeddings import ImageEmbeddingRequest
from inference.core.exceptions import InvalidNumpyInput
from inference.core.models import roboflow
from inference.core.models.embeddings import make_embedding_info
from inference.core.models.roboflow import RoboflowInferenceModel
from inference.core.utils.preprocess import is_shrink, stretch_antialiased
from inference.models.dinov3.dinov3_classification import DinoV3Classification
from inference.models.resnet.resnet_classification import ResNetClassification
from inference.models.vit.vit_classification import VitClassification
from inference.models.yolov8.yolov8_classification import YOLOv8Classification

SIZE = (224, 224)


@pytest.fixture
def antialias_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roboflow, "CLASSIFICATION_STRETCH_ANTIALIAS", True)


def thin_line_image(width: int = 2213, height: int = 1572) -> np.ndarray:
    """White, with a black vertical line 2 pixels wide every 50 columns (3 equal channels)."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    for x in range(0, width, 50):
        image[:, x : x + 2] = 0
    return image


def visible_lines(img_in: np.ndarray) -> int:
    """The number of dark runs (below 250) across the middle row of the first channel."""
    row = img_in[0, 0, img_in.shape[2] // 2] < 250
    return int(row[0]) + int(np.sum(row[1:] & ~row[:-1]))


def stretch_model(cls) -> RoboflowInferenceModel:
    model = object.__new__(cls)
    model.preproc = {}
    model.resize_method = "Stretch to"
    model.img_size_w, model.img_size_h = SIZE
    return model


def trainer_input(image: np.ndarray) -> np.ndarray:
    """What the trainer feeds the model, before the normalisation: PIL bilinear, NCHW float32."""
    resized = Image.fromarray(image).resize(SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None]


def cv2_input(image: np.ndarray) -> np.ndarray:
    """What preproc_image gave before the change: cv2 INTER_LINEAR on float32, BGR to RGB, NCHW."""
    resized = cv2.resize(image.astype(np.float32), SIZE)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]


@pytest.mark.parametrize(
    "cls", [VitClassification, ResNetClassification, DinoV3Classification]
)
def test_a_classification_shrink_equals_the_trainer_resize(cls, antialias_on) -> None:
    image = thin_line_image()
    img_in, img_dims = stretch_model(cls).preproc_image(image)
    assert img_dims == (1572, 2213)
    assert np.array_equal(img_in, trainer_input(image))
    # All 45 thin lines stay visible, as in the trainer's input.
    assert visible_lines(img_in) == len(range(0, 2213, 50)) == 45
    # cv2 INTER_LINEAR (the resize before this change) keeps only some of them.
    assert visible_lines(cv2_input(image)) < 45


@pytest.mark.parametrize(
    "cls", [VitClassification, ResNetClassification, YOLOv8Classification]
)
def test_an_enlarge_gives_the_same_bytes_as_before(cls, antialias_on) -> None:
    image = thin_line_image(width=120, height=90)
    img_in, _ = stretch_model(cls).preproc_image(image)
    assert img_in.tobytes() == cv2_input(image).tobytes()


def test_yolov8_classification_keeps_the_cv2_shrink(antialias_on) -> None:
    image = thin_line_image()
    img_in, _ = stretch_model(YOLOv8Classification).preproc_image(image)
    assert img_in.tobytes() == cv2_input(image).tobytes()


@pytest.mark.parametrize(
    "cls", [VitClassification, ResNetClassification, DinoV3Classification]
)
def test_with_the_flag_off_the_shrink_stays_cv2(
    cls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(roboflow, "CLASSIFICATION_STRETCH_ANTIALIAS", False)
    image = thin_line_image()
    img_in, _ = stretch_model(cls).preproc_image(image)
    assert img_in.tobytes() == cv2_input(image).tobytes()


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize(
    "shape", [(0, 500, 3), (500, 0, 3), (0, 100, 3), (100, 0, 3), (0, 0, 3)]
)
def test_an_empty_image_is_rejected(shape, dtype, antialias_on) -> None:
    # PIL resizes an empty image to an all-black one without an error.
    image = np.zeros(shape, dtype=dtype)
    with pytest.raises(InvalidNumpyInput):
        stretch_model(VitClassification).preproc_image(image)


def test_is_shrink_when_either_side_gets_smaller() -> None:
    image = np.zeros((100, 300, 3), dtype=np.uint8)
    assert is_shrink(image, (200, 100))
    assert is_shrink(image, (400, 50))
    assert not is_shrink(image, (300, 100))
    assert not is_shrink(image, (400, 120))


def test_a_float_image_is_resized_per_channel_with_pil_bilinear() -> None:
    image = thin_line_image(width=300, height=200).astype(np.float32)[..., :2]
    resized = stretch_antialiased(image, (60, 40))
    expected = np.asarray(
        Image.fromarray(np.ascontiguousarray(image[..., 0])).resize(
            (60, 40), Image.Resampling.BILINEAR
        )
    )
    assert resized.shape == (40, 60, 2)
    assert resized.dtype == np.float32
    assert np.array_equal(resized[..., 0], expected)
    assert np.array_equal(resized[..., 1], expected)


FEATURE_INFO = {
    "feature_definition": "classifier-linear-input@v1",
    "output_type": "feature_vector",
    "normalization": "none",
}
OVERRIDES = {
    "disable_preproc_auto_orient": False,
    "disable_preproc_contrast": False,
    "disable_preproc_grayscale": False,
    "disable_preproc_static_crop": False,
}


def embedding_space_id(cls, resize_method: str = "Stretch to") -> str:
    """The space_id that the legacy classifier gives to the embedding of one image."""
    model = stretch_model(cls)
    model.resize_method = resize_method
    model.endpoint = "my-classifier/1"
    model.input_name = "image"
    model._session_lock = Lock()
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=["batch", 3, *SIZE])],
        run=lambda _, feed: [feed["image"].mean(axis=(2, 3))],
    )
    model.prepare_image_embeddings = lambda output_type: (session, FEATURE_INFO)
    request = ImageEmbeddingRequest(
        model_id=model.endpoint,
        image={"type": "numpy_object", "value": thin_line_image(300, 250)},
    )
    return model._infer_embedding_arrays(request)[1].space_id


def space_id_without_the_flag(cls) -> str:
    return make_embedding_info(
        model_id="my-classifier/1",
        feature_info=FEATURE_INFO,
        preprocessing={
            "image_pre_processing": {},
            "means": cls.preprocess_means,
            "stds": cls.preprocess_stds,
            "overrides": OVERRIDES,
        },
        backend="onnx",
        precision="float32",
        dimension=3,
    ).space_id


@pytest.mark.parametrize(
    "cls", [VitClassification, ResNetClassification, DinoV3Classification]
)
def test_the_embedding_space_changes_only_when_the_flag_applies(
    cls, monkeypatch: pytest.MonkeyPatch
) -> None:
    unchanged = space_id_without_the_flag(cls)
    monkeypatch.setattr(roboflow, "CLASSIFICATION_STRETCH_ANTIALIAS", False)
    assert embedding_space_id(cls) == unchanged
    monkeypatch.setattr(roboflow, "CLASSIFICATION_STRETCH_ANTIALIAS", True)
    assert embedding_space_id(cls) != unchanged
    # Another resize method does not use the flag.
    assert embedding_space_id(cls, "Fit (black edges) in") == unchanged


def test_the_embedding_space_ignores_the_flag_where_the_shrink_does(
    antialias_on, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert embedding_space_id(YOLOv8Classification) == space_id_without_the_flag(
        YOLOv8Classification
    )
    # PyTorch preprocessing resizes a tensor and does not read the flag.
    monkeypatch.setattr(roboflow, "USE_PYTORCH_FOR_PREPROCESSING", True)
    assert not stretch_model(VitClassification).uses_antialiased_stretch
