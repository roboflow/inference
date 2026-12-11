import base64
from typing import Any, Callable, Generator, Tuple

import cv2
import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.common.query_language.errors import (
    InvalidInputTypeError,
    OperationError,
)
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    execute_operations,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.prototypes.image_codec import (
    WorkflowsLocalImageCodec,
    reset_image_codec,
    set_image_codec,
)

IMAGE_PROPERTIES = ["size", "height", "width", "aspect_ratio"]


def test_extract_image_property_operation_when_not_an_image_given() -> None:
    # given
    operations = [
        {
            "type": "ExtractImageProperty",
            "property_name": "size",
        }
    ]

    # when
    with pytest.raises(InvalidInputTypeError):
        _ = execute_operations(value="some", operations=operations)


@pytest.mark.parametrize(
    "property_name, expected_value",
    [("size", 192 * 168), ("height", 192), ("width", 168)],
)
def test_extract_image_property_operation_when_invalid_property_given(
    property_name: str, expected_value: Any
) -> None:
    # given
    operations = [
        {
            "type": "ExtractImageProperty",
            "property_name": property_name,
        }
    ]
    image = _create_workflow_image()

    # when
    result = execute_operations(value=image, operations=operations)
    assert result == expected_value


@pytest.fixture(scope="function")
def local_files_allowed() -> Generator[None, None, None]:
    # Standalone Workflows refuses local-file reads unless the host allows them.
    class _PermissiveLocalFileCodec(WorkflowsLocalImageCodec):
        def ensure_local_file_load_allowed(self, path: str) -> None:
            return None

    reset_image_codec()
    set_image_codec(_PermissiveLocalFileCodec())
    yield
    reset_image_codec()


def _numpy_born_image(tmp_path: Any) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((192, 168, 3), dtype=np.uint8),
    )


def _single_channel_numpy_born_image(tmp_path: Any) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((192, 168), dtype=np.uint8),
    )


def _base64_born_image(tmp_path: Any) -> WorkflowImageData:
    encoded = cv2.imencode(".png", np.zeros((192, 168, 3), dtype=np.uint8))[1]

    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        base64_image=base64.b64encode(encoded).decode("ascii"),
    )


def _reference_born_image(tmp_path: Any) -> WorkflowImageData:
    path = str(tmp_path / "reference.png")
    assert cv2.imwrite(path, np.zeros((192, 168, 3), dtype=np.uint8))

    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        image_reference=path,
    )


def _tensor_born_image(tmp_path: Any) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        tensor_image=torch.zeros((3, 192, 168), dtype=torch.uint8),
    )


def _single_channel_tensor_born_image(tmp_path: Any) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        tensor_image=torch.zeros((1, 192, 168), dtype=torch.uint8),
    )


def _properties_read_from_numpy_shape(image: WorkflowImageData) -> dict:
    # The extractors as they were when they read `numpy_image.shape`.
    height, width = image.numpy_image.shape[:2]

    return {
        "size": height * width,
        "height": height,
        "width": width,
        "aspect_ratio": width / height if height != 0 else 0,
    }


@pytest.mark.parametrize("property_name", IMAGE_PROPERTIES)
@pytest.mark.parametrize(
    "create_image",
    [
        _numpy_born_image,
        _single_channel_numpy_born_image,
        _base64_born_image,
        _reference_born_image,
        _tensor_born_image,
        _single_channel_tensor_born_image,
    ],
)
def test_extract_image_property_matches_numpy_shape_for_each_image_origin(
    create_image: Callable[[Any], WorkflowImageData],
    property_name: str,
    tmp_path: Any,
    local_files_allowed: None,
) -> None:
    # given
    operations = [{"type": "ExtractImageProperty", "property_name": property_name}]
    image = create_image(tmp_path)
    expected = _properties_read_from_numpy_shape(create_image(tmp_path))

    # when
    result = execute_operations(value=image, operations=operations)

    # then
    assert result == expected[property_name]
    assert type(result) is type(expected[property_name])
    assert expected["height"] == 192 and expected["width"] == 168


@pytest.mark.parametrize("property_name", IMAGE_PROPERTIES)
@pytest.mark.parametrize(
    "tensor_shape", [(3, 192, 168), (1, 192, 168)], ids=["color", "single_channel"]
)
def test_extract_image_property_does_not_materialise_numpy_for_tensor_image(
    tensor_shape: Tuple[int, int, int], property_name: str
) -> None:
    # given
    operations = [{"type": "ExtractImageProperty", "property_name": property_name}]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        tensor_image=torch.zeros(tensor_shape, dtype=torch.uint8),
    )

    # when
    result = execute_operations(value=image, operations=operations)

    # then
    expected = {
        "size": 192 * 168,
        "height": 192,
        "width": 168,
        "aspect_ratio": 168 / 192,
    }
    assert result == expected[property_name]
    assert image._numpy_image is None, "reading the size must not copy pixels to host"
    assert image._base64_image is None


@pytest.mark.parametrize("property_name", IMAGE_PROPERTIES)
@pytest.mark.parametrize(
    "create_image",
    [_numpy_born_image, _base64_born_image, _reference_born_image],
)
def test_extract_image_property_reads_non_tensor_image_through_numpy_as_before(
    create_image: Callable[[Any], WorkflowImageData],
    property_name: str,
    tmp_path: Any,
    local_files_allowed: None,
) -> None:
    # given
    operations = [{"type": "ExtractImageProperty", "property_name": property_name}]
    image = create_image(tmp_path)

    # when
    _ = execute_operations(value=image, operations=operations)

    # then - same representation as `numpy_image.shape` left behind, in both modes
    assert image._numpy_image is not None
    assert image._tensor_image is None


def test_extract_image_aspect_ratio_when_image_has_zero_height() -> None:
    # given
    operations = [{"type": "ExtractImageProperty", "property_name": "aspect_ratio"}]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((0, 168, 3), dtype=np.uint8),
    )

    # when
    result = execute_operations(value=image, operations=operations)

    # then
    assert result == 0


def test_encode_image_to_jpeg_when_invalid_input_provided() -> None:
    # given
    operations = [
        {
            "type": "ConvertImageToJPEG",
            "compression_level": 75,
        }
    ]

    # when
    with pytest.raises(InvalidInputTypeError):
        _ = execute_operations(value="invalid", operations=operations)


def test_encode_image_to_jpeg_when_valid_input_provided() -> None:
    # given
    operations = [
        {
            "type": "ConvertImageToJPEG",
            "compression_level": 75,
        }
    ]
    image = _create_workflow_image()

    # when
    result = execute_operations(value=image, operations=operations)

    # then
    try:
        recovered_image = cv2.imdecode(
            np.frombuffer(result, np.uint8), cv2.IMREAD_COLOR
        )
    except Exception:
        recovered_image = cv2.imdecode(
            np.fromstring(result, np.uint8), cv2.IMREAD_COLOR
        )
    assert np.allclose(image.numpy_image, recovered_image)


def test_encode_image_to_jpeg_when_corrupted_np_array_provided() -> None:
    # given
    operations = [
        {
            "type": "ConvertImageToJPEG",
            "compression_level": 75,
        }
    ]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((192, 168, 5), dtype=np.uint8),
    )

    # when
    with pytest.raises(OperationError):
        _ = execute_operations(value=image, operations=operations)


def test_encode_image_to_base64_when_invalid_input_provided() -> None:
    # given
    operations = [{"type": "ConvertImageToBase64"}]

    # when
    with pytest.raises(InvalidInputTypeError):
        _ = execute_operations(value="invalid", operations=operations)


def test_encode_image_to_base64_when_valid_input_provided() -> None:
    # given
    operations = [{"type": "ConvertImageToBase64"}]
    image = _create_workflow_image()

    # when
    result = execute_operations(value=image, operations=operations)

    # then
    result_bytes = base64.b64decode(result)
    try:
        recovered_image = cv2.imdecode(
            np.frombuffer(result_bytes, np.uint8), cv2.IMREAD_COLOR
        )
    except Exception:
        recovered_image = cv2.imdecode(
            np.fromstring(result_bytes, np.uint8), cv2.IMREAD_COLOR
        )
    assert np.allclose(image.numpy_image, recovered_image)


def test_encode_image_to_base64_when_corrupted_np_array_provided() -> None:
    # given
    operations = [{"type": "ConvertImageToBase64"}]
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((192, 168, 5), dtype=np.uint8),
    )

    # when
    with pytest.raises(OperationError):
        _ = execute_operations(value=image, operations=operations)


def _create_workflow_image() -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some_image"),
        numpy_image=np.zeros((192, 168, 3), dtype=np.uint8),
    )
