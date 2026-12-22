from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.loader import load_blocks
from roboflow_workflows.core_steps.models.foundation.fast_plate_ocr import v1
from roboflow_workflows.core_steps.models.foundation.fast_plate_ocr.v1 import (
    BlockManifest,
    FastPlateOCRBlockV1,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    LIST_OF_VALUES_KIND,
    STRING_KIND,
)
from roboflow_workflows.prototypes.block import (
    ModelExecutionLocation,
    roboflow_platform_model,
)

BASE_OUTPUTS = {"result", "parent_id", "root_parent_id", "prediction_type"}


def _manifest(**overrides) -> BlockManifest:
    data = {
        "type": "roboflow_core/fast_plate_ocr@v1",
        "name": "plate_reader",
        "images": "$steps.crop.crops",
        **overrides,
    }
    manifest = BlockManifest.model_validate(data)

    return manifest


def _block(
    model_manager: MagicMock,
    step_execution_mode: StepExecutionMode = StepExecutionMode.LOCAL,
) -> FastPlateOCRBlockV1:
    block = FastPlateOCRBlockV1(
        model_manager=model_manager,
        api_key="my-api-key",
        step_execution_mode=step_execution_mode,
    )

    return block


def _numpy_crops(parent_ids: list) -> Batch:
    images = [
        WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id=parent_id),
            workflow_root_ancestor_metadata=ImageParentMetadata(parent_id="frame"),
            numpy_image=np.zeros((40, 120, 3), dtype=np.uint8),
        )
        for parent_id in parent_ids
    ]
    batch = Batch(content=images, indices=[(0, i) for i in range(len(images))])

    return batch


def _tensor_crops(parent_ids: list) -> Batch:
    images = [
        WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id=parent_id),
            tensor_image=torch.zeros((3, 40, 120), dtype=torch.uint8),
        )
        for parent_id in parent_ids
    ]
    batch = Batch(content=images, indices=[(0, i) for i in range(len(images))])

    return batch


def _read(
    text: str,
    *,
    char_probs=None,
    region=None,
    region_prob=None,
) -> dict:
    return {
        "result": text,
        "char_probs": char_probs,
        "region": region,
        "region_prob": region_prob,
    }


def test_manifest_defaults() -> None:
    # when
    manifest = _manifest()

    # then
    assert manifest.model_size == "xs"
    assert manifest.include_region is False
    assert manifest.include_region_confidence is False
    assert manifest.include_character_confidences is False
    assert manifest.remove_pad_char is True


def test_manifest_accepts_image_alias_and_s_model() -> None:
    # when
    manifest = BlockManifest.model_validate(
        {
            "type": "roboflow_core/fast_plate_ocr@v1",
            "name": "plate_reader",
            "image": "$inputs.image",
            "model_size": "s",
        }
    )

    # then
    assert manifest.images == "$inputs.image"
    assert manifest.model_size == "s"


@pytest.mark.parametrize("model_size", ["m", "xs-v2-global", None])
def test_manifest_rejects_unknown_model_size(model_size) -> None:
    # when
    with pytest.raises(ValidationError):
        _ = _manifest(model_size=model_size)


def test_manifest_schema_names_block_and_exposes_options() -> None:
    # when
    schema = BlockManifest.model_json_schema()

    # then
    assert schema["name"] == "FastPlateOCR"
    assert schema["properties"]["type"]["const"] == "roboflow_core/fast_plate_ocr@v1"
    for option in (
        "model_size",
        "include_region",
        "include_region_confidence",
        "include_character_confidences",
        "remove_pad_char",
    ):
        assert option in schema["properties"]


def test_block_is_registered_in_loader() -> None:
    # when
    blocks = load_blocks()

    # then
    assert FastPlateOCRBlockV1 in blocks


@pytest.mark.parametrize(
    "model_size, model_id",
    [("xs", "fast-plate-ocr/xs-v2-global"), ("s", "fast-plate-ocr/s-v2-global")],
)
def test_dependent_resource_follows_model_size(model_size: str, model_id: str) -> None:
    # when
    manifest = _manifest(model_size=model_size)

    # then
    assert manifest.discover_dependent_resources() == [
        roboflow_platform_model(
            model_id=model_id,
            execution_location=ModelExecutionLocation.ENVIRONMENT_DEFINED,
        )
    ]
    assert model_id in BlockManifest.get_supported_model_variants()


def test_default_outputs_contain_text_and_lineage_only() -> None:
    # when
    outputs = _manifest().get_actual_outputs()

    # then
    assert {output.name for output in outputs} == BASE_OUTPUTS


def test_extra_outputs_follow_flags_independently() -> None:
    # when
    region_confidence_only = _manifest(include_region_confidence=True)
    everything = _manifest(
        include_region=True,
        include_region_confidence=True,
        include_character_confidences=True,
    )

    # then
    assert {o.name for o in region_confidence_only.get_actual_outputs()} == {
        *BASE_OUTPUTS,
        "region_confidence",
    }
    kinds = {o.name: o.kind for o in everything.get_actual_outputs()}
    assert kinds["region"] == [STRING_KIND]
    assert kinds["region_confidence"] == [FLOAT_ZERO_TO_ONE_KIND]
    assert kinds["character_confidences"] == [LIST_OF_VALUES_KIND]
    assert {o.name for o in BlockManifest.describe_outputs()} == set(kinds)


def test_run_reads_numpy_batch_in_one_call_with_bgr_and_default_text() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("ABC123"), _read("")]
    images = _numpy_crops(["crop-a", "crop-b"])

    # when
    result = _block(model_manager).run(images=images)

    # then
    model_manager.add_model.assert_called_once_with(
        model_id="fast-plate-ocr/xs-v2-global", api_key="my-api-key"
    )
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["model_id"] == "fast-plate-ocr/xs-v2-global"
    assert call["input_color_format"] == "bgr"
    assert all(isinstance(image, np.ndarray) for image in call["images"])
    assert len(call["images"]) == 2
    assert call["return_region"] is False
    assert call["return_confidence"] is False
    assert call["remove_pad_char"] is True
    assert result == [
        {
            "result": "ABC123",
            "parent_id": "crop-a",
            "root_parent_id": "frame",
            "prediction_type": "ocr",
        },
        {
            "result": "",
            "parent_id": "crop-b",
            "root_parent_id": "frame",
            "prediction_type": "ocr",
        },
    ]


def test_run_passes_tensor_batch_as_rgb() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("XY12"), _read("ZZ9")]
    images = _tensor_crops(["crop-a", "crop-b"])

    # when
    result = _block(model_manager).run(images=images, model_size="s")

    # then
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["model_id"] == "fast-plate-ocr/s-v2-global"
    assert call["input_color_format"] == "rgb"
    assert all(isinstance(image, torch.Tensor) for image in call["images"])
    assert [entry["result"] for entry in result] == ["XY12", "ZZ9"]


def test_run_uses_numpy_when_batch_mixes_representations() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("A"), _read("B")]
    numpy_crop = _numpy_crops(["crop-a"])[0]
    tensor_crop = _tensor_crops(["crop-b"])[0]
    images = Batch(content=[numpy_crop, tensor_crop], indices=[(0, 0), (0, 1)])

    # when
    _ = _block(model_manager).run(images=images)

    # then
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["input_color_format"] == "bgr"
    assert all(isinstance(image, np.ndarray) for image in call["images"])
    np.testing.assert_array_equal(call["images"][1], np.zeros((40, 120, 3)))


def test_run_normalizes_all_extras() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [
        _read(
            "AB12",
            char_probs=[0.9, 0.8, 0.7, 0.6, 0.99],
            region="Argentina",
            region_prob=0.75,
        ),
        _read(
            "CD34",
            char_probs=[0.5, 0.25],
            region="Brazil",
            region_prob=0.5,
        ),
    ]
    images = _numpy_crops(["crop-a", "crop-b"])

    # when
    result = _block(model_manager).run(
        images=images,
        include_region=True,
        include_region_confidence=True,
        include_character_confidences=True,
        remove_pad_char=False,
    )

    # then
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["return_region"] is True
    assert call["return_confidence"] is True
    assert call["remove_pad_char"] is False
    first, second = result
    assert first["region"] == "Argentina"
    assert first["region_confidence"] == pytest.approx(0.75)
    assert isinstance(first["region_confidence"], float)
    assert first["character_confidences"] == pytest.approx([0.9, 0.8, 0.7, 0.6, 0.99])
    assert all(isinstance(value, float) for value in first["character_confidences"])
    assert second["character_confidences"] == [0.5, 0.25]
    assert second["region"] == "Brazil"


def test_region_confidence_alone_requests_region_with_confidence() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [
        _read("AB12", char_probs=[0.9, 0.8], region="Chile", region_prob=0.6)
    ]
    images = _numpy_crops(["crop-a"])

    # when
    result = _block(model_manager).run(images=images, include_region_confidence=True)

    # then
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["return_region"] is True
    assert call["return_confidence"] is True
    assert result == [
        {
            "result": "AB12",
            "parent_id": "crop-a",
            "root_parent_id": "frame",
            "prediction_type": "ocr",
            "region_confidence": 0.6,
        }
    ]


def test_region_alone_does_not_request_confidences() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("AB12", region="Chile")]
    images = _numpy_crops(["crop-a"])

    # when
    result = _block(model_manager).run(images=images, include_region=True)

    # then
    call = model_manager.run_fast_plate_ocr.call_args.kwargs
    assert call["return_region"] is True
    assert call["return_confidence"] is False
    assert result[0]["region"] == "Chile"
    assert "region_confidence" not in result[0]
    assert "character_confidences" not in result[0]


def test_enabled_extras_missing_from_read_are_none() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("AB12")]
    images = _numpy_crops(["crop-a"])

    # when
    result = _block(model_manager).run(
        images=images,
        include_region=True,
        include_region_confidence=True,
        include_character_confidences=True,
    )

    # then
    assert result[0]["region"] is None
    assert result[0]["region_confidence"] is None
    assert result[0]["character_confidences"] is None


def test_empty_batch_skips_model() -> None:
    # given
    model_manager = MagicMock()

    # when
    result = _block(model_manager).run(images=Batch(content=[], indices=[]))

    # then
    assert result == []
    model_manager.add_model.assert_not_called()
    model_manager.run_fast_plate_ocr.assert_not_called()


def test_run_rejects_read_count_mismatch() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_fast_plate_ocr.return_value = [_read("A")]
    images = _numpy_crops(["crop-a", "crop-b"])

    # when
    with pytest.raises(RuntimeError):
        _ = _block(model_manager).run(images=images)


def test_remote_execution_preserves_order_and_optional_outputs(monkeypatch) -> None:
    model_manager = MagicMock()
    images = _numpy_crops(["crop-a", "crop-b", "crop-c"])
    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_TARGET", "hosted")
    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_KEY_TRANSPORT", "header")
    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE", 2)
    reads = [
        _read(text, region="UK", region_prob=0.98, char_probs=[0.99]) for text in "ABC"
    ]
    execute = MagicMock(
        return_value=[
            MagicMock(json=lambda: reads[:2]),
            MagicMock(json=lambda: reads[2:]),
        ]
    )
    monkeypatch.setattr(v1, "execute_requests_packages", execute)

    result = _block(model_manager, StepExecutionMode.REMOTE).run(
        images=images,
        model_size="s",
        include_region_confidence=True,
        include_character_confidences=True,
        remove_pad_char=False,
    )

    model_manager.add_model.assert_not_called()
    first, last = execute.call_args.kwargs["requests_data"]
    assert first.url == f"{v1.HOSTED_CORE_MODEL_URL}/ocr/fast-plate-ocr"
    assert first.headers["Authorization"] == "Bearer my-api-key"
    assert "api_key" not in first.payload
    assert first.payload["model_id"] == "fast-plate-ocr/s-v2-global"
    assert first.payload["return_region"] and first.payload["return_confidence"]
    assert first.payload["remove_pad_char"] is False
    assert [first.request_elements, last.request_elements] == [2, 1]
    assert [r["result"] for r in result] == ["A", "B", "C"]
    assert [r["parent_id"] for r in result] == ["crop-a", "crop-b", "crop-c"]
    assert all(r["root_parent_id"] == "frame" and "region" not in r for r in result)
    assert result[0]["region_confidence"] == 0.98
    assert result[0]["character_confidences"] == [0.99]


def test_remote_execution_rejects_missing_reads(monkeypatch) -> None:
    response = MagicMock()
    response.json.return_value = []
    monkeypatch.setattr(
        v1, "execute_requests_packages", MagicMock(return_value=[response])
    )
    with pytest.raises(RuntimeError, match="one read per crop"):
        _block(MagicMock(), StepExecutionMode.REMOTE).run(images=_numpy_crops(["a"]))


def test_remote_execution_is_supported() -> None:
    discovery = _manifest().get_actual_restrictions(
        ignore_environment_restrictions=True
    )
    assert discovery.complete and discovery.items == []
    assert BlockManifest.get_restrictions() == []
