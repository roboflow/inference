"""Typed serializers must handle batched (list) outputs — previously only
detections did; every other family crashed with AttributeError on lists."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from inference_model_manager.serializers_typed import (
    serialize_classification_compact,
    serialize_classification_rich,
    serialize_embeddings,
    serialize_instance_segmentation_compact,
    serialize_instance_segmentation_rich,
    serialize_keypoints_compact,
    serialize_multilabel_classification_compact,
    serialize_sam3_text_segmentation,
    serialize_semantic_segmentation_compact,
    serialize_text,
)

_MODEL = SimpleNamespace(class_names=["a", "b"])


def _cls(conf=(0.9, 0.1)):
    return SimpleNamespace(confidence=list(conf), class_id=[0, 1])


def _mlc():
    return SimpleNamespace(confidence=[0.9, 0.8], class_ids=[0, 1])


def _iseg():
    return SimpleNamespace(
        xyxy=[[0, 0, 1, 1]], class_id=[0], confidence=[0.9], mask=[[1]]
    )


def _semseg():
    return SimpleNamespace(segmentation_map=[[0, 1]], confidence=[[0.9, 0.8]])


def _kp():
    return SimpleNamespace(xy=[[1, 2]], class_id=[0], confidence=[0.9])


def _det():
    return SimpleNamespace(xyxy=[[0, 0, 1, 1]], class_id=[0], confidence=[0.9])


def _kp_tuple():
    return ([_kp()], [_det()])


def _cls_real(conf, class_id):
    return SimpleNamespace(
        confidence=np.asarray([conf]), class_id=np.asarray([class_id])
    )


class TestBatchedOutputs:
    def test_classification_compact_batch(self):
        out = serialize_classification_compact([_cls(), _cls()], _MODEL)
        assert len(out["batch"]) == 2
        assert out["batch"][0]["confidences"] == [0.9, 0.1]

    def test_multilabel_compact_batch(self):
        out = serialize_multilabel_classification_compact([_mlc(), _mlc()], _MODEL)
        assert len(out["batch"]) == 2
        assert out["batch"][0]["detected_classes_ids"] == [0, 1]

    def test_instance_segmentation_compact_batch(self):
        out = serialize_instance_segmentation_compact([_iseg(), _iseg()], _MODEL)
        assert len(out["batch"]) == 2

    def test_semantic_segmentation_compact_batch(self):
        out = serialize_semantic_segmentation_compact([_semseg(), _semseg()], _MODEL)
        assert len(out["batch"]) == 2

    def test_keypoints_compact_batch(self):
        out = serialize_keypoints_compact([_kp(), _kp()], _MODEL)
        assert len(out["batch"]) == 2

    def test_embeddings_batch(self):
        out = serialize_embeddings([[1.0, 2.0], [3.0, 4.0]], _MODEL)
        assert out["type"] == "roboflow-embeddings-compact-v1"

    def test_text_list_is_not_python_repr(self):
        out = serialize_text(["cap one", "cap two"], _MODEL)
        assert out == {
            "type": "roboflow-text-v1",
            "batch": [{"text": "cap one"}, {"text": "cap two"}],
        }

    def test_classification_rich_batch(self):
        out = serialize_classification_rich([_cls(), _cls((0.2, 0.8))], _MODEL)
        assert len(out["batch"]) == 2
        assert out["batch"][1]["top"][0]["class_name"] == "b"


class TestKeypointsModelShapes:
    def test_bare_keypoints(self):
        out = serialize_keypoints_compact(_kp(), _MODEL)
        assert out["xy"] == [[1, 2]]
        assert "boxes" not in out

    def test_single_image_tuple_with_detections(self):
        out = serialize_keypoints_compact(_kp_tuple(), _MODEL)
        assert out["xy"] == [[1, 2]]
        assert out["boxes"]["xyxy"] == [[0, 0, 1, 1]]

    def test_single_image_tuple_without_detections(self):
        out = serialize_keypoints_compact(([_kp()], None), _MODEL)
        assert out["xy"] == [[1, 2]]
        assert "boxes" not in out

    def test_batch_of_tuples(self):
        out = serialize_keypoints_compact([_kp_tuple(), _kp_tuple()], _MODEL)
        assert len(out["batch"]) == 2
        assert out["batch"][0]["boxes"]["xyxy"] == [[0, 0, 1, 1]]

    def test_tuple_with_several_keypoints_and_no_detections(self):
        out = serialize_keypoints_compact(([_kp(), _kp()], None), _MODEL)
        assert len(out["batch"]) == 2
        assert "boxes" not in out["batch"][0]
        assert "boxes" not in out["batch"][1]


class TestClassificationRichRealShapes:
    def test_two_class_single_image_returns_two_candidates(self):
        out = serialize_classification_rich(_cls_real((0.9, 0.1), 0), _MODEL)
        assert len(out["candidates"]) == 2
        assert out["top"][0]["class_id"] == 0

    def test_batch_of_two(self):
        out = serialize_classification_rich(
            [_cls_real((0.9, 0.1), 0), _cls_real((0.2, 0.8), 1)], _MODEL
        )
        assert len(out["batch"]) == 2
        assert out["batch"][1]["top"][0]["class_id"] == 1

    def test_tied_confidence_top_comes_from_class_id_not_sort(self):
        out = serialize_classification_rich(_cls_real((0.5, 0.5), 1), _MODEL)
        assert out["top"][0]["class_id"] == 1

    def test_single_object_multi_row_confidence_returns_batch(self):
        out = serialize_classification_rich(
            SimpleNamespace(
                confidence=np.asarray([[0.9, 0.1], [0.2, 0.8]]),
                class_id=np.asarray([0, 1]),
            ),
            _MODEL,
        )
        assert len(out["batch"]) == 2
        assert out["batch"][1]["top"][0]["class_id"] == 1


class _RLEMasks:
    def to_coco_rle_masks(self):
        return [{"size": [4, 4], "counts": b"02"}, {"size": [4, 4], "counts": "13"}]


def _iseg_rle():
    return SimpleNamespace(
        xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
        class_id=[0, 1],
        confidence=[0.9, 0.8],
        mask=_RLEMasks(),
    )


class TestRLEMasks:
    def test_compact_rle_masks_become_coco_dicts(self):
        out = serialize_instance_segmentation_compact(_iseg_rle(), _MODEL)
        assert out["mask"] == [
            {"format": "rle", "size": [4, 4], "counts": "02"},
            {"format": "rle", "size": [4, 4], "counts": "13"},
        ]

    def test_rich_rle_masks_are_per_detection(self):
        out = serialize_instance_segmentation_rich(_iseg_rle(), _MODEL)
        assert out["detections"][0]["mask"] == {
            "format": "rle",
            "size": [4, 4],
            "counts": "02",
        }
        assert out["detections"][1]["mask"]["counts"] == "13"

    def test_rich_dense_masks_unchanged(self):
        out = serialize_instance_segmentation_rich(_iseg(), _MODEL)
        assert out["detections"][0]["mask"] == [1]


class TestRichInstanceSegmentationWithoutBoxes:
    def test_dense_masks_without_xyxy_derive_boxes(self):
        mask = np.zeros((2, 6, 8), dtype=np.uint8)
        mask[0, 1:3, 2:5] = 1
        mask[1, 4:6, 0:2] = 1
        output = SimpleNamespace(
            class_id=[0, 1], confidence=[0.9, 0.8], mask=mask, xyxy=None
        )
        out = serialize_instance_segmentation_rich(output, _MODEL)
        assert out["detections"][0]["left_top"] == [2, 1]
        assert out["detections"][0]["right_bottom"] == [5, 3]
        assert out["detections"][1]["left_top"] == [0, 4]
        assert out["detections"][1]["right_bottom"] == [2, 6]
        assert out["detections"][1]["class_name"] == "b"

    def test_missing_xyxy_attribute_is_tolerated(self):
        mask = np.ones((1, 3, 4), dtype=np.uint8)
        output = SimpleNamespace(class_id=[0], confidence=[0.9], mask=mask)
        out = serialize_instance_segmentation_rich(output, _MODEL)
        assert out["detections"][0]["left_top"] == [0, 0]
        assert out["detections"][0]["right_bottom"] == [4, 3]

    def test_empty_mask_gets_zero_box(self):
        mask = np.zeros((1, 3, 4), dtype=np.uint8)
        output = SimpleNamespace(class_id=[0], confidence=[0.9], mask=mask)
        out = serialize_instance_segmentation_rich(output, _MODEL)
        assert out["detections"][0]["left_top"] == [0, 0]
        assert out["detections"][0]["right_bottom"] == [0, 0]

    def test_rle_masks_without_xyxy_omit_box_fields(self):
        output = SimpleNamespace(
            class_id=[0, 1], confidence=[0.9, 0.8], mask=_RLEMasks()
        )
        out = serialize_instance_segmentation_rich(output, _MODEL)
        assert len(out["detections"]) == 2
        for det in out["detections"]:
            assert "left_top" not in det and "right_bottom" not in det
            assert det["mask"]["format"] == "rle"


class TestCompactInstanceSegmentationWithoutBoxes:
    def test_dense_masks_without_xyxy_derive_boxes(self):
        mask = np.zeros((2, 6, 8), dtype=np.uint8)
        mask[0, 1:3, 2:5] = 1
        mask[1, 4:6, 0:2] = 1
        output = SimpleNamespace(class_id=[0, 1], confidence=[0.9, 0.8], mask=mask)
        out = serialize_instance_segmentation_compact(output, _MODEL)
        assert out["xyxy"] == [[2, 1, 5, 3], [0, 4, 2, 6]]
        assert out["class_id"] == [0, 1]

    def test_batch_without_xyxy_derives_boxes_per_item(self):
        mask = np.ones((1, 3, 4), dtype=np.uint8)
        item = SimpleNamespace(class_id=[0], confidence=[0.9], mask=mask)
        out = serialize_instance_segmentation_compact([item, item], _MODEL)
        assert [b["xyxy"] for b in out["batch"]] == [[[0, 0, 4, 3]]] * 2

    def test_rle_masks_without_xyxy_omit_xyxy(self):
        output = SimpleNamespace(
            class_id=[0, 1], confidence=[0.9, 0.8], mask=_RLEMasks()
        )
        out = serialize_instance_segmentation_compact(output, _MODEL)
        assert "xyxy" not in out
        assert out["mask"][0]["format"] == "rle"

    def test_torch_bool_mask_without_xyxy_matches_numpy(self):
        torch = pytest.importorskip("torch")
        mask = np.zeros((2, 4, 4), dtype=bool)
        mask[0, 1:3, 1:3] = True
        mask[1, 0:2, 2:4] = True
        numpy_out = serialize_instance_segmentation_compact(
            SimpleNamespace(class_id=[0, 1], confidence=[0.9, 0.8], mask=mask),
            _MODEL,
        )
        out = serialize_instance_segmentation_compact(
            SimpleNamespace(
                class_id=[0, 1],
                confidence=[0.9, 0.8],
                mask=torch.from_numpy(mask),
            ),
            _MODEL,
        )
        assert out["xyxy"] == numpy_out["xyxy"]

    def test_cuda_torch_mask_without_xyxy_derives_boxes(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        mask = np.zeros((2, 4, 4), dtype=bool)
        mask[0, 1:3, 1:3] = True
        mask[1, 0:2, 2:4] = True
        output = SimpleNamespace(
            class_id=[0, 1],
            confidence=[0.9, 0.8],
            mask=torch.from_numpy(mask).cuda(),
        )
        out = serialize_instance_segmentation_compact(output, _MODEL)
        assert out["xyxy"] == [[1, 1, 3, 3], [2, 0, 4, 2]]

    def test_explicit_xyxy_is_kept(self):
        out = serialize_instance_segmentation_compact(_iseg(), _MODEL)
        assert out["xyxy"] == [[0, 0, 1, 1]]


class TestSingleOutputsUnchanged:
    def test_classification_compact_single(self):
        out = serialize_classification_compact(_cls(), _MODEL)
        assert out["confidences"] == [0.9, 0.1]
        assert "batch" not in out

    def test_text_single(self):
        assert serialize_text("hello", _MODEL)["text"] == "hello"


def test_serialize_gaze_compact():
    from types import SimpleNamespace

    from inference_model_manager.serializers_typed import serialize_gaze_compact

    out = SimpleNamespace(yaw=[0.1, 0.2], pitch=[-0.3, 0.0])
    result = serialize_gaze_compact(out, model=None)
    assert result == {
        "type": "roboflow-gaze-compact-v1",
        "yaw": [0.1, 0.2],
        "pitch": [-0.3, 0.0],
    }


def test_serialize_gaze_compact_batch():
    from types import SimpleNamespace

    from inference_model_manager.serializers_typed import serialize_gaze_compact

    outs = [
        SimpleNamespace(yaw=[0.1], pitch=[0.2]),
        SimpleNamespace(yaw=[0.3], pitch=[0.4]),
    ]
    result = serialize_gaze_compact(outs, model=None)
    assert result["type"] == "roboflow-gaze-compact-v1"
    assert result["batch"] == [
        {"yaw": [0.1], "pitch": [0.2]},
        {"yaw": [0.3], "pitch": [0.4]},
    ]


def test_serialize_structured_ocr_compact():
    from types import SimpleNamespace

    from inference_model_manager.serializers_typed import (
        serialize_structured_ocr_compact,
    )

    det = SimpleNamespace(
        xyxy=[[0, 0, 10, 10]],
        class_id=[2],
        confidence=[0.9],
        bboxes_metadata=[{"text": "word"}],
    )
    model = SimpleNamespace(class_names=["block", "line", "word"])
    out = (["word"], [det])
    result = serialize_structured_ocr_compact(out, model)
    assert result["type"] == "roboflow-structured-ocr-compact-v1"
    assert result["class_names"] == ["block", "line", "word"]
    assert result["batch"] == [
        {
            "text": "word",
            "regions": {
                "xyxy": [[0, 0, 10, 10]],
                "class_id": [2],
                "confidence": [0.9],
                "texts": ["word"],
            },
        }
    ]


def test_serialize_sam_segmentation_compact():
    from types import SimpleNamespace

    from inference_model_manager.serializers_typed import (
        serialize_sam_segmentation_compact,
    )

    preds = [
        SimpleNamespace(masks="m0", scores="s0"),
        SimpleNamespace(masks="m1", scores="s1"),
    ]
    result = serialize_sam_segmentation_compact(preds, model=None)
    assert result["type"] == "roboflow-sam-segmentation-compact-v1"
    assert result["batch"] == [
        {"masks": "m0", "scores": "s0"},
        {"masks": "m1", "scores": "s1"},
    ]


def test_serialize_sam_segmentation_compact_single():
    from types import SimpleNamespace

    from inference_model_manager.serializers_typed import (
        serialize_sam_segmentation_compact,
    )

    pred = SimpleNamespace(masks="m0", scores="s0")
    result = serialize_sam_segmentation_compact(pred, model=None)
    assert result == {
        "type": "roboflow-sam-segmentation-compact-v1",
        "masks": "m0",
        "scores": "s0",
    }


def _det_with_metadata():
    return SimpleNamespace(
        xyxy=[[0, 0, 1, 1]],
        class_id=[0],
        confidence=[0.9],
        image_metadata={"class_names": ["bolt", "screw"]},
    )


def _det_without_metadata():
    return SimpleNamespace(xyxy=[[0, 0, 1, 1]], class_id=[0], confidence=[0.9])


class TestDetectionsClassNamesMetadataFallback:
    def test_compact_falls_back_to_image_metadata_when_model_lacks_class_names(self):
        from inference_model_manager.serializers_typed import (
            serialize_detections_compact,
        )

        out = serialize_detections_compact(_det_with_metadata(), None)
        assert out["class_names"] == ["bolt", "screw"]

    def test_compact_model_class_names_win_over_metadata(self):
        from inference_model_manager.serializers_typed import (
            serialize_detections_compact,
        )

        out = serialize_detections_compact(_det_with_metadata(), _MODEL)
        assert out["class_names"] == ["a", "b"]

    def test_compact_batch_falls_back_to_first_detection_with_metadata(self):
        from inference_model_manager.serializers_typed import (
            serialize_detections_compact,
        )

        out = serialize_detections_compact(
            [_det_without_metadata(), _det_with_metadata()], None
        )
        assert out["class_names"] == ["bolt", "screw"]

    def test_compact_class_names_stay_none_without_model_or_metadata(self):
        from inference_model_manager.serializers_typed import (
            serialize_detections_compact,
        )

        out = serialize_detections_compact(
            [_det_without_metadata(), _det_without_metadata()], None
        )
        assert out["class_names"] is None

    def test_rich_falls_back_to_image_metadata(self):
        from inference_model_manager.serializers_typed import serialize_detections_rich

        out = serialize_detections_rich(_det_with_metadata(), None)
        assert out["detections"][0]["class_name"] == "bolt"


def test_serialize_sam3_text_segmentation_turns_library_scores_into_floats():
    import torch

    masks = np.zeros((2, 4, 4), dtype=bool)
    output = [
        [
            {
                "prompt_index": 0,
                "masks": masks,
                "scores": [torch.tensor(0.75), np.float32(0.5)],
            }
        ]
    ]

    result = serialize_sam3_text_segmentation(output, _MODEL)

    assert result["type"] == "roboflow-generic-v1"
    (prompt_result,) = result["data"][0]
    assert prompt_result["scores"] == [0.75, 0.5]
    assert all(type(score) is float for score in prompt_result["scores"])
    assert prompt_result["masks"] is masks
    assert output[0][0]["scores"][0].dtype == torch.float32


def test_serialize_sam3_text_segmentation_accepts_a_single_image_result():
    result = serialize_sam3_text_segmentation(
        [{"prompt_index": 0, "masks": [], "scores": [np.float64(0.25)]}], _MODEL
    )

    assert result["data"] == [{"prompt_index": 0, "masks": [], "scores": [0.25]}]


def _anomaly(include_map: bool, *, is_anomalous: bool = True):
    metadata = {
        "anomaly_score": 3.5,
        "anomaly_threshold": 2.0,
        "anomaly_scale": 0.5,
        "is_anomalous": is_anomalous,
    }
    if include_map:
        metadata["anomaly_map"] = np.asarray([[0.0, 1.5], [2.5, 3.5]], np.float32)

    return SimpleNamespace(
        confidence=np.asarray([[0.1, 0.9]]),
        class_id=np.asarray([1]),
        images_metadata=[metadata],
    )


class TestClassificationAnomalyFields:
    @pytest.mark.parametrize(
        "serializer", [serialize_classification_compact, serialize_classification_rich]
    )
    def test_anomaly_score_threshold_and_decision_are_kept(self, serializer):
        out = serializer(_anomaly(include_map=False, is_anomalous=False), _MODEL)

        assert out["anomaly_score"] == 3.5
        assert out["anomaly_threshold"] == 2.0
        assert out["is_anomalous"] is False
        assert "anomaly_map" not in out

    @pytest.mark.parametrize(
        "serializer", [serialize_classification_compact, serialize_classification_rich]
    )
    def test_anomaly_map_is_kept_when_the_model_returned_it(self, serializer):
        out = serializer(_anomaly(include_map=True), _MODEL)

        assert np.asarray(out["anomaly_map"]).tolist() == [[0.0, 1.5], [2.5, 3.5]]

    @pytest.mark.parametrize(
        "serializer", [serialize_classification_compact, serialize_classification_rich]
    )
    def test_batched_anomaly_items_keep_their_own_fields(self, serializer):
        out = serializer(
            [_anomaly(include_map=True), _anomaly(False, is_anomalous=False)], _MODEL
        )

        assert out["batch"][0]["is_anomalous"] is True
        assert "anomaly_map" in out["batch"][0]
        assert out["batch"][1]["is_anomalous"] is False
        assert "anomaly_map" not in out["batch"][1]

    def test_plain_classification_has_no_anomaly_fields(self):
        plain = SimpleNamespace(
            confidence=np.asarray([[0.9, 0.1]]),
            class_id=np.asarray([0]),
            images_metadata=None,
        )

        compact = serialize_classification_compact(plain, _MODEL)
        rich = serialize_classification_rich(plain, _MODEL)

        assert set(compact) == {"type", "class_names", "confidences", "top_classes_ids"}
        assert set(rich) == {"type", "candidates", "top"}


def _two_image_anomaly_prediction(include_anomaly_map: bool):
    import torch

    from inference_models.models.common.anomaly_detection import (
        AnomalyCalibration,
        AnomalyRawPrediction,
        post_process_anomaly_scores,
    )

    raw = AnomalyRawPrediction(
        scores=torch.tensor([0.5, 3.0]),
        maps=torch.tensor([[[0.0, 0.5], [0.5, 0.5]], [[1.0, 2.0], [3.0, 3.0]]]),
        original_sizes_hw=[(8, 8), (8, 8)],
    )
    prediction = post_process_anomaly_scores(
        raw,
        calibration=AnomalyCalibration(threshold=2.0, scale=1.0),
        include_anomaly_map=include_anomaly_map,
        confidence="default",
        recommended_parameters=None,
    )

    return prediction


class TestClassificationCompactMultiRowAnomaly:
    def test_each_image_keeps_its_own_anomaly_fields(self):
        out = serialize_classification_compact(
            _two_image_anomaly_prediction(include_anomaly_map=True), _MODEL
        )

        first, second = out["batch"]
        assert [first["anomaly_score"], second["anomaly_score"]] == [0.5, 3.0]
        assert [first["is_anomalous"], second["is_anomalous"]] == [False, True]
        assert first["anomaly_threshold"] == second["anomaly_threshold"] == 2.0
        assert first["anomaly_scale"] == second["anomaly_scale"] == 1.0
        assert np.asarray(first["anomaly_map"]).tolist() == [[0.0, 0.5], [0.5, 0.5]]
        assert np.asarray(second["anomaly_map"]).tolist() == [[1.0, 2.0], [3.0, 3.0]]

    def test_each_item_has_the_single_image_shape(self):
        prediction = _two_image_anomaly_prediction(include_anomaly_map=False)

        out = serialize_classification_compact(prediction, _MODEL)

        assert "confidences" not in out
        for index, item in enumerate(out["batch"]):
            assert np.asarray(item["confidences"]).tolist() == (
                np.asarray(prediction.confidence[index : index + 1]).tolist()
            )
            assert np.asarray(item["top_classes_ids"]).tolist() == [index]
            assert "anomaly_map" not in item

    def test_multi_row_plain_classification_stays_flat(self):
        plain = SimpleNamespace(
            confidence=np.asarray([[0.9, 0.1], [0.2, 0.8]]),
            class_id=np.asarray([0, 1]),
            images_metadata=None,
        )

        out = serialize_classification_compact(plain, _MODEL)

        assert set(out) == {"type", "class_names", "confidences", "top_classes_ids"}
