from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch


def _assert_detections_match(
    actual: Any,
    expected_confidence: torch.Tensor,
    expected_class_id: torch.Tensor,
    expected_xyxy: torch.Tensor,
) -> None:
    """Match detections as a set while enforcing confidence-descending output."""
    actual_confidence = actual.confidence.cpu()
    actual_class_id = actual.class_id.cpu()
    actual_xyxy = actual.xyxy.cpu()
    expected_confidence = expected_confidence.cpu()
    expected_class_id = expected_class_id.cpu()
    expected_xyxy = expected_xyxy.cpu()

    assert actual_confidence.shape == expected_confidence.shape
    assert actual_class_id.shape == expected_class_id.shape
    assert actual_xyxy.shape == expected_xyxy.shape
    assert torch.all(actual_confidence[:-1] >= actual_confidence[1:]), (
        f"Detections are not ordered by decreasing confidence: "
        f"{actual_confidence.tolist()}"
    )

    unmatched_actual_indices = set(range(actual_confidence.shape[0]))
    for expected_index in range(expected_confidence.shape[0]):
        matching_actual_indices = [
            actual_index
            for actual_index in unmatched_actual_indices
            if actual_class_id[actual_index] == expected_class_id[expected_index]
            and torch.isclose(
                actual_confidence[actual_index],
                expected_confidence[expected_index],
                atol=0.01,
            )
            and torch.allclose(
                actual_xyxy[actual_index],
                expected_xyxy[expected_index],
                atol=5,
            )
        ]
        assert matching_actual_indices, (
            f"No detection matches expected index {expected_index}: "
            f"confidence={expected_confidence[expected_index].item()}, "
            f"class_id={expected_class_id[expected_index].item()}, "
            f"xyxy={expected_xyxy[expected_index].tolist()}"
        )
        unmatched_actual_indices.remove(matching_actual_indices[0])

    assert not unmatched_actual_indices


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_numpy(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_numpy: np.ndarray,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    # when
    predictions = model(coins_counting_image_numpy)

    # then
    expected_confidence = torch.tensor(
        [
            0.9697,
            0.9622,
            0.9612,
            0.9607,
            0.9602,
            0.9601,
            0.9563,
            0.9522,
            0.8563,
            0.8026,
            0.4912,
        ]
    )
    expected_class_id = torch.tensor(
        [1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 3], dtype=torch.int32
    )
    expected_xyxy = torch.tensor(
        [
            [1172, 2633, 1376, 2848],
            [1091, 2356, 1259, 2523],
            [1316, 531, 3024, 1962],
            [1741, 2299, 1918, 2469],
            [1458, 2304, 1628, 2473],
            [1254, 2061, 1425, 2231],
            [1706, 2579, 1888, 2761],
            [1501, 1884, 1724, 2095],
            [922, 1842, 1095, 2007],
            [2677, 803, 2874, 978],
            [2677, 803, 2874, 978],
        ],
        dtype=torch.int32,
    )
    _assert_detections_match(
        actual=predictions[0],
        expected_confidence=expected_confidence,
        expected_class_id=expected_class_id,
        expected_xyxy=expected_xyxy,
    )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_independent_public_stages_match_composed_inference(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_numpy: np.ndarray,
) -> None:
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )
    preprocess_readiness = model._scheduler._preprocess_readiness
    with patch.object(
        preprocess_readiness,
        "record",
        wraps=preprocess_readiness.record,
    ) as record_readiness:
        expected = model(coins_counting_image_numpy)
    record_readiness.assert_called_once()

    pre_processed, metadata = model.pre_process(coins_counting_image_numpy)
    assert preprocess_readiness.consume(pre_processed) is None
    raw_predictions = model.forward(pre_processed)
    actual = model.post_process(raw_predictions, metadata)

    assert len(actual) == len(expected)
    for actual_image, expected_image in zip(actual, expected):
        torch.testing.assert_close(actual_image.xyxy, expected_image.xyxy)
        torch.testing.assert_close(actual_image.class_id, expected_image.class_id)
        torch.testing.assert_close(
            actual_image.confidence,
            expected_image.confidence,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_batch_numpy(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_numpy: np.ndarray,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    # when
    predictions = model([coins_counting_image_numpy, coins_counting_image_numpy])

    # then
    expected_confidence = torch.tensor(
        [
            0.9697,
            0.9622,
            0.9612,
            0.9607,
            0.9602,
            0.9601,
            0.9563,
            0.9522,
            0.8563,
            0.8026,
            0.4912,
        ]
    )
    expected_class_id = torch.tensor(
        [1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 3], dtype=torch.int32
    )
    expected_xyxy = torch.tensor(
        [
            [1172, 2633, 1376, 2848],
            [1091, 2356, 1259, 2523],
            [1316, 531, 3024, 1962],
            [1741, 2299, 1918, 2469],
            [1458, 2304, 1628, 2473],
            [1254, 2061, 1425, 2231],
            [1706, 2579, 1888, 2761],
            [1501, 1884, 1724, 2095],
            [922, 1842, 1095, 2007],
            [2677, 803, 2874, 978],
            [2677, 803, 2874, 978],
        ],
        dtype=torch.int32,
    )
    for prediction in predictions:
        _assert_detections_match(
            actual=prediction,
            expected_confidence=expected_confidence,
            expected_class_id=expected_class_id,
            expected_xyxy=expected_xyxy,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_torch(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_torch: torch.Tensor,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    # when
    predictions = model(coins_counting_image_torch)

    # then
    expected_confidence = torch.tensor(
        [
            0.9686,
            0.9668,
            0.9668,
            0.9292,
            0.9239,
            0.8371,
            0.8295,
            0.7957,
            0.7114,
            0.5794,
            0.5176,
            0.4922,
        ]
    )
    expected_class_id = torch.tensor(
        [1, 1, 1, 4, 1, 3, 1, 1, 3, 3, 6, 1], dtype=torch.int32
    )
    expected_xyxy = torch.tensor(
        [
            [1171, 2632, 1379, 2845],
            [1458, 2305, 1631, 2471],
            [1090, 2354, 1261, 2520],
            [1315, 523, 3029, 1963],
            [1498, 1883, 1726, 2093],
            [2674, 801, 2878, 980],
            [1702, 2571, 1892, 2760],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
            [1737, 2289, 1922, 2472],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
        ],
        dtype=torch.int32,
    )
    _assert_detections_match(
        actual=predictions[0],
        expected_confidence=expected_confidence,
        expected_class_id=expected_class_id,
        expected_xyxy=expected_xyxy,
    )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_torch_multiple_predictions_in_row(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_torch: torch.Tensor,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    for _ in range(8):
        # when
        predictions = model(coins_counting_image_torch)

        # then
        expected_confidence = torch.tensor(
            [
                0.9686,
                0.9668,
                0.9668,
                0.9292,
                0.9239,
                0.8371,
                0.8295,
                0.7957,
                0.7114,
                0.5794,
                0.5176,
                0.4922,
            ]
        )
        expected_class_id = torch.tensor(
            [1, 1, 1, 4, 1, 3, 1, 1, 3, 3, 6, 1], dtype=torch.int32
        )
        expected_xyxy = torch.tensor(
            [
                [1171, 2632, 1379, 2845],
                [1458, 2305, 1631, 2471],
                [1090, 2354, 1261, 2520],
                [1315, 523, 3029, 1963],
                [1498, 1883, 1726, 2093],
                [2674, 801, 2878, 980],
                [1702, 2571, 1892, 2760],
                [1249, 2059, 1428, 2233],
                [918, 1838, 1099, 2007],
                [1737, 2289, 1922, 2472],
                [1249, 2059, 1428, 2233],
                [918, 1838, 1099, 2007],
            ],
            dtype=torch.int32,
        )
        _assert_detections_match(
            actual=predictions[0],
            expected_confidence=expected_confidence,
            expected_class_id=expected_class_id,
            expected_xyxy=expected_xyxy,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_torch_list(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_torch: torch.Tensor,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    # when
    predictions = model([coins_counting_image_torch, coins_counting_image_torch])

    # then
    expected_confidence = torch.tensor(
        [
            0.9686,
            0.9668,
            0.9668,
            0.9292,
            0.9239,
            0.8371,
            0.8295,
            0.7957,
            0.7114,
            0.5794,
            0.5176,
            0.4922,
        ]
    )
    expected_class_id = torch.tensor(
        [1, 1, 1, 4, 1, 3, 1, 1, 3, 3, 6, 1], dtype=torch.int32
    )
    expected_xyxy = torch.tensor(
        [
            [1171, 2632, 1379, 2845],
            [1458, 2305, 1631, 2471],
            [1090, 2354, 1261, 2520],
            [1315, 523, 3029, 1963],
            [1498, 1883, 1726, 2093],
            [2674, 801, 2878, 980],
            [1702, 2571, 1892, 2760],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
            [1737, 2289, 1922, 2472],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
        ],
        dtype=torch.int32,
    )
    for prediction in predictions:
        _assert_detections_match(
            actual=prediction,
            expected_confidence=expected_confidence,
            expected_class_id=expected_class_id,
            expected_xyxy=expected_xyxy,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_torch_batch(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_torch: torch.Tensor,
) -> None:
    # given
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )

    # when
    predictions = model(
        torch.stack([coins_counting_image_torch, coins_counting_image_torch], dim=0)
    )

    # then
    expected_confidence = torch.tensor(
        [
            0.9686,
            0.9668,
            0.9668,
            0.9292,
            0.9239,
            0.8371,
            0.8295,
            0.7957,
            0.7114,
            0.5794,
            0.5176,
            0.4922,
        ]
    )
    expected_class_id = torch.tensor(
        [1, 1, 1, 4, 1, 3, 1, 1, 3, 3, 6, 1], dtype=torch.int32
    )
    expected_xyxy = torch.tensor(
        [
            [1171, 2632, 1379, 2845],
            [1458, 2305, 1631, 2471],
            [1090, 2354, 1261, 2520],
            [1315, 523, 3029, 1963],
            [1498, 1883, 1726, 2093],
            [2674, 801, 2878, 980],
            [1702, 2571, 1892, 2760],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
            [1737, 2289, 1922, 2472],
            [1249, 2059, 1428, 2233],
            [918, 1838, 1099, 2007],
        ],
        dtype=torch.int32,
    )
    for prediction in predictions:
        _assert_detections_match(
            actual=prediction,
            expected_confidence=expected_confidence,
            expected_class_id=expected_class_id,
            expected_xyxy=expected_xyxy,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_cudagraph_output_matches_non_cudagraph_output(
    rfdetr_nano_t4_trt_package: str,
    dog_image_numpy: np.ndarray,
    bike_image_numpy: np.ndarray,
) -> None:
    from inference_models import AutoModel
    from inference_models.models.common.trt import TRTCudaGraphCache

    trt_cuda_graph_cache = TRTCudaGraphCache(capacity=16)
    model = AutoModel.from_pretrained(
        model_id_or_path=rfdetr_nano_t4_trt_package,
        device=torch.device("cuda:0"),
        trt_cuda_graph_cache=trt_cuda_graph_cache,
    )

    pre_processed_1, _ = model.pre_process(dog_image_numpy)
    pre_processed_2, _ = model.pre_process(bike_image_numpy)

    outputs = []
    for pre_processed in [pre_processed_1, pre_processed_2]:
        no_graph = model.forward(pre_processed, disable_cuda_graphs=True)
        capture_graph = model.forward(pre_processed)
        replay_graph = model.forward(pre_processed)

        outputs.append((no_graph, capture_graph, replay_graph))

    for image_outputs in outputs:
        no_graph, capture_graph, replay_graph = image_outputs
        for result_idx in range(2):
            assert torch.allclose(
                no_graph[result_idx],
                capture_graph[result_idx],
                atol=1e-6,
            )
            assert torch.allclose(
                no_graph[result_idx],
                replay_graph[result_idx],
                atol=1e-6,
            )

    # make sure that the allcloses aren't true because of buffer aliasing or something weird
    # outputs should be different between images and the same between execution branches.
    for execution_branch_idx in range(3):
        for result_idx in range(2):
            assert not torch.allclose(
                outputs[0][execution_branch_idx][result_idx],
                outputs[1][execution_branch_idx][result_idx],
                atol=1e-6,
            )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_cuda_graph_pool_output_matches_single_graph_output(
    rfdetr_nano_t4_trt_package: str,
    dog_image_numpy: np.ndarray,
    bike_image_numpy: np.ndarray,
) -> None:
    from inference_models import AutoModel
    from inference_models.models.common.trt import TRTCudaGraphCache

    device = torch.device("cuda:0")
    single_graph_model = AutoModel.from_pretrained(
        model_id_or_path=rfdetr_nano_t4_trt_package,
        device=device,
        trt_cuda_graph_cache=TRTCudaGraphCache(capacity=16),
    )
    pooled_cache = TRTCudaGraphCache(capacity=16, graphs_per_shape=3)
    pooled_model = AutoModel.from_pretrained(
        model_id_or_path=rfdetr_nano_t4_trt_package,
        device=device,
        trt_cuda_graph_cache=pooled_cache,
    )
    # The engine takes one image per batch, so 7 images make 7 chunks for 3 graphs.
    images = [dog_image_numpy, bike_image_numpy] * 3 + [dog_image_numpy]
    pre_processed, _ = single_graph_model.pre_process(images)

    single_graph_model.forward(pre_processed)  # capture
    single_graph = single_graph_model.forward(pre_processed)
    capture_pool = pooled_model.forward(pre_processed)
    replay_pool = pooled_model.forward(pre_processed)

    chunk_key = ((1, *pre_processed.shape[1:]), pre_processed.dtype, device)
    assert len(pooled_cache[chunk_key].replicas) == 2
    for result_idx in range(2):
        assert torch.equal(single_graph[result_idx], capture_pool[result_idx])
        assert torch.equal(single_graph[result_idx], replay_pool[result_idx])
        # make sure the outputs aren't equal because of buffer aliasing:
        # consecutive images differ, so do their outputs.
        assert not torch.allclose(
            replay_pool[result_idx][0],
            replay_pool[result_idx][1],
            atol=1e-6,
        )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_outputs_match_expected_shapes(
    rfdetr_nano_t4_trt_package: str,
    dog_image_numpy: np.ndarray,
) -> None:
    from inference_models import AutoModel
    from inference_models.models.common.trt import TRTCudaGraphCache

    trt_cuda_graph_cache = TRTCudaGraphCache(capacity=16)
    model = AutoModel.from_pretrained(
        model_id_or_path=rfdetr_nano_t4_trt_package,
        device=torch.device("cuda:0"),
        trt_cuda_graph_cache=trt_cuda_graph_cache,
    )

    pre_processed, _ = model.pre_process(dog_image_numpy)

    output = model.forward(pre_processed, disable_cuda_graphs=True)

    assert output[0].shape == (1, 300, 4)
    assert output[1].shape == (1, 300, 91)

    output = model.forward(pre_processed)  # capture

    assert output[0].shape == (1, 300, 4)
    assert output[1].shape == (1, 300, 91)

    output = model.forward(pre_processed)  # replay

    assert output[0].shape == (1, 300, 4)
    assert output[1].shape == (1, 300, 91)


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_per_class_confidence_filters_detections(
    rfdetr_coin_counting_trt_package: str,
    coins_counting_image_numpy: np.ndarray,
) -> None:
    from inference_models.models.rfdetr.rfdetr_object_detection_trt import (
        RFDetrForObjectDetectionTRT,
    )
    from inference_models.weights_providers.entities import RecommendedParameters

    model = RFDetrForObjectDetectionTRT.from_pretrained(
        model_name_or_path=rfdetr_coin_counting_trt_package,
        engine_host_code_allowed=True,
    )
    class_names = list(model.class_names)
    model.recommended_parameters = RecommendedParameters(
        confidence=0.3,
        per_class_confidence={class_names[1]: 1.01},
    )
    predictions = model(coins_counting_image_numpy, confidence="best")
    assert 1 not in predictions[0].class_id.cpu().tolist()
