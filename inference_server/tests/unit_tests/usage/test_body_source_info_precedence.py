from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np
import pytest

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.usage.test_request_hook import (
    _clip_gateway,
    _image,
    _model_row,
    _request_row,
)


def _url(path, query_source_info):
    if query_source_info is None:
        return path

    return f"{path}?{urlencode({'source_info': query_source_info})}"


def _body(body, body_source_info):
    if body_source_info is None:
        return body

    return {**body, "source_info": body_source_info}


def _depth_gateway():
    gateway = FakeGateway(
        predictions={
            ("depth-anything-v2/small", "infer"): np.array(
                [[0.0, 1.0], [2.0, 3.0]], dtype=np.float32
            )
        },
        model_info={"depth-anything-v2/small": {"actions": {"infer": {}}}},
    )

    return gateway


def _sam3_gateway():
    gateway = FakeGateway(
        predictions={
            ("sam3/sam3_final", "segment_with_text_prompts"): [
                {"prompt_index": 0, "masks": np.zeros((0, 6, 8)), "scores": []}
            ],
            ("sam3/sam3_final", "segment_with_visual_prompts"): [
                SimpleNamespace(
                    masks=np.zeros((1, 1, 6, 8), dtype=np.float32),
                    scores=np.array([[0.9]]),
                    logits=np.zeros((1, 1, 256, 256), dtype=np.float32),
                )
            ],
        },
        model_info={
            "sam3/sam3_final": {
                "actions": {
                    "segment_with_text_prompts": {},
                    "segment_with_visual_prompts": {},
                }
            },
        },
    )

    return gateway


SOURCE_INFO_CASES = [
    ("q", None, "q"),
    (None, "b", "b"),
    ("q", "b", "b"),
    ("q", "external", "q"),
    (None, None, None),
]


def _assert_source_info(usage_collector, expected):
    for row in (_request_row(usage_collector), _model_row(usage_collector)):
        assert row["resource_details"].get("source_info") == expected


@pytest.mark.parametrize("query,body,expected", SOURCE_INFO_CASES)
def test_clip_embed_text_rows_take_the_body_source_info_first(
    usage_client, usage_collector, query, body, expected
):
    client = usage_client(_clip_gateway())

    response = client.post(
        _url("/clip/embed_text", query),
        json=_body({"text": "a", "api_key": "k"}, body),
    )

    assert response.status_code == 200, response.text
    _assert_source_info(usage_collector, expected)


@pytest.mark.parametrize("body", ["", None])
def test_clip_embed_text_rows_take_the_query_when_the_body_source_info_is_empty(
    usage_client, usage_collector, body
):
    client = usage_client(_clip_gateway())

    response = client.post(
        _url("/clip/embed_text", "q"),
        json={"text": "a", "api_key": "k", "source_info": body},
    )

    assert response.status_code == 200, response.text
    _assert_source_info(usage_collector, "q")


@pytest.mark.parametrize(
    "path",
    ["/infer/depth-estimation", "/infer/depth-estimation/depth-anything-v2/small"],
)
@pytest.mark.parametrize("query,body,expected", SOURCE_INFO_CASES)
def test_depth_estimation_rows_take_the_body_source_info_first(
    usage_client, usage_collector, path, query, body, expected
):
    client = usage_client(_depth_gateway())

    response = client.post(
        _url(path, query),
        json=_body({"image": _image(), "api_key": "k"}, body),
    )

    assert response.status_code == 200, response.text
    _assert_source_info(usage_collector, expected)


def _detection(mask=None):
    prediction = SimpleNamespace(
        xyxy=np.array([[1, 1, 5, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    if mask is not None:
        prediction.mask = mask

    return prediction


@pytest.mark.parametrize(
    "path,task_type,prediction",
    [
        ("/infer/object_detection", "object-detection", _detection()),
        (
            "/infer/instance_segmentation",
            "instance-segmentation",
            _detection(np.ones((1, 6, 8), dtype=bool)),
        ),
    ],
)
def test_typed_infer_rows_take_the_body_source_info_when_both_are_sent(
    usage_client, usage_collector, fake_stat, path, task_type, prediction
):
    fake_stat["ds/1"] = (task_type, "infer")
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): prediction},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        _url(path, "workflowEvals"),
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image(),
            "source_info": "b",
        },
    )

    assert response.status_code == 200, response.text
    _assert_source_info(usage_collector, "b")


def test_yolo_world_row_takes_the_body_source_info_when_both_are_sent(
    usage_client, usage_collector
):
    client = usage_client(FakeGateway())

    response = client.post(
        _url("/yolo_world/infer", "workflowEvals"),
        json={"image": _image(), "api_key": "k", "text": ["cat"], "source_info": "b"},
    )

    assert response.status_code == 404
    assert _request_row(usage_collector)["resource_details"]["source_info"] == "b"
    assert [row["category"] for row in usage_collector.rows] == ["request"]


@pytest.mark.parametrize(
    "query,body,expected",
    [
        ("q", None, "q"),
        (None, "b", "b"),
        ("q", "b", "q"),
        ("external", "b", "b"),
        (None, None, None),
    ],
)
@pytest.mark.parametrize(
    "path,payload",
    [
        (
            "/sam3/concept_segment",
            {"model_id": "sam3/sam3_final", "prompts": [{"text": "cat"}]},
        ),
        ("/sam3/visual_segment", {}),
    ],
)
def test_sam3_segment_rows_take_the_query_source_info_first(
    usage_client, usage_collector, monkeypatch, path, payload, query, body, expected
):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    client = usage_client(_sam3_gateway())

    response = client.post(
        _url(path, query),
        json=_body({"image": _image(), "api_key": "k", **payload}, body),
    )

    assert response.status_code == 200, response.text
    _assert_source_info(usage_collector, expected)
