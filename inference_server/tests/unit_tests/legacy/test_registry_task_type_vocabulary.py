import asyncio

import pytest

from tests.unit_tests.legacy.conftest import FakeGateway


@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("sam2/hiera_large", "unsupervised-segmentation"),
        ("moondream2/moondream2_2b_jul24", "llm"),
        ("smolvlm2/smolvlm-2.2b-instruct", "lmm"),
        ("doctr/doctr_default", "ocr"),
        ("trocr/trocr-base-printed", "ocr"),
        ("yolo_world/l", "object-detection"),
        ("grounding_dino/groundingdino_swint_ogc", "object-detection"),
        ("owlv2/owlv2-base-patch16-ensemble", "object-detection"),
        ("clip/ViT-B-16", "embedding"),
    ],
)
def test_registry_reports_legacy_task_type_for_core_models(
    legacy_client, model_id, expected
):
    gw = FakeGateway(model_info={model_id: {"actions": {"infer": {}}}})
    client = legacy_client(gw)

    added = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})
    registry = client.get("/model/registry")

    assert added.status_code == 200
    assert added.json()["models"][0]["task_type"] == expected
    assert [m["task_type"] for m in registry.json()["models"]] == [expected]


@pytest.mark.parametrize(
    "platform_task_type, expected",
    [
        ("multi-label-classification", "classification"),
        ("open-vocabulary-object-detection", "object-detection"),
        ("vlm", "lmm"),
        ("structured-ocr", "ocr"),
        ("text-only-ocr", "ocr"),
        ("interactive-instance-segmentation", "unsupervised-segmentation"),
        ("object-detection", "object-detection"),
        ("semantic-segmentation", "semantic-segmentation"),
    ],
)
def test_registry_translates_platform_task_type_for_project_models(
    legacy_client, fake_stat, platform_task_type, expected
):
    fake_stat["ds/1"] = (platform_task_type, "infer")
    gw = FakeGateway(model_info={"ds/1": {"actions": {"infer": {}}}})
    client = legacy_client(gw)

    client.post("/model/add", json={"model_id": "ds/1", "api_key": "k"})

    assert [m["task_type"] for m in client.get("/model/registry").json()["models"]] == [
        expected
    ]


@pytest.mark.parametrize(
    "mro_name, expected",
    [
        ("MultiLabelClassificationModel", "classification"),
        ("StructuredOCRModel", "ocr"),
        ("Qwen25VLHF", "lmm"),
        ("OWLv2HF", "object-detection"),
        ("SAM2Torch", "unsupervised-segmentation"),
        ("ClassificationModel", "classification"),
    ],
)
def test_registry_translates_task_type_of_models_without_a_route(
    legacy_client, mro_name, expected
):
    gw = FakeGateway(model_info={"other/2": {"model_mro_names": [mro_name]}})
    client = legacy_client(gw)
    asyncio.run(gw.load("other/2"))

    assert [m["task_type"] for m in client.get("/model/registry").json()["models"]] == [
        expected
    ]


@pytest.mark.parametrize(
    "class_name, expected",
    [
        ("RFDetrForOrientedObjectDetectionONNX", "oriented-object-detection"),
        ("RFDetrForOrientedObjectDetectionTRT", "oriented-object-detection"),
        ("RFDetrForObjectDetectionONNX", "object-detection"),
        ("RFDetrForObjectDetectionTRT", "object-detection"),
    ],
)
def test_registry_reports_oriented_box_rfdetr_models_by_their_own_task_type(
    legacy_client, fake_stat, class_name, expected
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {
                "actions": {"infer": {}},
                "model_class_name": class_name,
                "model_mro_names": [class_name, "ObjectDetectionModel", "object"],
            }
        }
    )
    client = legacy_client(gw)

    added = client.post("/model/add", json={"model_id": "ds/1", "api_key": "k"})

    assert added.json()["models"][0]["task_type"] == expected
    assert [m["task_type"] for m in client.get("/model/registry").json()["models"]] == [
        expected
    ]


def test_usage_row_reports_oriented_box_rfdetr_models_by_their_own_task_type():
    from inference_server.legacy import bridge as bridge_mod

    route = bridge_mod.Route(
        model_id="ds/1",
        registry_id="ds/1",
        task_type="object-detection",
        action="infer",
        model_class_name="RFDetrForOrientedObjectDetectionONNX",
    )

    assert (
        bridge_mod._usage_details(route, "ds/1")["task_type"]
        == "oriented-object-detection"
    )


@pytest.mark.parametrize(
    "class_name, platform_task_type, expected",
    [
        ("MoonDream2HF", "vlm", "llm"),
        ("SAM3Torch", "instance-segmentation", "unsupervised-segmentation"),
        ("SAM2Torch", "instance-segmentation", "unsupervised-segmentation"),
        ("SAMTorch", "instance-segmentation", "unsupervised-segmentation"),
    ],
)
def test_registry_reports_adapter_task_type_for_core_classes_under_project_ids(
    legacy_client, fake_stat, class_name, platform_task_type, expected
):
    fake_stat["ds/1"] = (platform_task_type, "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {
                "actions": {"infer": {}},
                "model_class_name": class_name,
                "model_mro_names": [class_name, "object"],
            }
        }
    )
    client = legacy_client(gw)

    added = client.post("/model/add", json={"model_id": "ds/1", "api_key": "k"})

    assert added.json()["models"][0]["task_type"] == expected
    assert [m["task_type"] for m in client.get("/model/registry").json()["models"]] == [
        expected
    ]


def test_usage_row_reports_moondream_project_model_as_llm():
    from inference_server.legacy import bridge as bridge_mod

    route = bridge_mod.Route(
        model_id="ds/1",
        registry_id="ds/1",
        task_type="vlm",
        action="prompt",
        model_class_name="MoonDream2HF",
    )

    assert bridge_mod._usage_details(route, "ds/1")["task_type"] == "llm"
