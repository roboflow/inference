"""Unit tests for registry_defaults — class-vs-MRO skip logic on _register_from_config."""

import gc
import importlib
import inspect
import threading

import pytest

from inference_model_manager import registry_defaults
from inference_model_manager.registry import ModelRegistry
from inference_models.errors import MissingDependencyError

PREPROC_FLAGS = {
    "disable_preproc_contrast",
    "disable_preproc_grayscale",
    "disable_preproc_static_crop",
}


def test_subclass_override_registers_after_base(monkeypatch):
    """Subclass config must register even when a base class with same action is already registered.

    Regression: previously _register_from_config used get_entry_for_class (MRO-walking)
    to decide whether to skip. After Base.infer was registered, Sub.infer would be
    silently skipped, and Sub instances would inherit Base's validator instead of
    their own (e.g. open-vocabulary detection missing the `classes` requirement).
    """

    def base_validator(kwargs):
        return {"validator": "base", **kwargs}

    def sub_validator(kwargs):
        return {"validator": "sub", **kwargs}

    def fake_serializer(out, model):
        return {}

    fake_configs = {
        "FakeBase": [
            ("infer", "infer", True, {}, "base_v", "fake_ser", "fake-base-v1"),
        ],
        "FakeSub": [
            ("infer", "infer", True, {}, "sub_v", "fake_ser", "fake-sub-v1"),
        ],
    }
    fake_validators = {"base_v": base_validator, "sub_v": sub_validator}
    fake_serializers = {"fake_ser": fake_serializer}

    test_registry = ModelRegistry()
    monkeypatch.setattr(registry_defaults, "registry", test_registry)
    monkeypatch.setattr(registry_defaults, "_ACTION_CONFIGS", fake_configs)
    monkeypatch.setattr(
        registry_defaults,
        "_resolve_validator",
        lambda name: fake_validators[name],
    )
    monkeypatch.setattr(
        registry_defaults,
        "_resolve_serializer",
        lambda name: fake_serializers[name],
    )

    class FakeBase:
        pass

    class FakeSub(FakeBase):
        pass

    registry_defaults._register_from_config(FakeBase)
    registry_defaults._register_from_config(FakeSub)

    base_entry = test_registry.get_entry(FakeBase(), "infer")
    sub_entry = test_registry.get_entry(FakeSub(), "infer")

    assert base_entry is not None
    assert sub_entry is not None
    assert base_entry.response_type == "fake-base-v1"
    assert sub_entry.response_type == "fake-sub-v1"
    assert sub_entry.validator({}) == {"validator": "sub"}


def test_register_from_config_idempotent_for_same_class(monkeypatch):
    """Calling _register_from_config twice on same class must not duplicate or overwrite."""

    def validator(kwargs):
        return kwargs

    def serializer(out, model):
        return {}

    fake_configs = {
        "FakeBase": [
            ("infer", "infer", True, {}, "v", "s", "fake-v1"),
        ],
    }

    test_registry = ModelRegistry()
    monkeypatch.setattr(registry_defaults, "registry", test_registry)
    monkeypatch.setattr(registry_defaults, "_ACTION_CONFIGS", fake_configs)
    monkeypatch.setattr(registry_defaults, "_resolve_validator", lambda _: validator)
    monkeypatch.setattr(registry_defaults, "_resolve_serializer", lambda _: serializer)

    class FakeBase:
        pass

    registry_defaults._register_from_config(FakeBase)
    first_entry = test_registry.get_entry(FakeBase(), "infer")

    registry_defaults._register_from_config(FakeBase)
    second_entry = test_registry.get_entry(FakeBase(), "infer")

    assert first_entry is second_entry
    assert test_registry.registered_actions(FakeBase) == ["infer"]


class TestRegistryThreadSafety:
    def test_concurrent_register_and_mro_lookup(self):
        import threading

        reg = ModelRegistry()

        def _register(name):
            reg.register(
                type(name, (), {}),
                "infer",
                default=True,
                validator=lambda kw: kw,
                serializer=lambda out, model: {},
                response_type="x",
            )

        for i in range(300):
            _register(f"Seed{i}")

        errors: list = []
        stop = threading.Event()

        def reader():
            while not stop.is_set():
                try:
                    reg.get_entry_by_mro_names(["Seed0"], "infer")
                    reg.get_default_action_by_mro_names(["Seed299"])
                except Exception as exc:
                    errors.append(exc)
                    return

        def writer():
            for i in range(3000):
                _register(f"W{threading.get_ident()}_{i}")

        readers = [threading.Thread(target=reader) for _ in range(4)]
        writers = [threading.Thread(target=writer) for _ in range(2)]
        for t in readers + writers:
            t.start()
        for t in writers:
            t.join(timeout=30)
        stop.set()
        for t in readers:
            t.join(timeout=5)

        assert errors == []


def test_moondream2_action_configs_match_model_signatures():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["MoonDream2HF"]}

    assert cfgs["detect"][3]["classes"] == {"type": "list[str]", "required": True}
    assert cfgs["detect"][4] == "validate_images_and_classes"

    assert cfgs["query"][7] == {"prompt": "question"}

    assert cfgs["point"][3]["classes"] == {"type": "list[str]", "required": True}
    assert cfgs["point"][5] == "serialize_keypoints_compact"
    assert cfgs["point"][6] == "roboflow-keypoints-compact-v1"

    assert cfgs["caption"][3]["length"] == {"type": "str", "required": False}
    for action in ("caption", "detect", "query", "point"):
        assert "max_new_tokens" in cfgs[action][3]


def test_florence2_action_configs():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["Florence2HF"]}

    assert cfgs["segment_phrase"][7] == {"prompt": "phrase"}
    assert cfgs["ground_phrase"][7] == {"prompt": "phrase"}
    assert cfgs["segment_phrase"][5] == "serialize_instance_segmentation_compact"
    assert cfgs["segment_phrase"][6] == "roboflow-instance-segmentation-compact-v1"
    assert cfgs["ground_phrase"][5] == "serialize_detections_compact"
    assert cfgs["ground_phrase"][6] == "roboflow-object-detection-compact-v1"
    assert cfgs["detect"][5] == "serialize_detections_compact"
    assert cfgs["detect"][6] == "roboflow-object-detection-compact-v1"
    assert cfgs["caption"][3]["granularity"] == {"type": "str", "required": False}
    assert cfgs["detect"][3]["labels_mode"] == {"type": "str", "required": False}
    assert cfgs["detect"][3]["classes"] == {"type": "list[str]", "required": False}
    for action in ("caption", "detect", "ocr", "parse_document"):
        assert "max_new_tokens" in cfgs[action][3]


def test_sam_and_sam2_segment_configs():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    for key, cache_flags in (
        ("SAMTorch", {"enforce_mask_input", "use_mask_input_cache"}),
        ("SAM2Torch", {"load_from_mask_input_cache", "save_to_mask_input_cache"}),
    ):
        cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS[key]}
        seg = cfgs["segment"]
        assert "points" not in seg[3]
        assert seg[3]["embeddings"]["required"] is False
        for p in (
            "images",
            "image_hashes",
            "point_coordinates",
            "point_labels",
            "boxes",
            "mask_input",
            "multi_mask_output",
            "return_logits",
            "mask_threshold",
            "use_embeddings_cache",
            *cache_flags,
        ):
            assert p in seg[3], p
        assert seg[4] == "validate_sam_segment"
        assert seg[5] == "serialize_sam_segmentation_compact"
        emb = cfgs["embed"]
        assert "image_hashes" in emb[3] and "use_embeddings_cache" in emb[3]


def test_sam2_stream_configs_match_signatures():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["SAM2ForStream"]}
    assert cfgs["prompt"][3]["image"]["required"] is True
    assert cfgs["prompt"][3]["bboxes"]["required"] is True
    assert "prompt" not in cfgs["prompt"][3]
    assert cfgs["track"][3]["image"]["required"] is True
    assert cfgs["prompt"][5] == "serialize_passthrough"


def test_owlv2_few_shot_action_config():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["OWLv2HF"]}
    few_shot = cfgs["infer_with_reference_examples"]

    assert few_shot[1] == "infer_with_reference_examples"
    assert few_shot[2] is False
    assert few_shot[3]["images"] == {"type": "image", "required": True}
    assert few_shot[3]["reference_examples"] == {"type": "list", "required": True}
    for param in ("confidence", "iou_threshold", "max_detections"):
        assert few_shot[3][param]["required"] is False
        assert "default" not in few_shot[3][param]
    assert "classes" not in few_shot[3]
    assert "class_agnostic_nms" not in few_shot[3]
    assert few_shot[4] == "validate_images_required"
    assert few_shot[5] == "serialize_detections_compact"
    assert few_shot[6] == "roboflow-object-detection-compact-v1"


def test_cosmos3_edge_reasoner_action_config():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["Cosmos3EdgeReasoner"]}
    prompt_action = cfgs["prompt"]

    assert prompt_action[1] == "prompt"
    assert prompt_action[2] is True
    assert prompt_action[3]["images"] == {"type": "image", "required": True}
    assert prompt_action[3]["prompt"] == {"type": "str", "required": True}
    for param in (
        "max_new_tokens",
        "do_sample",
        "skip_special_tokens",
        "return_thinking",
    ):
        assert param in prompt_action[3], param
        assert prompt_action[3][param]["required"] is False
    assert prompt_action[3]["max_new_tokens"]["type"] == "int"
    assert prompt_action[3]["do_sample"]["type"] == "bool"
    assert prompt_action[3]["skip_special_tokens"]["type"] == "bool"
    assert prompt_action[3]["return_thinking"]["type"] == "bool"
    assert "default" not in prompt_action[3]["max_new_tokens"]
    assert "default" not in prompt_action[3]["do_sample"]
    assert prompt_action[4] == "validate_images_and_prompt"
    assert prompt_action[5] == "serialize_text"
    assert prompt_action[6] == "roboflow-text-v1"
    assert prompt_action[7] == {}


def test_action_recognition_action_config():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["ActionRecognitionModel"]}
    infer_action = cfgs["infer"]

    assert infer_action[1] == "infer"
    assert infer_action[2] is True
    assert infer_action[3] == {
        "frames": {"type": "list", "required": True},
        "class_names": {"type": "list[str]", "required": False},
        "fps": {"type": "float", "required": True},
        "confidence": {"type": "confidence", "required": False},
    }
    assert "images" not in infer_action[3]
    assert infer_action[4] == "validate_frames_and_fps"
    assert infer_action[5] == "serialize_passthrough"
    assert infer_action[6] == "roboflow-action-recognition-v1"
    assert infer_action[7] == {}


def test_oriented_object_detection_action_config():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    cfgs = {
        c[0]: _unpack_config(c)
        for c in _ACTION_CONFIGS["ObjectDetectionModelWithOrientedBoxes"]
    }
    infer_action = cfgs["infer"]

    assert infer_action[1] == "infer"
    assert infer_action[2] is True
    assert infer_action[3] == {
        "images": {"type": "image", "required": True},
        "confidence": {"type": "float", "required": False},
        "max_detections": {"type": "int", "required": False},
        **{flag: {"type": "bool", "required": False} for flag in PREPROC_FLAGS},
    }
    assert infer_action[4] == "validate_images_required"
    assert infer_action[5] == "serialize_passthrough"
    assert infer_action[6] == "roboflow-generic-v1"
    assert infer_action[7] == {}


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"fps": 4.0}, "'frames'"),
        ({"frames": [], "fps": 4.0}, "'frames'"),
        ({"frames": "not-a-list", "fps": 4.0}, "'frames'"),
        ({"frames": [object()]}, "'fps'"),
        ({"frames": [object()], "fps": None}, "'fps'"),
        ({"frames": [object()], "fps": 0}, "'fps'"),
        ({"frames": [object()], "fps": 0.0}, "'fps'"),
        ({"frames": [object()], "fps": -1}, "'fps'"),
        ({"frames": [object()], "fps": float("nan")}, "'fps'"),
        ({"frames": [object()], "fps": float("inf")}, "'fps'"),
        ({"frames": [object()], "fps": "12"}, "'fps'"),
        ({"frames": [object()], "fps": True}, "'fps'"),
    ],
)
def test_validate_frames_and_fps_rejects_missing_inputs(kwargs, message):
    from inference_model_manager.validators import validate_frames_and_fps

    with pytest.raises(ValueError, match=message):
        validate_frames_and_fps(kwargs)


def test_validate_frames_and_fps_returns_kwargs_unchanged():
    from inference_model_manager.validators import validate_frames_and_fps

    kwargs = {"frames": [object(), object()], "class_names": None, "fps": 4.0}

    assert validate_frames_and_fps(kwargs) is kwargs


def test_model_owned_defaults_not_injected():
    from inference_model_manager.registry_defaults import _K_ISEG, _K_KP, _K_OD

    for frag in (_K_OD, _K_ISEG, _K_KP):
        for name, spec in frag.items():
            assert "default" not in spec, name


def test_per_family_detector_contracts():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _K_ISEG,
        _unpack_config,
    )

    def params_of(key):
        return _unpack_config(_ACTION_CONFIGS[key][0])[3]

    for key in (
        "RFDetrForObjectDetectionTorch",
        "RFDetrForObjectDetectionONNX",
        "RFDetrForObjectDetectionTRT",
        "YOLO26ForObjectDetectionOnnx",
        "YOLO26ForObjectDetectionTorchScript",
        "YOLO26ForObjectDetectionTRT",
    ):
        p = params_of(key)
        assert set(p) == {"images", "confidence", *PREPROC_FLAGS}, key

    for key in (
        "YOLOv10ForObjectDetectionOnnx",
        "YOLOv10ForObjectDetectionTRT",
    ):
        p = params_of(key)
        assert set(p) == {"images", "confidence", "max_detections", *PREPROC_FLAGS}, key

    p = params_of("RoboflowInstantHF")
    assert set(p) == {"images", "confidence", "iou_threshold", "max_detections"}

    p = params_of("PPOCRv6DetectionOnnx")
    assert set(p) == {"images"}

    p = params_of("GroundingDinoForObjectDetectionTorch")
    assert "confidence" not in p
    assert set(p) == {
        "images",
        "classes",
        "box_confidence",
        "text_confidence",
        "iou_threshold",
        "max_detections",
        "class_agnostic_nms",
    }

    assert "mask_format" in _K_ISEG
    assert "default" not in _K_ISEG["mask_format"]

    for key in (
        "YOLOv5ForInstanceSegmentationOnnx",
        "YOLOv5ForInstanceSegmentationTRT",
        "YOLOv7ForInstanceSegmentationOnnx",
        "YOLOv7ForInstanceSegmentationTRT",
        "YOLOACTForInstanceSegmentationOnnx",
        "YOLOACTForInstanceSegmentationTRT",
    ):
        p = params_of(key)
        assert set(p) == {
            "images",
            "confidence",
            "iou_threshold",
            "max_detections",
            "class_agnostic_nms",
            "mask_format",
            *PREPROC_FLAGS,
        }, key

    for key in (
        "RFDetrForInstanceSegmentationTorch",
        "RFDetrForInstanceSegmentationOnnx",
        "RFDetrForInstanceSegmentationTRT",
    ):
        p = params_of(key)
        assert set(p) == {
            "images",
            "confidence",
            "mask_format",
            "max_detections",
            *PREPROC_FLAGS,
        }, key

    for key in (
        "YOLO26ForInstanceSegmentationOnnx",
        "YOLO26ForInstanceSegmentationTorchScript",
        "YOLO26ForInstanceSegmentationTRT",
    ):
        p = params_of(key)
        assert set(p) == {"images", "confidence", "mask_format", *PREPROC_FLAGS}, key

    for key in (
        "RFDetrForKeyPointsONNX",
        "YOLO26ForKeyPointsDetectionOnnx",
        "YOLO26ForKeyPointsDetectionTorchScript",
        "YOLO26ForKeyPointsDetectionTRT",
    ):
        p = params_of(key)
        assert set(p) == {
            "images",
            "confidence",
            "key_points_threshold",
            *PREPROC_FLAGS,
        }, key

    for key in ("SemanticSegmentationModel", "MultiLabelClassificationModel"):
        p = params_of(key)
        assert set(p) == {"images", "confidence", *PREPROC_FLAGS}, key
        assert p["confidence"] == {"type": "confidence", "required": False}, key


def test_per_family_contracts_have_no_default_keys():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    keys = (
        "RFDetrForObjectDetectionTorch",
        "RFDetrForObjectDetectionONNX",
        "RFDetrForObjectDetectionTRT",
        "YOLO26ForObjectDetectionOnnx",
        "YOLO26ForObjectDetectionTorchScript",
        "YOLO26ForObjectDetectionTRT",
        "YOLOv10ForObjectDetectionOnnx",
        "YOLOv10ForObjectDetectionTRT",
        "PPOCRv6DetectionOnnx",
        "RoboflowInstantHF",
        "GroundingDinoForObjectDetectionTorch",
        "YOLOv5ForInstanceSegmentationOnnx",
        "YOLOv5ForInstanceSegmentationTRT",
        "YOLOv7ForInstanceSegmentationOnnx",
        "YOLOv7ForInstanceSegmentationTRT",
        "YOLOACTForInstanceSegmentationOnnx",
        "YOLOACTForInstanceSegmentationTRT",
        "RFDetrForInstanceSegmentationTorch",
        "RFDetrForInstanceSegmentationOnnx",
        "RFDetrForInstanceSegmentationTRT",
        "YOLO26ForInstanceSegmentationOnnx",
        "YOLO26ForInstanceSegmentationTorchScript",
        "YOLO26ForInstanceSegmentationTRT",
        "RFDetrForKeyPointsONNX",
        "YOLO26ForKeyPointsDetectionOnnx",
        "YOLO26ForKeyPointsDetectionTorchScript",
        "YOLO26ForKeyPointsDetectionTRT",
        "SemanticSegmentationModel",
        "MultiLabelClassificationModel",
    )
    for key in keys:
        for cfg in _ACTION_CONFIGS[key]:
            for name, spec in _unpack_config(cfg)[3].items():
                assert "default" not in spec, (key, name)


def test_vlm_generation_params():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _P_VLM_PROMPT,
        _unpack_config,
    )

    assert "do_sample" in _P_VLM_PROMPT
    assert "skip_special_tokens" in _P_VLM_PROMPT

    g4 = _unpack_config(_ACTION_CONFIGS["Gemma4HF"][0])[3]
    assert "enable_thinking" in g4

    sv = _unpack_config(_ACTION_CONFIGS["SmolVLMHF"][0])[3]
    assert "images_to_single_prompt" in sv

    glm = {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS["GlmOcrHF"]}
    for action in ("recognize_text", "recognize_table", "recognize_formula"):
        p = glm[action][3]
        assert "max_new_tokens" in p and "do_sample" in p and "skip_special_tokens" in p


@pytest.mark.parametrize(
    "proxy_name, hf_name",
    [
        ("Qwen3VLVLLMProxy", "Qwen3VLHF"),
        ("Qwen35VLLMProxy", "Qwen35HF"),
        ("Qwen38VLLMProxy", "Qwen35HF"),
    ],
)
def test_vllm_proxy_action_configs_equal_the_hf_rows(proxy_name, hf_name):
    from inference_model_manager.registry_defaults import _ACTION_CONFIGS

    assert _ACTION_CONFIGS[proxy_name] == _ACTION_CONFIGS[hf_name]


def test_vlm_generation_contracts_match_model_signatures():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _P_GEN_FLAGS,
        _unpack_config,
    )

    assert _P_GEN_FLAGS == {
        "do_sample": {"type": "bool", "required": False},
        "skip_special_tokens": {"type": "bool", "required": False},
    }

    def cfgs_of(key):
        return {c[0]: _unpack_config(c) for c in _ACTION_CONFIGS[key]}

    for key in (
        "PaliGemmaHF",
        "Gemma4HF",
        "Qwen25VLHF",
        "Qwen3VLHF",
        "Qwen35HF",
        "SmolVLMHF",
    ):
        p = cfgs_of(key)["prompt"][3]
        assert p["images"] == {"type": "image", "required": True}, key
        assert p["prompt"] == {"type": "str", "required": True}, key
        assert p["do_sample"] == {"type": "bool", "required": False}, key
        assert p["skip_special_tokens"] == {"type": "bool", "required": False}, key

    g4 = cfgs_of("Gemma4HF")["prompt"][3]
    assert g4["enable_thinking"] == {"type": "bool", "required": False}

    sv = cfgs_of("SmolVLMHF")["prompt"][3]
    assert sv["images_to_single_prompt"] == {
        "type": "bool",
        "required": False,
        "default": True,
    }

    q35 = cfgs_of("Qwen35HF")["prompt"][3]
    assert q35["enable_thinking"] == {
        "type": "bool",
        "required": False,
        "default": False,
    }

    cosmos = cfgs_of("Cosmos3EdgeReasoner")["prompt"][3]
    assert set(cosmos) == {
        "images",
        "prompt",
        "max_new_tokens",
        "do_sample",
        "skip_special_tokens",
        "return_thinking",
    }

    florence = cfgs_of("Florence2HF")
    fp = florence["prompt"][3]
    assert "do_sample" in fp and "skip_special_tokens" in fp
    for action in ("segment_phrase", "ground_phrase"):
        p = florence[action][3]
        assert set(p) == {"images", "prompt", "max_new_tokens", "do_sample"}, action
        assert p["do_sample"] == {"type": "bool", "required": False}, action
        assert florence[action][7] == {"prompt": "phrase"}, action
    for action, cfg in florence.items():
        assert "num_beams" not in cfg[3], action

    md_query = cfgs_of("MoonDream2HF")["query"]
    assert set(md_query[3]) == {"images", "prompt", "max_new_tokens"}
    assert md_query[7] == {"prompt": "question"}

    glm = cfgs_of("GlmOcrHF")
    for action in ("recognize_text", "recognize_table", "recognize_formula"):
        p = glm[action][3]
        assert set(p) == {
            "images",
            "max_new_tokens",
            "do_sample",
            "skip_special_tokens",
        }, action
        for name, spec in p.items():
            assert "default" not in spec, (action, name)
    gp = glm["prompt"][3]
    assert "do_sample" in gp and "skip_special_tokens" in gp


def test_owlv2_few_shot_registers_alongside_zero_shot_default(monkeypatch):
    test_registry = ModelRegistry()
    monkeypatch.setattr(registry_defaults, "registry", test_registry)

    class OpenVocabularyObjectDetectionModel:
        pass

    class OWLv2HF(OpenVocabularyObjectDetectionModel):
        pass

    for cls in OWLv2HF.__mro__:
        registry_defaults._register_from_config(cls)

    model = OWLv2HF()
    zero_shot = test_registry.get_entry(model, "infer")
    few_shot = test_registry.get_entry(model, "infer_with_reference_examples")

    assert zero_shot is not None
    assert zero_shot.default is True
    assert few_shot is not None
    assert few_shot.default is False
    assert few_shot.method == "infer_with_reference_examples"


def test_classification_declares_include_anomaly_map():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        _unpack_config,
    )

    params = _unpack_config(_ACTION_CONFIGS["ClassificationModel"][0])[3]

    assert set(params) == {
        "images",
        "include_anomaly_map",
        "confidence",
        *PREPROC_FLAGS,
    }
    assert params["include_anomaly_map"] == {"type": "bool", "required": False}
    assert params["confidence"] == {"type": "confidence", "required": False}


def test_roboflow_trained_families_declare_pre_processing_flags():
    from inference_model_manager.registry_defaults import (
        _ACTION_CONFIGS,
        PRE_PROCESSING_OVERRIDE_FIELDS,
        _unpack_config,
    )

    assert PRE_PROCESSING_OVERRIDE_FIELDS == {
        "disable_preproc_contrast": "disable_contrast_enhancement",
        "disable_preproc_grayscale": "disable_grayscale",
        "disable_preproc_static_crop": "disable_static_crop",
    }
    declaring = (
        "ObjectDetectionModel",
        "RFDetrForObjectDetectionTorch",
        "RFDetrForObjectDetectionONNX",
        "RFDetrForObjectDetectionTRT",
        "YOLO26ForObjectDetectionOnnx",
        "YOLO26ForObjectDetectionTorchScript",
        "YOLO26ForObjectDetectionTRT",
        "YOLOv10ForObjectDetectionOnnx",
        "YOLOv10ForObjectDetectionTRT",
        "ClassificationModel",
        "MultiLabelClassificationModel",
        "InstanceSegmentationModel",
        "YOLOv5ForInstanceSegmentationOnnx",
        "YOLOv5ForInstanceSegmentationTRT",
        "YOLOv7ForInstanceSegmentationOnnx",
        "YOLOv7ForInstanceSegmentationTRT",
        "YOLOACTForInstanceSegmentationOnnx",
        "YOLOACTForInstanceSegmentationTRT",
        "RFDetrForInstanceSegmentationTorch",
        "RFDetrForInstanceSegmentationOnnx",
        "RFDetrForInstanceSegmentationTRT",
        "YOLO26ForInstanceSegmentationOnnx",
        "YOLO26ForInstanceSegmentationTorchScript",
        "YOLO26ForInstanceSegmentationTRT",
        "SemanticSegmentationModel",
        "KeyPointsDetectionModel",
        "RFDetrForKeyPointsONNX",
        "YOLO26ForKeyPointsDetectionOnnx",
        "YOLO26ForKeyPointsDetectionTorchScript",
        "YOLO26ForKeyPointsDetectionTRT",
    )
    for key in declaring:
        params = _unpack_config(_ACTION_CONFIGS[key][0])[3]
        for flag in PRE_PROCESSING_OVERRIDE_FIELDS:
            assert params[flag] == {"type": "bool", "required": False}, (key, flag)

    not_declaring = (
        "OpenVocabularyObjectDetectionModel",
        "OWLv2HF",
        "PPOCRv6DetectionOnnx",
        "RoboflowInstantHF",
        "GroundingDinoForObjectDetectionTorch",
        "DepthEstimationModel",
    )
    for key in not_declaring:
        params = _unpack_config(_ACTION_CONFIGS[key][0])[3]
        assert not set(params) & set(PRE_PROCESSING_OVERRIDE_FIELDS), key


@pytest.mark.parametrize("class_name", ["FastPlateOCROnnx", "FastPlateOCRTRT"])
def test_fast_plate_ocr_registers_structured_reads_beside_text_default(
    monkeypatch, class_name
):
    fast_plate_ocr = pytest.importorskip(
        "inference_models.models.fast_plate_ocr.fast_plate_ocr_common"
    )
    test_registry = ModelRegistry()
    monkeypatch.setattr(registry_defaults, "registry", test_registry)
    model_class = type(
        class_name,
        (fast_plate_ocr.FastPlateOCRModel,),
        {"from_pretrained": classmethod(lambda cls, *a, **k: None), "forward": None},
    )

    for cls in model_class.__mro__:
        registry_defaults._register_from_config(cls)

    model = object.__new__(model_class)
    text = test_registry.get_entry(model, "infer")
    reads = test_registry.get_entry(model, registry_defaults.FAST_PLATE_OCR_ACTION)
    assert text is not None and text.default is True
    assert text.response_type == "roboflow-text-v1"
    assert reads is not None and reads.default is False
    assert reads.method == "recognize_plates"
    accepted = set(
        inspect.signature(fast_plate_ocr.FastPlateOCRModel.recognize_plates).parameters
    ) | set(inspect.signature(fast_plate_ocr.FastPlateOCRModel.pre_process).parameters)
    assert set(reads.params) <= accepted
    assert {
        "return_region",
        "return_confidence",
        "remove_pad_char",
        "input_color_format",
    } <= set(reads.params)


_SIGNATURE_CHECKED_MODELS = [
    ("MoonDream2HF", "inference_models.models.moondream2.moondream2_hf"),
    ("SAM2ForStream", "inference_models.models.sam2_rt.sam2_pytorch"),
    ("PaliGemmaHF", "inference_models.models.paligemma.paligemma_hf"),
    ("Gemma4HF", "inference_models.models.gemma4.gemma4_hf"),
    ("Qwen25VLHF", "inference_models.models.qwen25vl.qwen25vl_hf"),
    ("Qwen3VLHF", "inference_models.models.qwen3vl.qwen3vl_hf"),
    ("Qwen35HF", "inference_models.models.qwen3_5.qwen3_5_hf"),
    ("SmolVLMHF", "inference_models.models.smolvlm.smolvlm_hf"),
    ("Cosmos3EdgeReasoner", "inference_models.models.cosmos3.cosmos3_reasoner_hf"),
    ("Florence2HF", "inference_models.models.florence2.florence2_hf"),
    ("GlmOcrHF", "inference_models.models.glm_ocr.glm_ocr_hf"),
]


@pytest.mark.parametrize("class_name, module_name", _SIGNATURE_CHECKED_MODELS)
def test_action_configs_match_the_real_method_signatures(class_name, module_name):
    try:
        model_class = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, MissingDependencyError) as error:
        pytest.skip(f"{module_name} is not importable here: {error}")

    for cfg in registry_defaults._ACTION_CONFIGS[class_name]:
        action, method, _, params, _, _, _, aliases = registry_defaults._unpack_config(
            cfg
        )
        signature = inspect.signature(getattr(model_class, method))
        accepted = {
            name
            for name, p in signature.parameters.items()
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and name != "self"
        }
        accepts_any_keyword = any(
            p.kind is p.VAR_KEYWORD for p in signature.parameters.values()
        )
        sent = {aliases.get(name, name) for name in params}
        if not accepts_any_keyword:
            assert sent <= accepted, (action, sorted(sent - accepted))
        must_send = {
            name
            for name in accepted
            if signature.parameters[name].default is inspect.Parameter.empty
        }
        assert must_send <= sent, (action, sorted(must_send - sent))


def _fake_registry_defaults(monkeypatch, configs):
    test_registry = ModelRegistry()
    monkeypatch.setattr(registry_defaults, "registry", test_registry)
    monkeypatch.setattr(registry_defaults, "_ACTION_CONFIGS", configs)
    monkeypatch.setattr(registry_defaults, "_resolve_validator", lambda _: dict)
    monkeypatch.setattr(registry_defaults, "_resolve_serializer", lambda _: dict)
    monkeypatch.setattr(registry_defaults, "_registered_name_keys", set())
    return test_registry


def test_lazy_register_does_not_skip_a_new_class_that_reuses_an_id(monkeypatch):
    test_registry = _fake_registry_defaults(
        monkeypatch,
        {
            "FirstModel": [("infer", "infer", True, {}, "v", "s", "first-v1")],
            "SecondModel": [("infer", "infer", True, {}, "v", "s", "second-v1")],
        },
    )
    monkeypatch.setattr(registry_defaults, "id", lambda _: 1, raising=False)

    class FirstModel:
        pass

    class SecondModel:
        pass

    registry_defaults.lazy_register(FirstModel)
    registry_defaults.lazy_register(SecondModel)

    assert test_registry.get_entry(SecondModel(), "infer").response_type == "second-v1"


def test_lazy_register_does_not_keep_unconfigured_classes_alive(monkeypatch):
    _fake_registry_defaults(monkeypatch, {})

    class Transient:
        pass

    registry_defaults.lazy_register(Transient)
    del Transient
    gc.collect()

    assert [
        c for c in registry_defaults._registered_classes if c.__name__ == "Transient"
    ] == []


def test_lazy_register_by_names_reuses_one_placeholder_per_class_name(monkeypatch):
    test_registry = _fake_registry_defaults(
        monkeypatch,
        {"SharedBase": [("infer", "infer", True, {}, "v", "s", "shared-v1")]},
    )
    monkeypatch.setattr(registry_defaults, "_placeholder_classes", {}, raising=False)

    registry_defaults.lazy_register_by_names(["Left", "SharedBase"])
    registry_defaults.lazy_register_by_names(["Right", "SharedBase"])
    registry_defaults.lazy_register_by_names(["SharedBase", "Object"])

    assert [c.__name__ for c in test_registry.registered_classes()] == ["SharedBase"]


def test_registry_entries_for_class_follow_mro_and_first_name_wins():
    test_registry = ModelRegistry()

    class Base:
        pass

    class Sub(Base):
        pass

    def register(cls, action, tag):
        test_registry.register(
            cls,
            action,
            method=action,
            default=False,
            params={},
            validator=dict,
            serializer=dict,
            response_type=tag,
        )

    register(Base, "infer", "base")
    register(Base, "embed", "base")
    register(Sub, "infer", "sub")

    entries = test_registry.entries_for_class(Sub)

    assert {n: e.response_type for n, e in entries.items()} == {
        "infer": "sub",
        "embed": "base",
    }


def test_registry_entries_by_mro_names_first_name_wins():
    test_registry = ModelRegistry()
    Sub = type("Sub", (), {})
    Base = type("Base", (), {})
    for cls, tag in ((Base, "base"), (Sub, "sub")):
        test_registry.register(
            cls,
            "infer",
            method="infer",
            default=False,
            params={},
            validator=dict,
            serializer=dict,
            response_type=tag,
        )

    entries = test_registry.entries_by_mro_names(["Sub", "Base"])

    assert entries["infer"].response_type == "sub"
    assert test_registry.entries_by_mro_names(["Nothing"]) == {}


def test_registry_entry_lookups_take_the_registry_lock():
    test_registry = ModelRegistry()
    acquisitions = []

    class CountingLock:
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            acquisitions.append(1)
            return self.inner.__enter__()

        def __exit__(self, *exc):
            return self.inner.__exit__(*exc)

    test_registry._lock = CountingLock(threading.RLock())

    test_registry.entries_for_class(object)
    test_registry.entries_by_mro_names(["object"])

    assert len(acquisitions) == 2
