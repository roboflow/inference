import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import load_file

from inference_models import configuration
from inference_models.models.vllm_proxy import adapter_patch as adapter_patch_module
from inference_models.models.vllm_proxy.adapter_patch import (
    BASE_MODEL_CHECK_MATCH,
    BASE_MODEL_CHECK_SKIPPED,
    _build_base_weight_lookup,
    _dora_merged_weight,
    normalize_base_model_reference,
    patch_adapter,
    patched_report_is_servable,
    remap_adapter_weight_key,
    svd_convert,
)
from inference_models.models.vllm_proxy.errors import AdapterNotServableError
from tests.unit_tests.models.vllm_proxy.common import (
    BASE_WEIGHT_KEY,
    IN_FEATURES,
    LANGUAGE_MODULE_PATH,
    LORA_ALPHA,
    LORA_RANK,
    OUT_FEATURES,
    VISION_MODULE_PATH,
    build_adapter_config,
    build_adapter_tensors,
    write_adapter_package,
    write_base_package,
)

DEFAULT_KEY_TEMPLATE = "base_model.model.model.language_model.layers.{suffix}"


def _set_served_base(monkeypatch, variant: str, name: str = None) -> None:
    monkeypatch.setattr(configuration, "VLLM_SERVED_BASE_VARIANT", variant)
    monkeypatch.setattr(configuration, "VLLM_SERVED_BASE_NAME", name or variant)


@pytest.fixture(autouse=True)
def default_served_base(monkeypatch) -> None:
    _set_served_base(monkeypatch, variant="qwen3_5-0.8b")


class TestRemapAdapterWeightKey:
    def test_language_layers_key_is_remapped_to_language_model_path(self) -> None:
        key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"

        result = remap_adapter_weight_key(key=key, key_template=DEFAULT_KEY_TEMPLATE)

        assert result == (
            "base_model.model.model.language_model.layers.0"
            ".self_attn.q_proj.lora_A.weight"
        )

    def test_already_remapped_key_is_idempotent(self) -> None:
        key = (
            "base_model.model.model.language_model.layers.0"
            ".self_attn.q_proj.lora_A.weight"
        )

        result = remap_adapter_weight_key(key=key, key_template=DEFAULT_KEY_TEMPLATE)

        assert result == key

    def test_key_without_peft_prefix_is_remapped_into_template(self) -> None:
        key = "model.layers.3.mlp.gate_proj.lora_B.weight"

        result = remap_adapter_weight_key(key=key, key_template=DEFAULT_KEY_TEMPLATE)

        assert result == (
            "base_model.model.model.language_model.layers.3"
            ".mlp.gate_proj.lora_B.weight"
        )

    def test_vision_key_is_left_unchanged(self) -> None:
        key = "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight"

        result = remap_adapter_weight_key(key=key, key_template=DEFAULT_KEY_TEMPLATE)

        assert result == key

    def test_custom_template_is_applied(self) -> None:
        key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"

        result = remap_adapter_weight_key(
            key=key, key_template="language_model.layers.{suffix}"
        )

        assert result == "language_model.layers.0.self_attn.q_proj.lora_A.weight"

    def test_default_template_comes_from_configuration(
        self, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setattr(
            configuration,
            "VLLM_ADAPTER_KEY_TEMPLATE",
            "custom.layers.{suffix}",
        )
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir)

        assert report.key_template == "custom.layers.{suffix}"
        patched_tensors = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        assert all(key.startswith("custom.layers.0.") for key in patched_tensors)


class TestPatchAdapterDoraPolicies:
    def test_dora_adapter_is_rejected_under_reject_policy(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(use_dora=True),
            tensors=build_adapter_tensors(use_dora=True),
        )

        with pytest.raises(AdapterNotServableError):
            patch_adapter(
                src_dir=src_dir, dst_dir=str(tmp_path / "dst"), policy="reject"
            )

    def test_strip_policy_drops_magnitude_vectors_and_disables_dora(
        self, tmp_path
    ) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(use_dora=True),
            tensors=build_adapter_tensors(use_dora=True),
        )
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir, policy="strip")

        patched_tensors = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        assert not any("lora_magnitude_vector" in key for key in patched_tensors)
        patched_config = json.loads((Path(dst_dir) / "adapter_config.json").read_text())
        assert patched_config["use_dora"] is False
        assert len(report.dropped_magnitude_keys) == 1

    def test_plain_lora_adapter_passes_under_reject_policy(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(use_dora=False),
            tensors=build_adapter_tensors(use_dora=False),
        )
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir, policy="reject")

        assert (Path(dst_dir) / "patch_report.json").is_file()
        assert report.remapped_keys == 2

    def test_patch_adapter_publishes_complete_directory(self, tmp_path) -> None:
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))
        dst_path = tmp_path / "dst"
        dst_path.mkdir()
        (dst_path / "stale-file").write_text("old")

        report = patch_adapter(src_dir=src_dir, dst_dir=str(dst_path))

        assert report.dst_dir == str(dst_path)
        assert not (dst_path / "stale-file").exists()
        assert (dst_path / "adapter_model.safetensors").is_file()
        assert (dst_path / "adapter_config.json").is_file()
        assert (dst_path / "patch_report.json").is_file()
        assert list(tmp_path.glob(".dst-*")) == []

    def test_unknown_policy_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))

        with pytest.raises(ValueError):
            patch_adapter(
                src_dir=src_dir, dst_dir=str(tmp_path / "dst"), policy="invalid"
            )


class TestPatchAdapterValidation:
    def test_modules_to_save_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(modules_to_save=["lm_head"]),
        )

        with pytest.raises(AdapterNotServableError):
            patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))

    def test_rank_above_max_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))

        with pytest.raises(AdapterNotServableError):
            patch_adapter(
                src_dir=src_dir,
                dst_dir=str(tmp_path / "dst"),
                max_lora_rank=LORA_RANK - 1,
            )

    def test_rank_above_configured_max_raises(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(configuration, "VLLM_MAX_LORA_RANK", LORA_RANK - 1)
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))

        with pytest.raises(AdapterNotServableError):
            patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))


class TestNormalizeBaseModelReference:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("qwen/qwen3_5-2b", "qwen352b"),
            ("qwen3_5-0.8b", "qwen3508b"),
            ("Qwen/Qwen3-VL-2B-Instruct", "qwen3vl2binstruct"),
            ("qwen3vl-2b-instruct", "qwen3vl2binstruct"),
            ("  Qwen3.5-0.8B  ", "qwen3508b"),
        ],
    )
    def test_normalization(self, value: str, expected: str) -> None:
        assert normalize_base_model_reference(value) == expected


class TestBaseModelCrossCheck:
    """Pre-flight cross-check of adapter_config.json's base against the pool."""

    def test_mismatched_base_raises_naming_both_values(
        self, monkeypatch, tmp_path
    ) -> None:
        _set_served_base(monkeypatch, variant="qwen3_5-0.8b")
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(base_model_name_or_path="qwen/qwen3_5-2b"),
        )

        with pytest.raises(AdapterNotServableError) as error:
            patch_adapter(
                src_dir=src_dir,
                dst_dir=str(tmp_path / "dst"),
                model_id="image-text/223",
            )
        message = str(error.value)
        assert "qwen/qwen3_5-2b" in message
        assert "qwen3_5-0.8b" in message
        assert "image-text/223" in message
        assert "registry" in message

    def test_matching_base_passes_and_is_recorded_in_patch_report(
        self, monkeypatch, tmp_path
    ) -> None:
        _set_served_base(monkeypatch, variant="qwen3_5-0.8b")
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(base_model_name_or_path="qwen/qwen3_5-0.8b"),
        )
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir)

        assert report.base_model_check == BASE_MODEL_CHECK_MATCH
        assert report.base_model_name_or_path == "qwen/qwen3_5-0.8b"
        persisted = json.loads((Path(dst_dir) / "patch_report.json").read_text())
        assert persisted["base_model_check"] == BASE_MODEL_CHECK_MATCH
        assert persisted["base_model_name_or_path"] == "qwen/qwen3_5-0.8b"

    def test_base_matching_served_base_name_passes(self, monkeypatch, tmp_path) -> None:
        _set_served_base(monkeypatch, variant="qwen3vl-2b", name="qwen3vl-2b-instruct")
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(
                base_model_name_or_path="Qwen/Qwen3-VL-2B-Instruct"
            ),
        )

        report = patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))

        assert report.base_model_check == BASE_MODEL_CHECK_MATCH

    def test_missing_base_model_field_skips_check_with_warning(
        self, monkeypatch, tmp_path
    ) -> None:
        logger_mock = MagicMock()
        monkeypatch.setattr(adapter_patch_module, "LOGGER", logger_mock)
        src_dir = write_adapter_package(target_dir=str(tmp_path / "src"))
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir)

        assert report.base_model_check == BASE_MODEL_CHECK_SKIPPED
        assert report.base_model_name_or_path is None
        logger_mock.warning.assert_called_once()
        persisted = json.loads((Path(dst_dir) / "patch_report.json").read_text())
        assert persisted["base_model_check"] == BASE_MODEL_CHECK_SKIPPED


class TestPatchAdapterVisionFiltering:
    def test_untrained_vision_tensors_are_dropped_and_recorded(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(),
            tensors=build_adapter_tensors(
                include_vision=True, vision_lora_b_nonzero=False
            ),
        )
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(src_dir=src_dir, dst_dir=dst_dir)

        assert sorted(report.dropped_vision_keys) == [
            f"{VISION_MODULE_PATH}.lora_A.weight",
            f"{VISION_MODULE_PATH}.lora_B.weight",
        ]
        patched_tensors = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        assert not any("visual" in key for key in patched_tensors)

    def test_trained_vision_lora_b_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(),
            tensors=build_adapter_tensors(
                include_vision=True, vision_lora_b_nonzero=True
            ),
        )

        with pytest.raises(AdapterNotServableError):
            patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))

    def test_trained_vision_lora_b_passes_with_high_threshold(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(),
            tensors=build_adapter_tensors(
                include_vision=True, vision_lora_b_nonzero=True
            ),
        )

        report = patch_adapter(
            src_dir=src_dir,
            dst_dir=str(tmp_path / "dst"),
            vision_norm_threshold=1e6,
        )

        assert len(report.dropped_vision_keys) == 2

    def test_trained_vision_lora_b_passes_with_high_configured_threshold(
        self, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setattr(configuration, "VLLM_VISION_LORA_NORM_THRESHOLD", 1e6)
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(),
            tensors=build_adapter_tensors(
                include_vision=True, vision_lora_b_nonzero=True
            ),
        )

        report = patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))

        assert len(report.dropped_vision_keys) == 2


class TestPatchAdapterConfigRewrite:
    def test_target_modules_are_intersected_and_unsupported_fields_stripped(
        self, tmp_path
    ) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(
                target_modules=["q_proj", "v_proj", "qkv", "lm_head"],
                use_rslora=True,
            ),
        )
        dst_dir = str(tmp_path / "dst")

        _ = patch_adapter(src_dir=src_dir, dst_dir=dst_dir)

        patched_config = json.loads((Path(dst_dir) / "adapter_config.json").read_text())
        assert patched_config["target_modules"] == ["q_proj", "v_proj"]
        assert "eva_config" not in patched_config
        assert "lora_bias" not in patched_config
        assert "exclude_modules" not in patched_config
        assert patched_config["use_rslora"] is True

    def test_no_supported_target_modules_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(target_modules=["qkv", "proj_out"]),
        )

        with pytest.raises(AdapterNotServableError):
            patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"))


class TestSVDConversion:
    def test_svd_round_trip_reconstructs_delta_when_rank_is_sufficient(
        self, tmp_path
    ) -> None:
        base_dir = str(tmp_path / "base")
        base_weight = write_base_package(target_dir=base_dir)
        tensors = build_adapter_tensors(use_dora=True)
        lora_a = tensors[f"{LANGUAGE_MODULE_PATH}.lora_A.weight"]
        lora_b = tensors[f"{LANGUAGE_MODULE_PATH}.lora_B.weight"]
        scaling = LORA_ALPHA / LORA_RANK
        candidate = base_weight + scaling * (lora_b @ lora_a)
        tensors[f"{LANGUAGE_MODULE_PATH}.lora_magnitude_vector.weight"] = (
            torch.linalg.norm(candidate, dim=1)
        )
        adapter_dir = write_adapter_package(
            target_dir=str(tmp_path / "adapter"),
            config=build_adapter_config(use_dora=True),
            tensors=tensors,
        )
        dst_dir = str(tmp_path / "dst")
        expected_delta = scaling * (lora_b @ lora_a)

        svd_convert(
            base_dir=base_dir,
            adapter_dir=adapter_dir,
            dst_dir=dst_dir,
            rank=LORA_RANK,
        )

        converted = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        new_a = converted[f"{LANGUAGE_MODULE_PATH}.lora_A.weight"]
        new_b = converted[f"{LANGUAGE_MODULE_PATH}.lora_B.weight"]
        reconstructed = new_b @ new_a
        assert torch.allclose(reconstructed, expected_delta, atol=1e-4)
        converted_config = json.loads(
            (Path(dst_dir) / "adapter_config.json").read_text()
        )
        assert converted_config["r"] == LORA_RANK
        assert converted_config["lora_alpha"] == LORA_RANK
        assert converted_config["use_dora"] is False
        assert converted_config["use_rslora"] is False

    def test_svd_with_full_rank_reconstructs_general_dora_delta(self, tmp_path) -> None:
        base_dir = str(tmp_path / "base")
        base_weight = write_base_package(target_dir=base_dir)
        tensors = build_adapter_tensors(use_dora=True)
        adapter_dir = write_adapter_package(
            target_dir=str(tmp_path / "adapter"),
            config=build_adapter_config(use_dora=True),
            tensors=tensors,
        )
        dst_dir = str(tmp_path / "dst")
        full_rank = min(OUT_FEATURES, IN_FEATURES)
        expected_merged = _dora_merged_weight(
            base_weight=base_weight,
            lora_a=tensors[f"{LANGUAGE_MODULE_PATH}.lora_A.weight"],
            lora_b=tensors[f"{LANGUAGE_MODULE_PATH}.lora_B.weight"],
            magnitude=tensors[f"{LANGUAGE_MODULE_PATH}.lora_magnitude_vector.weight"],
            scaling=LORA_ALPHA / LORA_RANK,
        )

        svd_convert(
            base_dir=base_dir,
            adapter_dir=adapter_dir,
            dst_dir=dst_dir,
            rank=full_rank,
        )

        converted = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        reconstructed = (
            converted[f"{LANGUAGE_MODULE_PATH}.lora_B.weight"]
            @ converted[f"{LANGUAGE_MODULE_PATH}.lora_A.weight"]
        )
        assert torch.allclose(base_weight + reconstructed, expected_merged, atol=1e-4)

    def test_patch_adapter_with_svd_policy_runs_end_to_end(self, tmp_path) -> None:
        base_dir = str(tmp_path / "base")
        write_base_package(target_dir=base_dir)
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(use_dora=True),
            tensors=build_adapter_tensors(use_dora=True),
        )
        dst_dir = str(tmp_path / "dst")

        report = patch_adapter(
            src_dir=src_dir, dst_dir=dst_dir, policy="svd", base_dir=base_dir
        )

        assert report.svd_rank == LORA_RANK
        patched_tensors = load_file(str(Path(dst_dir) / "adapter_model.safetensors"))
        assert sorted(patched_tensors.keys()) == [
            "base_model.model.model.language_model.layers.0"
            ".self_attn.q_proj.lora_A.weight",
            "base_model.model.model.language_model.layers.0"
            ".self_attn.q_proj.lora_B.weight",
        ]

    def test_svd_policy_without_base_dir_raises(self, tmp_path) -> None:
        src_dir = write_adapter_package(
            target_dir=str(tmp_path / "src"),
            config=build_adapter_config(use_dora=True),
            tensors=build_adapter_tensors(use_dora=True),
        )

        with pytest.raises(AdapterNotServableError):
            patch_adapter(src_dir=src_dir, dst_dir=str(tmp_path / "dst"), policy="svd")


class TestDoraMergeMathAgainstPeft:
    def test_merged_weight_matches_peft_merge_and_unload(self) -> None:
        peft = pytest.importorskip("peft")
        import torch.nn as nn

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)

            def forward(self, x):
                return self.lin(x)

        torch.manual_seed(3)
        lora_config = peft.LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            target_modules=["lin"],
            use_dora=True,
            init_lora_weights=False,
            bias="none",
        )
        peft_model = peft.get_peft_model(TinyModel(), lora_config)
        layer = peft_model.base_model.model.lin
        with torch.no_grad():
            layer.lora_A["default"].weight.copy_(
                torch.randn_like(layer.lora_A["default"].weight)
            )
            layer.lora_B["default"].weight.copy_(
                torch.randn_like(layer.lora_B["default"].weight)
            )
            layer.lora_magnitude_vector["default"].weight.copy_(
                torch.rand(OUT_FEATURES) + 0.5
            )
        base_weight = layer.base_layer.weight.detach().clone()
        lora_a = layer.lora_A["default"].weight.detach().clone()
        lora_b = layer.lora_B["default"].weight.detach().clone()
        magnitude = layer.lora_magnitude_vector["default"].weight.detach().clone()

        merged_model = peft_model.merge_and_unload()
        peft_merged_weight = merged_model.lin.weight.detach()
        our_merged_weight = _dora_merged_weight(
            base_weight=base_weight,
            lora_a=lora_a,
            lora_b=lora_b,
            magnitude=magnitude,
            scaling=LORA_ALPHA / LORA_RANK,
        )

        assert torch.allclose(our_merged_weight, peft_merged_weight, atol=1e-5)


def test_base_weight_lookup_handles_layers_naming_quirk(tmp_path) -> None:
    base_dir = str(tmp_path / "base")
    base_weight = write_base_package(target_dir=base_dir)
    lookup = _build_base_weight_lookup(base_dir=base_dir)

    resolved = lookup(LANGUAGE_MODULE_PATH)

    assert torch.equal(resolved, base_weight)
    assert BASE_WEIGHT_KEY.startswith("model.language_model.layers.")


def _servable_report(**overrides) -> dict:
    report = {
        "policy": configuration.VLLM_DORA_POLICY,
        "source_use_dora": False,
        "lora_rank": LORA_RANK,
        "key_template": configuration.VLLM_ADAPTER_KEY_TEMPLATE,
        "base_model_name_or_path": None,
    }
    report.update(overrides)
    return report


class TestPatchedReportIsServable:
    def test_report_matching_the_deployment_is_servable(self) -> None:
        assert patched_report_is_servable(_servable_report()) is True

    @pytest.mark.parametrize(
        "overrides",
        [
            {"lora_rank": True},
            {"lora_rank": 4.9},
            {"lora_rank": "4"},
            {"base_model_name_or_path": 42},
            {"base_model_name_or_path": ["qwen3_5-0.8b"]},
            {"key_template": "other.{suffix}"},
            {"key_template": None},
            {"source_use_dora": None, "policy": "strip"},
            {"source_use_dora": 0, "policy": "strip"},
            {"source_use_dora": 1},
            {"source_use_dora": "false"},
            {"policy": None},
            {"policy": "unknown"},
            {"policy": 3},
        ],
    )
    def test_malformed_or_stale_report_is_not_servable(self, overrides) -> None:
        assert patched_report_is_servable(_servable_report(**overrides)) is False

    @pytest.mark.parametrize("key", ["key_template", "policy", "source_use_dora"])
    def test_missing_key_is_not_servable(self, key) -> None:
        report = _servable_report()
        del report[key]

        assert patched_report_is_servable(report) is False

    def test_policy_change_refuses_a_dora_source(self, monkeypatch) -> None:
        report = _servable_report(policy="strip", source_use_dora=True)
        monkeypatch.setattr(configuration, "VLLM_DORA_POLICY", "reject")

        assert patched_report_is_servable(report) is False

    def test_policy_change_keeps_a_non_dora_source(self, monkeypatch) -> None:
        report = _servable_report(policy="strip", source_use_dora=False)
        monkeypatch.setattr(configuration, "VLLM_DORA_POLICY", "reject")

        assert patched_report_is_servable(report) is True
