from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def test_cu13_flash_attention_keeps_packaging_resolved_with_jupyterlab():
    """A later wheel install can hide a downgrade during the FlashAttention build."""
    dockerfile = (ROOT / "docker/dockerfiles/Dockerfile.onnx.cu13.gpu").read_text()
    notebook = dockerfile.index("jupyterlab")
    flash = dockerfile.index("-r requirements.pali.flash_attn.cu13.txt", notebook)

    assert "packaging==" not in dockerfile[notebook:flash]
