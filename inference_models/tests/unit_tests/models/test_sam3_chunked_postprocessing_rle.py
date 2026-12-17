import contextlib
import weakref

import pytest
import torch

sam3 = pytest.importorskip("sam3")

from sam3.eval.postprocessors import PostProcessImage  # noqa: E402
from sam3.train.masks_ops import robust_rle_encode  # noqa: E402

from inference_models.models.sam3 import chunked_postprocessing  # noqa: E402
from inference_models.models.sam3.chunked_postprocessing import (  # noqa: E402
    ChunkedPostProcessImage,
    _binarize_logits,
    _rle_encode,
)

pytestmark = [pytest.mark.gpu_only, pytest.mark.torch_models]

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

requires_validated_cutoff = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.__version__.startswith("2.6.0+cu124")
    or torch.cuda.get_device_capability() != (8, 9),
    reason="cutoff was proven exhaustively on torch 2.6.0+cu124, sm_89 only",
)

ONE_ULP_ABOVE_CUTOFF = 8.262958317573066e-08


@pytest.fixture
def no_change_budget(monkeypatch):
    monkeypatch.setattr(chunked_postprocessing, "_NONZERO_BYTES_PER_CHANGE", 0)


@pytest.fixture
def fresh_cutoff_cache(monkeypatch):
    cache = {}
    monkeypatch.setattr(chunked_postprocessing, "_SIGMOID_CUTOFF_HOLDS", cache)
    return cache


def _cuda_device():
    return torch.device("cuda", torch.cuda.current_device())


def _cutoff_band_logits():
    bits = torch.arange(0x33B17200, 0x33B17240).to(torch.int32)
    g = torch.Generator().manual_seed(3)
    return torch.cat([bits.view(torch.float32), torch.randn(1000, generator=g)]).cuda()


def _random_masks(n, h, w, p, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, h, w, generator=g) < p


def _mask_cases():
    cases = []
    shapes = [
        (1, 1, 1),
        (8, 1, 1),
        (1, 1, 9),
        (1, 9, 1),
        (2, 31, 1),
        (3, 17, 13),
        (8, 64, 48),
        (5, 33, 70),
    ]
    for shape in shapes:
        for p in (0.02, 0.5, 0.98):
            cases.append(_random_masks(*shape, p=p, seed=sum(shape)))
        cases.append(torch.ones(shape, dtype=torch.bool))
        cases.append(torch.zeros(shape, dtype=torch.bool))
    first_true = torch.zeros((3, 7, 5), dtype=torch.bool)
    first_true[:, 0, 0] = True
    last_true = torch.zeros((3, 7, 5), dtype=torch.bool)
    last_true[:, -1, -1] = True
    first_false = torch.ones((3, 7, 5), dtype=torch.bool)
    first_false[:, 0, 0] = False
    column_wrap = torch.zeros((2, 4, 6), dtype=torch.bool)
    column_wrap[0, -1, 2] = True
    column_wrap[1, 0, 3] = True
    checkerboard = (torch.arange(9 * 11).reshape(1, 9, 11) % 2).bool()
    mixed = torch.stack(
        [
            torch.zeros((6, 4), dtype=torch.bool),
            torch.ones((6, 4), dtype=torch.bool),
            _random_masks(1, 6, 4, 0.5, seed=7)[0],
        ]
    )
    cases += [first_true, last_true, first_false, column_wrap, checkerboard, mixed]
    return cases


def _ids(masks):
    return "x".join(str(d) for d in masks.shape)


@requires_cuda
@pytest.mark.parametrize("masks", _mask_cases(), ids=_ids)
def test_rle_encode_cuda_matches_reference(masks, no_change_budget):
    masks = masks.cuda()

    assert chunked_postprocessing._rle_encode_cuda(masks) == robust_rle_encode(masks)


@requires_cuda
@pytest.mark.parametrize("shape", [(0, 5, 7), (2, 0, 5), (2, 5, 0)])
def test_rle_encode_of_empty_masks_matches_reference(shape):
    masks = torch.zeros(shape, dtype=torch.bool, device="cuda")

    assert chunked_postprocessing._rle_encode_cuda(masks) == []
    assert _rle_encode(masks) == robust_rle_encode(masks) == []


@requires_cuda
def test_rle_encode_cuda_matches_reference_on_non_contiguous_inputs(
    no_change_budget,
):
    base = _random_masks(6, 21, 34, 0.5, seed=11).cuda()
    views = [
        base.transpose(1, 2),
        base[:, ::2, 1:],
        base[::2],
        base[:, :, :1],
        base[:1].expand(3, -1, -1),
    ]

    for view in views:
        assert not view.is_contiguous()
        assert chunked_postprocessing._rle_encode_cuda(view) == robust_rle_encode(
            view
        )


def test_rle_encode_of_cpu_masks_matches_reference():
    masks = _random_masks(4, 19, 23, 0.5, seed=5)

    assert _rle_encode(masks) == robust_rle_encode(masks)


@requires_cuda
def test_rle_encode_falls_back_to_reference_on_runtime_error(monkeypatch):
    masks = _random_masks(3, 15, 12, 0.5, seed=9).cuda()
    expected = robust_rle_encode(masks)
    calls = []

    def failing(_):
        raise RuntimeError("CUDA out of memory")

    def spy(arg):
        calls.append(arg)
        return robust_rle_encode(arg)

    monkeypatch.setattr(chunked_postprocessing, "_rle_encode_cuda", failing)
    monkeypatch.setattr(chunked_postprocessing, "robust_rle_encode", spy)

    assert _rle_encode(masks) == expected
    assert len(calls) == 1 and calls[0] is masks


@requires_cuda
def test_rle_fallback_runs_after_fast_path_tensors_are_released(monkeypatch):
    masks = _random_masks(2, 9, 8, 0.5, seed=4).cuda()
    expected = robust_rle_encode(masks)
    refs = []
    released = []

    def failing(_):
        scratch = torch.empty(16, device="cuda")
        refs.append(weakref.ref(scratch))
        raise RuntimeError("CUDA out of memory")

    def spy(arg):
        released.append(refs[0]() is None)
        return robust_rle_encode(arg)

    monkeypatch.setattr(chunked_postprocessing, "_rle_encode_cuda", failing)
    monkeypatch.setattr(chunked_postprocessing, "robust_rle_encode", spy)

    assert _rle_encode(masks) == expected
    assert released == [True]


@requires_cuda
def test_rle_encode_falls_back_when_change_points_exceed_budget(monkeypatch):
    masks = (torch.arange(4 * 30 * 21).reshape(4, 30, 21) % 2).bool().cuda()
    expected = robust_rle_encode(masks)
    calls = []

    def spy(arg):
        calls.append(arg)
        return robust_rle_encode(arg)

    monkeypatch.setattr(chunked_postprocessing, "robust_rle_encode", spy)

    assert chunked_postprocessing._rle_encode_cuda(masks) is None
    assert _rle_encode(masks) == expected
    assert len(calls) == 1 and calls[0] is masks


@requires_cuda
def test_rle_encode_cuda_keeps_sparse_changes_within_budget():
    y = torch.arange(96).reshape(1, 96, 1)
    x = torch.arange(64).reshape(1, 1, 64)
    masks = (((x + y) // 32) % 2).bool().cuda()

    assert chunked_postprocessing._rle_encode_cuda(masks) == robust_rle_encode(masks)


@requires_cuda
@pytest.mark.parametrize(
    "masks, message",
    [
        (torch.zeros((2, 3), dtype=torch.bool), "Mask must be of shape (N, H, W)"),
        (torch.zeros((1, 2, 3), dtype=torch.uint8), "Mask must have dtype=torch.bool"),
    ],
)
def test_rle_encode_keeps_upstream_input_assertions(masks, message):
    with pytest.raises(AssertionError) as error:
        _rle_encode(masks.cuda())

    assert str(error.value) == message


@requires_cuda
def test_rle_encode_propagates_other_errors(monkeypatch):
    def failing(_):
        raise ValueError("boom")

    monkeypatch.setattr(chunked_postprocessing, "_rle_encode_cuda", failing)

    with pytest.raises(ValueError):
        _rle_encode(torch.ones((1, 2, 2), dtype=torch.bool, device="cuda"))


@requires_validated_cutoff
def test_cutoff_matches_sigmoid_for_every_float32_on_cuda():
    chunk = 1 << 26
    mismatches = 0
    for start in range(-(1 << 31), 1 << 31, chunk):
        bits = torch.arange(start, start + chunk, device="cuda").to(torch.int32)
        logits = bits.view(torch.float32)
        cutoff = logits > chunked_postprocessing._CUDA_FLOAT32_SIGMOID_HALF_LOGIT
        mismatches += int((cutoff != (logits.sigmoid() > 0.5)).sum())

    assert mismatches == 0


@requires_validated_cutoff
def test_sigmoid_cutoff_self_check_passes_on_device(fresh_cutoff_cache):
    device = _cuda_device()

    assert chunked_postprocessing._check_sigmoid_cutoff(device) is True
    _binarize_logits(torch.zeros(4, device=device))
    assert fresh_cutoff_cache == {device: True}


@requires_cuda
def test_binarize_matches_sigmoid_on_any_cuda_setup(fresh_cutoff_cache):
    chunk = 1 << 26
    mismatches = 0
    for start in range(-(1 << 31), 1 << 31, chunk):
        bits = torch.arange(start, start + chunk, device="cuda").to(torch.int32)
        logits = bits.view(torch.float32)
        mismatches += int((_binarize_logits(logits) != (logits.sigmoid() > 0.5)).sum())

    assert mismatches == 0
    assert list(fresh_cutoff_cache) == [_cuda_device()]


@requires_cuda
def test_binarize_uses_sigmoid_when_self_check_finds_mismatch(
    monkeypatch, fresh_cutoff_cache
):
    monkeypatch.setattr(
        chunked_postprocessing, "_CUDA_FLOAT32_SIGMOID_HALF_LOGIT", ONE_ULP_ABOVE_CUTOFF
    )
    logits = _cutoff_band_logits()

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)
    assert fresh_cutoff_cache == {_cuda_device(): False}


@requires_cuda
def test_binarize_uses_sigmoid_when_self_check_raises(monkeypatch, fresh_cutoff_cache):
    def failing(_):
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(chunked_postprocessing, "_check_sigmoid_cutoff", failing)
    monkeypatch.setattr(
        chunked_postprocessing, "_CUDA_FLOAT32_SIGMOID_HALF_LOGIT", ONE_ULP_ABOVE_CUTOFF
    )
    logits = _cutoff_band_logits()

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)
    assert fresh_cutoff_cache == {_cuda_device(): False}


@requires_cuda
def test_binarize_skips_capture_query_while_compiling(monkeypatch, fresh_cutoff_cache):
    def capture_query():
        raise AssertionError("capture query called while compiling")

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capture_query)
    monkeypatch.setattr(
        chunked_postprocessing, "_CUDA_FLOAT32_SIGMOID_HALF_LOGIT", ONE_ULP_ABOVE_CUTOFF
    )
    logits = _cutoff_band_logits()

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)
    assert fresh_cutoff_cache == {}


@requires_cuda
def test_binarize_queries_capture_on_the_logits_device(
    monkeypatch, fresh_cutoff_cache
):
    active = []
    seen = []

    @contextlib.contextmanager
    def fake_device(device):
        active.append(device)
        yield
        active.pop()

    def capture_query():
        seen.append(list(active))
        return True

    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capture_query)
    logits = _cutoff_band_logits()

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)
    assert seen == [[logits.device]]
    assert fresh_cutoff_cache == {}


@requires_cuda
def test_binarize_skips_self_check_during_stream_capture(
    monkeypatch, fresh_cutoff_cache
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        chunked_postprocessing, "_CUDA_FLOAT32_SIGMOID_HALF_LOGIT", ONE_ULP_ABOVE_CUTOFF
    )
    logits = _cutoff_band_logits()

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)
    assert fresh_cutoff_cache == {}


@requires_cuda
def test_binarize_matches_sigmoid_for_every_bfloat16_on_cuda():
    bits = torch.arange(-(1 << 15), 1 << 15, device="cuda").to(torch.int16)
    logits = bits.view(torch.bfloat16)

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)


def test_binarize_matches_sigmoid_on_cpu():
    g = torch.Generator().manual_seed(1)
    logits = torch.cat(
        [
            torch.randn(10000, generator=g),
            torch.randn(10000, generator=g) * 1e-7,
            torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan")]),
        ]
    )

    assert torch.equal(_binarize_logits(logits), logits.sigmoid() > 0.5)


def _cuda_outputs(seed, queries=40, low=24):
    g = torch.Generator().manual_seed(seed)
    return {
        "pred_boxes": (torch.rand(1, queries, 4, generator=g) * 0.5 + 0.25).cuda(),
        "pred_logits": torch.randn(1, queries, 1, generator=g).cuda(),
        "pred_masks": (torch.randn(1, queries, low, low, generator=g) * 6)
        .to(torch.bfloat16)
        .cuda(),
    }


def _build(cls, **overrides):
    kwargs = dict(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=0.3,
        to_cpu=True,
        always_interpolate_masks_on_gpu=True,
        use_presence=False,
    )
    kwargs.update(overrides)
    return cls(**kwargs)


@requires_cuda
@pytest.mark.parametrize("rle", [True, False])
@pytest.mark.parametrize("chunk", [1, 8])
def test_cuda_postprocessing_matches_parent_under_autocast(rle, chunk, monkeypatch):
    fallbacks = []

    def spy(arg):
        fallbacks.append(arg)
        return robust_rle_encode(arg)

    monkeypatch.setattr(chunked_postprocessing, "robust_rle_encode", spy)
    outputs = _cuda_outputs(seed=13)
    sizes = torch.tensor([[517, 389]], device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        parent = _build(PostProcessImage, convert_mask_to_rle=rle)(
            outputs, sizes, sizes
        )
        ours = _build(
            ChunkedPostProcessImage, convert_mask_to_rle=rle, mask_chunk_size=chunk
        )(outputs, sizes, sizes)

    assert torch.equal(parent[0]["scores"], ours[0]["scores"])
    assert fallbacks == []
    if rle:
        assert len(ours[0]["masks_rle"]) > 1
        assert parent[0]["masks_rle"] == ours[0]["masks_rle"]
    else:
        assert ours[0]["masks"].shape[0] > 1
        assert torch.equal(parent[0]["masks"], ours[0]["masks"])
