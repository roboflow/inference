"""``roboflow_core/identify_changes@v1``: V1 statistics per source, bounded and checked.

Calls run inside a hand-built execution context whose scope answers the
call's source, as the engine's does. Recorded V1 flags pin the decisions.
Numeric expectations come from V1 tensor operations on the current CPU because
float32 reductions can round differently across architectures.
"""

import math
from typing import Any, Dict, List, Optional

import pytest
import torch
from pydantic import ValidationError
from roboflow_workflows.core_steps.sampling.identify_changes.v1_tensor import (
    IdentifyChangesBlockV1,
)
from roboflow_workflows.v2.blocks.sampling import (
    IdentifyChangesBlock,
    SamplingCapacityError,
)
from roboflow_workflows.v2.blocks.sampling._state import unit_vector
from roboflow_workflows.v2.blocks.sampling.identify_changes.v1 import EMA, SLIDING_WINDOW, SMA, _cosine
from roboflow_workflows.v2.data.batch import SampleContext
from roboflow_workflows.v2.engine.context import (
    ExecutionContext,
    use_execution_context,
)

STRATEGIES = [EMA, SMA, SLIDING_WINDOW]
PARAMS = {
    "threshold_percentile": 0.2,
    "warmup": 3,
    "smoothing_factor": 0.1,
    "window_size": 4,
}


def camera(phase: float, shift_at: int, steps: int) -> List[List[float]]:
    """4-dim embeddings wobbling around one direction, then another from shift_at."""
    rows = []
    for i in range(steps):
        wobble = (
            round(0.08 * math.sin(1.7 * i + phase), 3),
            round(0.06 * math.cos(1.1 * i + phase), 3),
        )
        if i < shift_at:
            row = [1.0, 0.2 + wobble[0], 0.1 + wobble[1], 0.05]
        else:
            row = [0.1 + wobble[0], 1.0, 0.3 + wobble[1], -0.2]
        rows.append(row)

    return rows


A = camera(0.0, 9, 14)
B = camera(2.0, 6, 10)

# Zero-based outlier calls in the recorded V1 camera A trace.
V1_OUTLIER_CALLS = {
    EMA: {3, 8, 9, 10, 11},
    SMA: {3, 4, 9, 10, 11},
    SLIDING_WINDOW: {4, 9, 12},
}


class _Scope:
    """Engine side of a call whose ``embedding`` binding has context ``sample``."""

    def __init__(self, sample: Optional[SampleContext]) -> None:
        self._sample = sample

    def sample_at(self, index, *, field=None):
        # The state key must come from the embedding, not the whole call.
        assert field == "embedding", field
        return self._sample

    def temporal_at(self, index, *, field=None):
        return None


def _call(
    block: IdentifyChangesBlock,
    embedding: Any,
    *,
    source: Optional[str] = "cam-a",
    index=(0,),
    **overrides: Any,
) -> Dict[str, Any]:
    sample = SampleContext(source_id=source) if source is not None else None
    context = ExecutionContext(
        step_path=("changes",),
        block_type=IdentifyChangesBlock.type,
        session_id="session",
        run_id="run",
        indices=(index,),
        call_scope=_Scope(sample),
    )
    if not isinstance(embedding, torch.Tensor):
        embedding = torch.tensor(embedding)
    params = {
        "strategy": EMA,
        **PARAMS,
        "scope": "source",
        "max_sources": 256,
        **overrides,
    }
    with use_execution_context(context):
        result = IdentifyChangesBlock.run(block, embedding=embedding, **params)

    return result


def _scalars(result: Dict[str, Any]) -> tuple:
    scalars = (
        result["is_outlier"],
        result["warming_up"],
        result["percentile"],
        result["z_score"],
    )

    return scalars


# ------------------------------------------------------------------ V1 trace
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_matches_the_recorded_v1_trace(strategy):
    block = IdentifyChangesBlock()
    reference = IdentifyChangesBlockV1()

    for index, embedding in enumerate(A):
        expected = reference.run(
            embedding=torch.tensor(embedding), strategy=strategy, **PARAMS
        )
        result = _call(block, embedding, strategy=strategy)

        assert result["is_outlier"] is (index in V1_OUTLIER_CALLS[strategy])
        assert result["warming_up"] is (index < PARAMS["warmup"])
        assert result["is_outlier"] == expected["is_outlier"]
        assert result["warming_up"] == expected["warming_up"]
        assert result["percentile"] == pytest.approx(expected["percentile"], abs=1e-9)
        assert result["z_score"] == pytest.approx(expected["z_score"], abs=1e-9)
        assert type(result["z_score"]) is float
        assert result["average"].dtype == torch.float32
        torch.testing.assert_close(
            result["average"], expected["average"], atol=0, rtol=0
        )
        torch.testing.assert_close(result["std"], expected["std"], atol=0, rtol=0)


def test_average_and_std_are_per_dimension_tensors_on_the_input_device():
    block = IdentifyChangesBlock()
    embedding = torch.tensor(A[0], dtype=torch.float64)

    result = _call(block, embedding)

    assert result["average"].shape == (4,)
    assert result["average"].dtype == torch.float64
    assert result["average"].device == embedding.device
    assert result["std"].shape == (4,)


# --------------------------------------------------------------- per source
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_two_cameras_keep_separate_statistics(strategy):
    alone = IdentifyChangesBlock()
    expected_a = [_scalars(_call(alone, row, strategy=strategy)) for row in A]
    alone = IdentifyChangesBlock()
    expected_b = [
        _scalars(_call(alone, row, source="cam-b", strategy=strategy)) for row in B
    ]
    block = IdentifyChangesBlock()
    got_a, got_b = [], []

    for n, row in enumerate(A):
        got_a.append(_scalars(_call(block, row, strategy=strategy)))
        if n < len(B):
            got_b.append(
                _scalars(_call(block, B[n], source="cam-b", strategy=strategy))
            )

    assert got_a == expected_a
    assert got_b == expected_b


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_global_scope_shares_one_state_like_v1(strategy):
    interleaved = [row for pair in zip(A, B) for row in pair] + A[len(B) :]
    single = IdentifyChangesBlock()
    expected = [_scalars(_call(single, row, strategy=strategy)) for row in interleaved]
    block = IdentifyChangesBlock()
    sources = ["cam-a", "cam-b"] * len(B) + ["cam-a"] * (len(A) - len(B))

    got = [
        _scalars(_call(block, row, source=source, strategy=strategy, scope="global"))
        for row, source in zip(interleaved, sources)
    ]

    assert got == expected
    per_source = IdentifyChangesBlock()
    separate = [
        _scalars(_call(per_source, row, source=source, strategy=strategy))
        for row, source in zip(interleaved, sources)
    ]
    assert separate != expected


def test_without_a_source_each_top_level_position_is_a_source():
    block = IdentifyChangesBlock()

    first = [_call(block, A[n], source=None, index=(0, 5)) for n in range(4)]
    other = _call(block, B[0], source=None, index=(1,))

    assert [r["warming_up"] for r in first] == [True, True, True, False]
    assert other["warming_up"] is True


def test_a_source_too_many_fails_and_keeps_the_others():
    block = IdentifyChangesBlock()
    _call(block, A[0], source="cam-a", max_sources=2)
    _call(block, A[0], source="cam-b", max_sources=2)

    with pytest.raises(SamplingCapacityError, match="max_sources=2"):
        _call(block, A[0], source="cam-c", max_sources=2)

    assert _call(block, A[1], source="cam-a", max_sources=2)["warming_up"] is True
    assert _call(block, A[0], source="cam-c", max_sources=3)["warming_up"] is True


def test_global_scope_needs_one_state_whatever_max_sources():
    block = IdentifyChangesBlock()

    for source in ["cam-a", "cam-b", "cam-c"]:
        _call(block, A[0], source=source, scope="global", max_sources=1)

    result = _call(block, A[1], source="cam-d", scope="global", max_sources=1)
    assert result["warming_up"] is False


def test_reset_state_forgets_every_source():
    block = IdentifyChangesBlock()
    for row in A[:4]:
        _call(block, row)
        _call(block, row, source="cam-b")

    block.reset_state()

    assert _call(block, A[0])["warming_up"] is True
    assert _call(block, A[0], source="cam-b")["warming_up"] is True


# ------------------------------------------------------- warmup and constants
def test_warmup_still_reports_the_percentile_as_v1_does():
    block = IdentifyChangesBlock()

    results = [_call(block, row, warmup=100) for row in A]

    assert all(r["warming_up"] and not r["is_outlier"] for r in results)
    reference = IdentifyChangesBlockV1()
    expected = [
        reference.run(embedding=torch.tensor(row), strategy=EMA, **PARAMS)["percentile"]
        for row in A
    ]
    assert [r["percentile"] for r in results] == pytest.approx(expected, abs=1e-9)


def test_selected_warmup_may_change_between_calls():
    block = IdentifyChangesBlock()

    flags = [_call(block, row, warmup=w)["warming_up"] for row, w in zip(A, [5, 5, 1])]

    assert flags == [True, True, False]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_constant_embedding_never_changes(strategy):
    block = IdentifyChangesBlock()

    # Normalizes exactly in float32, so no rounding residue enters the stats.
    results = [_call(block, [0.0, 0.0, 2.0], strategy=strategy) for _ in range(8)]

    assert all(r["percentile"] == 0.5 and r["z_score"] == 0.0 for r in results)
    assert not any(r["is_outlier"] for r in results)
    torch.testing.assert_close(results[-1]["average"], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(results[-1]["std"], torch.zeros(3))


# V1 on [0, 3, 4] (EMA, float32): rounding gave a cosine std of ~3e-8 and
# these flags and this third percentile. V2 treats that std as noise.
V1_CONSTANT_FLAGS = [False] * 3 + [True] * 3
V1_CONSTANT_PERCENTILE_2 = 0.000782701129001


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "embedding",
    [[0.0, 3.0, 4.0], torch.randn(512, generator=torch.Generator().manual_seed(5))],
    ids=["v1-034", "random-512"],
)
def test_rounding_of_a_constant_embedding_is_not_a_change(embedding, strategy, dtype):
    block = IdentifyChangesBlock()
    embedding = torch.as_tensor(embedding, dtype=dtype)

    results = [_call(block, embedding, strategy=strategy) for _ in range(12)]

    assert [r["is_outlier"] for r in results] == [False] * 12
    assert all(r["percentile"] == 0.5 and r["z_score"] == 0.0 for r in results)


def test_v2_does_not_flag_the_constant_embedding_that_v1_flagged():
    block = IdentifyChangesBlock()

    results = [_call(block, [0.0, 3.0, 4.0]) for _ in range(6)]

    assert [r["is_outlier"] for r in results] == [False] * 6 != V1_CONSTANT_FLAGS
    assert results[2]["percentile"] == 0.5 != V1_CONSTANT_PERCENTILE_2


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_near_constant_embedding_keeps_real_statistics(strategy):
    block = IdentifyChangesBlock()
    generator = torch.Generator().manual_seed(3)
    scene = torch.randn(64, generator=generator)
    rows = [scene + 1e-2 * torch.randn(64, generator=generator) for _ in range(12)]

    results = [_call(block, row, strategy=strategy) for row in rows]

    # 1% noise moves the cosine by ~1e-5, far above float32 rounding (~6e-8),
    # so every call with a cosine history is scored. Noise of ~0.1% moves it
    # by only a few rounding steps and sits at the floor.
    assert all(r["z_score"] != 0.0 for r in results[3:])
    state = block._states.get(("source", "cam-a"))
    assert state.cs_std > 10 * 2 * torch.finfo(torch.float32).eps


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_real_change_after_a_constant_scene_is_flagged(strategy):
    block = IdentifyChangesBlock()
    constant = [_call(block, [0.0, 3.0, 4.0], strategy=strategy) for _ in range(20)]

    changed = _call(block, [3.0, 0.0, 4.0], strategy=strategy)

    assert not any(r["is_outlier"] for r in constant)
    assert changed["is_outlier"] is True
    assert changed["percentile"] >= 1 - PARAMS["threshold_percentile"] / 2


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_cosine_is_clamped_to_one(sign, monkeypatch):
    # Simulate the norm rounding one float below 1 on every CPU backend.
    e = torch.ones(1, dtype=torch.float32)
    average = sign * e
    norm = torch.nextafter(torch.tensor(1.0), torch.tensor(0.0))
    monkeypatch.setattr(torch, "sqrt", lambda value: norm)
    assert abs((torch.dot(e, average) / norm).item()) > 1
    assert _cosine(e, average) == sign


def test_a_zero_vector_is_kept_as_a_new_zero_tensor():
    block = IdentifyChangesBlock()
    zero = torch.zeros(3)

    result = _call(block, zero)

    assert result["average"] is not zero
    assert result["average"].untyped_storage().data_ptr() != zero.data_ptr()
    torch.testing.assert_close(result["average"], zero)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "rows",
    [
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        [[0.0, 0.0]] * 5,
        [[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]],
    ],
    ids=["zero-then-finite", "all-zero", "opposite"],
)
def test_zero_vectors_have_cosine_0_and_never_poison_the_state(rows, strategy):
    # V1 computed 0/0 = NaN for a zero vector and kept NaN statistics forever.
    block = IdentifyChangesBlock()

    results = [
        _call(block, row, strategy=strategy, window_size=2, warmup=1) for row in rows
    ]

    for r in results:
        assert math.isfinite(r["percentile"]) and math.isfinite(r["z_score"])
        assert torch.isfinite(r["average"]).all() and torch.isfinite(r["std"]).all()
    later = _call(block, [0.0, 1.0], strategy=strategy, window_size=2)
    assert math.isfinite(later["z_score"])


def test_sliding_windows_trim_to_a_smaller_selected_size_at_once():
    block = IdentifyChangesBlock()
    rows = camera(0.0, 9, 14)
    for row in rows[:8]:
        _call(block, row, strategy=SLIDING_WINDOW, window_size=5)
    state = block._states.get(("source", "cam-a"))

    sizes = []
    for row, size in zip(rows[8:12], [2, 2, 1, 3]):
        result = _call(block, row, strategy=SLIDING_WINDOW, window_size=size)
        sizes.append((len(state.window), len(state.cs_window)))

    assert sizes == [(2, 2), (2, 2), (1, 1), (2, 2)]
    newest = torch.stack([unit_vector(torch.tensor(row)) for row in rows[10:12]])
    torch.testing.assert_close(result["average"], newest.mean(dim=0))
    assert state.cs_avg == pytest.approx(sum(state.cs_window) / 2)
    assert state.samples == 12


def test_outputs_do_not_change_when_later_calls_update_the_state():
    block = IdentifyChangesBlock()
    first = _call(block, A[0])
    kept = first["average"].clone()

    _call(block, A[9])

    torch.testing.assert_close(first["average"], kept)


# ----------------------------------------------------------- invalid inputs
@pytest.mark.parametrize(
    "embedding",
    [
        torch.zeros(0),
        torch.zeros(2, 3),
        torch.tensor([1, 2, 3]),
        [1.0, 2.0],
    ],
    ids=["empty", "2-D", "integer", "list"],
)
def test_an_embedding_must_be_a_non_empty_1d_float_tensor(embedding):
    block = IdentifyChangesBlock()

    with pytest.raises(ValueError, match="non-empty 1-D floating tensor"):
        IdentifyChangesBlock.run(
            block,
            embedding=embedding,
            strategy=EMA,
            **PARAMS,
            scope="global",
            max_sources=1,
        )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("scope", ["source", "global"])
def test_a_nonfinite_embedding_fails_and_changes_nothing(bad, scope):
    fresh, block = IdentifyChangesBlock(), IdentifyChangesBlock()
    expected = [_scalars(_call(fresh, row)) for row in A[:6]]

    # A rejected first call of cam-b takes no max_sources slot.
    with pytest.raises(ValueError, match="must be finite"):
        _call(block, [bad, 1.0, 0.0, 0.0], source="cam-b", scope=scope, max_sources=1)
    got = [_scalars(_call(block, row, scope=scope, max_sources=1)) for row in A[:3]]
    with pytest.raises(ValueError, match="must be finite"):
        _call(block, [1.0, bad, 0.0, 0.0], scope=scope, max_sources=1)
    got += [_scalars(_call(block, row, scope=scope, max_sources=1)) for row in A[3:6]]

    assert got == expected
    assert block._states.get(("source", "cam-b")) is None


@pytest.mark.parametrize(
    "changed",
    [torch.tensor(A[1][:3]), torch.tensor(A[1], dtype=torch.float64)],
    ids=["length", "dtype"],
)
def test_an_embedding_unlike_the_source_fails_and_changes_nothing(changed):
    fresh, block = IdentifyChangesBlock(), IdentifyChangesBlock()
    expected = [_scalars(_call(fresh, row)) for row in A[:5]]
    got = [_scalars(_call(block, row)) for row in A[:2]]

    with pytest.raises(ValueError, match="does not match this source"):
        _call(block, changed)

    got += [_scalars(_call(block, row)) for row in A[2:5]]
    assert got == expected
    assert _call(block, changed, source="cam-b")["warming_up"] is True


def test_the_strategy_parameters_it_needs_must_be_present():
    block = IdentifyChangesBlock()

    with pytest.raises(ValueError, match="needs smoothing_factor"):
        _call(block, A[0], smoothing_factor=None)
    with pytest.raises(ValueError, match="needs window_size"):
        _call(block, A[0], strategy=SLIDING_WINDOW, window_size=None)

    _call(block, A[0], strategy=SMA, smoothing_factor=None, window_size=None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"threshold_percentile": 1.5},
        {"threshold_percentile": True},
        {"smoothing_factor": -0.1},
        {"strategy": SLIDING_WINDOW, "window_size": 0},
    ],
)
def test_selected_parameters_are_checked_before_any_update(overrides):
    block = IdentifyChangesBlock()

    with pytest.raises(ValueError):
        _call(block, A[0], **overrides)

    assert _call(block, A[0])["warming_up"] is True
    assert _call(block, A[1])["average"].shape == (4,)


@pytest.mark.parametrize(
    "overrides",
    [
        {"threshold_percentile": 1.5},
        {"smoothing_factor": 2.0},
        {"window_size": 0},
        {"strategy": "EMA"},
        {"scope": "camera"},
        {"max_sources": 0},
    ],
)
def test_literal_parameters_are_checked_when_the_workflow_compiles(overrides):
    with pytest.raises(ValidationError):
        IdentifyChangesBlock.Params(embedding="$inputs.embedding", **overrides)


def test_defaults_match_v1():
    params = IdentifyChangesBlock.Params(embedding="$inputs.embedding")

    assert (
        params.strategy,
        params.threshold_percentile,
        params.warmup,
        params.smoothing_factor,
        params.window_size,
    ) == (EMA, 0.2, 3, 0.1, 10)
    assert (params.scope, params.max_sources) == ("source", 256)
