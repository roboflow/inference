from typing import Callable, Tuple, Type, Union

import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.sampling.identify_outliers.v1 import (
    IdentifyOutliersBlockV1,
)
from roboflow_workflows.core_steps.sampling.identify_outliers.v1_tensor import (
    IdentifyOutliersBlockV1 as IdentifyOutliersBlockV1Tensor,
)

default_inputs = {"threshold_percentile": 0.05, "warmup": 3, "window_size": 32}


def get_perturbed_value(initial_value: np.ndarray, perturbation: float) -> np.ndarray:
    # randomly fluctuate by +- rand in perturbation in dimensions
    return initial_value + np.random.uniform(
        -perturbation, perturbation, size=len(initial_value)
    )


@pytest.mark.skip(
    reason="Solve flakiness of the block: https://github.com/roboflow/inference/issues/901"
)
def test_identify_outliers() -> None:
    # given
    identify_changes_block = IdentifyOutliersBlockV1()

    # 5 random floats between -1 and 1
    initial_value = np.random.uniform(-1, 1, size=5)

    # warm up
    result = identify_changes_block.run(**default_inputs, embedding=initial_value)

    assert result is not None
    assert not result.get("is_outlier")
    assert result.get("warming_up")

    # add a bit of variance
    for i in range(32):
        result = identify_changes_block.run(
            **default_inputs, embedding=get_perturbed_value(initial_value, 1e-6)
        )

    assert not result.get("is_outlier")
    assert not result.get("warming_up")

    # make a large change
    result = identify_changes_block.run(
        **default_inputs, embedding=[0.5, 0.5, 0.5, 0.5, 0.5]
    )

    assert result.get("is_outlier")


BlockVariant = Tuple[
    Type[Union[IdentifyOutliersBlockV1, IdentifyOutliersBlockV1Tensor]],
    Callable[[np.ndarray], Union[list, torch.Tensor]],
]


@pytest.fixture(
    params=[
        (IdentifyOutliersBlockV1, np.ndarray.tolist),
        (
            IdentifyOutliersBlockV1Tensor,
            lambda e: torch.tensor(e, dtype=torch.float32),
        ),
    ],
    ids=["numpy", "tensor"],
)
def block_variant(request: pytest.FixtureRequest) -> BlockVariant:
    return request.param


def test_identical_embeddings_are_not_outliers(block_variant: BlockVariant) -> None:
    # given
    block_class, to_embedding = block_variant
    block = block_class()
    embedding = to_embedding(np.random.default_rng(0).normal(size=512))

    # when
    results = [block.run(**default_inputs, embedding=embedding) for _ in range(40)]

    # then
    assert not any(result["is_outlier"] for result in results)


@pytest.mark.parametrize("history_size", [5, 11, 19, 31])
def test_opposite_embedding_ranks_last(
    block_variant: BlockVariant, history_size: int
) -> None:
    # Several seeds, because rounding decides whether a score mismatch shows up.
    block_class, to_embedding = block_variant
    for seed in range(20):
        # given
        rng = np.random.default_rng(seed)
        base = rng.normal(size=512)
        block = block_class()
        for _ in range(history_size):
            block.run(
                **default_inputs,
                embedding=to_embedding(base + 0.05 * rng.normal(size=512)),
            )

        # when
        result = block.run(**default_inputs, embedding=to_embedding(-base))

        # then
        assert result["is_outlier"]
        assert result["percentile"] == 0.0


def test_new_embedding_after_identical_ones_is_an_outlier(
    block_variant: BlockVariant,
) -> None:
    # given
    block_class, to_embedding = block_variant
    block = block_class()
    for _ in range(10):
        block.run(**default_inputs, embedding=to_embedding(np.array([1.0, 0.0, 0.0])))

    # when
    changed = block.run(
        **default_inputs, embedding=to_embedding(np.array([0.0, 1.0, 0.0]))
    )
    restored = block.run(
        **default_inputs, embedding=to_embedding(np.array([1.0, 0.0, 0.0]))
    )

    # then
    assert changed["is_outlier"]
    assert not restored["is_outlier"]
