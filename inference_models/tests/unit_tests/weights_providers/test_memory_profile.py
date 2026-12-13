import pytest

from inference_models.weights_providers.entities import MemoryProfile


def test_vram_for_batch_without_profile_is_none() -> None:
    assert MemoryProfile().vram_for_batch(4) is None


@pytest.mark.parametrize("batch_size, expected", [(1, 1000), (8, 4000), (16, 6000)])
def test_vram_for_batch_returns_profiled_value_on_exact_hit(
    batch_size: int, expected: int
) -> None:
    profile = MemoryProfile(peak_vram_mb={1: 1000, 8: 4000, 16: 6000})

    assert profile.vram_for_batch(batch_size) == expected


@pytest.mark.parametrize("batch_size, expected", [(4, 4000), (12, 6000)])
def test_vram_for_batch_between_profiled_sizes_returns_next_larger_value(
    batch_size: int, expected: int
) -> None:
    profile = MemoryProfile(peak_vram_mb={1: 1000, 8: 4000, 16: 6000})

    assert profile.vram_for_batch(batch_size) == expected


def test_vram_for_batch_below_smallest_profiled_size_returns_smallest_value() -> None:
    profile = MemoryProfile(peak_vram_mb={4: 2000, 8: 4000})

    assert profile.vram_for_batch(1) == 2000


def test_vram_for_batch_above_largest_size_extrapolates_from_two_largest_points() -> (
    None
):
    profile = MemoryProfile(peak_vram_mb={1: 1000, 8: 4000, 16: 6000})

    assert profile.vram_for_batch(24) == 8000
    assert profile.vram_for_batch(32) == 10000


def test_vram_for_batch_above_largest_size_never_drops_below_largest_value() -> None:
    profile = MemoryProfile(peak_vram_mb={1: 4000, 8: 3000})

    assert profile.vram_for_batch(16) == 3000


def test_vram_for_batch_with_single_point_scales_proportionally_above_it() -> None:
    profile = MemoryProfile(peak_vram_mb={4: 2000})

    assert profile.vram_for_batch(4) == 2000
    assert profile.vram_for_batch(8) == 4000
    assert profile.vram_for_batch(6) == 3000


def test_vram_for_batch_with_single_non_positive_key_returns_its_value() -> None:
    profile = MemoryProfile(peak_vram_mb={0: 500})

    assert profile.vram_for_batch(4) == 500
