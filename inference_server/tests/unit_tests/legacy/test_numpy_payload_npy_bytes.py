import io

import numpy as np
import pytest

from inference_server.legacy import common
from inference_server.legacy.common import _numpy_object_payload


def _reference(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(value), allow_pickle=False)
    return buffer.getvalue()


def _random(shape, dtype, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = int(np.prod(shape))
    raw = rng.integers(0, 256, size=size * np.dtype(dtype).itemsize, dtype=np.uint8)
    return raw.view(dtype).reshape(shape)


def _assert_equivalent(value: np.ndarray) -> None:
    payload = _numpy_object_payload(value, ndarray_ok=False)
    assert isinstance(payload.data, bytes)
    assert payload.data == _reference(value)
    assert (payload.width, payload.height) == (value.shape[1], value.shape[0])
    loaded = np.load(io.BytesIO(payload.data), max_header_size=1 << 20)
    assert loaded.dtype == value.dtype
    assert loaded.tobytes() == np.ascontiguousarray(value).tobytes()


def _cases():
    big = _random((300, 400, 3), np.uint8)
    wide = _random((5, 70000, 3), np.uint8)
    return {
        "hwc3": _random((12, 17, 3), np.uint8),
        "hwc1": _random((12, 17, 1), np.uint8),
        "gray": _random((12, 17), np.uint8),
        "fortran_2d": np.asfortranarray(_random((12, 17), np.uint8)),
        "fortran_3d": np.asfortranarray(_random((12, 17, 3), np.uint8)),
        "crop_view": big[40:200, 100:360],
        "channel_slice": big[:, :, :1],
        "row_step": big[::2],
        "col_step": big[:, ::3],
        "flip_rows": big[::-1],
        "flip_cols": big[:, ::-1],
        "flip_both": big[::-1, ::-1],
        "transposed": big.transpose(1, 0, 2),
        "zero_rows": np.zeros((0, 5, 3), np.uint8),
        "zero_cols": np.zeros((5, 0), np.uint8),
        "float32": _random((9, 11, 3), np.float32),
        "bool": _random((9, 11), np.bool_) & True,
        "uint16": _random((9, 11, 3), np.uint16),
        "big_endian_u2": _random((9, 11, 3), np.dtype(">u2")),
        "wide": wide,
        "wide_fortran": np.asfortranarray(wide),
        "wide_view": wide[:, ::7],
        "single_row": _random((1, 33, 3), np.uint8),
        "single_col": _random((33, 1, 3), np.uint8),
        "structured_unicode_field_view": np.zeros(
            (4, 4), dtype=[("\u6e29\u5ea6", "u1")]
        )[:, ::2],
        "zero_itemsize_field_view": np.zeros(
            (4, 4), dtype=[("empty", "V0"), ("x", "u1")]
        )["empty"],
        "structured_view": np.zeros((6, 6), dtype=[("a", "u1"), ("b", "<f4")])[
            1:5, ::2
        ],
        "datetime_view": np.zeros((6, 6), dtype="M8[ns]")[:, ::2],
        "unicode_view": np.full((6, 6), "ab", dtype="<U5")[::-1],
        "structured_long_descr": np.zeros(
            (3, 4),
            dtype=[(f"field_{i:04d}", "u1") for i in range(4000)],
        ),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_npy_bytes_match_numpy_save(name):
    _assert_equivalent(_cases()[name])


def test_random_shapes_strides_and_dtypes_match_numpy_save():
    rng = np.random.default_rng(1234)
    dtypes = [np.uint8, np.uint16, np.float32, np.bool_, np.dtype(">u2"), np.int64]
    for _ in range(400):
        dtype = dtypes[rng.integers(len(dtypes))]
        ndim = int(rng.integers(2, 4))
        shape = [int(rng.integers(0, 9)) for _ in range(ndim)]
        if ndim == 3:
            shape[2] = int(rng.choice([1, 3]))
        base_shape = [s * 3 + 2 for s in shape]
        base = _random(base_shape, dtype, seed=int(rng.integers(1 << 30)))
        index = []
        for axis in range(ndim):
            step = int(rng.choice([1, 1, 2, 3, -1, -2]))
            length = shape[axis]
            start = int(rng.integers(0, base_shape[axis] - 1))
            if step > 0:
                stop = min(start + length * step, base_shape[axis])
                index.append(slice(start, stop, step))
            else:
                stop = start - length * (-step)
                index.append(slice(start, stop if stop >= 0 else None, step))
        view = base[tuple(index)]
        if view.ndim == 3 and view.shape[-1] not in (1, 3):
            continue
        if rng.integers(2):
            view = np.asfortranarray(view)
        _assert_equivalent(view)


@pytest.mark.parametrize("sliced", [False, True])
def test_object_dtype_still_refused(sliced):
    value = np.empty((4, 4), dtype=object)
    if sliced:
        value = value[:, ::2]
    with pytest.raises(ValueError, match="Object arrays"):
        _numpy_object_payload(value, ndarray_ok=False)


def test_non_contiguous_serialization_does_not_go_through_np_save(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("np.save must not be used")

    monkeypatch.setattr(common.np, "save", fail)
    monkeypatch.setattr(common.np, "ascontiguousarray", fail)
    value = _random((20, 30, 3), np.uint8)[2:15, 3:25]
    payload = _numpy_object_payload(value, ndarray_ok=False)
    assert np.array_equal(np.load(io.BytesIO(payload.data)), value)


def test_ndarray_ok_returns_array_untouched():
    value = _random((8, 8, 3), np.uint8)
    payload = _numpy_object_payload(value, ndarray_ok=True)
    assert payload.data is value


def test_c_contiguous_input_matches_numpy_save():
    for value in (
        _random((20, 30, 3), np.uint8),
        _random((20, 30), np.uint8),
        _random((9, 11, 3), np.float32),
        np.ascontiguousarray(_random((40, 50, 3), np.uint8)[::2, ::-1]),
    ):
        assert value.flags.c_contiguous
        _assert_equivalent(value)


def _sfloat_view():
    try:
        from numpy._core._multiarray_umath import _get_sfloat_dtype
    except ImportError:
        pytest.skip("custom scaled-float test dtype unavailable")
    return np.arange(8, dtype=np.float64).astype(_get_sfloat_dtype()(1.0)).reshape(
        4, 2
    )[::2]


def test_custom_dtype_view_behaves_like_numpy_save():
    value = _sfloat_view()
    with pytest.raises(ValueError) as expected:
        _reference(value)
    with pytest.raises(ValueError) as actual:
        _numpy_object_payload(value, ndarray_ok=False)
    assert str(actual.value) == str(expected.value)
