"""Tests for the sorting primitives and `argmax` and `argmin`, compared against
`jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

INTEGER_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
"""The integer dtypes that the tests use."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""

SPECIAL_VALUES = [np.nan, 1.0, -0.0, 0.0, -np.nan, -np.inf, np.inf, 0.0, -0.0, 1.0]
"""Values that contain NaN with both signs, both infinities and both signs of zero."""


def _signed_nan(dtype):
    """Return a NaN of `dtype` with the sign bit set."""
    unsigned = np.uint32 if dtype == np.float32 else np.uint64
    return np.array(-np.nan, dtype=dtype).view(unsigned)


def _cube(dtype):
    """Return a 4x3x5 array of `dtype` with repeated values, so that ties occur."""
    values = (np.arange(60).reshape(4, 3, 5) * 13 % 7).astype(np.int64)
    if np.issubdtype(dtype, np.signedinteger) or np.issubdtype(dtype, np.floating):
        values = values - 3
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", [np.bool_, *INTEGER_DTYPES, *FLOAT_DTYPES])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_sort(axis, dtype, assert_matches_jax):
    """The `sort` primitive matches JAX for every dtype and axis."""
    values = _cube(dtype) if dtype != np.bool_ else _cube(np.int32) > 1
    assert_matches_jax(
        lambda x: jax.lax.sort(x, dimension=axis), values, enable_x64=True, exact=True
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sort_special_floats(dtype, assert_matches_jax):
    """The `sort` primitive places NaN last and keeps equal zeros in their input order, bit for
    bit like JAX."""
    values = np.array(SPECIAL_VALUES, dtype=dtype)
    assert_matches_jax(lambda x: jax.lax.sort(x), values, enable_x64=True, exact=True)
    assert_matches_jax(lambda x: jnp.argsort(x), values, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_argsort(dtype, assert_matches_jax):
    """The `jnp.argsort` function matches JAX, which sorts an index array together with the keys
    and keeps the order of equal keys."""
    assert_matches_jax(lambda x: jnp.argsort(x, axis=1), _cube(dtype)[:, :, 0], exact=True)


@pytest.mark.parametrize("num_keys", [1, 2, 3])
@pytest.mark.parametrize("axis", [0, 1])
def test_sort_several_operands(num_keys, axis, assert_matches_jax):
    """The `sort` primitive orders several operands by their first `num_keys` operands, which
    can have different dtypes."""
    first = (np.arange(24).reshape(4, 6) * 5 % 3).astype(np.int32)
    second = (np.arange(24).reshape(4, 6) * 7 % 4).astype(np.float32)
    third = np.arange(24, dtype=np.int64).reshape(4, 6)
    assert_matches_jax(
        lambda a, b, c: jax.lax.sort((a, b, c), dimension=axis, num_keys=num_keys),
        first,
        second,
        third,
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize(
    "shape, axis", [((0,), 0), ((3, 0), 0), ((3, 0), 1), ((0, 2), 0), ((1,), 0), ((2, 1), 1)]
)
def test_sort_empty_and_size_one(shape, axis, assert_matches_jax):
    """The `sort` primitive matches JAX for empty arrays and axes of size 1."""
    values = np.ones(shape, dtype=np.float32)
    assert_matches_jax(lambda x: jax.lax.sort(x, dimension=axis), values, exact=True)
    assert_matches_jax(
        lambda x: jax.lax.sort((x, x), dimension=axis, num_keys=1), values, exact=True
    )


def test_sort_of_transposed_operand(assert_matches_jax):
    """The `jnp.sort` function matches JAX for an operand with a permuted layout."""
    values = np.random.default_rng(0).normal(size=(5, 7)).astype(np.float32)
    assert_matches_jax(lambda x: jnp.sort(x.T, axis=0), values, exact=True)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES[:-1] + FLOAT_DTYPES)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_top_k(k, axis, dtype, assert_matches_jax):
    """The `top_k` primitive matches JAX for every dtype, axis and `k`, including ties."""
    assert_matches_jax(
        lambda x: jax.lax.top_k(jnp.moveaxis(x, axis, -1), k),
        _cube(dtype),
        enable_x64=True,
        exact=True,
    )


def test_top_k_along_inner_axis(assert_matches_jax):
    """The `top_k` primitive selects along an axis that is not the last."""
    values = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    assert_matches_jax(lambda x: jax.lax.top_k(x, 2, axis=0), values, exact=True)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_top_k_special_floats(dtype, assert_matches_jax):
    """The `top_k` primitive uses the total order of floating point values like JAX."""
    values = np.array(SPECIAL_VALUES, dtype=dtype)
    for k in (1, 4, len(values)):
        assert_matches_jax(lambda x, k=k: jax.lax.top_k(x, k), values, enable_x64=True, exact=True)


def test_top_k_empty(assert_matches_jax):
    """The `top_k` primitive matches JAX for an operand without lanes."""
    assert_matches_jax(
        lambda x: jax.lax.top_k(x, 2), np.zeros((0, 3), dtype=np.float32), exact=True
    )


@pytest.mark.parametrize("dtype", [np.bool_, *INTEGER_DTYPES, *FLOAT_DTYPES])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("function", [jnp.argmax, jnp.argmin])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_argmax_and_argmin(index_dtype, function, axis, dtype, assert_matches_jax):
    """The `argmax` and `argmin` primitives match JAX for every dtype and axis, and return the
    first position of repeated extreme values."""
    values = _cube(dtype) if dtype != np.bool_ else _cube(np.int32) > 1
    assert_matches_jax(
        lambda x: (
            jax.lax.argmax(x, axis, index_dtype)
            if function is jnp.argmax
            else jax.lax.argmin(x, axis, index_dtype)
        ),
        values,
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [jnp.argmax, jnp.argmin])
def test_argmax_and_argmin_special_floats(function, dtype, assert_matches_jax):
    """The `argmax` and `argmin` primitives return the first NaN if the lane has one, and compare
    signed zeros as equal."""
    for values in (
        SPECIAL_VALUES,
        [1.0, np.nan, 3.0, np.nan, 0.0],
        [-0.0, 0.0],
        [0.0, -0.0],
        [np.inf, np.inf],
        [-np.inf],
    ):
        assert_matches_jax(
            lambda x: function(x),
            np.array(values, dtype=dtype),
            enable_x64=True,
            exact=True,
        )


def test_argmax_of_numpy_function_on_matrix(assert_matches_jax):
    """The `jnp.argmax` function matches JAX on a matrix with an empty batch."""
    assert_matches_jax(
        lambda x: jnp.argmax(x, axis=1), np.zeros((0, 3), dtype=np.float32), exact=True
    )
