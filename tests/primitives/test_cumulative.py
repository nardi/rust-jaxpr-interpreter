"""Tests for the cumulative primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

INTEGER_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
"""The integer dtypes that the tests use."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


def _cube(dtype):
    """Return a 3x4x2 array of `dtype` with small values."""
    values = (np.arange(24).reshape(3, 4, 2) * 7 % 11).astype(np.int64)
    if np.issubdtype(dtype, np.signedinteger) or np.issubdtype(dtype, np.floating):
        values = values - 5
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES + FLOAT_DTYPES)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "function", [jax.lax.cumsum, jax.lax.cumprod, jax.lax.cummax, jax.lax.cummin]
)
def test_cumulative(function, reverse, axis, dtype, assert_matches_jax):
    """The `cumsum`, `cumprod`, `cummax` and `cummin` primitives match JAX for every dtype, axis
    and direction. Integer results wrap around on overflow."""
    assert_matches_jax(
        lambda x: function(x, axis=axis, reverse=reverse),
        _cube(dtype),
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_cumprod_wraps_on_overflow(dtype, assert_matches_jax):
    """The `cumprod` primitive wraps around on integer overflow like JAX."""
    values = np.full((8,), 100, dtype=dtype)
    assert_matches_jax(lambda x: jax.lax.cumprod(x), values, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [jax.lax.cummax, jax.lax.cummin])
def test_cumulative_extremum_with_nan(function, dtype, assert_matches_jax):
    """The `cummax` and `cummin` primitives propagate NaN and order signed zeros like JAX."""
    values = np.array([1.0, np.nan, 3.0, -0.0, 0.0, -np.inf], dtype=dtype)
    assert_matches_jax(lambda x: function(x, axis=0), values, enable_x64=True, exact=True)
    zeros = np.array([-0.0, 0.0, -0.0], dtype=dtype)
    assert_matches_jax(lambda x: function(x, axis=0), zeros, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("reverse", [False, True])
def test_cumlogsumexp(reverse, dtype, assert_matches_jax):
    """The `cumlogsumexp` primitive matches JAX, including infinities, NaN and large values."""
    values = np.array([1.0, 2.0, -np.inf, np.inf, 3.0, np.inf, 1000.0, -1000.0], dtype=dtype)
    assert_matches_jax(
        lambda x: jax.lax.cumlogsumexp(x, reverse=reverse),
        values,
        enable_x64=True,
        absolute_tolerance=1e-5,
    )
    assert_matches_jax(
        lambda x: jax.lax.cumlogsumexp(x, reverse=reverse),
        np.array([-np.inf, -np.inf, 2.0, np.nan, 1.0], dtype=dtype),
        enable_x64=True,
        absolute_tolerance=1e-5,
    )
    matrix = np.random.default_rng(0).normal(size=(4, 5)).astype(dtype)
    for axis in (0, 1):
        assert_matches_jax(
            lambda x, axis=axis: jax.lax.cumlogsumexp(x, axis=axis, reverse=reverse),
            matrix,
            enable_x64=True,
            absolute_tolerance=1e-5,
        )


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
@pytest.mark.parametrize(
    "shape, axis", [((0,), 0), ((3, 0), 1), ((0, 3), 0), ((1,), 0), ((2, 1), 1)]
)
def test_cumulative_empty_and_size_one(shape, axis, dtype, assert_matches_jax):
    """The cumulative primitives match JAX for empty arrays and for axes of size 1."""
    values = np.ones(shape, dtype=dtype)
    assert_matches_jax(lambda x: jax.lax.cumsum(x, axis=axis), values, exact=True)
    assert_matches_jax(lambda x: jax.lax.cummax(x, axis=axis, reverse=True), values, exact=True)


def test_cumulative_of_numpy_functions(assert_matches_jax):
    """The `jnp.cumsum` and `jnp.cumprod` functions match JAX, also for a transposed operand."""
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert_matches_jax(lambda x: jnp.cumsum(x, axis=1), values)
    assert_matches_jax(lambda x: jnp.cumprod(x.T, axis=0), values)
