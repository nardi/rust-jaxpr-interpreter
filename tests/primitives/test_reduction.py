"""Tests for the reduction primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx

REDUCE_MATRIX = np.array([[1.0, 5.0, -2.0], [3.0, 0.0, 4.0]], dtype=np.float32)
"""The operand for the `float32` cases."""
REDUCE_INT_MATRIX = np.array([[1, 5, -2], [3, 0, 4]], dtype=np.int32)
"""The operand for the `int32` cases."""


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
def test_reduce_sum(axis, assert_matches_jax):
    """The `reduce_sum` primitive matches JAX over each axis."""
    assert_matches_jax(lambda x: jnp.sum(x, axis=axis), REDUCE_MATRIX)
    assert_matches_jax(lambda x: jnp.sum(x, axis=axis), REDUCE_INT_MATRIX)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_reduce_max(axis, assert_matches_jax):
    """The `reduce_max` primitive matches JAX over each axis."""
    assert_matches_jax(lambda x: jnp.max(x, axis=axis), REDUCE_MATRIX)
    assert_matches_jax(lambda x: jnp.max(x, axis=axis), REDUCE_INT_MATRIX)


def test_reduce_max_propagates_nan(assert_matches_jax):
    """The `reduce_max` primitive propagates NaN like JAX."""
    x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    assert_matches_jax(lambda a: jnp.max(a), x)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_reduce_and(axis, assert_matches_jax):
    """The `reduce_and` primitive matches JAX over each axis."""
    mask = np.array([[True, True, False], [True, True, True]])
    assert_matches_jax(lambda x: jnp.all(x, axis=axis), mask)


NUMERIC_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
"""The numeric dtypes that the tests use."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


def _matrix(dtype):
    """Return a 3x4 matrix of `dtype` with small values, including negative ones if possible."""
    values = np.array([[3, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8]])
    if np.issubdtype(dtype, np.signedinteger) or np.issubdtype(dtype, np.floating):
        values = values - 4
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES + FLOAT_DTYPES)
@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("function", [jnp.prod, jnp.min, jnp.max, jnp.sum])
def test_reduce_numeric(function, axis, dtype, assert_matches_jax):
    """The `reduce_prod`, `reduce_min`, `reduce_max` and `reduce_sum` primitives match JAX for
    every numeric dtype."""
    assert_matches_jax(
        lambda x: function(x, axis=axis), _matrix(dtype), enable_x64=True, exact=True
    )


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
def test_reduce_prod_wraps_on_overflow(dtype, assert_matches_jax):
    """The `reduce_prod` primitive wraps around on integer overflow like JAX."""
    values = np.full((6,), 100, dtype=dtype)
    assert_matches_jax(lambda x: jnp.prod(x), values, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [jnp.min, jnp.max])
def test_reduce_extremum_with_special_values(function, dtype, assert_matches_jax):
    """The `reduce_min` and `reduce_max` primitives match JAX for NaN, infinity and signed zeros."""
    for values in (
        [1.0, np.nan, -np.inf],
        [np.inf, -np.inf],
        [0.0, -0.0],
        [-0.0, 0.0],
        [-0.0],
    ):
        assert_matches_jax(
            lambda x: function(x), np.array(values, dtype=dtype), enable_x64=True, exact=True
        )


@pytest.mark.parametrize("function", [jnp.prod, jnp.sum])
@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_reduce_empty_axis(function, dtype, assert_matches_jax):
    """The `reduce_sum` and `reduce_prod` primitives return the identity element for an empty
    axis."""
    assert_matches_jax(lambda x: function(x, axis=1), np.zeros((3, 0), dtype=dtype), exact=True)


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_reduce_size_one_axis(dtype, assert_matches_jax):
    """A reduction over an axis of size 1 returns the elements of that axis."""
    values = np.array([[[3], [-1]]], dtype=dtype)
    for function in (jnp.sum, jnp.prod, jnp.min, jnp.max):
        assert_matches_jax(lambda x, function=function: function(x, axis=2), values, exact=True)


@pytest.mark.parametrize("function", [jnp.min, jnp.max])
def test_reduce_bool_extremum(function, assert_matches_jax):
    """The `reduce_min` and `reduce_max` primitives match JAX for booleans."""
    values = np.array([[True, False, True], [True, True, True]])
    for axis in (None, 0, 1):
        assert_matches_jax(lambda x, axis=axis: function(x, axis=axis), values, exact=True)


@pytest.mark.parametrize("dtype", [np.bool_, *NUMERIC_DTYPES])
@pytest.mark.parametrize("function", [jnp.bitwise_and, jnp.bitwise_or, jnp.bitwise_xor])
def test_reduce_bitwise(function, dtype, assert_matches_jax):
    """The `reduce_and`, `reduce_or` and `reduce_xor` primitives match JAX for booleans and
    integers, including the identity element on an empty axis."""
    reduce = {
        jnp.bitwise_and: jax.lax.reduce_and_p,
        jnp.bitwise_or: jax.lax.reduce_or_p,
        jnp.bitwise_xor: jax.lax.reduce_xor_p,
    }[function]
    values = (np.arange(12).reshape(3, 4) * 37 % 5).astype(dtype)
    for axes in ((0,), (1,), (0, 1)):
        assert_matches_jax(
            lambda x, axes=axes: reduce.bind(x, axes=axes), values, enable_x64=True, exact=True
        )
    assert_matches_jax(
        lambda x: reduce.bind(x, axes=(1,)),
        np.zeros((2, 0), dtype=dtype),
        enable_x64=True,
        exact=True,
    )


def test_any_and_all(assert_matches_jax):
    """The `jnp.any` and `jnp.all` functions match JAX."""
    values = np.array([[True, False], [False, False]])
    assert_matches_jax(lambda x: (jnp.any(x), jnp.all(x), jnp.any(x, axis=0)), values)


def test_reduce_float_sum_accuracy(assert_matches_jax):
    """The `reduce_sum` primitive of float32 values agrees with JAX within the rounding error of
    the summation order."""
    values = np.random.default_rng(0).uniform(0.0, 1.0, 1_000_000).astype(np.float32)
    closed_jaxpr = jax.make_jaxpr(jnp.sum)(values)

    (actual,) = ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, values)
    expected = float(values.astype(np.float64).sum())
    assert abs(float(actual) - expected) / expected < 1e-6


def test_softmax(assert_matches_jax):
    """The `jax.nn.softmax` function matches JAX."""
    values = np.random.default_rng(1).normal(size=(4, 7)).astype(np.float32)
    assert_matches_jax(lambda x: jax.nn.softmax(x, axis=-1), values, absolute_tolerance=1e-6)
