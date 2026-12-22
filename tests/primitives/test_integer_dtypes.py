"""Tests for the integer dtypes at the edges of their range, compared against
`jax.core.eval_jaxpr`.

XLA defines a result for integer overflow and for integer division by zero. These tests check that
oxijax computes the same results for each signed and unsigned integer dtype.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

INTEGER_DTYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
]
"""The integer dtypes that the tests use."""
SIGNED_DTYPES = [np.int8, np.int16, np.int32, np.int64]
"""The signed integer dtypes."""


def edge_case_operands(dtype):
    """Return two arrays that contain the bounds of `dtype`, zero divisors and, for a signed
    dtype, the pair of the smallest value and -1."""
    information = np.iinfo(dtype)
    if information.min < 0:
        left = [7, -7, information.min, information.max, 0, information.min]
        right = [0, 0, -1, 2, 0, 3]
    else:
        left = [7, 9, information.min, information.max, 0, information.max]
        right = [0, 0, 1, 2, 0, 3]
    return np.array(left, dtype=dtype), np.array(right, dtype=dtype)


def requires_x64(dtype):
    """Return whether JAX can trace `dtype` only in 64 bit mode."""
    return np.dtype(dtype).itemsize == 8


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize(
    "f", [jax.lax.add, jax.lax.sub, jax.lax.mul, jax.lax.div, jax.lax.rem, jax.lax.max]
)
def test_binary_integer_edge_cases(f, dtype, assert_matches_jax):
    """The binary arithmetic primitives match JAX on overflow and division by zero."""
    left, right = edge_case_operands(dtype)
    assert_matches_jax(f, left, right, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize(
    "f",
    [
        jax.lax.neg,
        jax.lax.bitwise_not,
        lambda x: jax.lax.integer_pow(x, 3),
        lambda x: jnp.sum(x),
        lambda x: jnp.max(x),
        lambda x: x < 1,
        lambda x: jnp.where(x == 0, x, x + 1),
    ],
)
def test_unary_integer_edge_cases(f, dtype, assert_matches_jax):
    """The unary, reduction, comparison and selection primitives match JAX at the bounds of each
    integer dtype."""
    left, _ = edge_case_operands(dtype)
    assert_matches_jax(f, left, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", SIGNED_DTYPES)
def test_abs_of_smallest_value(dtype, assert_matches_jax):
    """The `abs` primitive returns the smallest value of a signed dtype unchanged, as in JAX."""
    left, _ = edge_case_operands(dtype)
    assert_matches_jax(jax.lax.abs, left, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("source", INTEGER_DTYPES + [np.float32, np.bool_])
@pytest.mark.parametrize("target", INTEGER_DTYPES + [np.float32, np.bool_])
def test_convert_element_type_between_dtypes(source, target, assert_matches_jax):
    """The `convert_element_type` primitive matches JAX for each pair of dtypes, which includes
    narrowing casts, NaN and values outside the range of the target."""
    if source is np.float32:
        values = np.array([np.nan, np.inf, -np.inf, 3e10, -1.7, 300.5, 0.0], dtype=np.float32)
    elif source is np.bool_:
        values = np.array([True, False], dtype=np.bool_)
    else:
        information = np.iinfo(source)
        values = np.array([information.min, information.max, 0, 1, 44], dtype=source)
    enable_x64 = requires_x64(source) or requires_x64(target)
    assert_matches_jax(
        lambda x: jax.lax.convert_element_type(x, target), values, enable_x64=enable_x64
    )


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_reduce_sum_without_promotion(dtype, assert_matches_jax):
    """The `reduce_sum` primitive wraps around for each integer dtype. `jnp.sum` promotes small
    integer dtypes, so the test calls `jax.lax.reduce_sum` directly."""
    left, _ = edge_case_operands(dtype)
    assert_matches_jax(
        lambda x: jax.lax.reduce_sum(x, axes=(0,)), left, enable_x64=requires_x64(dtype)
    )
