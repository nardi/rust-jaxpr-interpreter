"""Tests for the `clamp` primitive, compared against `jax.core.eval_jaxpr`.

The bounds are either scalars or arrays with the shape of the value. A NaN in any operand gives NaN.
The sign of each zero in the result matches JAX.
"""

import contextlib
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx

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
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""
ALL_DTYPES = [np.bool_, *INTEGER_DTYPES, *FLOAT_DTYPES]
"""The boolean, integer and floating point dtypes."""


def needs_x64(dtype):
    """Return whether `dtype` is 64 bits wide, so that JAX needs 64 bit mode for it."""
    return np.dtype(dtype).itemsize == 8


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_clamp_with_scalar_bounds(dtype, assert_matches_jax):
    """The `clamp` primitive matches JAX for scalar bounds and an array value."""
    lower = np.asarray(1).astype(dtype)
    value = np.array([0, 1, 2, 3, 4, 5, 6]).astype(dtype)
    upper = np.asarray(4).astype(dtype)
    assert_matches_jax(jax.lax.clamp, lower, value, upper, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_clamp_with_array_bounds(dtype, assert_matches_jax):
    """The `clamp` primitive matches JAX for array bounds with the shape of the value."""
    lower = np.array([0, 3, 1, 5, 2]).astype(dtype)
    value = np.array([2, 1, 0, 4, 3]).astype(dtype)
    upper = np.array([1, 2, 5, 3, 4]).astype(dtype)
    assert_matches_jax(jax.lax.clamp, lower, value, upper, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_clamp_with_lower_bound_above_upper_bound(dtype, assert_matches_jax):
    """The `clamp` primitive matches JAX when the lower bound is above the upper bound, which
    returns the upper bound."""
    lower = np.asarray(5).astype(dtype)
    value = np.array([0, 1, 2, 3, 4, 5]).astype(dtype)
    upper = np.asarray(2).astype(dtype)
    assert_matches_jax(jax.lax.clamp, lower, value, upper, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_clamp_integer_extremes(dtype, assert_matches_jax):
    """The `clamp` primitive matches JAX at the bounds of each integer dtype."""
    information = np.iinfo(dtype)
    lower = np.asarray(information.min + 1).astype(dtype)
    value = np.array([information.min, information.max, 0], dtype=dtype)
    upper = np.asarray(information.max - 1).astype(dtype)
    assert_matches_jax(jax.lax.clamp, lower, value, upper, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("position", ["lower", "value", "upper"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_clamp_nan_in_each_operand(dtype, position, assert_matches_jax):
    """The `clamp` primitive returns NaN for every element when a bound is NaN, and for the element
    whose value is NaN."""
    operands = {
        "lower": np.asarray(0.0).astype(dtype),
        "value": np.array([-1.0, 1.0, 3.0]).astype(dtype),
        "upper": np.asarray(2.0).astype(dtype),
    }
    if position == "value":
        operands["value"] = np.array([np.nan, 1.0, 3.0]).astype(dtype)
    else:
        operands[position] = np.asarray(np.nan).astype(dtype)
    assert_matches_jax(
        jax.lax.clamp,
        operands["lower"],
        operands["value"],
        operands["upper"],
        enable_x64=needs_x64(dtype),
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_clamp_infinite_values(dtype, assert_matches_jax):
    """The `clamp` primitive matches JAX for infinite values and bounds."""
    lower = np.asarray(-np.inf).astype(dtype)
    value = np.array([np.inf, -np.inf, 1.0]).astype(dtype)
    upper = np.asarray(np.inf).astype(dtype)
    assert_matches_jax(jax.lax.clamp, lower, value, upper, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_clamp_sign_of_zero_matches_jax(dtype):
    """The `clamp` primitive returns each zero with the same sign as JAX, for all combinations of
    signed zeros in the bounds and the value."""
    zeros = [0.0, -0.0]
    combinations = list(itertools.product(zeros, repeat=3))
    lower = np.array([c[0] for c in combinations]).astype(dtype)
    value = np.array([c[1] for c in combinations]).astype(dtype)
    upper = np.array([c[2] for c in combinations]).astype(dtype)

    with contextlib.ExitStack() as stack:
        if needs_x64(dtype):
            stack.enter_context(jax.enable_x64())
        closed_jaxpr = jax.make_jaxpr(jax.lax.clamp)(lower, value, upper)
        reference = np.asarray(
            jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, lower, value, upper)[0]
        )
    actual = np.asarray(
        ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, lower, value, upper)[0]
    )

    assert np.array_equal(np.signbit(actual), np.signbit(reference))
    assert np.array_equal(actual, reference)


def test_clamp_boolean_operands(assert_matches_jax):
    """The `clamp` primitive matches JAX for boolean operands with each combination of bounds."""
    values = np.array([False, True, False, True])
    for lower_value, upper_value in itertools.product([False, True], repeat=2):
        lower = np.asarray(lower_value)
        upper = np.asarray(upper_value)
        assert_matches_jax(jax.lax.clamp, lower, values, upper)


def test_clamp_followed_by_other_primitives(assert_matches_jax):
    """The `clamp` primitive matches JAX when its result is the operand of other primitives."""
    lower = np.array([-1.0, 0.0, 0.5], dtype=np.float32)
    value = np.array([-2.0, 0.25, 4.0], dtype=np.float32)

    def function(lower, value):
        return jnp.sum(jax.lax.clamp(lower, value, jnp.float32(1.0)) * 2.0)

    assert_matches_jax(function, lower, value)
