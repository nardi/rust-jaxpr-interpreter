"""Tests for the binary elementwise primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

FLOAT_LEFT = np.array([1.0, -2.0, 3.5, 0.0], dtype=np.float32)
"""The left operand for the `float32` cases."""
FLOAT_RIGHT = np.array([2.0, -2.0, 1.5, 4.0], dtype=np.float32)
"""The right operand for the `float32` cases."""
INT_LEFT = np.array([7, -3, 4, 10], dtype=np.int32)
"""The left operand for the `int32` cases."""
INT_RIGHT = np.array([2, -3, 5, 3], dtype=np.int32)
"""The right operand for the `int32` cases."""


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a - b,
        lambda a, b: a / b,
        jnp.maximum,
        jnp.less,
        jnp.equal,
    ],
)
def test_binary_float(f, assert_matches_jax):
    """The float binary primitives match JAX."""
    assert_matches_jax(f, FLOAT_LEFT, FLOAT_RIGHT)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a - b,
        # `jax.lax.div` truncates toward zero for integers, matching Rust's `/`. Python's `//`
        # would instead lower to floor division, which is a different primitive.
        jax.lax.div,
        jnp.maximum,
        jnp.less,
        jnp.equal,
    ],
)
def test_binary_int(f, assert_matches_jax):
    """The integer binary primitives match JAX."""
    assert_matches_jax(f, INT_LEFT, INT_RIGHT)


def test_max_propagates_nan(assert_matches_jax):
    """The `max` primitive propagates NaN like JAX."""
    lhs = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    rhs = np.array([2.0, 2.0, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.maximum, lhs, rhs)


def test_scalar_broadcast_in_comparison(assert_matches_jax):
    """The `lt` primitive broadcasts a scalar literal like JAX."""
    # Comparisons against a scalar literal exercise the broadcasting path.
    assert_matches_jax(lambda x: x < 0.0, FLOAT_LEFT)


@pytest.mark.parametrize("f", [jnp.logical_and, jnp.logical_or])
def test_binary_bool(f, assert_matches_jax):
    """The boolean `and` and `or` primitives match JAX."""
    lhs = np.array([True, True, False, False])
    rhs = np.array([True, False, True, False])
    assert_matches_jax(f, lhs, rhs)


@pytest.mark.parametrize("f", [jnp.bitwise_and, jnp.bitwise_or])
def test_binary_int_bitwise(f, assert_matches_jax):
    """The bitwise `and` and `or` primitives match JAX on integer inputs."""
    assert_matches_jax(f, INT_LEFT, INT_RIGHT)
