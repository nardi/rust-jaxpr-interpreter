"""Tests for the reduction primitives, compared against `jax.core.eval_jaxpr`."""

import jax.numpy as jnp
import numpy as np
import pytest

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
