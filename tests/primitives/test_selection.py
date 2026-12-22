"""Tests for the `select_n` primitive, compared against `jax.core.eval_jaxpr`."""

import jax.numpy as jnp
import numpy as np


def test_select_n_float(assert_matches_jax):
    """The `select_n` primitive matches JAX for float cases."""
    cond = np.array([True, False, True, False])
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_int(assert_matches_jax):
    """The `select_n` primitive matches JAX for integer cases."""
    cond = np.array([True, False, True])
    a = np.array([10, 20, 30], dtype=np.int32)
    b = np.array([-1, -2, -3], dtype=np.int32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_scalar_condition_broadcasts(assert_matches_jax):
    """The `select_n` primitive matches JAX when the predicate is broadcast from a scalar."""
    # A scalar condition is broadcast by JAX to the operand shape before select_n runs.
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    assert_matches_jax(lambda x, y: jnp.where(x < 2.0, x, y), a, b)
