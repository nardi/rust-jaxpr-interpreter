"""Tests for the unary elementwise primitives, compared against `jax.core.eval_jaxpr`."""

import jax.numpy as jnp
import numpy as np
import pytest

FLOAT_INPUT = np.array([0.5, -1.5, 2.0, 3.0], dtype=np.float32)
"""The operand for the `float32` cases."""
INT_INPUT = np.array([1, -2, 3, -4], dtype=np.int32)
"""The operand for the `int32` cases."""
BOOL_INPUT = np.array([True, False, True, False])
"""The operand for the boolean cases."""


@pytest.mark.parametrize(
    "f",
    [jnp.sin, jnp.tanh, jnp.sinh, jnp.exp, jnp.log, jnp.sqrt, jnp.abs, jnp.negative],
)
def test_unary_float(f, assert_matches_jax):
    """The unary float primitives match JAX on positive inputs."""
    assert_matches_jax(f, np.abs(FLOAT_INPUT) + 0.1)


@pytest.mark.parametrize("f", [jnp.abs, jnp.negative])
def test_unary_int(f, assert_matches_jax):
    """The `abs` and `neg` primitives match JAX on integer inputs."""
    assert_matches_jax(f, INT_INPUT)


def test_copy(assert_matches_jax):
    """The `copy` primitive matches JAX on integer inputs."""
    assert_matches_jax(lambda x: jnp.copy(x), INT_INPUT)


def test_not_bool(assert_matches_jax):
    """The `not` primitive matches JAX on boolean inputs."""
    assert_matches_jax(jnp.logical_not, BOOL_INPUT)


def test_not_int(assert_matches_jax):
    """The `not` primitive matches JAX on integer inputs."""
    assert_matches_jax(jnp.bitwise_not, INT_INPUT)


def test_is_finite(assert_matches_jax):
    """The `is_finite` primitive matches JAX on finite, infinite and NaN inputs."""
    x = np.array([1.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.isfinite, x)
