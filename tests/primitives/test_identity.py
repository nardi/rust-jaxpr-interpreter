"""Tests for the identity primitives and `add_any`, compared against `jax.core.eval_jaxpr`.

The identity primitives return their inputs unchanged. `add_any` appears in the gradient of
expressions with a value that is used more than once, and the interpreter evaluates it as `add`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

INTEGER_DTYPES = [np.int8, np.int32, np.int64, np.uint8, np.uint32, np.uint64]
"""The integer dtypes that the tests use."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


def needs_x64(dtype):
    """Return whether `dtype` is 64 bits wide, so that JAX needs 64 bit mode for it."""
    return np.dtype(dtype).itemsize == 8


@pytest.mark.parametrize("dtype", [*FLOAT_DTYPES, *INTEGER_DTYPES, np.bool_])
def test_stop_gradient_matches_jax(dtype, assert_matches_jax):
    """The `stop_gradient` primitive returns its operand unchanged, as JAX does."""
    value = np.array([0, 1, 2]).astype(dtype)

    def function(x):
        return jax.lax.stop_gradient(x) + x

    assert_matches_jax(function, value, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_stop_gradient_inside_gradient_matches_jax(dtype, assert_matches_jax):
    """The `stop_gradient` primitive matches JAX for a gradient that stops at one operand."""
    value = np.array([1.5, -2.0, 0.5]).astype(dtype)

    def function(x):
        return jax.grad(lambda y: jnp.sum(jax.lax.stop_gradient(y) * y))(x)

    assert_matches_jax(function, value, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", [*FLOAT_DTYPES, *INTEGER_DTYPES, np.bool_])
def test_optimization_barrier_matches_jax(dtype, assert_matches_jax):
    """The `optimization_barrier` primitive returns each of its two operands unchanged."""
    first = np.array([0, 1, 2]).astype(dtype)
    second = np.array([3, 4]).astype(dtype)

    def function(a, b):
        return jax.lax.optimization_barrier((a, b))

    assert_matches_jax(function, first, second, enable_x64=needs_x64(dtype))


def test_optimization_barrier_with_computed_operand_matches_jax(assert_matches_jax):
    """The `optimization_barrier` primitive matches JAX when one operand is computed."""
    first = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    second = np.array([4.0, 5.0], dtype=np.float32)

    def function(a, b):
        barrier_a, barrier_b = jax.lax.optimization_barrier((a, b * 2.0))
        return barrier_a + jnp.sum(barrier_b)

    assert_matches_jax(function, first, second)


def test_optimization_barrier_with_single_operand_matches_jax(assert_matches_jax):
    """The `optimization_barrier` primitive matches JAX with one operand."""
    value = np.array([1.5, -2.5], dtype=np.float32)
    assert_matches_jax(jax.lax.optimization_barrier, value)


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_equinox_identity_primitives_match_jax(dtype, assert_matches_jax):
    """The Equinox primitives `nonbatchable`, `nondifferentiable_backward` and `nontraceable`
    return their operands unchanged, as they do in JAX."""
    eqx = pytest.importorskip("equinox")
    value = np.array([0, 1, 2]).astype(dtype)
    other = np.array([3, 4, 5]).astype(dtype)

    def function(a, b):
        nonbatchable_result = eqx.internal.nonbatchable(a)
        backward_result = eqx.internal.nondifferentiable_backward((b,))[0]
        traceable_result = eqx.internal.nontraceable((a, b))
        return nonbatchable_result, backward_result, traceable_result[1]

    assert_matches_jax(function, value, other)


def test_add_any_matches_jax_for_gradient(assert_matches_jax):
    """The `add_any` primitive matches JAX in the gradient of an expression with a shared value."""
    value = np.array([1.0, 2.0, -3.0], dtype=np.float32)

    def gradient(x):
        return jax.grad(lambda y: jnp.sum(y * y + y))(x)

    assert "add_any" in str(jax.make_jaxpr(gradient)(value))
    assert_matches_jax(gradient, value)


def test_add_any_matches_jax_for_float64_gradient(assert_matches_jax):
    """The `add_any` primitive matches JAX for a float64 gradient."""
    value = np.array([1.0, 2.0, -3.0], dtype=np.float64)

    def gradient(x):
        return jax.grad(lambda y: jnp.sum(y * y + y))(x)

    with jax.enable_x64():
        assert "add_any" in str(jax.make_jaxpr(gradient)(value))
    assert_matches_jax(gradient, value, enable_x64=True)
