"""Tests for the callback primitives, which call Python functions during evaluation."""

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx


def test_pure_callback():
    """A `pure_callback` receives NumPy arrays and returns the declared result."""

    def f(x):
        return jax.pure_callback(
            lambda array: np.asarray(array) * 2, jax.ShapeDtypeStruct(x.shape, x.dtype), x
        )

    x = jnp.arange(4.0)
    np.testing.assert_array_equal(ojx.jit(f)(x), jax.jit(f)(x))


def test_pure_callback_wrong_shape():
    """A `pure_callback` that returns the wrong shape raises a `ValueError`."""

    def f(x):
        return jax.pure_callback(
            lambda array: np.zeros(2, np.float32), jax.ShapeDtypeStruct(x.shape, x.dtype), x
        )

    with pytest.raises(ValueError, match="pure_callback"):
        ojx.jit(f)(jnp.arange(4.0))


def test_pure_callback_wrong_dtype():
    """A `pure_callback` that returns the wrong dtype raises a `ValueError`."""

    def f(x):
        return jax.pure_callback(
            lambda array: np.zeros(4, np.int32), jax.ShapeDtypeStruct(x.shape, x.dtype), x
        )

    with pytest.raises(ValueError, match="dtype"):
        ojx.jit(f)(jnp.arange(4.0))


def test_pure_callback_several_results():
    """A `pure_callback` can return several arrays."""

    def f(x):
        shapes = (jax.ShapeDtypeStruct(x.shape, x.dtype), jax.ShapeDtypeStruct((), x.dtype))
        return jax.pure_callback(lambda a: (np.asarray(a) + 1, np.asarray(a).sum()), shapes, x)

    x = jnp.arange(4.0)
    for actual, expected in zip(ojx.jit(f)(x), jax.jit(f)(x), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_io_callback():
    """An `io_callback` runs once for each evaluation and returns its result."""
    calls = []

    def record(array):
        calls.append(np.asarray(array).copy())
        return np.asarray(array) + 1

    def f(x):
        return jax.experimental.io_callback(record, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    x = jnp.arange(3.0)
    result = ojx.jit(f)(x)
    np.testing.assert_array_equal(result, np.arange(3.0) + 1)
    assert len(calls) == 1


def test_debug_callback():
    """A `debug_callback` calls the function and does not change the outputs."""
    calls = []

    def f(x):
        jax.debug.callback(lambda array: calls.append(np.asarray(array).copy()), x)
        return x + 1

    result = ojx.jit(f)(jnp.arange(3.0))
    np.testing.assert_array_equal(result, np.arange(3.0) + 1)
    np.testing.assert_array_equal(calls[0], np.arange(3.0))


def test_debug_print(capfd):
    """A `debug_print` prints the formatted value."""

    def f(x):
        jax.debug.print("value {}", x)
        return x + 1

    ojx.jit(f)(jnp.arange(3.0))
    assert "value [0. 1. 2.]" in capfd.readouterr().out
