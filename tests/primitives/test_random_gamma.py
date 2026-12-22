"""Tests for the `random_gamma` primitive, compared against `jax.jit`.

The interpreter draws the samples with the same keys and the same sampling algorithm as JAX.
The samples can differ by a few ULP, because the transcendental functions differ. Each test runs
with both settings of `jax_threefry_partitionable`, because the settings create different keys.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx

SHAPES = np.array([0.01, 0.5, 0.99, 1.0, 2.5, 30.0, 400.0])
"""The shapes that the tests use."""


@pytest.fixture(params=[True, False], ids=["partitionable", "sequential"])
def threefry_mode(request):
    """Run the test with one setting of `jax_threefry_partitionable`."""
    with jax.threefry_partitionable(request.param):
        yield request.param


def assert_same_as_jax(function, *args, relative_tolerance=1e-4):
    """Assert that `ojx.jit` and `jax.jit` return the same samples for `function`."""
    actual = ojx.jit(function)(*args)
    expected = jax.jit(function)(*args)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=relative_tolerance, atol=1e-30)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gamma_matches_jax(threefry_mode, dtype):
    """`jax.random.gamma` returns the samples of JAX for shapes below and above 1."""
    with jax.enable_x64(dtype == np.float64):
        shapes = jnp.asarray(SHAPES, dtype)
        assert_same_as_jax(
            lambda key, shapes: jax.random.gamma(key, shapes),
            jax.random.key(0),
            shapes,
            relative_tolerance=1e-4 if dtype == np.float32 else 1e-9,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_loggamma_matches_jax(threefry_mode, dtype):
    """`jax.random.loggamma` returns the logarithmic samples of JAX, also for tiny shapes."""
    with jax.enable_x64(dtype == np.float64):
        shapes = jnp.asarray([1e-4, 1e-2, *SHAPES], dtype)
        assert_same_as_jax(
            lambda key, shapes: jax.random.loggamma(key, shapes),
            jax.random.key(1),
            shapes,
            relative_tolerance=1e-4 if dtype == np.float32 else 1e-9,
        )


def test_gamma_with_a_shape_array_matches_jax(threefry_mode):
    """`jax.random.gamma` accepts an output shape that broadcasts the shape argument."""
    assert_same_as_jax(
        lambda key, shapes: jax.random.gamma(key, shapes, shape=(3, 4)),
        jax.random.key(2),
        jnp.asarray([0.5, 1.5, 2.5, 10.0], jnp.float32),
    )


def test_gamma_with_batched_keys_matches_jax(threefry_mode):
    """A `vmap` over keys draws the same samples as JAX for each key."""
    keys = jax.random.split(jax.random.key(3), 3)
    shapes = jnp.asarray([[0.3, 1.2], [4.0, 0.9], [8.0, 0.05]], jnp.float32)
    assert_same_as_jax(jax.vmap(jax.random.gamma), keys, shapes)


def test_gamma_of_a_scalar_matches_jax(threefry_mode):
    """`jax.random.gamma` draws one sample for a scalar shape."""
    assert_same_as_jax(jax.random.gamma, jax.random.key(4), jnp.float32(2.0))


def test_gamma_of_an_invalid_shape_is_nan(threefry_mode):
    """The samples for a negative or NaN shape are NaN, as in JAX."""
    shapes = jnp.asarray([-1.0, jnp.nan, 0.0], jnp.float32)
    assert_same_as_jax(jax.random.gamma, jax.random.key(5), shapes)


def test_gamma_gradient_matches_jax(threefry_mode):
    """The gradient of a gamma sample with respect to its shape matches JAX."""

    def total(shapes, key):
        return jnp.sum(jax.random.gamma(key, shapes))

    shapes = jnp.asarray([0.5, 1.5, 4.0], jnp.float32)
    actual = ojx.jit(jax.grad(total))(shapes, jax.random.key(6))
    expected = jax.jit(jax.grad(total))(shapes, jax.random.key(6))
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


def test_dirichlet_matches_jax(threefry_mode):
    """`jax.random.dirichlet`, which normalizes gamma samples, matches JAX."""
    assert_same_as_jax(
        lambda key, concentration: jax.random.dirichlet(key, concentration, shape=(5,)),
        jax.random.key(7),
        jnp.asarray([0.5, 2.0, 5.0], jnp.float32),
    )
