"""Tests for the shape primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize(
    "f, x",
    [
        # The broadcast of a row vector against a column vector uses `broadcast_in_dim` for both.
        (lambda a: jnp.broadcast_to(a, (3, 4)), np.arange(4, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([5.0], dtype=np.float32)),
        (lambda a: a[:, None] + a[None, :], np.arange(3, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([True, False, True])),
    ],
)
def test_broadcast_in_dim(f, x, assert_matches_jax):
    """The `broadcast_in_dim` primitive matches JAX for broadcasts and outer sums."""
    assert_matches_jax(f, x)


SHAPE_DTYPES = [np.bool_, np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64]
"""One or more dtypes of each kind."""


def _values(dtype, shape):
    """Return an array of `shape` with distinct values of `dtype`, including NaN and -0.0 for
    floating point dtypes."""
    count = int(np.prod(shape))
    if dtype == np.bool_:
        return (np.arange(count) % 3 == 0).reshape(shape)
    values = np.arange(count).astype(dtype)
    if np.issubdtype(dtype, np.floating) and count >= 3:
        values[1] = np.nan
        values[2] = -0.0
    return values.reshape(shape)


@pytest.mark.parametrize("dtype", SHAPE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: a.reshape(6, 4), (2, 3, 4)),
        (lambda a: a.reshape(-1), (2, 3, 4)),
        (lambda a: a.reshape(()), ()),
        (lambda a: a.reshape(0, 5), (0,)),
        (lambda a: jnp.ravel(a.T), (3, 4)),
        # A reshape with an explicit axis order creates the `dimensions` parameter.
        (lambda a: jax.lax.reshape(a, (4, 6), dimensions=(1, 0, 2)), (2, 3, 4)),
    ],
)
def test_reshape(f, shape, dtype, assert_matches_jax):
    """The `reshape` primitive matches JAX, including a reshape that permutes the axes first."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SHAPE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: jnp.squeeze(a), (1, 3, 1)),
        (lambda a: jnp.squeeze(a, axis=0), (1, 3, 1)),
        (lambda a: jnp.squeeze(a), (1, 1)),
        (lambda a: jnp.squeeze(a, axis=1), (0, 1)),
    ],
)
def test_squeeze(f, shape, dtype, assert_matches_jax):
    """The `squeeze` primitive matches JAX for single and several removed axes."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SHAPE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: a.T, (3, 4)),
        (lambda a: jnp.transpose(a, (2, 0, 1)), (2, 3, 4)),
        (lambda a: jnp.transpose(a, (1, 0)), (0, 3)),
        (lambda a: jnp.transpose(a, (1, 0)), (1, 5)),
        (lambda a: jnp.transpose(a, (0, 1)), (2, 2)),
    ],
)
def test_transpose(f, shape, dtype, assert_matches_jax):
    """The `transpose` primitive matches JAX, including empty and size-1 axes."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SHAPE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: jnp.flip(a), (2, 3)),
        (lambda a: jnp.flip(a, axis=0), (4, 3)),
        (lambda a: jnp.flip(a, axis=(0, 2)), (2, 3, 4)),
        (lambda a: jnp.flip(a), (0, 3)),
        (lambda a: jnp.flip(a), ()),
    ],
)
def test_rev(f, shape, dtype, assert_matches_jax):
    """The `rev` primitive matches JAX for one axis, several axes and empty arrays."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SHAPE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: jnp.tile(a, 2), (3,)),
        (lambda a: jnp.tile(a, (2, 3)), (2, 2)),
        (lambda a: jnp.tile(a, (2, 1, 2)), (2, 3)),
        (lambda a: jnp.tile(a, (0, 2)), (2, 3)),
        (lambda a: jnp.tile(a, (2, 2)), (0, 3)),
        (lambda a: jnp.tile(a, 3), (1,)),
    ],
)
def test_tile(f, shape, dtype, assert_matches_jax):
    """The `tile` primitive matches JAX for repetitions that add axes, remove elements or act on
    empty arrays."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


def test_shape_primitives_accept_transposed_input(assert_matches_jax):
    """The shape primitives match JAX when the input array is not contiguous."""
    values = _values(np.float32, (4, 6)).T
    assert_matches_jax(lambda a: a.reshape(3, 8), values, exact=True)
    assert_matches_jax(lambda a: jnp.flip(a, axis=0), values, exact=True)
    assert_matches_jax(lambda a: jnp.tile(a, (1, 2)), values, exact=True)
    assert_matches_jax(lambda a: a.T, values, exact=True)
