"""Tests for the `concatenate`, `stack`, `unstack`, `pad` and `iota` primitives, compared against
`jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

CONSTRUCTION_DTYPES = [np.bool_, np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64]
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


@pytest.mark.parametrize("dtype", CONSTRUCTION_DTYPES)
@pytest.mark.parametrize(
    "axis, shapes",
    [
        (0, [(2, 3), (4, 3)]),
        (1, [(2, 3), (2, 1), (2, 2)]),
        (0, [(0, 3), (2, 3)]),
        (0, [(3,)]),
        (-1, [(2, 1), (2, 1)]),
    ],
)
def test_concatenate(axis, shapes, dtype, assert_matches_jax):
    """The `concatenate` primitive matches JAX for several operands and empty operands."""
    arrays = [_values(dtype, shape) for shape in shapes]

    def f(*operands):
        return jnp.concatenate(operands, axis=axis)

    assert_matches_jax(f, *arrays, exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", CONSTRUCTION_DTYPES)
@pytest.mark.parametrize(
    "axis, shape",
    [(0, (3,)), (1, (3,)), (-1, (2, 3)), (1, (2, 3)), (0, ()), (0, (0, 2))],
)
def test_stack(axis, shape, dtype, assert_matches_jax):
    """The `stack` primitive matches JAX for several axes, scalars and empty operands."""
    arrays = [_values(dtype, shape) for _ in range(3)]

    def f(*operands):
        return jnp.stack(operands, axis=axis)

    assert_matches_jax(f, *arrays, exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", CONSTRUCTION_DTYPES)
@pytest.mark.parametrize(
    "axis, shape",
    [(0, (3,)), (1, (2, 3)), (-1, (2, 3)), (0, (2, 0)), (0, (1, 2, 3))],
)
def test_unstack(axis, shape, dtype, assert_matches_jax):
    """The `unstack` primitive matches JAX for several axes and for an empty remainder."""
    array = _values(dtype, shape)

    def f(operand):
        return tuple(jnp.unstack(operand, axis=axis))

    assert_matches_jax(f, array, exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", CONSTRUCTION_DTYPES)
@pytest.mark.parametrize(
    "config, shape",
    [
        (((1, 2, 0),), (3,)),
        (((0, 0, 2),), (4,)),
        (((2, 1, 1),), (3,)),
        (((-1, -1, 0),), (5,)),
        (((-2, 3, 1),), (4,)),
        (((3, -2, 2),), (4,)),
        (((-4, 0, 0),), (4,)),
        (((0, 0, 0),), (4,)),
        (((1, 1, 0), (0, 2, 1)), (2, 3)),
        (((-1, 1, 1), (2, -1, 0), (0, 0, 0)), (3, 2, 2)),
        (((1, 1, 3),), (0,)),
        (((2, 2, 1),), (1,)),
        (((-1, -1, 0),), (2,)),
        (((-3, -1, 0),), (4,)),
        (((3, -4, 0),), (4,)),
    ],
)
def test_pad(config, shape, dtype, assert_matches_jax):
    """The `pad` primitive matches JAX with negative, interior and mixed padding, and when the
    padding removes the entire operand."""
    value = _values(dtype, (4,))[3] if dtype != np.bool_ else np.bool_(True)

    def f(a, v):
        return jax.lax.pad(a, v, config)

    assert_matches_jax(
        f, _values(dtype, shape), np.asarray(value, dtype), exact=True, enable_x64=True
    )


def test_pad_with_nan_value(assert_matches_jax):
    """The `pad` primitive keeps a NaN padding value."""

    def f(a):
        return jnp.pad(a, (2, 1), constant_values=np.nan)

    assert_matches_jax(f, _values(np.float32, (3,)), exact=True)


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64])
@pytest.mark.parametrize(
    "shape, dimension",
    [((5,), 0), ((3, 4), 0), ((3, 4), 1), ((2, 3, 4), 2), ((0, 3), 1), ((0, 3), 0)],
)
def test_iota(shape, dimension, dtype, assert_matches_jax):
    """The `iota` primitive matches JAX along each axis of arrays with several shapes."""

    def f(a):
        return a + jax.lax.broadcasted_iota(dtype, shape, dimension)

    assert_matches_jax(f, np.zeros(shape, dtype), exact=True, enable_x64=True)


def test_arange_and_linspace(assert_matches_jax):
    """The functions `jnp.arange` and `jnp.linspace`, which use `iota`, match JAX."""
    assert_matches_jax(lambda a: a + jnp.arange(5, dtype=jnp.float32), np.ones(5, np.float32))
    assert_matches_jax(
        lambda a: a * jnp.linspace(0.0, 1.0, 7, dtype=jnp.float32),
        np.ones(7, np.float32),
        absolute_tolerance=1e-6,
    )
