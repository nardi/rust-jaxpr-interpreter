"""Tests for the slicing primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

SLICE_DTYPES = [np.bool_, np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64]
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


@pytest.mark.parametrize("dtype", SLICE_DTYPES)
@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda a: a[1:3], (5,)),
        (lambda a: a[::2], (5,)),
        (lambda a: a[1::3], (8,)),
        (lambda a: a[:, 1:4:2], (3, 6)),
        (lambda a: a[1:, :-1], (3, 4)),
        (lambda a: a[2:2], (4,)),
        (lambda a: a[:], (0,)),
        (lambda a: a[1:2, ::2, :], (3, 5, 1)),
    ],
)
def test_slice(f, shape, dtype, assert_matches_jax):
    """The `slice` primitive matches JAX with strides, empty results and size-1 axes."""
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SLICE_DTYPES)
@pytest.mark.parametrize(
    "sizes, axis, shape",
    [
        ((2, 3), 0, (5, 2)),
        ((1, 0, 2), 1, (2, 3)),
        ((0, 4), 0, (4,)),
        ((4,), 0, (4, 2)),
        ((2, 2), 2, (2, 3, 4)),
    ],
)
def test_split(sizes, axis, shape, dtype, assert_matches_jax):
    """The `split` primitive matches JAX, including parts of size zero and several outputs."""

    def f(a):
        return tuple(jnp.split(a, np.cumsum(sizes)[:-1], axis=axis)) if len(sizes) > 1 else (a,)

    def g(a):
        return jax.lax.split(a, sizes, axis=axis)

    assert_matches_jax(g, _values(dtype, shape), exact=True, enable_x64=True)
    assert_matches_jax(f, _values(dtype, shape), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", SLICE_DTYPES)
@pytest.mark.parametrize("index", [0, 1, 3, 4, 5, 100, -1, -2, -4, -100])
def test_dynamic_slice_clamps_start_index(index, dtype, assert_matches_jax):
    """The `dynamic_slice` primitive matches JAX for indices that are negative, too large and
    inside the operand. JAX adds equations that wrap negative indices, and the primitive clamps
    the rest."""
    values = _values(dtype, (5, 3))

    def f(a, i):
        return jax.lax.dynamic_slice(a, (i, jnp.zeros_like(i)), (2, 3))

    assert_matches_jax(f, values, np.int32(index), exact=True, enable_x64=True)


@pytest.mark.parametrize(
    "index_dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint32]
)
def test_dynamic_slice_index_dtypes(index_dtype, assert_matches_jax):
    """The `dynamic_slice` primitive accepts start indices of each integer dtype."""
    values = _values(np.float32, (6,))

    def f(a, i):
        return jax.lax.dynamic_slice(a, (i,), (3,))

    assert_matches_jax(f, values, index_dtype(2), exact=True, enable_x64=True)


def test_dynamic_slice_on_several_axes(assert_matches_jax):
    """The `dynamic_slice` primitive matches JAX with a start index for each axis. One case has a
    slice with the size of the operand along one axis."""
    values = _values(np.float32, (4, 5, 3))

    def f(a, i, j):
        return jax.lax.dynamic_slice(a, (i, j, 0), (2, 4, 3))

    assert_matches_jax(f, values, np.int32(3), np.int32(-1), exact=True)


@pytest.mark.parametrize("dtype", SLICE_DTYPES)
@pytest.mark.parametrize("index", [0, 2, 4, 5, 100, -1, -3, -100])
def test_dynamic_update_slice_clamps_start_index(index, dtype, assert_matches_jax):
    """The `dynamic_update_slice` primitive matches JAX for indices that are negative, too large
    and inside the operand."""
    operand = _values(dtype, (5, 3))
    update = _values(dtype, (2, 3))[::-1]

    def f(a, u, i):
        return jax.lax.dynamic_update_slice(a, u, (i, jnp.zeros_like(i)))

    assert_matches_jax(
        f, operand, np.ascontiguousarray(update), np.int32(index), exact=True, enable_x64=True
    )


def test_dynamic_update_slice_with_empty_update(assert_matches_jax):
    """The `dynamic_update_slice` primitive leaves the operand unchanged for an empty update."""
    operand = _values(np.float32, (4,))

    def f(a, u, i):
        return jax.lax.dynamic_update_slice(a, u, (i,))

    assert_matches_jax(f, operand, np.zeros(0, np.float32), np.int32(2), exact=True)


def test_dynamic_slice_in_loop(assert_matches_jax):
    """The dynamic slicing primitives match JAX inside a `while_loop`, where the index changes."""

    def f(a):
        def body(state):
            i, total = state
            part = jax.lax.dynamic_slice(a, (i,), (2,))
            total = jax.lax.dynamic_update_slice(total, part * 2, (i,))
            return i + 1, total

        _, result = jax.lax.while_loop(lambda state: state[0] < 5, body, (0, jnp.zeros(6)))
        return result

    assert_matches_jax(f, _values(np.float32, (6,)).astype(np.float32))
