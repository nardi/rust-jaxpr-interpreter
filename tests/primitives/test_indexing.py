"""Tests for the `gather` and `scatter` primitives, compared against `jax.core.eval_jaxpr`."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import oxijax as ojx

INDEXING_DTYPES = [np.bool_, np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64]
"""One or more dtypes of each kind."""


def _other_values(dtype, shape):
    """Return an array like `_values` with other elements."""
    if dtype == np.bool_:
        return ~_values(dtype, shape)
    return _values(dtype, shape) + 7


def _values(dtype, shape):
    """Return an array of `shape` with distinct values of `dtype`."""
    count = int(np.prod(shape))
    if dtype == np.bool_:
        return (np.arange(count) % 3 == 0).reshape(shape)
    return (np.arange(count) % 50 + 1).astype(dtype).reshape(shape)


@pytest.mark.parametrize("dtype", INDEXING_DTYPES)
@pytest.mark.parametrize(
    "f",
    [
        lambda a: a[1],
        lambda a: a[1, 2],
        lambda a: a[-1, -2],
        lambda a: a[:, 2],
        lambda a: a[..., 1],
        lambda a: a[None, 1, ::2],
        lambda a: a[np.array([0, 2, 2])],
        lambda a: a[np.array([[0, 1], [2, 0]])],
        lambda a: a[:, np.array([3, 0])],
        lambda a: a[np.array([0, 2]), np.array([1, 3])],
        lambda a: a[np.array([0, 2])[:, None], np.array([1, 3])],
        lambda a: a[1:, np.array([0, 3])],
        lambda a: a[np.array([True, False, True])],
        lambda a: a[np.array([5, -7])],
    ],
)
def test_gather_indexing(f, dtype, assert_matches_jax):
    """A selection with integers, slices and index arrays matches JAX for each dtype."""
    assert_matches_jax(f, _values(dtype, (3, 4)), exact=True, enable_x64=True)


@pytest.mark.parametrize("dtype", INDEXING_DTYPES)
@pytest.mark.parametrize(
    "f",
    [
        lambda a, u: a.at[1].set(u[0]),
        lambda a, u: a.at[np.array([0, 2])].set(u[:2]),
        lambda a, u: a.at[:, np.array([3, 0])].set(u[:, :2]),
        lambda a, u: a.at[np.array([0, 2]), np.array([1, 3])].set(u[:2, 0]),
        lambda a, u: a.at[np.array([0, 0, 1])].set(u),
        lambda a, u: a.at[5].set(u[0]),
        lambda a, u: a.at[np.array([-1, 7])].set(u[:2]),
    ],
)
def test_scatter_set(f, dtype, assert_matches_jax):
    """An update with integers, slices and index arrays matches JAX for each dtype."""
    assert_matches_jax(
        f, _values(dtype, (3, 4)), _other_values(dtype, (3, 4)), exact=True, enable_x64=True
    )


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.uint8, np.uint64, np.float32, np.float64])
@pytest.mark.parametrize("method", ["add", "subtract", "multiply", "min", "max"])
def test_scatter_combine(method, dtype, assert_matches_jax):
    """Each combining scatter matches JAX, including duplicate and out-of-bounds indices."""

    def f(a, u):
        indices = np.array([0, 2, 2, 5, -1])
        return getattr(a.at[indices], method)(u)

    operand = _values(dtype, (3, 4))
    updates = _values(dtype, (5, 4))[::-1].copy() % 5 + 1
    assert_matches_jax(f, operand, updates, exact=True, enable_x64=True)


@pytest.mark.parametrize("method", ["min", "max"])
def test_scatter_combine_bool(method, assert_matches_jax):
    """The scatters `min` and `max` on `bool` match JAX. JAX rejects the other combinations."""

    def f(a, u):
        return getattr(a.at[np.array([0, 2, 2])], method)(u)

    operand = np.array([[True, False], [False, False], [True, True]])
    updates = np.array([[True, True], [False, True], [False, False]])
    assert_matches_jax(f, operand, updates, exact=True)


@pytest.mark.parametrize("method", ["min", "max"])
def test_scatter_min_max_nan(method, assert_matches_jax):
    """The scatters `min` and `max` propagate NaN and order the zeros like JAX."""

    def f(a, u):
        return getattr(a.at[np.array([0, 1, 2, 3])], method)(u)

    operand = np.array([np.nan, 1.0, 0.0, -0.0], dtype=np.float32)
    updates = np.array([1.0, np.nan, -0.0, 0.0], dtype=np.float32)
    assert_matches_jax(f, operand, updates, exact=True)


def test_scatter_integer_overflow(assert_matches_jax):
    """The integer scatters wrap around on overflow like XLA."""

    def f(a, u):
        return a.at[np.array([0, 0, 1])].add(u), a.at[np.array([0, 1])].multiply(u[:2])

    operand = np.array([120, -120, 3], dtype=np.int8)
    updates = np.array([100, 100, -100], dtype=np.int8)
    assert_matches_jax(f, operand, updates, exact=True)


@pytest.mark.parametrize(
    "mode",
    [
        lax.GatherScatterMode.CLIP,
        lax.GatherScatterMode.FILL_OR_DROP,
        lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    ],
)
@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.uint32, np.float32])
def test_gather_modes(mode, dtype, assert_matches_jax):
    """The modes of `gather` match JAX for indices inside and outside the operand."""
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
    )

    def f(a, i):
        return lax.gather(a, i, dimension_numbers, (1, 2), mode=mode)

    indices = np.array([[0], [1], [2]], dtype=np.int32)
    if mode != lax.GatherScatterMode.PROMISE_IN_BOUNDS:
        indices = np.array([[0], [-1], [2], [9]], dtype=np.int32)
    assert_matches_jax(f, _values(dtype, (3, 4)), indices, exact=True)


@pytest.mark.parametrize("fill_value", [None, 7, -3.5, True])
@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint8, np.int32, np.float32])
def test_gather_fill_value(fill_value, dtype, assert_matches_jax):
    """The fill value of `gather` has the default of JAX or a converted `fill_value`."""
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
    )

    def f(a, i):
        return lax.gather(a, i, dimension_numbers, (1, 2), mode="fill", fill_value=fill_value)

    indices = np.array([[0], [-1], [5], [1]], dtype=np.int32)
    if np.issubdtype(dtype, np.integer) and isinstance(fill_value, float):
        pytest.skip("JAX rejects a float fill value for an integer dtype.")
    assert_matches_jax(f, _values(dtype, (3, 4)), indices, exact=True)


@pytest.mark.parametrize(
    "index_dtype",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
def test_gather_index_dtypes(index_dtype, assert_matches_jax):
    """The index array can have any integer dtype."""

    def f(a, i):
        return a[i]

    assert_matches_jax(
        f,
        _values(np.float32, (5, 2)),
        np.array([4, 0, 2], dtype=index_dtype),
        exact=True,
        enable_x64=True,
    )


def test_gather_window_shapes(assert_matches_jax):
    """A gather with a window of several axes, offset axes in the middle and empty indices
    matches JAX."""
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(0, 2), collapsed_slice_dims=(1,), start_index_map=(1, 2)
    )

    def f(a, i):
        return lax.gather(a, i, dimension_numbers, (2, 1, 3), mode="clip")

    operand = _values(np.float32, (3, 4, 5))
    for indices in (
        np.array([[0, 1], [3, 2], [9, 9]], dtype=np.int32),
        np.zeros((0, 2), dtype=np.int32),
        np.array([[1, 4]], dtype=np.int32),
    ):
        assert_matches_jax(f, operand, indices, exact=True)


def test_gather_empty_operand(assert_matches_jax):
    """A gather from an operand with a zero-size axis matches JAX."""
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
    )

    def f(a, i):
        return lax.gather(a, i, dimension_numbers, (1, 0), mode="clip")

    assert_matches_jax(
        f, np.zeros((3, 0), np.float32), np.array([[0], [2]], dtype=np.int32), exact=True
    )


@pytest.mark.parametrize("mode", ["clip", "drop"])
@pytest.mark.parametrize(
    "operation", ["scatter", "scatter_add", "scatter_mul", "scatter_min", "scatter_max"]
)
def test_scatter_modes(mode, operation, assert_matches_jax):
    """The modes of `scatter` match JAX for windows inside and outside the operand."""
    dimension_numbers = lax.ScatterDimensionNumbers(
        update_window_dims=(1,), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,)
    )
    function = getattr(lax, operation)

    def f(a, i, u):
        return function(a, i, u, dimension_numbers, mode=mode)

    indices = np.array([[0], [-1], [2], [9], [2]], dtype=np.int32)
    assert_matches_jax(
        f,
        _values(np.float32, (3, 4)),
        indices,
        _values(np.float32, (5, 4)) % 4 + 1,
        exact=True,
    )


def test_scatter_window_not_inside_operand(assert_matches_jax):
    """A window that is partly outside the operand is clipped or skipped as a whole."""
    dimension_numbers = lax.ScatterDimensionNumbers(
        update_window_dims=(1,), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(1,)
    )
    for mode in ("clip", "drop"):

        def f(a, i, u, mode=mode):
            return lax.scatter(a, i, u, dimension_numbers, mode=mode)

        assert_matches_jax(
            f,
            _values(np.float32, (2, 5)),
            np.array([[3], [1], [4]], dtype=np.int32),
            _values(np.float32, (3, 2)) + 100,
            exact=True,
        )


def test_scatter_empty_updates(assert_matches_jax):
    """A scatter without index vectors returns the operand."""

    def f(a, u):
        return a.at[np.zeros((0,), dtype=np.int32)].set(u)

    assert_matches_jax(f, _values(np.float32, (3, 4)), np.zeros((0, 4), np.float32), exact=True)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_take_along_axis(axis, assert_matches_jax):
    """`jnp.take_along_axis` matches JAX. It uses batching axes in the dimension numbers."""

    def f(a, i):
        return jnp.take_along_axis(a, i, axis=axis)

    indices = np.array([[0, 1, 2], [2, 0, 1], [1, 1, 0]], dtype=np.int32)
    assert_matches_jax(f, _values(np.float32, (3, 3)), indices, exact=True)


def test_vmap_of_indexing(assert_matches_jax):
    """A `vmap` of an indexing function creates batching axes in `gather` and `scatter`."""

    def f(a, i, u):
        gathered = jax.vmap(lambda row, k: row[k])(a, i)
        scattered = jax.vmap(lambda row, k, v: row.at[k].add(v))(a, i, u)
        return gathered, scattered

    assert_matches_jax(
        f,
        _values(np.float32, (4, 5)),
        np.array([0, 4, 2, 9], dtype=np.int32),
        np.array([1, 2, 3, 4], dtype=np.float32),
        exact=True,
    )


def test_gradient_of_indexing(assert_matches_jax):
    """The gradient of an indexing function contains `scatter-add` and matches JAX."""

    def f(a):
        return jax.grad(lambda x: jnp.sum(x[np.array([0, 2, 2])] ** 2))(a)

    assert_matches_jax(f, _values(np.float32, (3, 4)), exact=True)


def _random_index(random_state, size, array_size):
    """Return a random index expression for an axis of the given size. Index arrays have
    `array_size` elements, so that several of them broadcast together."""
    kind = random_state.integers(0, 5)
    if kind == 0:
        return int(random_state.integers(-size, size))
    if kind == 1:
        start, stop = sorted(random_state.integers(-size, size + 1, size=2))
        return slice(int(start), int(stop), int(random_state.integers(1, 3)))
    if kind == 2:
        return random_state.integers(-size, size, size=array_size)
    if kind == 3:
        return None
    return slice(None)


@pytest.mark.parametrize("seed", range(40))
def test_random_indexing_expressions(seed, assert_matches_jax):
    """Random expressions with integers, slices, index arrays and `None` match JAX for
    reading and for the four forms of writing."""
    random_state = np.random.default_rng(seed)
    shape = tuple(int(size) for size in random_state.integers(1, 5, size=3))
    array_size = int(random_state.integers(0, 4))
    expression = []
    axis = 0
    while axis < 3 and random_state.random() < 0.85:
        index = _random_index(random_state, shape[axis], array_size)
        expression.append(index)
        axis += 0 if index is None else 1
    key = tuple(expression)
    operand = _values(np.float32, shape)

    assert_matches_jax(lambda a: a[key], operand, exact=True)
    result_shape = np.asarray(jnp.zeros(shape)[key]).shape
    updates = np.full(result_shape, 3.0, dtype=np.float32)
    assert_matches_jax(lambda a: a.at[key].set(updates), operand, exact=True)
    assert_matches_jax(lambda a: a.at[key].add(updates), operand, exact=True)
    assert_matches_jax(lambda a: a.at[key].max(updates), operand, exact=True)
    assert_matches_jax(lambda a: a.at[key].multiply(updates), operand, exact=True)


@pytest.mark.parametrize("combination", itertools.product([0, 1], [0, 1]))
def test_dynamic_index_under_jit(combination):
    """A selection with traced indices inside `ojx.jit` matches `jax.jit`."""

    @ojx.jit
    def f(a, i, j):
        return a[i, j], a.at[i].add(a[j])

    @jax.jit
    def reference(a, i, j):
        return a[i, j], a.at[i].add(a[j])

    operand = _values(np.float32, (3, 4))
    for actual, expected in zip(
        f(operand, *combination), reference(operand, *combination), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_unsupported_mode():
    """The mode `ONE_HOT` raises `NotImplementedError`."""
    dimension_numbers = lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
    )

    def f(a, i):
        return lax.gather(a, i, dimension_numbers, (1, 2), mode=lax.GatherScatterMode.ONE_HOT)

    closed_jaxpr = jax.make_jaxpr(f)(np.zeros((3, 4), np.float32), np.zeros((2, 1), np.int32))
    with pytest.raises(NotImplementedError, match="ONE_HOT"):
        ojx.eval_jaxpr(
            closed_jaxpr.jaxpr,
            closed_jaxpr.consts,
            np.zeros((3, 4), np.float32),
            np.zeros((2, 1), np.int32),
        )
