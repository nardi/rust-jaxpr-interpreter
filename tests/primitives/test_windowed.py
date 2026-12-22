"""Tests for the windowed primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

PADDINGS = [
    "VALID",
    "SAME",
    [(1, 2), (0, 0), (2, 1), (-1, 1)],
]
"""The `padding` arguments that the tests use."""

REDUCTIONS = [
    pytest.param(lax.add, 0.0, id="sum"),
    pytest.param(lax.max, -jnp.inf, id="max"),
    pytest.param(lax.min, jnp.inf, id="min"),
]
"""The computation and the initial value of each reduction."""


def _array(shape, dtype=np.float32, seed=0):
    """Return a random array of `dtype`."""
    values = np.random.default_rng(seed).normal(size=shape) * 10
    return values.astype(dtype)


@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize(("operation", "init_value"), REDUCTIONS)
def test_reduce_window(operation, init_value, padding, assert_matches_jax):
    """The `reduce_window_*` primitives match JAX with strides and every kind of padding."""
    assert_matches_jax(
        lambda x: lax.reduce_window(x, init_value, operation, (1, 1, 3, 2), (1, 1, 2, 1), padding),
        _array((2, 3, 9, 8)),
        absolute_tolerance=1e-4,
        relative_tolerance=1e-4,
    )


@pytest.mark.parametrize(("operation", "init_value"), REDUCTIONS)
def test_reduce_window_dilations(operation, init_value, assert_matches_jax):
    """The `reduce_window_*` primitives match JAX with a base dilation and a window dilation."""
    assert_matches_jax(
        lambda x: lax.reduce_window(
            x,
            init_value,
            operation,
            (1, 2, 3, 2),
            (1, 1, 2, 1),
            [(0, 0), (0, 0), (1, 1), (0, 0)],
            base_dilation=(1, 1, 2, 1),
            window_dilation=(1, 1, 1, 2),
        ),
        _array((2, 3, 9, 8)),
        absolute_tolerance=1e-4,
        relative_tolerance=1e-4,
    )


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
)
@pytest.mark.parametrize("operation", [lax.add, lax.max, lax.min])
def test_reduce_window_integers(operation, dtype, assert_matches_jax):
    """The `reduce_window_*` primitives match JAX for integers, with wrap-around sums."""
    # JAX uses the primitives `reduce_window_max` and `reduce_window_min` only for the
    # identity element of the operation.
    init_values = {
        lax.add: 0,
        lax.max: np.iinfo(dtype).min,
        lax.min: np.iinfo(dtype).max,
    }
    assert_matches_jax(
        lambda x: lax.reduce_window(
            x, np.array(init_values[operation], dtype), operation, (3, 2), (1, 1), "SAME"
        ),
        np.abs(_array((6, 7))).astype(dtype) + 100,
        enable_x64=True,
    )


@pytest.mark.parametrize("dtype", [np.float16, jnp.bfloat16, np.float64, np.complex64])
def test_reduce_window_dtypes(dtype, assert_matches_jax):
    """The windowed sum matches JAX for half-precision, double-precision and complex values."""
    assert_matches_jax(
        lambda x: lax.reduce_window(x, np.array(0, dtype), lax.add, (2, 2), (1, 1), "SAME"),
        _array((5, 6), dtype),
        enable_x64=True,
        absolute_tolerance=1e-2,
        relative_tolerance=1e-2,
    )


@pytest.mark.parametrize("dtype", [np.float16, jnp.bfloat16])
def test_reduce_window_max_half(dtype, assert_matches_jax):
    """The windowed maximum matches JAX for half-precision values."""
    assert_matches_jax(
        lambda x: lax.reduce_window(x, np.array(-np.inf, dtype), lax.max, (2, 2), (2, 2), "VALID"),
        _array((6, 6), dtype),
        exact=False,
    )


def test_reduce_window_nan(assert_matches_jax):
    """A window that contains `nan` has the result `nan` for a maximum and a minimum."""
    x = _array((6, 6))
    x[1, 1] = np.nan
    assert_matches_jax(lambda v: lax.reduce_window(v, -jnp.inf, lax.max, (3, 3), (1, 1), "SAME"), x)
    assert_matches_jax(lambda v: lax.reduce_window(v, jnp.inf, lax.min, (3, 3), (1, 1), "SAME"), x)


def test_reduce_window_empty_output(assert_matches_jax):
    """A window that is larger than the padded operand has an empty result."""
    assert_matches_jax(
        lambda x: lax.reduce_window(x, 0.0, lax.add, (5, 2), (1, 1), "VALID"), _array((4, 3))
    )


def test_reduce_window_scalar(assert_matches_jax):
    """A window over an operand without axes returns the operand."""
    assert_matches_jax(lambda x: lax.reduce_window(x, 0.0, lax.add, (), (), ()), np.float32(3.0))


@pytest.mark.parametrize("padding", ["VALID", "SAME"])
def test_max_pool_gradient(padding, assert_matches_jax):
    """The gradient of a maximum pooling uses `select_and_scatter_add` and matches JAX."""

    def loss(x):
        pooled = lax.reduce_window(x, -jnp.inf, lax.max, (1, 1, 3, 3), (1, 1, 2, 2), padding)
        return (pooled**2).sum()

    assert_matches_jax(jax.grad(loss), _array((2, 3, 9, 9)))


def test_min_pool_gradient(assert_matches_jax):
    """The gradient of a minimum pooling uses the comparison `le` and matches JAX."""

    def loss(x):
        pooled = lax.reduce_window(x, jnp.inf, lax.min, (1, 1, 2, 2), (1, 1, 1, 1), "SAME")
        return (pooled**2).sum()

    assert_matches_jax(jax.grad(loss), _array((2, 3, 6, 6)))


def test_max_pool_gradient_with_ties(assert_matches_jax):
    """The window of a maximum pooling selects the first of several equal elements."""

    def loss(x):
        pooled = lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 2), (1, 1, 1), "VALID")
        return (pooled * jnp.arange(pooled.size).reshape(pooled.shape)).sum()

    assert_matches_jax(jax.grad(loss), np.ones((2, 4, 4), np.float32))


def test_average_pool_gradient(assert_matches_jax):
    """The gradient of a windowed sum is a windowed sum over the padded cotangent."""

    def loss(x):
        pooled = lax.reduce_window(x, 0.0, lax.add, (1, 1, 2, 2), (1, 1, 2, 2), "SAME")
        return (pooled**2).sum()

    assert_matches_jax(jax.grad(loss), _array((2, 3, 7, 7)))


def test_max_pool_tangent(assert_matches_jax):
    """The tangent of a maximum pooling uses `select_and_gather_add` and matches JAX."""

    def pool(x):
        return lax.reduce_window(x, -jnp.inf, lax.max, (1, 1, 3, 2), (1, 1, 2, 1), "SAME")

    assert_matches_jax(
        lambda x, t: jax.jvp(pool, (x,), (t,)), _array((2, 3, 7, 6)), _array((2, 3, 7, 6), seed=1)
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float16])
def test_pool_derivative_dtypes(dtype, assert_matches_jax):
    """The derivatives of a pooling match JAX for double and half precision."""

    def pool(x):
        return lax.reduce_window(x, -jnp.inf, lax.max, (2, 2), (2, 2), "SAME")

    x = _array((5, 5), dtype)
    assert_matches_jax(jax.grad(lambda v: pool(v).astype(np.float32).sum()), x, enable_x64=True)
    assert_matches_jax(lambda v, t: jax.jvp(pool, (v,), (t,)), x, x, enable_x64=True)


def test_custom_window_reduction(assert_matches_jax):
    """A `reduce_window` with a custom combination matches JAX."""
    assert_matches_jax(
        lambda x: lax.reduce_window(
            x, 1.0, lambda a, b: a * b + 0.5 * a, (1, 2, 2), (1, 1, 2), "VALID"
        ),
        _array((2, 3, 4)) / 10,
        absolute_tolerance=1e-4,
        relative_tolerance=1e-4,
    )


def test_custom_window_reduction_padding(assert_matches_jax):
    """A `reduce_window` with a custom combination and padding matches JAX."""
    assert_matches_jax(
        lambda x: lax.reduce_window(x, 0.0, lambda a, b: a + b * b, (2, 2), (1, 1), "SAME"),
        _array((4, 5)),
        absolute_tolerance=1e-3,
        relative_tolerance=1e-4,
    )


def test_custom_reduction(assert_matches_jax):
    """A `reduce` with a custom combination matches JAX over one axis and over several axes."""
    x = _array((2, 3, 4)) / 10
    for dimensions in [(1,), (0, 2), (0, 1, 2)]:
        assert_matches_jax(
            lambda v, dimensions=dimensions: lax.reduce(
                v, 0.0, lambda a, b: a * 2 + b * b, dimensions
            ),
            x,
            absolute_tolerance=1e-4,
            relative_tolerance=1e-4,
        )


def test_custom_reduction_without_axes(assert_matches_jax):
    """A `reduce` over no axes returns the operand without applying the combination."""
    assert_matches_jax(lambda v: lax.reduce(v, 0.0, lambda a, b: a + b * b, ()), _array((2, 3)))


def test_custom_reduction_empty_axis(assert_matches_jax):
    """A `reduce` over an empty axis returns the initial value."""
    assert_matches_jax(
        lambda v: lax.reduce(v, 7.0, lambda a, b: a + b * b, (1,)), np.zeros((3, 0), np.float32)
    )


def test_custom_reduction_integers(assert_matches_jax):
    """A `reduce` with a custom combination matches JAX for integers."""
    assert_matches_jax(
        lambda v: lax.reduce(v, np.int32(0), lambda a, b: a * 3 + b, (1,)),
        _array((3, 4)).astype(np.int32),
    )


def test_custom_reduction_several_operands(assert_matches_jax):
    """A `reduce` over several operands returns one result for each operand."""

    def argmax_pair(x):
        positions = jnp.broadcast_to(jnp.arange(x.shape[1], dtype=jnp.int32), x.shape)
        return lax.reduce(
            (x, positions),
            (-jnp.inf, np.int32(0)),
            lambda a, b: (jnp.maximum(a[0], b[0]), jnp.where(a[0] >= b[0], a[1], b[1])),
            (1,),
        )

    assert_matches_jax(argmax_pair, _array((3, 5)))


def test_custom_window_reduction_several_operands(assert_matches_jax):
    """A `reduce_window` over several operands returns one result for each operand."""

    def window_argmax(x):
        positions = jnp.broadcast_to(jnp.arange(x.shape[0], dtype=jnp.int32)[:, None], x.shape)
        return lax.reduce_window(
            (x, positions),
            (-jnp.inf, np.int32(0)),
            lambda a, b: (jnp.maximum(a[0], b[0]), jnp.where(a[0] >= b[0], a[1], b[1])),
            (2, 2),
            (1, 1),
            "VALID",
        )

    assert_matches_jax(window_argmax, _array((4, 5)))
