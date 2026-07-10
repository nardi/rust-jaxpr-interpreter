"""Tests for individual primitives, comparing the Rust interpreter against `jax.core.eval_jaxpr`."""

import contextlib

import numpy as np
import jax
import jax.core
import jax.numpy as jnp
import pytest

import rust_jaxpr_interpreter


def assert_matches_jax(f, *args, enable_x64: bool = False):
    """Trace `f` on `args`, evaluate the resulting Jaxpr with both JAX and the Rust interpreter,
    and assert that the outputs are equal. When `enable_x64` is set, tracing and the reference
    evaluation run in 64 bit mode so that 64 bit inputs match the Jaxpr type annotations."""
    context = jax.enable_x64() if enable_x64 else contextlib.nullcontext()
    with context:
        closed_jaxpr = jax.make_jaxpr(f)(*args)
        y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
    y = rust_jaxpr_interpreter.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)

    assert len(y) == len(y_ref)
    for actual, reference in zip(y, y_ref, strict=True):
        reference = np.asarray(reference)
        assert actual.dtype == reference.dtype
        if np.issubdtype(actual.dtype, np.floating):
            # Transcendental functions may differ by a few ULP between Rust's standard library
            # and the implementation JAX uses, so we compare floating point outputs up to a
            # small tolerance rather than exactly.
            assert np.allclose(actual, reference, equal_nan=True)
        else:
            assert np.array_equal(actual, reference)


FLOAT_INPUT = np.array([0.5, -1.5, 2.0, 3.0], dtype=np.float32)
INT_INPUT = np.array([1, -2, 3, -4], dtype=np.int32)
BOOL_INPUT = np.array([True, False, True, False])


@pytest.mark.parametrize(
    "f",
    [jnp.sin, jnp.tanh, jnp.sinh, jnp.exp, jnp.log, jnp.sqrt, jnp.abs, jnp.negative],
)
def test_unary_float(f):
    assert_matches_jax(f, np.abs(FLOAT_INPUT) + 0.1)


@pytest.mark.parametrize("f", [jnp.abs, jnp.negative])
def test_unary_int(f):
    assert_matches_jax(f, INT_INPUT)


def test_copy():
    assert_matches_jax(lambda x: jnp.copy(x), INT_INPUT)


def test_not_bool():
    assert_matches_jax(jnp.logical_not, BOOL_INPUT)


def test_not_int():
    assert_matches_jax(jnp.bitwise_not, INT_INPUT)


def test_is_finite():
    x = np.array([1.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.isfinite, x)


FLOAT_LHS = np.array([1.0, -2.0, 3.5, 0.0], dtype=np.float32)
FLOAT_RHS = np.array([2.0, -2.0, 1.5, 4.0], dtype=np.float32)
INT_LHS = np.array([7, -3, 4, 10], dtype=np.int32)
INT_RHS = np.array([2, -3, 5, 3], dtype=np.int32)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a - b,
        lambda a, b: a / b,
        jnp.maximum,
        jnp.less,
        jnp.equal,
    ],
)
def test_binary_float(f):
    assert_matches_jax(f, FLOAT_LHS, FLOAT_RHS)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a - b,
        # `jax.lax.div` truncates toward zero for integers, matching Rust's `/`. Python's `//`
        # would instead lower to floor division, which is a different primitive.
        jax.lax.div,
        jnp.maximum,
        jnp.less,
        jnp.equal,
    ],
)
def test_binary_int(f):
    assert_matches_jax(f, INT_LHS, INT_RHS)


def test_max_propagates_nan():
    lhs = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    rhs = np.array([2.0, 2.0, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.maximum, lhs, rhs)


def test_scalar_broadcast_in_comparison():
    # Comparisons against a scalar literal exercise the broadcasting path.
    assert_matches_jax(lambda x: x < 0.0, FLOAT_LHS)


@pytest.mark.parametrize("f", [jnp.logical_and, jnp.logical_or])
def test_binary_bool(f):
    lhs = np.array([True, True, False, False])
    rhs = np.array([True, False, True, False])
    assert_matches_jax(f, lhs, rhs)


@pytest.mark.parametrize("f", [jnp.bitwise_and, jnp.bitwise_or])
def test_binary_int_bitwise(f):
    assert_matches_jax(f, INT_LHS, INT_RHS)


@pytest.mark.parametrize(
    "source, target",
    [
        (np.array([0, 1, -3, 5], dtype=np.int32), np.float32),
        (np.array([0, 1, -3, 5], dtype=np.int32), np.int64),
        (np.array([0, 1, -3, 5], dtype=np.int32), np.bool_),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.int32),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.float64),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.bool_),
        (np.array([True, False, True], dtype=np.bool_), np.int32),
        (np.array([True, False, True], dtype=np.bool_), np.float32),
    ],
)
def test_convert_element_type(source, target):
    enable_x64 = target in (np.int64, np.float64) or source.dtype in (
        np.int64,
        np.float64,
    )
    assert_matches_jax(lambda x: x.astype(target), source, enable_x64=enable_x64)


REDUCE_MATRIX = np.array([[1.0, 5.0, -2.0], [3.0, 0.0, 4.0]], dtype=np.float32)
REDUCE_INT_MATRIX = np.array([[1, 5, -2], [3, 0, 4]], dtype=np.int32)


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
def test_reduce_sum(axis):
    assert_matches_jax(lambda x: jnp.sum(x, axis=axis), REDUCE_MATRIX)
    assert_matches_jax(lambda x: jnp.sum(x, axis=axis), REDUCE_INT_MATRIX)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_reduce_max(axis):
    assert_matches_jax(lambda x: jnp.max(x, axis=axis), REDUCE_MATRIX)
    assert_matches_jax(lambda x: jnp.max(x, axis=axis), REDUCE_INT_MATRIX)


def test_reduce_max_propagates_nan():
    x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    assert_matches_jax(lambda a: jnp.max(a), x)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_reduce_and(axis):
    mask = np.array([[True, True, False], [True, True, True]])
    assert_matches_jax(lambda x: jnp.all(x, axis=axis), mask)


@pytest.mark.parametrize(
    "f, x",
    [
        # Broadcasting a row vector against a column vector forces broadcast_in_dim on both.
        (lambda a: jnp.broadcast_to(a, (3, 4)), np.arange(4, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([5.0], dtype=np.float32)),
        (lambda a: a[:, None] + a[None, :], np.arange(3, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([True, False, True])),
    ],
)
def test_broadcast_in_dim(f, x):
    assert_matches_jax(f, x)


def test_select_n_float():
    cond = np.array([True, False, True, False])
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_int():
    cond = np.array([True, False, True])
    a = np.array([10, 20, 30], dtype=np.int32)
    b = np.array([-1, -2, -3], dtype=np.int32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_scalar_condition_broadcasts():
    # A scalar condition is broadcast by JAX to the operand shape before select_n runs.
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    assert_matches_jax(lambda x, y: jnp.where(x < 2.0, x, y), a, b)


def test_while_loop():
    # Count up from the initial value until reaching ten.
    def f(start):
        return jax.lax.while_loop(
            lambda value: value < 10, lambda value: value + 1, start
        )

    assert_matches_jax(f, np.array(3, dtype=np.int32))


def test_while_loop_accumulate():
    # Sum the integers from the initial index down to zero, using a two-element carry.
    def f(n):
        def cond(carry):
            index, _total = carry
            # Use jnp.less so that this lowers to the `lt` primitive rather than `gt`.
            return jnp.less(0, index)

        def body(carry):
            index, total = carry
            return index - 1, total + index

        _index, total = jax.lax.while_loop(cond, body, (n, 0))
        return total

    assert_matches_jax(f, np.array(5, dtype=np.int32))


def test_cond():
    def f(index, x):
        return jax.lax.cond(index, lambda a: a * 2, lambda a: a + 100, x)

    x = np.array([1, 2, 3], dtype=np.int32)
    assert_matches_jax(lambda x: f(np.int32(0), x), x)
    assert_matches_jax(lambda x: f(np.int32(1), x), x)
