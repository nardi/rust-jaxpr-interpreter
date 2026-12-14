"""Tests for the `select_n` primitive, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_select_n_float(assert_matches_jax):
    """The `select_n` primitive matches JAX for float cases."""
    cond = np.array([True, False, True, False])
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_int(assert_matches_jax):
    """The `select_n` primitive matches JAX for integer cases."""
    cond = np.array([True, False, True])
    a = np.array([10, 20, 30], dtype=np.int32)
    b = np.array([-1, -2, -3], dtype=np.int32)
    assert_matches_jax(lambda c, x, y: jnp.where(c, x, y), cond, a, b)


def test_select_n_scalar_condition_broadcasts(assert_matches_jax):
    """The `select_n` primitive matches JAX when the predicate is broadcast from a scalar."""
    # A scalar condition is broadcast by JAX to the operand shape before select_n runs.
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    assert_matches_jax(lambda x, y: jnp.where(x < 2.0, x, y), a, b)


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.int32, np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("predicate_dtype", [np.int8, np.int32, np.int64, np.uint8, np.uint32])
def test_select_n_with_integer_predicate(predicate_dtype, dtype, assert_matches_jax):
    """The `select_n` primitive matches JAX for an integer predicate and three cases."""
    predicate = np.array([[0, 1, 2], [2, 1, 0]], dtype=predicate_dtype)
    cases = [np.full((2, 3), value).astype(dtype) for value in (1, 0, 1)]
    cases[1][0, 1] = 1
    cases[2][1, 0] = 0

    def f(p, a, b, c):
        return jax.lax.select_n(p, a, b, c)

    assert_matches_jax(f, predicate, *cases, enable_x64=True)


def test_select_n_with_many_cases_and_scalar_predicate(assert_matches_jax):
    """The `select_n` primitive matches JAX for five cases, and for a scalar predicate."""
    cases = [np.full(4, value, np.float32) for value in range(5)]

    def f(p, *arrays):
        return jax.lax.select_n(p, *arrays)

    assert_matches_jax(f, np.array([4, 0, 3, 2], np.int32), *cases)
    assert_matches_jax(f, np.int32(3), *cases)
    assert_matches_jax(
        lambda p, a, b: jax.lax.select_n(p, a, b), np.bool_(True), cases[0], cases[1]
    )


def test_select_n_with_nan_and_negative_zero(assert_matches_jax):
    """The `select_n` primitive copies NaN and -0.0 without change."""
    first = np.array([np.nan, -0.0, 1.0], np.float32)
    second = np.array([0.0, np.nan, -0.0], np.float32)
    predicate = np.array([1, 0, 1], np.int32)
    assert_matches_jax(
        lambda p, a, b, c: jax.lax.select_n(p, a, b, c),
        predicate,
        first,
        second,
        first,
        exact=True,
    )
