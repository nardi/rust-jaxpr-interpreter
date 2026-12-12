"""Tests for the `while` and `cond` primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np


def test_while_loop(assert_matches_jax):
    """The `while` primitive matches JAX for a counting loop."""

    # Count up from the initial value until reaching ten.
    def f(start):
        return jax.lax.while_loop(lambda value: value < 10, lambda value: value + 1, start)

    assert_matches_jax(f, np.array(3, dtype=np.int32))


def test_while_loop_accumulate(assert_matches_jax):
    """The `while` primitive matches JAX for a loop with a two-element carry."""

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


def test_cond(assert_matches_jax):
    """The `cond` primitive matches JAX for both branches."""

    def f(index, x):
        return jax.lax.cond(index, lambda a: a * 2, lambda a: a + 100, x)

    x = np.array([1, 2, 3], dtype=np.int32)
    assert_matches_jax(lambda x: f(np.int32(0), x), x)
    assert_matches_jax(lambda x: f(np.int32(1), x), x)
