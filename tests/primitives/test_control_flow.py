"""Tests for the control flow primitives, compared against `jax.core.eval_jaxpr`."""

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


def test_scan(assert_matches_jax):
    """The `scan` primitive matches JAX for a carry and a stacked output."""

    def f(values):
        return jax.lax.scan(lambda carry, value: (carry + value, carry * value), 0.0, values)

    assert_matches_jax(f, np.arange(5.0, dtype=np.float32))


def test_scan_reverse(assert_matches_jax):
    """The `scan` primitive stacks the outputs by position when it runs in reverse."""

    def f(values):
        step = lambda carry, value: (carry + value, carry * value)  # noqa: E731
        return jax.lax.scan(step, 0.0, values, reverse=True)

    assert_matches_jax(f, np.arange(5.0, dtype=np.float32))


def test_scan_without_steps(assert_matches_jax):
    """The `scan` primitive returns empty stacked outputs for a length of zero."""

    def f(values):
        return jax.lax.scan(lambda carry, value: (carry + value, value * 2), 1.0, values[:0])

    assert_matches_jax(f, np.arange(5.0, dtype=np.float32))


def test_scan_constants_and_several_outputs(assert_matches_jax):
    """The `scan` primitive passes closed-over constants and stacks several outputs."""

    def f(scale, matrix):
        def step(carry, row):
            return carry + row * scale, (row.sum(), carry)

        return jax.lax.scan(step, jnp.zeros(3, jnp.float32), matrix)

    assert_matches_jax(f, np.float32(2.0), np.ones((4, 3), np.float32))


def test_fori_loop(assert_matches_jax):
    """The `fori_loop` function with static bounds matches JAX."""

    def f(x):
        return jax.lax.fori_loop(0, 4, lambda index, carry: carry * 2 + x, x)

    assert_matches_jax(f, np.arange(3.0, dtype=np.float32))


def test_switch(assert_matches_jax):
    """The `cond` primitive selects among more than two branches."""

    def f(index, x):
        return jax.lax.switch(index, [jnp.sin, jnp.cos, jnp.exp], x)

    for index in range(3):
        assert_matches_jax(f, np.int32(index), np.arange(3.0, dtype=np.float32))


def test_checkpoint(assert_matches_jax):
    """The `remat2` primitive evaluates its open Jaxpr."""
    assert_matches_jax(jax.checkpoint(lambda x: jnp.sin(x) * 2), np.arange(3.0, dtype=np.float32))


def test_custom_vjp(assert_matches_jax):
    """The `custom_vjp_call` primitive evaluates its primal function."""

    @jax.custom_vjp
    def f(x):
        return jnp.sin(x)

    f.defvjp(lambda x: (jnp.sin(x), x), lambda residual, tangent: (tangent * jnp.cos(residual),))
    assert_matches_jax(f, np.arange(3.0, dtype=np.float32))


def test_composite(assert_matches_jax):
    """The `composite` primitive evaluates its Jaxpr."""
    composite = jax.lax.composite(lambda x: x * 2 + 1, "test.double_plus_one")
    assert_matches_jax(composite, np.arange(3.0, dtype=np.float32))


def test_copy(assert_matches_jax):
    """The `copy` primitive returns its input."""
    assert_matches_jax(lambda x: jnp.array(x, copy=True), np.arange(3.0, dtype=np.float32))
