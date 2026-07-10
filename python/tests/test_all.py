import numpy as np
import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import pytest

import rust_jaxpr_interpreter

JaxprAndArgs = tuple[jax.extend.core.ClosedJaxpr, tuple[np.ndarray, ...]]


@pytest.fixture
def closed_jaxpr_and_args() -> JaxprAndArgs:
    def f(x):
        return (np.array([2.0, 4, 6]) * jnp.sin(x)) ** 2 + 5

    x = np.array([1.0, 2, 3])

    # Trace with 64 bit mode enabled, so that the Jaxpr expects the float64 arrays we pass in.
    # The interpreter checks dtypes strictly and does not cast inputs.
    with jax.enable_x64():
        f_closed_jaxpr = jax.make_jaxpr(f)(x)

    return f_closed_jaxpr, (x,)


def test_eval_jaxpr(closed_jaxpr_and_args: JaxprAndArgs):
    closed_jaxpr, args = closed_jaxpr_and_args

    with jax.enable_x64():
        y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
    y = rust_jaxpr_interpreter.eval_jaxpr(
        closed_jaxpr.jaxpr, closed_jaxpr.consts, *args
    )

    assert all(np.allclose(a, b) for a, b in zip(y_ref, y, strict=True))


def test_execute():
    def f(d):
        return {"y": d["x"] ** 2}

    x = np.array([1.0, 2, 3])

    with jax.enable_x64():
        y = rust_jaxpr_interpreter.execute(f, {"x": x})["y"]

    assert np.allclose(y, x**2)


def test_eval_jaxpr_float32():
    def f(x):
        return (jnp.sin(x) * 2.0) ** 2 + 5.0

    x = np.array([1.0, 2, 3], dtype=np.float32)

    # Without 64 bit mode enabled, JAX traces float32 inputs to float32 avals.
    closed_jaxpr = jax.make_jaxpr(f)(x)

    y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
    y = rust_jaxpr_interpreter.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)

    assert y[0].dtype == np.float32
    assert all(np.allclose(a, b) for a, b in zip(y_ref, y, strict=True))


def test_eval_jaxpr_int64():
    def f(x):
        return x**2 * x + 2

    x = np.array([1, 2, 3], dtype=np.int64)

    with jax.enable_x64():
        closed_jaxpr = jax.make_jaxpr(f)(x)
        y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
    y = rust_jaxpr_interpreter.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)

    assert y[0].dtype == np.int64
    assert all(np.array_equal(a, b) for a, b in zip(y_ref, y, strict=True))


def test_eval_jaxpr_bool_passthrough():
    # No boolean primitives are implemented yet, so this only tests that boolean arrays pass
    # through the interpreter unchanged.
    def f(mask):
        return mask

    mask = np.array([True, False, True])

    closed_jaxpr = jax.make_jaxpr(f)(mask)

    y = rust_jaxpr_interpreter.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, mask)

    assert y[0].dtype == np.bool_
    assert np.array_equal(y[0], mask)


def test_eval_jaxpr_dtype_mismatch():
    def f(x):
        return x + 1.0

    x_float32 = np.array([1.0, 2, 3], dtype=np.float32)
    closed_jaxpr = jax.make_jaxpr(f)(x_float32)

    # Passing a float64 array into a Jaxpr traced for float32 must raise instead of casting.
    x_float64 = np.array([1.0, 2, 3], dtype=np.float64)
    with pytest.raises(TypeError, match="dtype"):
        rust_jaxpr_interpreter.eval_jaxpr(
            closed_jaxpr.jaxpr, closed_jaxpr.consts, x_float64
        )
