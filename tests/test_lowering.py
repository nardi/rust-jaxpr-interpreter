"""Tests for the Equinox and Lineax primitives, which the parser lowers to JAX operations.

Each function runs plainly, with a transformation inside `ojx.jit`, and with a transformation
outside `ojx.jit`. The transformation outside receives tracers, so `ojx.jit` delegates to
`jax.jit` there.
"""

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

import oxijax as ojx
from oxijax._lowering import lower_equation


def _unvmap_any(x):
    return jnp.where(eqxi.unvmap_any(x > 0), x, -x)


def _unvmap_all(x):
    return jnp.where(eqxi.unvmap_all(x > 0), x, -x)


def _unvmap_max(x):
    return x * eqxi.unvmap_max(x)


def _select_if_vmap(x):
    return eqxi.select_if_vmap_p.bind(jnp.sum(x) > 1.0, x, -x)


def _noinline(x):
    return eqxi.noinline(lambda y: y * 2)(x)


def _linear_solve(x):
    matrix = jnp.eye(3) * 2 + 0.1 * jnp.outer(x, x)
    return lx.linear_solve(lx.MatrixLinearOperator(matrix), x + 1).value


def _filter_jit_inner(x):
    return eqx.filter_jit(lambda y: jnp.sin(y))(x)


FUNCTIONS = [
    _unvmap_any,
    _unvmap_all,
    _unvmap_max,
    _select_if_vmap,
    _noinline,
    _linear_solve,
    _filter_jit_inner,
]
"""The functions that bind the primitives of other libraries."""
FUNCTION_IDS = [function.__name__.lstrip("_") for function in FUNCTIONS]
"""The test identifier for each value in `FUNCTIONS`."""
DIFFERENTIABLE = [_select_if_vmap, _linear_solve, _filter_jit_inner]
"""The functions that `jax.grad` can differentiate."""


def _assert_close(actual, expected):
    for leaf, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(leaf, reference, rtol=1e-5, atol=1e-6)


@pytest.fixture
def point():
    return jnp.array([0.3, 0.8, 1.4], dtype=jnp.float32)


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_plain(function, point):
    """The lowered primitive matches `jax.jit` without a transformation."""
    _assert_close(ojx.jit(function)(point), jax.jit(function)(point))


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_vmap_inside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.vmap` is applied inside."""
    batch = jnp.stack([point, point - 0.5])
    _assert_close(
        ojx.jit(jax.vmap(function))(batch),
        jax.jit(jax.vmap(function))(batch),
    )


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_vmap_outside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.vmap` is applied outside."""
    batch = jnp.stack([point, point - 0.5])
    _assert_close(
        jax.vmap(ojx.jit(function))(batch),
        jax.jit(jax.vmap(function))(batch),
    )


@pytest.mark.parametrize("function", DIFFERENTIABLE, ids=lambda function: function.__name__)
def test_grad_inside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.grad` is applied inside."""

    def loss(x):
        return jnp.sum(function(x) ** 2)

    _assert_close(ojx.jit(jax.grad(loss))(point), jax.jit(jax.grad(loss))(point))


@pytest.mark.parametrize("function", DIFFERENTIABLE, ids=lambda function: function.__name__)
def test_grad_outside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.grad` is applied outside."""

    def loss(x):
        return jnp.sum(function(x) ** 2)

    _assert_close(jax.grad(ojx.jit(loss))(point), jax.jit(jax.grad(loss))(point))


@pytest.mark.parametrize("function", DIFFERENTIABLE, ids=lambda function: function.__name__)
def test_jvp_inside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.jvp` is applied inside."""

    def jvp(x):
        return jax.jvp(function, (x,), (jnp.ones_like(x),))

    _assert_close(ojx.jit(jvp)(point), jax.jit(jvp)(point))


@pytest.mark.parametrize("function", DIFFERENTIABLE, ids=lambda function: function.__name__)
def test_jvp_outside(function, point):
    """The lowered primitive matches `jax.jit` when `jax.jvp` is applied outside."""
    tangent = jnp.ones_like(point)
    _assert_close(
        jax.jvp(ojx.jit(function), (point,), (tangent,)),
        jax.jvp(jax.jit(function), (point,), (tangent,)),
    )


def _create_custom_primitive(name, implementation):
    """Return a primitive with the given `impl` rule and an abstract evaluation that keeps the
    shape and dtype of its input."""
    primitive = jax.extend.core.Primitive(name)
    primitive.def_impl(implementation)
    primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    return primitive


def test_lowered_equation_computes_the_same_outputs():
    """The Jaxpr of `lower_equation` applies the primitive to the inputs of the equation."""
    primitive = _create_custom_primitive("direct_example", lambda x: jnp.sin(x))
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    (equation,) = jaxpr.jaxpr.eqns
    lowered = lower_equation(equation)
    (output,) = jax.core.eval_jaxpr(lowered.jaxpr, lowered.consts, jnp.arange(3.0))
    np.testing.assert_allclose(output, np.sin(np.arange(3.0)), rtol=1e-6)


def test_primitive_without_native_implementation_is_lowered():
    """A custom primitive whose `impl` rule traces JAX operations evaluates by default."""
    primitive = _create_custom_primitive("lowered_example", lambda x: jnp.sin(x) * 2)
    point = jnp.arange(3.0)
    np.testing.assert_allclose(ojx.jit(primitive.bind)(point), np.sin(point) * 2, rtol=1e-6)


def test_primitive_that_binds_itself_raises():
    """A primitive without an `impl` rule raises `NotImplementedError`."""
    primitive = jax.extend.core.Primitive("self_binding_example")
    primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    with pytest.raises(NotImplementedError, match="`self_binding_example`"):
        ojx.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, np.ones(3))


@pytest.mark.parametrize("wrapper", [jax.jit, jax.checkpoint])
def test_nested_primitive_that_binds_itself_raises(wrapper):
    """The check for a primitive that binds itself also looks in nested Jaxprs."""
    primitive = _create_custom_primitive("nested_example", lambda x: wrapper(primitive.bind)(x))
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    (equation,) = jaxpr.jaxpr.eqns
    with pytest.raises(NotImplementedError, match="binds the primitive again"):
        lower_equation(equation)


def test_primitive_that_cannot_be_traced_keeps_the_unsupported_error():
    """An error while the `impl` rule is traced becomes the cause of the unsupported error."""
    primitive = _create_custom_primitive("untraceable_example", lambda x: np.asarray(x) + 1)
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    with pytest.raises(NotImplementedError, match="`untraceable_example`") as error:
        ojx.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, np.ones(3))
    assert error.value.__cause__ is not None


@pytest.mark.skipif(
    not hasattr(jax.lax, "one_minus_square"), reason="This JAX version has no `one_minus_square`."
)
def test_one_minus_square_matches_jax():
    """The derivative of `tanh` binds `one_minus_square`, which runs without XLA."""
    points = jnp.linspace(-2.0, 2.0, 7)
    function = jax.vmap(jax.grad(jnp.tanh))
    np.testing.assert_allclose(ojx.jit(function)(points), function(points), rtol=1e-6)


@pytest.mark.skipif(not hasattr(jax.lax, "fma"), reason="This JAX version has no `fma`.")
def test_fused_multiply_add_matches_jax():
    """The `fma` primitive computes `first * second + third`."""
    first, second, third = jnp.arange(3.0), jnp.arange(3.0) + 2, jnp.ones(3)
    np.testing.assert_allclose(
        ojx.jit(jax.lax.fma)(first, second, third), jax.lax.fma(first, second, third), rtol=1e-6
    )
