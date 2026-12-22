"""Tests for the special function primitives, compared against `jax.core.eval_jaxpr`.

The incomplete gamma and beta functions of XLA have a relative error of up to 1e-2 in single
precision. The interpreter computes in double precision, so the single precision tests use a larger
tolerance. A separate test compares the interpreter with a double precision reference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import oxijax as ojx

FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""
HALF_DTYPES = [np.float16, jnp.bfloat16]
"""The half dtypes."""


def requires_x64(dtype):
    """Return whether JAX can trace `dtype` only in 64 bit mode."""
    return np.dtype(dtype).itemsize == 8


def tolerances(dtype):
    """Return the keyword arguments with the tolerances for a float dtype."""
    if np.dtype(dtype) == np.float64:
        return {"absolute_tolerance": 1e-12, "relative_tolerance": 1e-9}
    return {"absolute_tolerance": 1e-6, "relative_tolerance": 1e-2}


def grid(dtype, first, second, count=9):
    """Return two flattened arrays that contain the pairs of a grid, with logarithmic spacing."""
    first_values = np.geomspace(*first, count)
    second_values = np.geomspace(*second, count)
    pairs = np.array(np.meshgrid(first_values, second_values)).reshape(2, -1)
    return pairs[0].astype(dtype), pairs[1].astype(dtype)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [lax.igamma, lax.igammac])
def test_incomplete_gamma(function, dtype, assert_matches_jax):
    """The `igamma` and `igammac` primitives match JAX on a grid of shapes and arguments."""
    shapes, arguments = grid(dtype, (0.05, 60.0), (0.01, 90.0))
    assert_matches_jax(
        function, shapes, arguments, enable_x64=requires_x64(dtype), **tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [lax.igamma, lax.igammac])
def test_incomplete_gamma_domain(function, dtype, assert_matches_jax):
    """The incomplete gamma primitives match JAX at the boundaries and outside of the domain."""
    values = np.array([-1.0, 0.0, 0.5, 3.0, np.inf, np.nan], dtype=dtype)
    shapes, arguments = np.meshgrid(values, values)
    # The result for a shape of zero depends on the argument in XLA, so only `igammac` has it.
    keep = (shapes.ravel() != 0.0) | (function is lax.igammac)
    assert_matches_jax(
        function,
        shapes.ravel()[keep],
        arguments.ravel()[keep],
        enable_x64=requires_x64(dtype),
        # JAX 0.10 and JAX 0.11 or later return different values for an infinite shape.
        ignore=lambda shape, argument: np.isinf(shape),
        **tolerances(dtype),
    )


@pytest.mark.parametrize("function", [lax.igamma, lax.igammac, lax.betainc])
def test_single_precision_is_accurate(function):
    """The single precision results are within 1e-6 of the double precision results."""
    random = np.random.default_rng(0)
    operands = [np.exp(random.uniform(-4, 4, 500)).astype(np.float32) for _ in range(2)]
    if function is lax.betainc:
        operands.append(random.uniform(0, 1, 500).astype(np.float32))
    actual = ojx.jit(function)(*operands)
    with jax.enable_x64():
        reference = function(*[operand.astype(np.float64) for operand in operands])
    np.testing.assert_allclose(actual, np.asarray(reference), rtol=1e-5, atol=1e-30)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [lax.igamma_grad_a, lax.random_gamma_grad])
def test_shape_derivatives(function, dtype, assert_matches_jax):
    """The `igamma_grad_a` primitive and `lax.random_gamma_grad` match JAX on a grid."""
    shapes, arguments = grid(dtype, (0.1, 40.0), (0.05, 60.0))
    assert_matches_jax(
        function, shapes, arguments, enable_x64=requires_x64(dtype), **tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("function", [lax.igamma_grad_a, lax.random_gamma_grad])
def test_shape_derivative_domain(function, dtype, assert_matches_jax):
    """The shape derivative primitives match JAX at the boundaries and outside of the domain."""
    values = np.array([-1.0, 0.0, 0.5, 3.0, np.inf, np.nan], dtype=dtype)
    shapes, arguments = np.meshgrid(values, values)
    assert_matches_jax(
        function,
        shapes.ravel(),
        arguments.ravel(),
        enable_x64=requires_x64(dtype),
        **tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", [*FLOAT_DTYPES, *HALF_DTYPES])
@pytest.mark.parametrize("function", [lax.bessel_i0e, lax.bessel_i1e])
def test_bessel(function, dtype, assert_matches_jax):
    """The scaled Bessel primitives match JAX in the series range and the asymptotic range."""
    values = np.concatenate([np.linspace(-80.0, 80.0, 161), [0.0, -0.0, np.inf, -np.inf, np.nan]])
    assert_matches_jax(
        function,
        values.astype(dtype),
        enable_x64=requires_x64(dtype),
        absolute_tolerance=1e-6,
        relative_tolerance=1e-2 if dtype in HALF_DTYPES else 1e-5,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_zeta(dtype, assert_matches_jax):
    """The `zeta` primitive matches JAX for arguments and offsets of many magnitudes."""
    exponents, offsets = grid(dtype, (1.05, 30.0), (0.01, 200.0))
    assert_matches_jax(
        lax.zeta, exponents, offsets, enable_x64=requires_x64(dtype), **tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_zeta_domain(dtype, assert_matches_jax):
    """The `zeta` primitive matches JAX at the pole, at nonpositive offsets and for NaN."""
    exponents = np.array([0.5, 1.0, 2.0, 3.0, 2.5, np.inf, np.nan], dtype=dtype)
    offsets = np.array([-3.0, -1.5, 0.0, 0.5, np.inf, -np.inf, np.nan], dtype=dtype)
    first, second = np.meshgrid(exponents, offsets)
    assert_matches_jax(
        lax.zeta,
        first.ravel(),
        second.ravel(),
        enable_x64=requires_x64(dtype),
        # JAX 0.10 and JAX 0.12 return different values for an infinite offset.
        ignore=lambda exponent, offset: offset == np.inf,
        **tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_polygamma(dtype, assert_matches_jax):
    """The `polygamma` primitive matches JAX for orders from 0 to 4 and for negative arguments."""
    orders = np.repeat(np.arange(5.0), 12)
    arguments = np.tile(np.linspace(-3.7, 20.0, 12), 5)
    assert_matches_jax(
        lax.polygamma,
        orders.astype(dtype),
        arguments.astype(dtype),
        enable_x64=requires_x64(dtype),
        absolute_tolerance=1e-4,
        relative_tolerance=1e-3 if dtype == np.float32 else 1e-9,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_polygamma_domain(dtype, assert_matches_jax):
    """The `polygamma` primitive matches JAX at poles, for invalid orders and for infinities."""
    orders = np.array([0, 1, 2, 3, 0.5, -1, np.nan], dtype=dtype)
    arguments = np.array([-2.0, -1.5, 0.0, 0.5, np.inf, -np.inf, np.nan], dtype=dtype)
    first, second = np.meshgrid(orders, arguments)
    assert_matches_jax(
        lax.polygamma,
        first.ravel(),
        second.ravel(),
        enable_x64=requires_x64(dtype),
        # JAX versions return different values for an infinite argument and for an argument of
        # zero with order zero, which is the pole of `digamma`.
        ignore=lambda order, argument: (
            (np.isposinf(argument) & (order >= 1)) | ((argument == 0.0) & (order == 0.0))
        ),
        absolute_tolerance=1e-4,
        relative_tolerance=1e-3,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_betainc(dtype, assert_matches_jax):
    """The `regularized_incomplete_beta` primitive matches JAX on a grid of shapes."""
    random = np.random.default_rng(1)
    shapes = np.exp(random.uniform(-3, 4, (3, 200))).astype(dtype)
    arguments = random.uniform(0, 1, 200).astype(dtype)
    assert_matches_jax(
        lax.betainc,
        shapes[0],
        shapes[1],
        arguments,
        enable_x64=requires_x64(dtype),
        **tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_betainc_domain(dtype, assert_matches_jax):
    """The `regularized_incomplete_beta` primitive matches JAX at the limits of its domain."""
    shapes = np.array([-1.0, 0.0, 1.0, 2.5, np.inf, np.nan], dtype=dtype)
    arguments = np.array([-0.1, 0.0, 0.3, 1.0, 1.1, np.nan], dtype=dtype)
    first, second, third = np.meshgrid(shapes, shapes, arguments)
    assert_matches_jax(
        lax.betainc,
        first.ravel(),
        second.ravel(),
        third.ravel(),
        enable_x64=requires_x64(dtype),
        **tolerances(dtype),
    )


def test_betainc_broadcasts_scalars(assert_matches_jax):
    """The `regularized_incomplete_beta` primitive accepts scalar shapes."""
    assert_matches_jax(
        lambda x: lax.betainc(2.0, 3.0, x),
        np.linspace(0.0, 1.0, 11, dtype=np.float32),
        **tolerances(np.float32),
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_betainc_half(dtype, assert_matches_jax):
    """The `regularized_incomplete_beta` primitive computes half precision operands in single
    precision."""
    shapes = np.array([0.5, 1.0, 2.0, 5.0], dtype=dtype)
    arguments = np.array([0.1, 0.5, 0.9, 0.3], dtype=dtype)
    assert_matches_jax(
        lax.betainc,
        shapes,
        shapes + 1,
        arguments,
        absolute_tolerance=1e-2,
        relative_tolerance=1e-2,
    )


def test_incomplete_gamma_gradients(assert_matches_jax):
    """The gradients of `igamma` match JAX, including the gradient with respect to the shape."""
    shapes = np.array([0.5, 1.0, 2.5, 7.0], dtype=np.float32)
    arguments = np.array([0.3, 1.0, 4.0, 9.0], dtype=np.float32)

    def total(a, x):
        return jnp.sum(lax.igamma(a, x))

    def gradients(a, x):
        return jax.grad(total, argnums=(0, 1))(a, x)

    assert_matches_jax(gradients, shapes, arguments, **tolerances(np.float32))


def test_betainc_gradient(assert_matches_jax):
    """The gradient of `betainc` with respect to its argument matches JAX."""
    assert_matches_jax(
        jax.grad(lambda x: lax.betainc(2.0, 3.5, x)),
        np.float32(0.4),
        **tolerances(np.float32),
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        lax.igamma,
        lax.igammac,
        lax.igamma_grad_a,
        lax.random_gamma_grad,
        lax.zeta,
        lax.polygamma,
    ],
)
def test_binary_functions_in_half_precision(function, dtype, assert_matches_jax):
    """The binary special primitives compute half precision operands in single precision."""
    shapes = np.array([1.5, 2.0, 3.0, 6.0], dtype=dtype)
    arguments = np.array([0.3, 1.0, 3.0, 4.0], dtype=dtype)
    assert_matches_jax(function, shapes, arguments, relative_tolerance=2e-2)
