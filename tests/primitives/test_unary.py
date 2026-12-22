"""Tests for the unary elementwise primitives, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

FLOAT_INPUT = np.array([0.5, -1.5, 2.0, 3.0], dtype=np.float32)
"""The operand for the `float32` cases."""
INT_INPUT = np.array([1, -2, 3, -4], dtype=np.int32)
"""The operand for the `int32` cases."""
BOOL_INPUT = np.array([True, False, True, False])
"""The operand for the boolean cases."""


@pytest.mark.parametrize(
    "f",
    [jnp.sin, jnp.tanh, jnp.sinh, jnp.exp, jnp.log, jnp.sqrt, jnp.abs, jnp.negative],
)
def test_unary_float(f, assert_matches_jax):
    """The unary float primitives match JAX on positive inputs."""
    assert_matches_jax(f, np.abs(FLOAT_INPUT) + 0.1)


@pytest.mark.parametrize("f", [jnp.abs, jnp.negative])
def test_unary_int(f, assert_matches_jax):
    """The `abs` and `neg` primitives match JAX on integer inputs."""
    assert_matches_jax(f, INT_INPUT)


def test_copy(assert_matches_jax):
    """The `copy` primitive matches JAX on integer inputs."""
    assert_matches_jax(lambda x: jnp.copy(x), INT_INPUT)


def test_not_bool(assert_matches_jax):
    """The `not` primitive matches JAX on boolean inputs."""
    assert_matches_jax(jnp.logical_not, BOOL_INPUT)


def test_not_int(assert_matches_jax):
    """The `not` primitive matches JAX on integer inputs."""
    assert_matches_jax(jnp.bitwise_not, INT_INPUT)


def test_is_finite(assert_matches_jax):
    """The `is_finite` primitive matches JAX on finite, infinite and NaN inputs."""
    x = np.array([1.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.isfinite, x)


FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""
SIGNED_INTEGER_DTYPES = [np.int8, np.int16, np.int32, np.int64]
"""The signed integer dtypes."""
UNSIGNED_INTEGER_DTYPES = [np.uint8, np.uint16, np.uint32, np.uint64]
"""The unsigned integer dtypes."""
INTEGER_DTYPES = SIGNED_INTEGER_DTYPES + UNSIGNED_INTEGER_DTYPES
"""The integer dtypes that the tests use."""


def requires_x64(dtype):
    """Return whether JAX can trace `dtype` only in 64 bit mode."""
    return np.dtype(dtype).itemsize == 8


def float_special_values(dtype):
    """Return signed zeros, infinities, NaN and finite values of `dtype`."""
    values = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5, 7.25, np.inf, -np.inf, np.nan]
    return np.array(values, dtype=dtype)


# Each entry contains a function and a domain where JAX returns finite values. The domain is
# used for the float32 and float64 inputs.
DOMAIN_RESTRICTED_FLOAT_FUNCTIONS = [
    (jax.lax.cos, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.tan, np.linspace(-1.5, 1.5, 41)),
    (jax.lax.asin, np.linspace(-1.0, 1.0, 41)),
    (jax.lax.acos, np.linspace(-1.0, 1.0, 41)),
    (jax.lax.atan, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.cosh, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.asinh, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.acosh, np.linspace(1.0, 10.0, 41)),
    (jax.lax.atanh, np.linspace(-0.99, 0.99, 41)),
    (jax.lax.exp2, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.expm1, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.log1p, np.linspace(-0.99, 10.0, 41)),
    (jax.lax.logistic, np.linspace(-20.0, 20.0, 41)),
    (jax.lax.rsqrt, np.linspace(0.1, 10.0, 41)),
    (jax.lax.cbrt, np.linspace(-10.0, 10.0, 41)),
    (jax.lax.erf, np.linspace(-4.0, 4.0, 41)),
    (jax.lax.erfc, np.linspace(-4.0, 4.0, 41)),
    (jax.lax.erf_inv, np.linspace(-0.99, 0.99, 41)),
    (jax.lax.digamma, np.linspace(0.1, 10.0, 41)),
]
"""The functions and their inputs."""


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(("f", "domain"), DOMAIN_RESTRICTED_FLOAT_FUNCTIONS)
def test_unary_float_domain(f, domain, dtype, assert_matches_jax):
    """The transcendental and special primitives match JAX on the interior of their domain."""
    assert_matches_jax(f, domain.astype(dtype), enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "f",
    [
        jax.lax.cos,
        jax.lax.tan,
        jax.lax.exp2,
        jax.lax.expm1,
        jax.lax.log1p,
        jax.lax.logistic,
        jax.lax.rsqrt,
        jax.lax.cbrt,
        jax.lax.floor,
        jax.lax.ceil,
        jax.lax.erf,
        jax.lax.erfc,
        jax.lax.square,
        jax.lax.sign,
    ],
)
def test_unary_float_special_values(f, dtype, assert_matches_jax):
    """The float primitives match JAX on signed zeros, infinities and NaN."""
    assert_matches_jax(f, float_special_values(dtype), enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "f",
    [
        jax.lax.asin,
        jax.lax.acos,
        jax.lax.acosh,
        jax.lax.atanh,
        jax.lax.erf_inv,
        jax.lax.digamma,
    ],
)
def test_unary_float_out_of_domain(f, dtype, assert_matches_jax):
    """The inverse and special primitives match JAX at the boundary and outside of the domain."""
    values = np.array([-np.inf, -2.0, -1.0, -0.0, 0.0, 1.0, 1.5, 2.0, np.inf, np.nan], dtype=dtype)
    # JAX versions return different values for `digamma` at zero.
    ignore = (lambda value: value == 0.0) if f is jax.lax.digamma else None
    assert_matches_jax(f, values, enable_x64=requires_x64(dtype), ignore=ignore)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_erf_inv_tails(dtype, assert_matches_jax):
    """The `erf_inv` primitive matches JAX for magnitudes close to 1."""
    if dtype == np.float32:
        values = np.array([1 - 1e-6, -(1 - 1e-7), 1e-30, 0.999999], dtype=dtype)
    else:
        values = np.array([1 - 1e-10, -(1 - 1e-12), 1 - 1e-15, 1e-300], dtype=dtype)
    assert_matches_jax(jax.lax.erf_inv, values, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_digamma_poles_and_reflection(dtype, assert_matches_jax):
    """The `digamma` primitive matches JAX at the poles, on negative inputs and near zero."""
    values = np.array(
        [0.0, -0.0, -1.0, -2.0, -2.5, -0.5, -1e-30, 1e-30, 9.999, 10.0, 1e10, np.inf],
        dtype=dtype,
    )
    assert_matches_jax(
        jax.lax.digamma,
        values,
        enable_x64=requires_x64(dtype),
        # JAX versions return different values at zero.
        ignore=lambda value: value == 0.0,
    )


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("f", [jax.lax.square, jax.lax.sign])
def test_square_and_sign_integer(f, dtype, assert_matches_jax):
    """The `square` and `sign` primitives match JAX on the bounds of each integer dtype."""
    information = np.iinfo(dtype)
    values = np.array([0, 1, 2, 7, information.max, information.max - 1, 100], dtype=dtype)
    if information.min < 0:
        values = np.concatenate([values, np.array([information.min, -1, -7], dtype=dtype)])
    assert_matches_jax(f, values, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("f", [jax.lax.population_count, jax.lax.clz])
def test_bit_count_integer(f, dtype, assert_matches_jax):
    """The `population_count` and `clz` primitives match JAX on the bit patterns of each dtype."""
    information = np.iinfo(dtype)
    values = np.array([0, 1, 2, 3, 5, information.max, information.max // 2], dtype=dtype)
    if information.min < 0:
        values = np.concatenate([values, np.array([information.min, -1, -2], dtype=dtype)])
    assert_matches_jax(f, values, enable_x64=requires_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "rounding_method",
    [jax.lax.RoundingMethod.AWAY_FROM_ZERO, jax.lax.RoundingMethod.TO_NEAREST_EVEN],
)
def test_round(rounding_method, dtype, assert_matches_jax):
    """The `round` primitive matches JAX for both rounding methods on halfway values."""
    values = np.array(
        [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, -2.6, -0.0, np.inf, np.nan, 1e30],
        dtype=dtype,
    )
    assert_matches_jax(
        lambda x: jax.lax.round(x, rounding_method),
        values,
        enable_x64=requires_x64(dtype),
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("f", [jax.lax.floor, jax.lax.ceil])
def test_floor_and_ceil(f, dtype, assert_matches_jax):
    """The `floor` and `ceil` primitives match JAX on fractional, signed zero and NaN inputs."""
    values = np.array([-0.5, -0.0, 0.0, 2.7, -2.7, 1e30, np.nan], dtype=dtype)
    assert_matches_jax(f, values, enable_x64=requires_x64(dtype))


# XLA computes `lgamma` and `digamma` in float32 with an absolute error of up to about 5e-7 near
# their zeros. oxijax computes them more accurately, so the comparison near the zeros needs an
# absolute tolerance that is larger than the `np.allclose` default.
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "values",
    [
        np.linspace(0.1, 10.0, 41),
        np.array([0.0, -0.0, 0.5, 1.0, 1.09, 2.0, 7.25, np.inf, -np.inf, np.nan]),
        np.array([-1.0, -2.5, 1e30, 1e-30]),
    ],
)
def test_lgamma(values, dtype, assert_matches_jax):
    """The `lgamma` primitive matches JAX, including the poles and the zeros."""
    assert_matches_jax(
        jax.lax.lgamma,
        values.astype(dtype),
        enable_x64=requires_x64(dtype),
        absolute_tolerance=1e-6,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_digamma_on_grid(dtype, assert_matches_jax):
    """The `digamma` primitive matches JAX on a grid that contains negative inputs and zeros."""
    values = np.linspace(-12.0, 12.0, 4001)
    assert_matches_jax(
        jax.lax.digamma,
        values.astype(dtype),
        enable_x64=requires_x64(dtype),
        # JAX versions return different values at zero.
        ignore=lambda value: value == 0.0,
        absolute_tolerance=1e-6,
    )


KERNEL_FUNCTIONS = [
    jnp.exp,
    jnp.exp2,
    jnp.expm1,
    jnp.log,
    jnp.log1p,
    jnp.tanh,
    jax.nn.sigmoid,
    jnp.sin,
    jnp.cos,
    jnp.tan,
]
"""The functions that a vector kernel computes."""


def kernel_inputs(dtype):
    """Return inputs that contain special values and values with large magnitudes."""
    special = [0.0, -0.0, 1.0, -1.0, 1e-10, -1e-10, 0.3, -0.3, np.inf, -np.inf, np.nan]
    large = [100.0, -100.0, 1e4, -1e4, 1e7, -1e7, 1e30]
    return np.array(special + large + list(np.linspace(-20.0, 20.0, 301)), dtype=dtype)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("f", KERNEL_FUNCTIONS)
def test_vectorized_functions(f, dtype, assert_matches_jax):
    """The vectorized kernels match JAX on special values, large values and a grid."""
    assert_matches_jax(
        f,
        kernel_inputs(dtype),
        enable_x64=requires_x64(dtype),
        absolute_tolerance=1e-4,
    )


@pytest.mark.parametrize("f", [jnp.sin, jnp.cos, jnp.tan])
def test_trigonometric_functions_beyond_limit(f, assert_matches_jax):
    """The trigonometric functions match JAX for arguments beyond the vectorized limit."""
    values = np.array([1.0, 3e4, -3e4, 2e9, -2e9, 1e30, 2.0, np.inf], dtype=np.float32)
    assert_matches_jax(f, values, absolute_tolerance=1e-3)


@pytest.mark.parametrize("f", [jnp.sin, jnp.exp])
def test_vectorized_functions_on_transposed_input(f, assert_matches_jax):
    """The vectorized kernels match JAX when the input does not have a contiguous layout."""
    values = np.linspace(-3.0, 3.0, 12, dtype=np.float32).reshape(3, 4)
    assert_matches_jax(f, values.T, absolute_tolerance=1e-5)
    assert_matches_jax(lambda x: jnp.sin(x * 3e9), values.T, absolute_tolerance=1e-3)


def test_binary_with_scalar_on_either_side(assert_matches_jax):
    """A binary primitive matches JAX when a scalar is the left or the right operand."""
    values = np.linspace(-3.0, 3.0, 12, dtype=np.float32).reshape(3, 4)
    assert_matches_jax(lambda x: 2.0 - x, values)
    assert_matches_jax(lambda x: x - 2.0, values)
    assert_matches_jax(lambda x, y: x + y, values, np.float32(1.5))
    assert_matches_jax(lambda x, y: y + x, values, np.float32(1.5))
    assert_matches_jax(lambda x: x * jnp.ones((4,), jnp.float32), values)
