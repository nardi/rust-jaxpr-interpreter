"""Tests for the binary elementwise primitives, compared against `jax.core.eval_jaxpr`."""

import contextlib
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx

FLOAT_LEFT = np.array([1.0, -2.0, 3.5, 0.0], dtype=np.float32)
"""The left operand for the `float32` cases."""
FLOAT_RIGHT = np.array([2.0, -2.0, 1.5, 4.0], dtype=np.float32)
"""The right operand for the `float32` cases."""
INT_LEFT = np.array([7, -3, 4, 10], dtype=np.int32)
"""The left operand for the `int32` cases."""
INT_RIGHT = np.array([2, -3, 5, 3], dtype=np.int32)
"""The right operand for the `int32` cases."""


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
def test_binary_float(f, assert_matches_jax):
    """The float binary primitives match JAX."""
    assert_matches_jax(f, FLOAT_LEFT, FLOAT_RIGHT)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a - b,
        # `jax.lax.div` truncates toward zero for integers. Python's `//` would instead lower to
        # floor division, which is a different primitive.
        jax.lax.div,
        jnp.maximum,
        jnp.less,
        jnp.equal,
    ],
)
def test_binary_int(f, assert_matches_jax):
    """The integer binary primitives match JAX."""
    assert_matches_jax(f, INT_LEFT, INT_RIGHT)


def test_max_propagates_nan(assert_matches_jax):
    """The `max` primitive propagates NaN like JAX."""
    lhs = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    rhs = np.array([2.0, 2.0, np.nan], dtype=np.float32)
    assert_matches_jax(jnp.maximum, lhs, rhs)


def test_scalar_broadcast_in_comparison(assert_matches_jax):
    """The `lt` primitive broadcasts a scalar literal like JAX."""
    # Comparisons against a scalar literal exercise the broadcasting path.
    assert_matches_jax(lambda x: x < 0.0, FLOAT_LEFT)


@pytest.mark.parametrize("f", [jnp.logical_and, jnp.logical_or])
def test_binary_bool(f, assert_matches_jax):
    """The boolean `and` and `or` primitives match JAX."""
    lhs = np.array([True, True, False, False])
    rhs = np.array([True, False, True, False])
    assert_matches_jax(f, lhs, rhs)


@pytest.mark.parametrize("f", [jnp.bitwise_and, jnp.bitwise_or])
def test_binary_int_bitwise(f, assert_matches_jax):
    """The bitwise `and` and `or` primitives match JAX on integer inputs."""
    assert_matches_jax(f, INT_LEFT, INT_RIGHT)


ALL_DTYPES = [
    np.bool_,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float32,
    np.float64,
]
"""The boolean, integer and floating point dtypes."""
INT_DTYPES = ALL_DTYPES[1:9]
"""The signed and unsigned integer dtypes."""
SIGNED_INT_DTYPES = ALL_DTYPES[1:5]
"""The signed integer dtypes."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""
NAN = np.nan
"""The NaN value, for the test parameters."""
INF = np.inf
"""The infinite value, for the test parameters."""


def needs_x64(dtype):
    """Return whether `dtype` needs 64 bit mode to be traced by JAX."""
    return np.dtype(dtype).itemsize == 8


def comparison_samples(dtype):
    """Return a pair of arrays of `dtype` that contain the edge values of the dtype."""
    if dtype == np.bool_:
        return (
            np.array([True, True, False, False]),
            np.array([True, False, True, False]),
        )
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return (
            np.array([info.min, info.max, 0, 1, 1], dtype=dtype),
            np.array([info.max, info.min, 0, 1, 2], dtype=dtype),
        )
    return (
        np.array([1.0, NAN, NAN, -0.0, 2.0, INF, -INF], dtype=dtype),
        np.array([NAN, 1.0, NAN, 0.0, 2.0, -INF, -INF], dtype=dtype),
    )


def evaluate_with_jax(f, args, enable_x64):
    """Return the output of `f` evaluated by oxijax and by JAX, as a pair."""
    context = jax.enable_x64() if enable_x64 else contextlib.nullcontext()
    with context:
        closed_jaxpr = jax.make_jaxpr(f)(*args)
        reference = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
    actual = ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
    return actual[0], np.asarray(reference[0])


def assert_exact_match(actual, reference):
    """Assert that the arrays have the same dtype, the same values and the same sign of zero.

    NaN values compare equal to each other. Their sign is not compared, because it is not
    defined for NaN.
    """
    assert actual.dtype == reference.dtype
    np.testing.assert_array_equal(actual, reference)
    finite = ~np.isnan(reference)
    np.testing.assert_array_equal(np.signbit(actual[finite]), np.signbit(reference[finite]))


@pytest.mark.parametrize("primitive", [jax.lax.gt, jax.lax.ge, jax.lax.le, jax.lax.ne])
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_comparison_all_dtypes(primitive, dtype, assert_matches_jax):
    """The `gt`, `ge`, `le` and `ne` primitives match JAX for every dtype, including NaN."""
    lhs, rhs = comparison_samples(dtype)
    assert_matches_jax(primitive, lhs, rhs, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("primitive", [jax.lax.min, jax.lax.max])
@pytest.mark.parametrize("dtype", [np.bool_, *INT_DTYPES])
def test_min_max_integer(primitive, dtype, assert_matches_jax):
    """The `min` and `max` primitives match JAX on booleans and on integer edge values."""
    lhs, rhs = comparison_samples(dtype)
    assert_matches_jax(primitive, lhs, rhs, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("primitive", [jax.lax.min, jax.lax.max])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_min_max_float_propagates_nan(primitive, dtype, assert_matches_jax):
    """The `min` and `max` primitives propagate NaN from either operand, like JAX."""
    lhs = np.array([1.0, NAN, 3.0, -INF, NAN, 0.5], dtype=dtype)
    rhs = np.array([2.0, 2.0, NAN, NAN, NAN, 0.5], dtype=dtype)
    assert_matches_jax(primitive, lhs, rhs, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_min_max_signed_zero(dtype):
    """The `min` primitive returns the negative zero and the `max` primitive the positive zero."""
    lhs = np.array([-0.0, 0.0, -0.0, 0.0], dtype=dtype)
    rhs = np.array([0.0, -0.0, -0.0, 0.0], dtype=dtype)
    for primitive in [jax.lax.min, jax.lax.max]:
        actual, reference = evaluate_with_jax(primitive, (lhs, rhs), enable_x64=needs_x64(dtype))
        assert_exact_match(actual, reference)


POW_BASES = np.array([0.0, -0.0, -2.0, -8.0, INF, -INF, 2.0, NAN, 1.0, -0.0, 0.0, -0.5])
"""The bases of the `pow` cases, which include zeros of both signs, infinities and NaN."""
POW_FLOAT_EXPONENTS = np.array([0.0, 0.5, 3.0, 1.0 / 3.0, 0.0, 2.0, INF, 0.0, NAN, 3.0, -1.0, -INF])
"""The floating point exponent for each value in `POW_BASES`."""
POW_INTEGER_EXPONENTS = np.array([0, 1, 2, 3, 0, 5, 2, 1, 0, 3, 2, 4])
"""The nonnegative integer exponent for each value in `POW_BASES`."""
POW_SIGNED_INTEGER_EXPONENTS = np.array([0, -1, 2, -3, 0, -5, 2, 1, 0, -3, 2, -4])
"""The signed integer exponent for each value in `POW_BASES`."""
POW_DTYPE_PAIRS = [
    (base_dtype, exponent_dtype)
    for base_dtype in FLOAT_DTYPES
    for exponent_dtype in [base_dtype, *INT_DTYPES]
]
"""The pairs of a base dtype and an exponent dtype."""


@pytest.mark.parametrize(("base_dtype", "exponent_dtype"), POW_DTYPE_PAIRS)
def test_pow_dtype_pairs(base_dtype, exponent_dtype, assert_matches_jax):
    """The `pow` primitive matches JAX for a float base and a float or integer exponent.

    The edge cases are `0 ** 0`, a negative base with a fractional exponent, and infinities.
    """
    if np.issubdtype(exponent_dtype, np.floating):
        exponent = POW_FLOAT_EXPONENTS.astype(exponent_dtype)
    else:
        exponent = POW_INTEGER_EXPONENTS.astype(exponent_dtype)
    assert_matches_jax(
        jax.lax.pow,
        POW_BASES.astype(base_dtype),
        exponent,
        enable_x64=needs_x64(base_dtype) or needs_x64(exponent_dtype),
    )


@pytest.mark.parametrize("base_dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("exponent_dtype", SIGNED_INT_DTYPES)
def test_pow_negative_integer_exponent(base_dtype, exponent_dtype, assert_matches_jax):
    """The `pow` primitive matches JAX for negative integer exponents."""
    assert_matches_jax(
        jax.lax.pow,
        POW_BASES.astype(base_dtype),
        POW_SIGNED_INTEGER_EXPONENTS.astype(exponent_dtype),
        enable_x64=needs_x64(base_dtype) or needs_x64(exponent_dtype),
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_pow_signed_zero(dtype):
    """The `pow` primitive keeps the sign of a negative zero base for an odd integer exponent."""
    base = np.array([-0.0, -0.0, 0.0], dtype=dtype)
    exponent = np.array([3, 2, 3], dtype=np.int32)
    actual, reference = evaluate_with_jax(
        jax.lax.pow, (base, exponent), enable_x64=needs_x64(dtype)
    )
    assert_exact_match(actual, reference)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_atan2_matches_jax(dtype, assert_matches_jax):
    """The `atan2` primitive matches JAX on signed zeros, NaN and infinities."""
    lhs = np.array([0.0, -0.0, 0.0, -0.0, NAN, 1.0, -1.0, 1e-3, 3.0], dtype=dtype)
    rhs = np.array([-0.0, -0.0, 0.0, 0.0, 1.0, INF, -INF, -2.0, -4.0], dtype=dtype)
    assert_matches_jax(jax.lax.atan2, lhs, rhs, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nextafter_matches_jax_exactly(dtype):
    """The `nextafter` primitive returns the adjacent float, with the edge cases of JAX."""
    largest = np.finfo(dtype).max
    lhs = np.array([1.0, 0.0, -0.0, NAN, INF, 0.0, -INF, largest, 1.0, 1.0, 2.0], dtype=dtype)
    rhs = np.array([2.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, INF, 1.0, 0.0, 2.0], dtype=dtype)
    actual, reference = evaluate_with_jax(
        jax.lax.nextafter, (lhs, rhs), enable_x64=needs_x64(dtype)
    )
    assert_exact_match(actual, reference)


@pytest.mark.parametrize("dtype", [np.bool_, *INT_DTYPES])
def test_xor_matches_jax(dtype, assert_matches_jax):
    """The `xor` primitive matches JAX on booleans and on integer edge values."""
    lhs, rhs = comparison_samples(dtype)
    assert_matches_jax(jax.lax.bitwise_xor, lhs, rhs, enable_x64=needs_x64(dtype))


def shift_samples(dtype):
    """Return a pair of integer arrays that cover the shift counts around the bit width.

    The counts include zero, one less than the width, the width, the width plus one, the largest
    value, and for signed types negative counts.
    """
    info = np.iinfo(dtype)
    bits = info.bits
    values = [info.min, info.max, 0, 1, 5]
    counts = [0, 1, bits - 2, bits - 1, bits, bits + 1, 2 * bits + 3, info.max]
    if info.min < 0:
        values.append(-1)
        counts.extend([-1, -bits, info.min])
    pairs = list(itertools.product(values, counts))
    lhs = np.array([value for value, _ in pairs], dtype=dtype)
    rhs = np.array([count for _, count in pairs], dtype=dtype)
    return lhs, rhs


@pytest.mark.parametrize(
    "primitive",
    [jax.lax.shift_left, jax.lax.shift_right_arithmetic, jax.lax.shift_right_logical],
)
@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_shift_matches_jax_for_all_counts(primitive, dtype, assert_matches_jax):
    """The shift primitives match JAX for counts beyond the bit width and negative counts."""
    lhs, rhs = shift_samples(dtype)
    assert_matches_jax(primitive, lhs, rhs, enable_x64=needs_x64(dtype))


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_shift_by_scalar_literal(dtype, assert_matches_jax):
    """The shift primitives broadcast a scalar shift count like JAX."""
    values = [-7, 5, 0] if np.issubdtype(dtype, np.signedinteger) else [7, 5, 0]
    sample = np.array(values, dtype=dtype)
    assert_matches_jax(
        lambda x: jax.lax.shift_right_arithmetic(x, np.array(2, dtype=dtype)),
        sample,
        enable_x64=needs_x64(dtype),
    )
    assert_matches_jax(
        lambda x: jax.lax.shift_left(x, np.array(1, dtype=dtype)),
        sample,
        enable_x64=needs_x64(dtype),
    )
