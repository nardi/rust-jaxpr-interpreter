"""Tests for the complex dtypes, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx

COMPLEX_DTYPES = [np.complex64, np.complex128]
"""The complex dtypes."""


def _tolerances(dtype):
    """Return the keyword arguments for `assert_matches_jax` that suit the complex `dtype`."""
    if dtype == np.complex64:
        return {"absolute_tolerance": 1e-5, "relative_tolerance": 1e-4}
    return {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-9}


def _complex_matrix(dtype, rows=4, columns=6, seed=0):
    """Return a random matrix of `dtype` with a nonzero real and imaginary part."""
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(rows, columns)) + 1j * generator.normal(size=(rows, columns))
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        jnp.negative,
        jnp.conj,
        jnp.real,
        jnp.imag,
        jnp.abs,
        jnp.angle,
        jnp.square,
        jnp.exp,
        jnp.expm1,
        jnp.exp2,
        jnp.log,
        jnp.log1p,
        jnp.sqrt,
        jax.lax.rsqrt,
        jnp.sign,
        jnp.sin,
        jnp.cos,
        jnp.tan,
        jnp.sinh,
        jnp.cosh,
        jnp.tanh,
        jnp.arcsin,
        jnp.arccos,
        jnp.arctan,
        jnp.arcsinh,
        jnp.arccosh,
        jnp.arctanh,
        jax.nn.sigmoid,
        lambda x: jax.lax.integer_pow(x, 3),
        lambda x: jax.lax.integer_pow(x, -2),
    ],
)
def test_unary(function, dtype, assert_matches_jax):
    """The unary primitives match JAX on complex inputs, including the real and imaginary
    parts and the absolute value, which return real dtypes."""
    assert_matches_jax(function, _complex_matrix(dtype), enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "function",
    [jnp.tan, jnp.tanh, jnp.arcsin, jnp.arccos, jnp.arcsinh, jnp.arccosh],
)
def test_unary_with_large_operands(function, dtype, assert_matches_jax):
    """The tangents and the inverse functions match JAX when the square of the operand
    overflows."""
    large = 1e25 if dtype == np.complex64 else 1e200
    operands = np.array([95 + 1j, -95 - 2j, 1 + 95j, 2 - 95j, large, large * 1j], dtype=dtype)
    if function in (jnp.tan, jnp.tanh):
        operands = operands[:4]
    assert_matches_jax(function, operands, enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_division_limits(dtype, assert_matches_jax):
    """The division matches JAX for large operands and for a zero or infinite divisor."""
    large = 1e30 if dtype == np.complex64 else 1e200
    dividends = np.array([large * (1 + 2j), 1 + 2j, -1 + 2j, 1 + 1j], dtype=dtype)
    divisors = np.array([large * (3 - 1j), 0, 0, complex(np.inf, 1)], dtype=dtype)
    assert_matches_jax(jnp.divide, dividends, divisors, enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        jnp.add,
        jnp.subtract,
        jnp.multiply,
        jnp.divide,
        jnp.equal,
        jnp.not_equal,
        jnp.power,
    ],
)
def test_binary(function, dtype, assert_matches_jax):
    """The binary primitives match JAX on complex inputs."""
    assert_matches_jax(
        function,
        _complex_matrix(dtype, seed=1),
        _complex_matrix(dtype, seed=2) + 2,
        enable_x64=True,
        **_tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_construct_from_real_and_imaginary_parts(dtype, assert_matches_jax):
    """The `complex` primitive combines two real arrays into one complex array."""
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    generator = np.random.default_rng(3)
    real = generator.normal(size=(3, 5)).astype(real_dtype)
    imaginary = generator.normal(size=(3, 5)).astype(real_dtype)
    assert_matches_jax(jax.lax.complex, real, imaginary, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reductions_and_cumulative(dtype, assert_matches_jax):
    """The sum and product reductions and the cumulative sum and product match JAX."""
    assert_matches_jax(
        lambda x: (
            jnp.sum(x, axis=0),
            jnp.prod(x, axis=1),
            jnp.cumsum(x, axis=1),
            jax.lax.cumprod(x, axis=0, reverse=True),
        ),
        _complex_matrix(dtype),
        enable_x64=True,
        **_tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_dot_general(dtype, assert_matches_jax):
    """The `dot_general` primitive multiplies complex matrices and batches."""
    left = _complex_matrix(dtype, 4, 6, seed=4)
    right = _complex_matrix(dtype, 6, 3, seed=5)
    assert_matches_jax(jnp.matmul, left, right, enable_x64=True, **_tolerances(dtype))
    batched_left = np.stack([left, left * 2])
    batched_right = np.stack([right, right * 3])
    assert_matches_jax(
        jnp.matmul, batched_left, batched_right, enable_x64=True, **_tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_data_movement(dtype, assert_matches_jax):
    """Slicing, selection, concatenation, gather and scatter work on complex arrays."""
    values = _complex_matrix(dtype)
    assert_matches_jax(
        lambda x: (
            x[1:3, ::2],
            jnp.where(x.real > 0, x, 0),
            jnp.concatenate([x, x]),
            x.T,
            x[jnp.array([2, 0, 3])],
            x.at[0].add(1j),
            x.at[jnp.array([1, 1])].set(2.0),
        ),
        values,
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_sort_is_lexicographic(dtype, assert_matches_jax):
    """A sort orders complex values by the real part and then by the imaginary part."""
    values = np.array([2 + 1j, 1 + 3j, 1 + 2j, 2 - 1j, 0 + 0j], dtype=dtype)
    assert_matches_jax(jnp.sort, values, enable_x64=True, exact=True)
    assert_matches_jax(jnp.argsort, values, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("function", [jnp.argmax, jnp.argmin])
def test_argument_extremum_raises(function, dtype):
    """The `argmax` and `argmin` primitives raise `TypeError` for complex inputs."""
    with pytest.raises(TypeError, match=function.__name__):
        ojx.jit(function)(_complex_matrix(dtype))


@pytest.mark.parametrize("source", COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "target", [np.complex64, np.complex128, np.float32, np.float64, np.int32, np.bool_]
)
def test_convert(source, target, assert_matches_jax):
    """Conversions from complex dtypes match JAX. Real targets keep only the real part."""
    values = _complex_matrix(source) * 3
    values[0, 0] = 0
    values[0, 1] = 1j
    with jax.enable_x64():
        reference = jax.core.eval_jaxpr(
            *(lambda c: (c.jaxpr, c.consts))(
                jax.make_jaxpr(lambda x: jax.lax.convert_element_type(x, target))(values)
            ),
            values,
        )[0]
    with jax.enable_x64():
        actual = ojx.jit(lambda x: jax.lax.convert_element_type(x, target))(values)
    assert np.asarray(actual).dtype == np.asarray(reference).dtype
    assert np.array_equal(np.asarray(actual), np.asarray(reference))


@pytest.mark.parametrize("target", [np.complex64, np.complex128])
@pytest.mark.parametrize("source", [np.int32, np.float32, np.bool_])
def test_convert_to_complex(source, target, assert_matches_jax):
    """Conversions from real dtypes to complex dtypes match JAX."""
    values = np.array([[0, 1, 2], [3, 0, 5]]).astype(source)
    assert_matches_jax(
        lambda x: jax.lax.convert_element_type(x, target),
        values,
        enable_x64=True,
        exact=True,
    )


def test_conjugate_of_real_input():
    """The `conj` primitive converts a real input to a complex output."""
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    result = ojx.jit(jax.lax.conj)(values)
    assert result.dtype == np.complex64
    assert np.array_equal(result, values.astype(np.complex64))


def test_bitcast_raises():
    """The `bitcast_convert_type` primitive raises `TypeError` for complex inputs."""
    with pytest.raises(TypeError):
        ojx.jit(lambda x: jax.lax.bitcast_convert_type(x, jnp.float32))(
            _complex_matrix(np.complex64)
        )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_iota(dtype, assert_matches_jax):
    """The `iota` primitive creates complex sequences."""
    assert_matches_jax(
        lambda: jax.lax.iota(dtype, 5) + jnp.zeros(5, dtype), enable_x64=True, exact=True
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_scatter_operations(dtype, assert_matches_jax):
    """The scatter primitives combine complex values with each operation."""
    indices = jnp.array([0, 2, 2])
    updates = _complex_matrix(dtype, 3, 1, seed=7)[:, 0]
    values = _complex_matrix(dtype, 4, 1, seed=8)[:, 0]
    assert_matches_jax(
        lambda x: (
            x.at[indices].multiply(updates),
            x.at[indices].min(updates),
            x.at[indices].max(updates),
            jax.lax.scatter_sub(
                x,
                indices[:, None],
                updates,
                jax.lax.ScatterDimensionNumbers((), (0,), (0,)),
            ),
        ),
        values,
        enable_x64=True,
        **_tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_sign_of_zero(dtype, assert_matches_jax):
    """The `sign` primitive returns zero for zero and a unit complex number otherwise."""
    values = np.array([0, 3 + 4j, -2j, -1], dtype=dtype)
    assert_matches_jax(jnp.sign, values, enable_x64=True, **_tolerances(dtype))
