"""Tests for the `float16` and `bfloat16` dtypes, compared against `jax.core.eval_jaxpr`.

XLA computes most half precision operations in single precision and rounds the result to
half precision. The interpreter does the same. The sums can still differ by one unit in the
last place from the XLA results, because the order of the additions can differ.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

HALF_DTYPES = [np.float16, ml_dtypes.bfloat16]
"""The half dtypes."""


def _tolerances(dtype):
    """Return the tolerance arguments of `assert_matches_jax` for the half `dtype`."""
    if dtype == np.float16:
        return {"absolute_tolerance": 2e-2, "relative_tolerance": 2e-3}
    return {"absolute_tolerance": 1e-1, "relative_tolerance": 1.6e-2}


def _matrix(dtype):
    """Return a 3x4 matrix of `dtype` with values between 0.1 and 3."""
    return np.linspace(0.1, 3, 12).reshape(3, 4).astype(dtype)


@pytest.mark.parametrize("dtype", HALF_DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        jnp.exp,
        jnp.log,
        jnp.tanh,
        jnp.sqrt,
        jnp.sin,
        jnp.negative,
        jnp.floor,
        lambda x: x * x + 1,
        lambda x: x / 3,
        lambda x: jnp.maximum(x, 1.5),
        lambda x: jnp.sum(x, axis=0),
        lambda x: jnp.max(x, axis=1),
        lambda x: jnp.cumsum(x, axis=1),
        lambda x: jnp.clip(x, 0.5, 2),
        lambda x: jnp.where(x > 1, x, 0),
        lambda x: x.at[0].add(1),
    ],
)
def test_elementwise_and_reductions(function, dtype, assert_matches_jax):
    """Elementwise operations, reductions and scatter match JAX for half dtypes and keep
    the dtype of the input."""
    assert_matches_jax(function, _matrix(dtype), enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_data_movement_is_exact(dtype, assert_matches_jax):
    """Sorting, slicing, transposing and gathering do not change the values."""
    assert_matches_jax(
        lambda x: (
            jnp.sort(x)[::-1],
            jnp.argmax(x, axis=1),
            jax.lax.top_k(x, 2)[0],
            x.T,
            x[jnp.array([2, 0])],
            jnp.concatenate([x, x]),
        ),
        _matrix(dtype),
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_dot_general(dtype, assert_matches_jax):
    """The `dot_general` primitive accumulates in single precision and rounds the result."""
    matrix = _matrix(dtype)
    assert_matches_jax(lambda x: x @ x.T, matrix, enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", HALF_DTYPES)
@pytest.mark.parametrize("target", [np.float32, np.float64, np.int32, np.bool_, np.float16])
def test_convert_from_half(dtype, target, assert_matches_jax):
    """Conversions from half dtypes match JAX."""
    assert_matches_jax(
        lambda x: jax.lax.convert_element_type(x - 1, target),
        _matrix(dtype),
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
@pytest.mark.parametrize("source", [np.float32, np.float64, np.int32, np.uint8])
def test_convert_to_half(dtype, source, assert_matches_jax):
    """Conversions to half dtypes round to nearest even like JAX."""
    values = (np.linspace(-3000, 3000, 24) * 1.1).reshape(4, 6).astype(source)
    assert_matches_jax(
        lambda x: jax.lax.convert_element_type(x, dtype), values, enable_x64=True, exact=True
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_special_values(dtype, assert_matches_jax):
    """The conversions and operations preserve infinity, NaN and the sign of zero."""
    values = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0, 65504.0, 1e-8], dtype=np.float32)
    assert_matches_jax(
        lambda x: (x.astype(dtype), (x.astype(dtype) * 2).astype(jnp.float32)),
        values,
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_mixed_precision_dot(dtype, assert_matches_jax):
    """A `dot_general` with `preferred_element_type` set to single precision returns the
    single precision accumulator."""
    matrix = _matrix(dtype)
    assert_matches_jax(
        lambda x: jax.lax.dot(x, x.T, preferred_element_type=jnp.float32),
        matrix,
        enable_x64=True,
        absolute_tolerance=1e-4,
        relative_tolerance=1e-4,
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_bitcast(dtype, assert_matches_jax):
    """The `bitcast_convert_type` primitive reinterprets half dtypes as 16 bit integers."""
    assert_matches_jax(
        lambda x: jax.lax.bitcast_convert_type(x, jnp.uint16),
        _matrix(dtype),
        enable_x64=True,
        exact=True,
    )
    assert_matches_jax(
        lambda x: jax.lax.bitcast_convert_type(x, dtype),
        np.arange(12, dtype=np.uint16).reshape(3, 4) + 0x3C00,
        enable_x64=True,
        exact=True,
    )


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_iota(dtype, assert_matches_jax):
    """The `iota` primitive creates half sequences."""
    assert_matches_jax(lambda: jax.lax.iota(dtype, 7), enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_power_with_integer_exponent(dtype, assert_matches_jax):
    """The `pow` primitive accepts an integer exponent for a half base."""
    exponent = np.array([[1, 2, 3, -1]] * 3, dtype=np.int32)
    assert_matches_jax(jax.lax.pow, _matrix(dtype), exponent, enable_x64=True, **_tolerances(dtype))


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_sort_of_long_lane_orders_special_values(dtype, assert_matches_jax):
    """A sort of a long lane places NaN last, and both zeros are equal."""
    generator = np.random.default_rng(0)
    values = generator.normal(size=1024).astype(dtype)
    values[::100] = np.nan
    values[5] = 0.0
    values[6] = -0.0
    values[7] = np.inf
    assert_matches_jax(jnp.sort, values, enable_x64=True, exact=True)
    assert_matches_jax(jnp.argsort, values, enable_x64=True, exact=True)


@pytest.mark.parametrize("dtype", HALF_DTYPES)
def test_scatter_operations(dtype, assert_matches_jax):
    """The scatter primitives combine half values with each operation."""
    indices = jnp.array([0, 2, 2])
    updates = _matrix(dtype)[:3, 0] + 1
    assert_matches_jax(
        lambda x: (
            x.at[indices].set(updates),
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
        _matrix(dtype)[:, 0],
        enable_x64=True,
        **_tolerances(dtype),
    )
