"""Tests for the `dot_general` primitive, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

INTEGER_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
"""The integer dtypes that the tests use."""
FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


def _matrix(shape, dtype, seed):
    """Return an array of `dtype` with small values, so that integer products do not overflow."""
    values = np.random.default_rng(seed).integers(0, 5, size=shape)
    if np.issubdtype(dtype, np.signedinteger) or np.issubdtype(dtype, np.floating):
        values = values - 2
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", [*INTEGER_DTYPES, *FLOAT_DTYPES])
def test_matrix_product(dtype, assert_matches_jax):
    """The product of two matrices matches JAX for every numeric dtype."""
    assert_matches_jax(
        jnp.matmul, _matrix((5, 7), dtype, 0), _matrix((7, 3), dtype, 1), enable_x64=True
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_matrix_product_random(dtype, assert_matches_jax):
    """The product of random matrices matches JAX up to a rounding error."""
    generator = np.random.default_rng(2)
    left = generator.normal(size=(40, 60)).astype(dtype)
    right = generator.normal(size=(60, 30)).astype(dtype)
    tolerance = 1e-4 if dtype == np.float32 else 1e-10
    assert_matches_jax(jnp.matmul, left, right, enable_x64=True, absolute_tolerance=tolerance)


def test_large_product_uses_parallel_kernel(assert_matches_jax):
    """A product above the parallel threshold matches JAX."""
    generator = np.random.default_rng(3)
    left = generator.normal(size=(256, 256))
    right = generator.normal(size=(256, 256))
    assert_matches_jax(jnp.matmul, left, right, enable_x64=True, absolute_tolerance=1e-9)


def test_vector_products(assert_matches_jax):
    """Products of a vector with a vector and of a matrix with a vector match JAX."""
    vector = _matrix((6,), np.float64, 4)
    matrix = _matrix((6, 6), np.float64, 5)
    assert_matches_jax(jnp.dot, vector, vector, enable_x64=True)
    assert_matches_jax(jnp.dot, matrix, vector, enable_x64=True)
    assert_matches_jax(jnp.dot, vector, matrix, enable_x64=True)


def test_batched_product(assert_matches_jax):
    """A product with batch dimensions matches JAX."""
    assert_matches_jax(
        jnp.matmul,
        _matrix((2, 3, 4, 5), np.float64, 6),
        _matrix((2, 3, 5, 6), np.float64, 7),
        enable_x64=True,
    )


@pytest.mark.parametrize(
    ("left_shape", "right_shape", "dimension_numbers"),
    [
        ((3, 4), (4, 5), (((1,), (0,)), ((), ()))),
        ((4, 3), (5, 4), (((0,), (1,)), ((), ()))),
        ((3, 4, 5), (5, 6, 3), (((0, 2), (2, 0)), ((), ()))),
        ((2, 3, 4), (2, 4, 5), (((2,), (1,)), ((0,), (0,)))),
        ((3, 4, 2), (2, 5, 4), (((1,), (2,)), ((2,), (0,)))),
        ((3, 2), (4,), (((), ()), ((), ()))),
    ],
)
def test_dimension_numbers(left_shape, right_shape, dimension_numbers, assert_matches_jax):
    """The products with contracting and batch dimensions in any position match JAX."""
    assert_matches_jax(
        lambda x, y: jax.lax.dot_general(x, y, dimension_numbers),
        _matrix(left_shape, np.float64, 8),
        _matrix(right_shape, np.float64, 9),
        enable_x64=True,
    )


def test_outer_product(assert_matches_jax):
    """A product without contracting dimensions is an outer product."""
    assert_matches_jax(
        jnp.outer, _matrix((4,), np.float64, 10), _matrix((3,), np.float64, 11), enable_x64=True
    )


@pytest.mark.parametrize(
    ("dtype", "preferred"),
    [
        (np.int8, np.int32),
        (np.uint8, np.int64),
        (np.float32, np.float64),
        (np.int32, np.float64),
        (np.float64, np.float32),
    ],
)
def test_preferred_element_type(dtype, preferred, assert_matches_jax):
    """The `preferred_element_type` parameter selects the dtype of the result."""
    assert_matches_jax(
        lambda x, y: jax.lax.dot(x, y, preferred_element_type=preferred),
        _matrix((4, 5), dtype, 12),
        _matrix((5, 3), dtype, 13),
        enable_x64=True,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_empty_contraction(dtype, assert_matches_jax):
    """A contraction over a dimension of size 0 returns zeros."""
    assert_matches_jax(
        jnp.matmul, np.zeros((3, 0), dtype), np.zeros((0, 4), dtype), enable_x64=True
    )


def test_empty_result(assert_matches_jax):
    """A product with an empty result dimension returns an empty array."""
    assert_matches_jax(
        jnp.matmul, np.zeros((0, 3), np.int32), np.ones((3, 4), np.int32), enable_x64=True
    )
    assert_matches_jax(jnp.matmul, np.zeros((0, 3)), np.ones((3, 4)), enable_x64=True)
    assert_matches_jax(jnp.matmul, np.ones((2, 3)), np.zeros((3, 0)), enable_x64=True)


def test_non_contiguous_operands(assert_matches_jax):
    """Operands with a transposed memory layout match JAX."""
    left = np.asfortranarray(_matrix((5, 7), np.float64, 14))
    right = np.asfortranarray(_matrix((7, 3), np.float64, 15))
    assert_matches_jax(lambda x, y: jnp.matmul(x, y.T.T), left, right, enable_x64=True)
    assert_matches_jax(lambda x, y: x.T @ y.T, left.T.copy(), right.T.copy(), enable_x64=True)
