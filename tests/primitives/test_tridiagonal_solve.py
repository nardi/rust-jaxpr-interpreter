"""Tests for the primitive `tridiagonal_solve`, which has a unique result that matches JAX."""

import jax
import numpy as np
import pytest
from jax.lax import linalg

FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


@pytest.fixture(autouse=True)
def enable_double_precision():
    """Enable `float64` operands for every test in this module."""
    with jax.enable_x64():
        yield


def _tolerance(dtype):
    """Return the absolute tolerance for a comparison in `dtype`."""
    return 1e-3 if dtype == np.float32 else 1e-9


def _random(shape, dtype, seed):
    """Return random matrices with the batch and matrix `shape`."""
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1,), (2,), (6,), (3, 5), (2, 2, 4)])
@pytest.mark.parametrize("columns", [1, 3])
def test_tridiagonal_solve(dtype, shape, columns, assert_matches_jax):
    """The `tridiagonal_solve` primitive matches JAX."""
    lower, diagonal, upper = (_random(shape, dtype, seed) for seed in range(3))
    right_hand_side = _random((*shape, columns), dtype, 3)
    assert_matches_jax(
        linalg.tridiagonal_solve,
        lower,
        diagonal,
        upper,
        right_hand_side,
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype) * 100,
    )


def test_tridiagonal_solve_with_row_exchanges(assert_matches_jax):
    """The solver exchanges rows when the subdiagonal element is larger than the diagonal."""
    size = 8
    lower = np.full(size, 4.0)
    diagonal = np.full(size, 0.5)
    upper = np.full(size, -1.0)
    right_hand_side = np.arange(size * 2, dtype=np.float64).reshape(size, 2)
    assert_matches_jax(
        linalg.tridiagonal_solve,
        lower,
        diagonal,
        upper,
        right_hand_side,
        enable_x64=True,
        absolute_tolerance=1e-8,
    )


def test_tridiagonal_solve_with_zero_subdiagonal(assert_matches_jax):
    """The solver skips the elimination for a subdiagonal element that is zero."""
    lower = np.array([0.0, 0.0, 2.0, 0.0])
    diagonal = np.array([2.0, 3.0, 4.0, 5.0])
    upper = np.array([1.0, 1.0, 1.0, 0.0])
    right_hand_side = np.ones((4, 1))
    assert_matches_jax(
        linalg.tridiagonal_solve,
        lower,
        diagonal,
        upper,
        right_hand_side,
        enable_x64=True,
    )
