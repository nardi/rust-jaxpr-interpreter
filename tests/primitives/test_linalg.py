"""Tests for the linear algebra primitives, compared against `jax.core.eval_jaxpr` or checked by
reconstruction."""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.lax import linalg

import oxijax as ojx

FLOAT_DTYPES = [np.float32, np.float64]
"""The floating point dtypes, except the half dtypes."""


def _tolerance(dtype):
    """Return the absolute tolerance for a comparison in `dtype`."""
    return 1e-3 if dtype == np.float32 else 1e-9


def _positive_definite(shape, dtype, seed):
    """Return symmetric positive definite matrices with the batch and matrix `shape`."""
    values = np.random.default_rng(seed).normal(size=shape)
    return (values @ values.swapaxes(-1, -2) + shape[-1] * np.eye(shape[-1])).astype(dtype)


def _general(shape, dtype, seed):
    """Return random matrices with the batch and matrix `shape`."""
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (3, 5, 5), (2, 1, 1), (0, 0), (2, 0, 0)])
def test_cholesky(dtype, shape, assert_matches_jax):
    """The `cholesky` primitive matches JAX and keeps the upper triangle of the operand."""
    matrix = _positive_definite(shape, dtype, 0)
    if matrix.size:
        matrix[..., 0, -1] = 7.0
    assert_matches_jax(
        lambda x: linalg.cholesky(x, symmetrize_input=False),
        matrix,
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype),
    )


def test_cholesky_not_positive_definite(assert_matches_jax):
    """The result for a matrix that is not positive definite is NaN, for that matrix only."""
    matrix = _positive_definite((3, 4, 4), np.float64, 1)
    matrix[1] = -np.eye(4)
    assert_matches_jax(
        lambda x: linalg.cholesky(x, symmetrize_input=False), matrix, enable_x64=True
    )


@pytest.mark.parametrize(
    ("left_side", "lower", "transpose_a", "unit_diagonal"),
    list(itertools.product([True, False], repeat=4)),
)
def test_triangular_solve(left_side, lower, transpose_a, unit_diagonal, assert_matches_jax):
    """The `triangular_solve` primitive matches JAX for every combination of its parameters."""
    matrix = _general((2, 4, 4), np.float64, 2) + 4 * np.eye(4)
    right_hand_side = _general((2, 4, 3) if left_side else (2, 3, 4), np.float64, 3)
    assert_matches_jax(
        lambda a, b: linalg.triangular_solve(
            a,
            b,
            left_side=left_side,
            lower=lower,
            transpose_a=transpose_a,
            unit_diagonal=unit_diagonal,
        ),
        matrix,
        right_hand_side,
        enable_x64=True,
        absolute_tolerance=1e-9,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_triangular_solve_dtypes(dtype, assert_matches_jax):
    """The `triangular_solve` primitive supports both floating point dtypes."""
    matrix = _general((5, 5), dtype, 4) + 5 * np.eye(5, dtype=dtype)
    assert_matches_jax(
        lambda a, b: linalg.triangular_solve(a, b, left_side=True, lower=True),
        matrix,
        _general((5, 2), dtype, 5),
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype),
    )


@pytest.mark.parametrize("left_side", [True, False])
def test_triangular_solve_empty(left_side, assert_matches_jax):
    """The `triangular_solve` primitive supports empty matrices and empty right-hand sides."""
    for size, other in [(0, 3), (3, 0), (0, 0)]:
        shape = (size, other) if left_side else (other, size)
        assert_matches_jax(
            lambda a, b: linalg.triangular_solve(a, b, left_side=left_side, lower=True),
            np.zeros((size, size)),
            np.zeros(shape),
            enable_x64=True,
        )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(5, 5), (3, 4, 6), (2, 6, 4), (1, 1), (0, 3), (3, 0)])
def test_lu(dtype, shape, assert_matches_jax):
    """The `lu` primitive matches JAX in the factors, the pivots and the permutation."""
    assert_matches_jax(
        linalg.lu,
        _general(shape, dtype, 6),
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype),
    )


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 2.0], [2.0, 4.0]]),
        np.zeros((3, 3)),
        np.array([[0.0, 1.0], [0.0, 2.0]]),
        np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 4.0], [0.0, 5.0, 6.0]]),
    ],
)
def test_lu_singular(matrix, assert_matches_jax):
    """The `lu` primitive does not raise an error for singular matrices."""
    assert_matches_jax(linalg.lu, matrix, enable_x64=True)


@pytest.mark.parametrize("size", [3, 5, 8])
def test_lu_pivots_to_permutation(size, assert_matches_jax):
    """The `lu_pivots_to_permutation` primitive matches JAX."""
    pivots = np.array([[2, 2, 2], [0, 1, 2], [1, 2, 2]], dtype=np.int32)
    assert_matches_jax(lambda p: linalg.lu_pivots_to_permutation(p, size), pivots, enable_x64=True)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (2, 5, 3), (2, 3, 5), (0, 3), (3, 0), (1, 1)])
@pytest.mark.parametrize("full_matrices", [False, True])
def test_qr(dtype, shape, full_matrices, assert_matches_jax):
    """The `qr` primitive has the shapes of JAX, and its factors reconstruct the operand."""
    matrix = _general(shape, dtype, 7)
    mode = "complete" if full_matrices else "reduced"
    tolerance = _tolerance(dtype)
    with jax.enable_x64():
        q, r = ojx.jit(lambda x: jnp.linalg.qr(x, mode=mode))(matrix)
        q_reference, r_reference = jnp.linalg.qr(matrix, mode=mode)
    assert q.shape == q_reference.shape
    assert r.shape == r_reference.shape
    assert q.dtype == dtype
    assert np.allclose(q @ r, matrix, atol=tolerance)
    assert np.allclose(q.swapaxes(-1, -2) @ q, np.eye(q.shape[-1], dtype=dtype), atol=tolerance)
    assert np.array_equal(np.tril(r, -1), np.zeros_like(r))


def test_householder_product(assert_matches_jax):
    """The `householder_product` primitive matches JAX."""
    reflections = _general((3, 6, 4), np.float64, 8)
    factors = _general((3, 3), np.float64, 9)
    assert_matches_jax(
        linalg.householder_product, reflections, factors, enable_x64=True, absolute_tolerance=1e-9
    )
    assert_matches_jax(
        linalg.householder_product,
        _general((3, 3), np.float32, 10),
        _general((3,), np.float32, 11),
        enable_x64=True,
        absolute_tolerance=1e-3,
    )
    assert_matches_jax(
        linalg.householder_product,
        _general((4, 2), np.float64, 12),
        np.zeros((0,)),
        enable_x64=True,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (3, 5, 5), (2, 1, 1), (0, 0), (2, 0, 0)])
@pytest.mark.parametrize("lower", [True, False])
def test_eigh(dtype, shape, lower):
    """The eigenvalues of `eigh` match JAX, and the eigenvectors reconstruct the triangle."""
    matrix = _positive_definite(shape, dtype, 13)
    if matrix.size:
        matrix[..., 0, -1] += 3.0
    tolerance = _tolerance(dtype)
    with jax.enable_x64():

        def decompose(x):
            return linalg.eigh(x, lower=lower, symmetrize_input=False)

        vectors, values = ojx.jit(decompose)(matrix)
        _, values_reference = jax.jit(decompose)(matrix)
    assert vectors.dtype == dtype
    assert np.allclose(values, values_reference, atol=tolerance * 10)
    triangle = np.tril(matrix) if lower else np.triu(matrix)
    diagonal = np.einsum("...ii->...i", matrix)
    expected = triangle + triangle.swapaxes(-1, -2)
    expected = expected - np.einsum("...i,ij->...ij", diagonal, np.eye(shape[-1]))
    assert np.allclose(
        np.einsum("...ij,...j,...kj->...ik", vectors, values, vectors),
        expected,
        atol=tolerance * 10,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (2, 5, 3), (2, 3, 5), (0, 3), (3, 0), (1, 1)])
@pytest.mark.parametrize("full_matrices", [False, True])
def test_svd(dtype, shape, full_matrices):
    """The singular values of `svd` match JAX, and the factors reconstruct the operand."""
    matrix = _general(shape, dtype, 14)
    tolerance = _tolerance(dtype)
    with jax.enable_x64():

        def decompose(x):
            return jnp.linalg.svd(x, full_matrices=full_matrices)

        u, s, vt = ojx.jit(decompose)(matrix)
        u_reference, s_reference, vt_reference = jax.jit(decompose)(matrix)
        values_only = ojx.jit(lambda x: jnp.linalg.svd(x, compute_uv=False))(matrix)
    assert u.shape == u_reference.shape
    assert vt.shape == vt_reference.shape
    assert s.dtype == dtype
    assert np.allclose(s, s_reference, atol=tolerance)
    assert np.allclose(values_only, s_reference, atol=tolerance)
    rank = min(shape[-2:])
    assert np.allclose(
        (u[..., :rank] * s[..., None, :]) @ vt[..., :rank, :], matrix, atol=tolerance
    )
    assert np.allclose(u.swapaxes(-1, -2) @ u, np.eye(u.shape[-1]), atol=tolerance)
    assert np.allclose(vt @ vt.swapaxes(-1, -2), np.eye(vt.shape[-2]), atol=tolerance)


def test_decompositions_reject_unsupported_parameters():
    """Parameters that oxijax and XLA do not support raise a `NotImplementedError`."""
    matrix = _positive_definite((4, 4), np.float64, 15)
    with pytest.raises(NotImplementedError, match="subset_by_index"):
        ojx.jit(lambda x: linalg.eigh(x, subset_by_index=(0, 2)))(matrix)
    with pytest.raises(NotImplementedError, match="subset_by_index"):
        ojx.jit(lambda x: linalg.svd(x, full_matrices=False, subset_by_index=(0, 2)))(matrix)


def test_pivoted_qr_runs_with_xla():
    """A pivoted QR decomposition has no native implementation and runs with XLA."""
    pytest.importorskip("cyxla")
    matrix = _positive_definite((4, 4), np.float64, 15)

    def function(x):
        return linalg.qr(x, pivoting=True)

    for actual, expected in zip(ojx.jit(function)(matrix), jax.jit(function)(matrix), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


@pytest.mark.parametrize("platforms", ["cpu", "default", "other"])
def test_platform_dependent(platforms, assert_matches_jax):
    """The `platform_index` primitive selects the CPU branch, or else the default branch."""
    branches = {
        "cpu": {"cpu": lambda x: x + 1.0, "default": lambda x: x + 2.0},
        "default": {"cuda": lambda x: x + 1.0, "default": lambda x: x + 2.0},
        "other": {"cuda": lambda x: x + 1.0, "cpu": lambda x: x + 3.0},
    }[platforms]
    assert_matches_jax(lambda x: jax.lax.platform_dependent(x, **branches), np.float32(1.0))


def test_platform_dependent_without_branch():
    """A `platform_index` equation without a CPU or default branch raises a `ValueError`."""
    with pytest.raises(ValueError, match="platform_index"):
        ojx.jit(lambda x: jax.lax.platform_dependent(x, cuda=lambda x: x + 1.0))(np.float32(1.0))


def test_custom_linear_solve(assert_matches_jax):
    """The `custom_linear_solve` primitive evaluates its solver."""
    matrix = _positive_definite((4, 4), np.float64, 16)
    right_hand_side = _general((4,), np.float64, 17)

    def solve(a, b):
        return jax.lax.custom_linear_solve(
            lambda x: a @ x,
            b,
            solve=lambda _, rhs: jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(a), True), rhs),
            symmetric=True,
        )

    assert_matches_jax(solve, matrix, right_hand_side, enable_x64=True, absolute_tolerance=1e-9)


@pytest.mark.parametrize(
    "function",
    [
        lambda a, b: jnp.linalg.pinv(a),
        lambda a, b: jnp.linalg.lstsq(a, b)[0],
        lambda a, b: jnp.linalg.norm(a),
        lambda a, b: jnp.linalg.cond(a),
        lambda a, b: jnp.linalg.matrix_power(a, 3),
        lambda a, b: jax.scipy.linalg.cho_solve(
            jax.scipy.linalg.cho_factor(a @ a.T + 5 * jnp.eye(5)), b
        ),
        lambda a, b: jax.scipy.linalg.solve_triangular(a, b, lower=True),
        lambda a, b: jnp.linalg.svd(a, compute_uv=False),
        lambda a, b: jnp.linalg.eigvalsh(a @ a.T),
    ],
)
def test_numpy_linalg(function):
    """Functions in `jax.numpy.linalg` that use only the supported primitives match JAX."""
    matrix = _general((5, 5), np.float64, 18)
    vector = _general((5,), np.float64, 19)
    with jax.enable_x64():
        expected = jax.jit(function)(matrix, vector)
        actual = ojx.jit(function)(matrix, vector)
    assert np.allclose(actual, expected, atol=1e-8)


def test_equinox_mlp_gradient():
    """The gradient of an Equinox MLP matches JAX."""
    model = eqx.nn.MLP(4, 2, 16, 2, key=jax.random.key(0))
    inputs = _general((4,), np.float32, 20)
    target = np.zeros(2, np.float32)

    def loss(model, inputs, target):
        return jnp.sum((model(inputs) - target) ** 2)

    expected = eqx.filter_jit(eqx.filter_value_and_grad(loss))(model, inputs, target)
    actual = ojx.filter_jit(eqx.filter_value_and_grad(loss))(model, inputs, target)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert np.allclose(actual_leaf, expected_leaf, atol=1e-5)
