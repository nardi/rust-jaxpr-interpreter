"""Tests for the primitives `hessenberg`, `tridiagonal`, `tridiagonal_solve`, `schur` and `eig`.

The first three primitives have a unique result, so they are compared with JAX. The result of
the other two primitives depends on the algorithm, so the tests check the defining properties.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.lax import linalg

import oxijax as ojx

FLOAT_DTYPES = [np.float32, np.float64]
SHAPES = [(1, 1), (2, 2), (5, 5), (3, 6, 6), (2, 1, 4, 4)]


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


def _run(function, *operands):
    """Return the results of oxijax and JAX for a function, evaluated in double precision."""
    with jax.enable_x64():
        return ojx.jit(function)(*operands), jax.jit(function)(*operands)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_hessenberg(dtype, shape, assert_matches_jax):
    """The `hessenberg` primitive matches JAX."""
    assert_matches_jax(
        linalg.hessenberg,
        _random(shape, dtype, 0),
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype),
    )


def test_hessenberg_reconstructs_the_operand():
    """The reduced matrix and the basis of `hessenberg` reconstruct the operand."""
    matrix = _random((3, 7, 7), np.float64, 1)
    with jax.enable_x64():
        reduced, basis = ojx.jit(lambda x: jax.scipy.linalg.hessenberg(x, calc_q=True))(matrix)
    reduced, basis = np.asarray(reduced), np.asarray(basis)
    assert not np.tril(reduced, -2).any()
    assert np.allclose(basis @ reduced @ basis.swapaxes(-1, -2), matrix)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("lower", [True, False])
def test_tridiagonal(dtype, shape, lower, assert_matches_jax):
    """The `tridiagonal` primitive matches JAX and reads only one triangle."""
    matrix = _random(shape, dtype, 2)
    assert_matches_jax(
        lambda x: linalg.tridiagonal(x, lower=lower),
        matrix,
        enable_x64=True,
        absolute_tolerance=_tolerance(dtype) * 10,
    )


@pytest.mark.parametrize("lower", [True, False])
def test_tridiagonal_reconstructs_the_operand(lower):
    """The diagonals of `tridiagonal` are the diagonals of an orthogonal similarity transform."""
    matrix = _random((6, 6), np.float64, 3)
    matrix = matrix + matrix.T
    _, diagonal, off_diagonal, _ = ojx.jit(lambda x: linalg.tridiagonal(x, lower=lower))(matrix)
    tridiagonal = np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    assert np.allclose(np.linalg.eigvalsh(tridiagonal), np.linalg.eigvalsh(matrix))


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


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (5, 5), (3, 6, 6), (2, 0, 0), (30, 30)])
def test_schur(dtype, shape):
    """The matrices of `schur` reconstruct the operand and have the Schur structure."""
    matrix = _random(shape, dtype, 4)
    tolerance = _tolerance(dtype) * 10
    triangular, vectors = ojx.jit(jax.scipy.linalg.schur)(matrix)
    triangular, vectors = np.asarray(triangular), np.asarray(vectors)
    assert triangular.dtype == dtype
    size = shape[-1]
    assert np.allclose(vectors @ triangular @ vectors.swapaxes(-1, -2), matrix, atol=tolerance)
    assert np.allclose(vectors @ vectors.swapaxes(-1, -2), np.eye(size), atol=tolerance)
    assert not np.tril(triangular, -2).any()
    # A nonzero element on the first subdiagonal belongs to a block of complex eigenvalues.
    # The block has equal diagonal elements and off-diagonal elements with opposite signs.
    flat = triangular.reshape(-1, size, size) if size else []
    for quasi_triangular in flat:
        for row in np.flatnonzero(np.diagonal(quasi_triangular, -1)):
            block = quasi_triangular[row : row + 2, row : row + 2]
            assert block[0, 0] == block[1, 1]
            assert block[0, 1] * block[1, 0] < 0
    assert np.allclose(
        np.sort_complex(np.linalg.eigvals(triangular)),
        np.sort_complex(np.linalg.eigvals(matrix.astype(triangular.dtype))),
        atol=tolerance * 10,
    )


@pytest.mark.parametrize("seed", [268, 278, 288])
def test_schur_with_deflation_during_a_sweep(seed):
    """A sweep that deflates a block before its last step does not produce NaN values."""
    matrix = np.random.default_rng(seed).normal(size=(60, 60))
    with jax.enable_x64():
        triangular, vectors = ojx.jit(jax.scipy.linalg.schur)(matrix)
    triangular, vectors = np.asarray(triangular), np.asarray(vectors)
    assert triangular.dtype == np.float64
    assert np.allclose(vectors @ triangular @ vectors.T, matrix, atol=1e-10)


def test_schur_of_special_matrices():
    """The `schur` primitive handles matrices that are triangular, nilpotent or permutations."""
    for matrix in [
        np.triu(_random((5, 5), np.float64, 5)),
        np.eye(4),
        np.zeros((3, 3)),
        np.roll(np.eye(6), 1, axis=0),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
        np.array([[1.0, 2.0], [0.0, 1.0]]),
        np.array([[0.0, 3.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [3.0, 0.0]]),
    ]:
        triangular, vectors = ojx.jit(jax.scipy.linalg.schur)(matrix)
        assert np.allclose(vectors @ triangular @ vectors.T, matrix, atol=1e-12)


def test_schur_with_almost_deflated_subdiagonal():
    """A subdiagonal element that is slightly larger than the deflation limit does not
    disturb the decomposition."""
    rng = np.random.default_rng(16)
    for size in (4, 7):
        for position in range(1, size):
            for magnitude in (1e-12, 1e-15, 1e-17):
                matrix = np.triu(rng.normal(size=(size, size)), -1)
                matrix[position, position - 1] = magnitude
                triangular, vectors = ojx.jit(jax.scipy.linalg.schur)(matrix)
                assert np.allclose(vectors @ triangular @ vectors.T, matrix, atol=1e-12)


def test_schur_without_vectors():
    """The `schur` primitive returns only the matrix `T` if `compute_schur_vectors` is false."""
    matrix = _random((4, 4), np.float64, 6)
    (triangular,), (reference,) = _run(
        lambda x: linalg.schur(x, compute_schur_vectors=False), matrix
    )
    assert np.allclose(
        np.sort_complex(np.linalg.eigvals(np.asarray(triangular))),
        np.sort_complex(np.linalg.eigvals(np.asarray(reference))),
    )


def test_schur_of_non_finite_matrix():
    """A matrix with a non-finite element gives NaN for that matrix only."""
    matrices = _random((2, 3, 3), np.float64, 7)
    matrices[0, 1, 1] = np.nan
    triangular, vectors = ojx.jit(jax.scipy.linalg.schur)(matrices)
    assert np.isnan(triangular[0]).all() and np.isnan(vectors[0]).all()
    assert np.isfinite(triangular[1]).all() and np.isfinite(vectors[1]).all()


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (5, 5), (3, 6, 6), (2, 0, 0), (30, 30)])
def test_eig(dtype, shape):
    """The eigenvalues of `eig` match JAX, and the eigenvectors satisfy their definition."""
    matrix = _random(shape, dtype, 8)
    tolerance = _tolerance(dtype) * 10
    size = shape[-1]

    def decompose(x):
        return linalg.eig(x, compute_left_eigenvectors=True, compute_right_eigenvectors=True)

    with jax.enable_x64():
        values, left, right = (np.asarray(array) for array in ojx.jit(decompose)(matrix))
        reference = np.asarray(
            jax.jit(lambda x: linalg.eig(x, compute_left_eigenvectors=False)[0])(matrix)
        )
    assert values.dtype == np.result_type(dtype, np.complex64)
    assert np.allclose(np.sort_complex(values), np.sort_complex(reference), atol=tolerance), (
        "The eigenvalues differ."
    )
    assert np.allclose(matrix @ right, right * values[..., None, :], atol=tolerance)
    left_adjoint = np.conj(left).swapaxes(-1, -2)
    assert np.allclose(left_adjoint @ matrix, values[..., :, None] * left_adjoint, atol=tolerance)
    for vectors in (left, right) if size else ():
        assert np.allclose(np.linalg.norm(vectors, axis=-2), 1.0, atol=tolerance)
        # The element with the largest magnitude of each vector is real.
        positions = np.abs(vectors).argmax(axis=-2)
        largest = np.take_along_axis(vectors, positions[..., None, :], axis=-2)
        assert np.allclose(largest.imag, 0.0, atol=tolerance)


def test_eig_output_selection():
    """The `eig` primitive returns only the requested eigenvectors."""
    matrix = _random((4, 4), np.float64, 9)
    for left, right in [(False, False), (True, False), (False, True)]:
        outputs = ojx.jit(
            functools.partial(
                linalg.eig, compute_left_eigenvectors=left, compute_right_eigenvectors=right
            )
        )(matrix)
        assert len(outputs) == 1 + left + right


def test_eig_of_special_matrices():
    """The `eig` primitive handles symmetric, triangular and defective matrices."""
    for matrix in [
        np.eye(3),
        np.triu(_random((4, 4), np.float64, 10)),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
        np.array([[1.0, 1.0], [0.0, 1.0]]),
    ]:
        values, right = ojx.jit(lambda x: linalg.eig(x, compute_left_eigenvectors=False))(matrix)
        assert np.allclose(matrix @ right, right * values, atol=1e-7)


def test_eig_of_non_finite_matrix():
    """A matrix with a non-finite element gives NaN for that matrix only."""
    matrices = _random((2, 3, 3), np.float64, 11)
    matrices[1, 0, 2] = np.inf
    values, left, right = ojx.jit(linalg.eig)(matrices)
    assert np.isfinite(values[0]).all() and np.isfinite(right[0]).all()
    assert np.isnan(values[1]).all() and np.isnan(left[1]).all() and np.isnan(right[1]).all()


def test_schur_with_a_selection_runs_with_xla():
    """A Schur decomposition with a `select_callable` runs with XLA."""
    pytest.importorskip("cyxla")
    matrix = _random((4, 4), np.float64, 12)

    def function(x):
        return linalg.schur(x, select_callable=lambda value: value.real < 0)

    for actual, expected in zip(ojx.jit(function)(matrix), jax.jit(function)(matrix), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_decompositions_reject_unsupported_parameters():
    """Parameters that oxijax and XLA do not support raise a `NotImplementedError`."""
    matrix = _random((4, 4), np.float64, 12)
    with pytest.raises(NotImplementedError, match="sort_eig_vals"):
        ojx.jit(lambda x: linalg.schur(x, sort_eig_vals=True, select_callable=None))(matrix)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: linalg.eig(x, compute_left_eigenvectors=False),
        linalg.schur,
        linalg.hessenberg,
        linalg.tridiagonal,
    ],
)
def test_decompositions_reject_complex_operands(function):
    """The decompositions of general matrices support only real operands."""
    matrix = _random((3, 3), np.float64, 13) + 1j * _random((3, 3), np.float64, 14)
    with pytest.raises(TypeError, match="not supported for dtype"):
        ojx.jit(function)(matrix)


def test_jax_scipy_functions():
    """The functions of `jax.scipy.linalg` that use the primitives run."""
    matrix = jnp.asarray(_random((5, 5), np.float64, 15))
    assert np.allclose(ojx.jit(jnp.linalg.eigvals)(matrix), jnp.linalg.eigvals(matrix))
    reduced, basis = ojx.jit(lambda x: jax.scipy.linalg.hessenberg(x, calc_q=True))(matrix)
    assert np.allclose(basis @ reduced @ basis.T, matrix)
