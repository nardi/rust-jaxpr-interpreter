"""Tests for the `ffi_call` primitive, which calls the native handlers of the typed XLA FFI.

The handlers are the LAPACK functions in `jaxlib`, which use column-major layouts, aliases from
an input to an output and attributes.
"""

import ctypes

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import ffi as jax_ffi
from jax._src.lib import lapack

import oxijax as ojx
from oxijax import _ffi


def _getrf(matrix, *, target_name="lapack_sgetrf_ffi"):
    """Compute the LU decomposition in place, like the lowering of `jax.lax.linalg.lu`."""
    # The handler needs the initialization that `jax.lax.linalg.lu` performs on a lowering.
    lapack.prepare_lapack_call("getrf_ffi", np.float32)
    rows, columns = matrix.shape
    return jax.ffi.ffi_call(
        target_name,
        (
            jax.ShapeDtypeStruct(matrix.shape, matrix.dtype),
            jax.ShapeDtypeStruct((min(rows, columns),), np.int32),
            jax.ShapeDtypeStruct((), np.int32),
        ),
        input_layouts=[(0, 1)],
        output_layouts=[(0, 1), None, None],
        input_output_aliases={0: 0},
    )(matrix)


def _syevd(matrix):
    """Compute the eigenvalues and eigenvectors, which passes two scalar attributes."""
    lapack.prepare_lapack_call("syevd_ffi", np.float32)
    size = matrix.shape[0]
    return jax.ffi.ffi_call(
        "lapack_ssyevd_ffi",
        (
            jax.ShapeDtypeStruct(matrix.shape, matrix.dtype),
            jax.ShapeDtypeStruct((size,), matrix.dtype),
            jax.ShapeDtypeStruct((), np.int32),
        ),
        input_layouts=[(0, 1)],
        output_layouts=[(0, 1), None, None],
        input_output_aliases={0: 0},
    )(matrix, mode=np.uint8(ord("V")), uplo=np.uint8(ord("L")))


def test_column_major_layouts_and_alias():
    """A handler that needs column-major arrays and an alias returns the results of JAX."""
    matrix = jnp.asarray(np.random.default_rng(0).normal(size=(4, 4)), dtype=np.float32)
    expected = jax.jit(_getrf)(matrix)
    actual = ojx.jit(_getrf)(matrix)
    for actual_array, expected_array in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_array, expected_array)


def test_rectangular_matrix():
    """A matrix that is not square has a pivot for each of the smaller axis."""
    matrix = jnp.asarray(np.random.default_rng(1).normal(size=(5, 3)), dtype=np.float32)
    expected = jax.jit(_getrf)(matrix)
    actual = ojx.jit(_getrf)(matrix)
    for actual_array, expected_array in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_array, expected_array)


def test_alias_does_not_change_the_input():
    """The interpreter copies the aliased input, so the caller keeps its array."""
    matrix = np.random.default_rng(2).normal(size=(3, 3)).astype(np.float32)
    original = matrix.copy()
    ojx.jit(_getrf)(matrix)
    np.testing.assert_array_equal(matrix, original)


def test_scalar_attributes():
    """A handler receives the attributes that are NumPy scalars."""
    generator = np.random.default_rng(3)
    matrix = generator.normal(size=(4, 4)).astype(np.float32)
    matrix = matrix + matrix.T
    expected = jax.jit(_syevd)(matrix)
    actual = ojx.jit(_syevd)(matrix)
    for actual_array, expected_array in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_array, expected_array)


def test_handler_error():
    """An error that the handler returns raises a `ValueError` that names the target."""

    def f(matrix):
        # An int32 matrix is not valid for the handler of float32 matrices.
        return _getrf(matrix, target_name="lapack_sgetrf_ffi")

    with pytest.raises(ValueError, match="lapack_sgetrf_ffi"):
        ojx.jit(f)(np.zeros((3, 3), np.int32))


def test_unregistered_target():
    """A target that no library registered raises a `ValueError`."""

    def f(x):
        return jax.ffi.ffi_call("oxijax_missing_target", jax.ShapeDtypeStruct(x.shape, x.dtype))(x)

    with pytest.raises(ValueError, match="oxijax_missing_target"):
        ojx.jit(f)(jnp.ones(3))


def test_legacy_api_version():
    """An API version other than 4 raises a `NotImplementedError`."""

    def f(x):
        return jax.ffi.ffi_call(
            "lapack_sgetrf_ffi", jax.ShapeDtypeStruct(x.shape, x.dtype), custom_call_api_version=2
        )(x)

    with pytest.raises(NotImplementedError, match="version 2"):
        ojx.jit(f)(jnp.ones(3))


def _replace_capsule(monkeypatch, replacement):
    """Make the lookup of handlers return `replacement` for each target."""
    monkeypatch.setattr(_ffi, "find_handler_capsule", lambda target_name: replacement)


def test_capsule_with_the_name_of_handlers(monkeypatch):
    """A capsule that has the name `xla._CUSTOM_CALL_TARGET` contains a handler."""
    original = _ffi.find_handler_capsule("lapack_sgetrf_ffi")
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    named = new_capsule(get_pointer(original, None), b"xla._CUSTOM_CALL_TARGET", None)
    _replace_capsule(monkeypatch, named)
    matrix = np.random.default_rng(4).normal(size=(3, 3)).astype(np.float32)
    expected = jax.jit(_getrf)(matrix)
    actual = ojx.jit(_getrf)(matrix)
    np.testing.assert_array_equal(actual[0], expected[0])


def test_capsule_with_another_name(monkeypatch):
    """A capsule with a name other than the name of handlers raises a `TypeError`."""
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    _replace_capsule(monkeypatch, new_capsule(1, b"other", None))
    with pytest.raises(TypeError, match="other"):
        ojx.jit(_getrf)(np.zeros((3, 3), np.float32))


def test_object_that_is_not_a_capsule(monkeypatch):
    """A lookup that does not return a capsule raises a `TypeError`."""
    _replace_capsule(monkeypatch, object())
    with pytest.raises(TypeError):
        ojx.jit(_getrf)(np.zeros((3, 3), np.float32))


def _bind(**changes):
    """Return a function that binds an `ffi_call` equation with parameters that `changes` replace.

    The parameters of `jax.ffi.ffi_call` are valid, so a test that needs an invalid combination
    binds the primitive directly.
    """

    def function(x):
        aval = jax.core.ShapedArray(x.shape, x.dtype)
        parameters = {
            "target_name": "lapack_sgetrf_ffi",
            "attributes": (),
            "result_avals": (aval,),
            "input_layouts": ((1, 0),),
            "output_layouts": ((1, 0),),
            "input_output_aliases": (),
            "has_side_effect": False,
            "custom_call_api_version": 4,
            "legacy_backend_config": None,
            "vmap_method": None,
        }
        parameters.update(changes)
        return jax_ffi.ffi_call_p.bind(x, **parameters)

    return function


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_layouts": ((0, 0),)}, "not a permutation"),
        ({"output_layouts": ()}, "0 output layouts for 1 results"),
        ({"output_layouts": ((0,),)}, "for a result with 2 axes"),
        ({"input_output_aliases": ((1, 0),)}, "aliases the input 1 to the output 0"),
    ],
)
def test_parameters_that_do_not_match(changes, message):
    """The parameters of an equation must be consistent."""
    with pytest.raises(ValueError, match=message):
        ojx.jit(_bind(**changes))(np.zeros((2, 2), np.float32))
