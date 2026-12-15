"""Tests for the XLA fallback, which runs primitives without a native implementation with `cyxla`.

The tests are skipped when `cyxla` is not installed.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse

import oxijax as ojx
from oxijax import _xla

pytest.importorskip("cyxla")


def _create_equation(function, *arguments):
    """Return the only equation in the Jaxpr of a function."""
    (equation,) = jax.make_jaxpr(function)(*arguments).jaxpr.eqns
    return equation


def test_sort_of_sparse_indices_runs_with_xla():
    """The primitive `bcoo_sort_indices` has no native implementation and runs with XLA."""
    indices = jnp.array([[2], [0], [1]])
    data = jnp.array([1.0, 2.0, 3.0])
    matrix = sparse.BCOO((data, indices), shape=(4,))

    def function(matrix):
        return matrix.sort_indices().todense()

    np.testing.assert_allclose(ojx.jit(function)(matrix), jax.jit(function)(matrix))


def test_transpose_of_sparse_matrix_runs_with_xla():
    """The primitive `bcoo_transpose` runs with XLA and returns the same values as JAX."""
    dense = jnp.arange(12.0).reshape(3, 4)

    def function(dense):
        return sparse.BCOO.fromdense(dense, nse=12).T.todense()

    np.testing.assert_allclose(ojx.jit(function)(dense), jax.jit(function)(dense))


def test_compiled_equation_describes_the_inputs():
    """The compiled equation contains the PJRT element type of each input."""
    equation = _create_equation(jnp.sin, jnp.ones((2, 3), np.float32))
    compiled = _xla.compile_equation(equation)
    assert isinstance(compiled, _xla.CompiledEquation)
    assert compiled.input_codes == (11,)
    assert compiled.handle != 0


def test_unknown_executable_layout_raises(monkeypatch):
    """A `cyxla` version with another `Executable` layout raises `NotImplementedError`."""
    monkeypatch.setattr(_xla, "EXECUTABLE_SIZE", 0)
    equation = _create_equation(jnp.sin, jnp.ones(3, np.float32))
    with pytest.raises(NotImplementedError, match="`Executable` layout"):
        _xla.compile_equation(equation)


def test_equation_with_many_inputs_raises(monkeypatch):
    """An equation with more inputs than `cyxla` supports raises `NotImplementedError`."""
    monkeypatch.setattr(_xla, "MAXIMUM_INPUTS", 0)
    equation = _create_equation(jnp.sin, jnp.ones(3, np.float32))
    with pytest.raises(NotImplementedError, match="at most 0 inputs"):
        _xla.compile_equation(equation)


def test_equation_with_other_types_raises():
    """A 64-bit equation that is compiled while `jax_enable_x64` is off raises an error."""
    with jax.enable_x64(True):
        equation = _create_equation(jnp.sin, jnp.ones(3, np.float64))
    with pytest.raises(NotImplementedError, match="other types than the equation"):
        _xla.compile_equation(equation)


def test_failed_fallback_adds_a_note():
    """The error for an unsupported primitive has a note with the error of the fallback."""
    primitive = jax.extend.core.Primitive("self_binding_xla_example")
    primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    with pytest.raises(NotImplementedError) as error:
        ojx.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, np.ones(3))
    assert any("The XLA program for the primitive failed" in note for note in error.value.__notes__)


def test_missing_cyxla_adds_a_note(monkeypatch):
    """The note of the failed fallback names the missing module when `cyxla` is not installed."""
    monkeypatch.setitem(sys.modules, "cyxla", None)
    primitive = jax.extend.core.Primitive("self_binding_missing_example")
    primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    jaxpr = jax.make_jaxpr(primitive.bind)(jnp.ones(3))
    with pytest.raises(NotImplementedError) as error:
        ojx.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, np.ones(3))
    assert any("ModuleNotFoundError" in note for note in error.value.__notes__)
