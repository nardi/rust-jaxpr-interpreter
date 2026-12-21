"""Tests for the version dependent parts of JAX in `oxijax._compat`."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from oxijax import _compat


def test_normalize_parameters_adds_the_scan_counts_from_the_flat_trees():
    """JAX 0.11 and later describe the scan inputs in `ft_in`, which has no explicit counts."""
    constants = (None, None)
    carry = (None,)
    scanned = (None, None, None)
    parameters = {
        "length": 4,
        "ft_in": SimpleNamespace(unpack=lambda: (constants, carry, scanned)),
    }
    normalized = _compat.normalize_parameters("scan", parameters)
    assert normalized["num_consts"] == 2
    assert normalized["num_carry"] == 1
    assert normalized["length"] == 4
    assert "num_consts" not in parameters


def test_normalize_parameters_keeps_the_counts_that_the_primitive_has():
    """A `scan` with `num_consts` and the parameters of other primitives are not changed."""
    scan_parameters = {"num_consts": 1, "num_carry": 2}
    assert _compat.normalize_parameters("scan", scan_parameters) == scan_parameters
    assert _compat.normalize_parameters("add", {"axis": 1}) == {"axis": 1}


def test_normalize_parameters_of_a_traced_scan_contains_the_counts():
    """The counts that the function computes match the counts of the carry and the constants."""

    def f(constant, carry, scanned):
        return jax.lax.scan(lambda c, x: (c + x * constant, c), carry, scanned)

    equation = jax.make_jaxpr(f)(2.0, 1.0, jnp.ones(3)).jaxpr.eqns[0]
    normalized = _compat.normalize_parameters("scan", equation.params)
    assert (normalized["num_consts"], normalized["num_carry"]) == (1, 1)


def test_key_functions_describe_typed_keys():
    """The functions return the implementation name and the word shape of a Threefry key."""
    dtype = jax.random.key(0).dtype
    assert _compat.read_key_implementation_name(dtype) == "threefry2x32"
    assert _compat.read_key_word_shape(dtype) == (2,)
    assert _compat.find_key_word_shape(dtype) == (2,)
    assert _compat.find_key_word_shape(np.dtype(np.float32)) is None


def test_physical_shape_and_dtype_appends_the_words_of_a_key():
    """The physical type of an array of keys has one more axis, with `uint32` elements."""
    keys = jax.random.split(jax.random.key(0), 3)
    assert _compat.read_physical_shape_and_dtype(keys.aval) == ((3, 2), np.dtype(np.uint32))
    plain_aval = jax.make_jaxpr(lambda x: x)(np.zeros(4, np.float32)).jaxpr.invars[0].aval
    assert _compat.read_physical_shape_and_dtype(plain_aval) == ((4,), np.dtype(np.float32))


def test_custom_call_targets_contain_the_handlers_of_jaxlib():
    """The CPU registry contains a LAPACK handler after JAX has initialized its CPU backend."""
    jax.devices("cpu")
    assert "lapack_sgetrf_ffi" in _compat.read_custom_call_targets("cpu")


@pytest.mark.parametrize("seed", [0, 7])
def test_seed_and_split_words_match_the_functions_of_jax(seed):
    """The words that the functions return are the words of the keys that JAX creates."""
    key = jax.random.key(seed)
    implementation = _compat.read_key_implementation(key.dtype)
    words = _compat.create_seed_words(np.uint32(seed), implementation)
    np.testing.assert_array_equal(words, jax.random.key_data(key))
    split = _compat.split_words(key.dtype, words, 0, (2,))
    np.testing.assert_array_equal(split, jax.random.key_data(jax.random.split(key)))
    folded = _compat.fold_in_words(key.dtype, words, np.uint32(3), ())
    np.testing.assert_array_equal(folded, jax.random.key_data(jax.random.fold_in(key, 3)))
    bits = _compat.draw_bits_words(key.dtype, words, 0, 32, (4,))
    np.testing.assert_array_equal(bits, jax.random.bits(key, (4,)))


def test_draw_bits_words_rejects_several_streams():
    """Only one stream of bits is supported."""
    key = jax.random.key(0)
    with pytest.raises(NotImplementedError, match="several streams"):
        _compat.draw_bits_words(key.dtype, jax.random.key_data(key), 0, 32, (4,), num_streams=2)


def test_normalize_parameters_closes_the_jaxpr_of_a_composite():
    """A `composite` with an open Jaxpr in `call_jaxpr` receives a closed Jaxpr in `jaxpr`."""
    open_jaxpr = jax.make_jaxpr(lambda x: x * 2)(np.float32(1)).jaxpr
    normalized = _compat.normalize_parameters("composite", {"call_jaxpr": open_jaxpr})
    assert isinstance(normalized["jaxpr"], jax.extend.core.ClosedJaxpr)
    assert len(normalized["jaxpr"].jaxpr.eqns) == len(open_jaxpr.eqns) == 1
    closed = {"jaxpr": jax.make_jaxpr(lambda x: x)(np.float32(1))}
    assert _compat.normalize_parameters("composite", closed) == closed
