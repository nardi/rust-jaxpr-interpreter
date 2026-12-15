"""Tests for the lowering of key arrays in `oxijax._keys`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx
from oxijax._keys import KEY_LOWERED_PRIMITIVES, is_key_dtype, lower_key_equation


def find_equation(function, *arguments, name):
    """Return the first equation of the Jaxpr of `function` that uses the primitive `name`."""
    jaxpr = jax.make_jaxpr(function)(*arguments)
    return next(equation for equation in jaxpr.jaxpr.eqns if equation.primitive.name == name)


def test_is_key_dtype_recognizes_only_keys():
    """Only the dtype of a typed key is a key dtype."""
    assert is_key_dtype(jax.random.key(0).dtype)
    assert not is_key_dtype(np.dtype(np.uint32))
    assert not is_key_dtype(None)


def test_lowered_primitives_are_unique_and_contain_the_key_operations():
    """Each primitive name appears once, and the tuple names the primitives that create keys."""
    assert len(set(KEY_LOWERED_PRIMITIVES)) == len(KEY_LOWERED_PRIMITIVES)
    assert {"random_seed", "random_split", "random_fold_in", "random_bits"} <= set(
        KEY_LOWERED_PRIMITIVES
    )


def test_slice_of_keys_lowers_to_a_slice_of_words():
    """The lowered `slice` keeps the trailing axis of the words whole."""
    keys = jax.random.split(jax.random.key(0), 6)
    equation = find_equation(lambda keys: keys[1:4:2], keys, name="slice")
    lowered = lower_key_equation(equation)
    (input_variable,) = lowered.jaxpr.invars
    assert input_variable.aval.shape == (6, 2)
    assert input_variable.aval.dtype == np.uint32
    (result,) = ojx.eval_jaxpr(lowered.jaxpr, lowered.consts, np.asarray(jax.random.key_data(keys)))
    np.testing.assert_array_equal(result, np.asarray(jax.random.key_data(keys[1:4:2])))


def test_primitive_without_a_rule_raises():
    """A primitive without a rule for key arrays raises `NotImplementedError`."""
    keys = jax.random.split(jax.random.key(0), 4)
    equation = find_equation(lambda keys: keys[jnp.array([0, 2])], keys, name="gather")
    with pytest.raises(NotImplementedError, match="`gather` is not supported for key arrays"):
        lower_key_equation(equation)
    with pytest.raises(NotImplementedError, match="is not supported for key arrays"):
        ojx.jit(lambda keys: keys[jnp.array([0, 2])])(keys)


def test_key_of_another_implementation_raises():
    """A key with another implementation than Threefry raises `NotImplementedError`."""
    key = jax.random.key(0, impl="rbg")
    with pytest.raises(NotImplementedError, match="`rbg` is not supported"):
        ojx.jit(jax.random.split)(key)


def test_dynamic_slice_of_a_key_array_without_indices():
    """A `dynamic_slice` of a single key has no indices, so the lowering adds a zero index."""
    key = jax.random.key(0)
    equation = find_equation(
        lambda key: jax.lax.dynamic_slice(key[None], (0,), (1,)), key, name="dynamic_slice"
    )
    lowered = lower_key_equation(equation)
    assert lowered.jaxpr.eqns[0].primitive.name == "dynamic_slice"
