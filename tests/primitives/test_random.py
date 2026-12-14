"""Tests for the random number primitives, compared against `jax.jit`.

The interpreter evaluates the key primitives of JAX with a native Threefry-2x32 hash. The
results of integer and key outputs must be identical to the results of JAX. Floating point
outputs can differ by a few ULP, because they use transcendental functions. Each test runs
with both settings of `jax_threefry_partitionable`, because the settings create different bits.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx


@pytest.fixture(params=[True, False], ids=["partitionable", "sequential"])
def threefry_mode(request):
    """Run the test with one setting of `jax_threefry_partitionable`."""
    with jax.threefry_partitionable(request.param):
        yield request.param


def as_numpy(value):
    """Return the words of a key array, or the value as a NumPy array."""
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        return np.asarray(jax.random.key_data(value))
    return np.asarray(value)


def assert_same_as_jax(function, *args):
    """Assert that `ojx.jit` and `jax.jit` return the same values for `function`."""
    actual = jax.tree.leaves(ojx.jit(function)(*args))
    expected = jax.tree.leaves(jax.jit(function)(*args))
    assert len(actual) == len(expected)
    for actual_value, expected_value in zip(actual, expected, strict=True):
        assert actual_value.dtype == expected_value.dtype
        assert actual_value.shape == expected_value.shape
        is_key = jax.dtypes.issubdtype(actual_value.dtype, jax.dtypes.prng_key)
        if not is_key and np.issubdtype(actual_value.dtype, np.floating):
            np.testing.assert_allclose(actual_value, expected_value, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(as_numpy(actual_value), as_numpy(expected_value))


@pytest.mark.parametrize("seed", [0, 1, 42, 2**31 - 1])
def test_split_matches_jax(threefry_mode, seed):
    """`jax.random.split` returns the same keys as JAX."""
    assert_same_as_jax(lambda key: jax.random.split(key, 5), jax.random.key(seed))


def test_split_of_a_key_array_matches_jax(threefry_mode):
    """`jax.random.split` accepts an array of keys."""
    keys = jax.random.split(jax.random.key(3), 4)
    assert_same_as_jax(lambda keys: jax.vmap(jax.random.split)(keys), keys)


@pytest.mark.parametrize(
    "draw",
    [
        lambda key: jax.random.uniform(key, (7,)),
        lambda key: jax.random.uniform(key, (2, 3), minval=-1.0, maxval=2.0),
        lambda key: jax.random.normal(key, (3, 4)),
        lambda key: jax.random.randint(key, (6,), 0, 10),
        lambda key: jax.random.randint(key, (6,), -5, 5, dtype=np.int32),
        lambda key: jax.random.bernoulli(key, 0.3, (9,)),
        lambda key: jax.random.permutation(key, 8),
        lambda key: jax.random.categorical(key, jnp.arange(5.0), shape=(4,)),
        lambda key: jax.random.truncated_normal(key, -1.0, 2.0, (5,)),
        lambda key: jax.random.exponential(key, (4,)),
        lambda key: jax.random.gumbel(key, (4,)),
        lambda key: jax.random.laplace(key, (4,)),
        lambda key: jax.random.logistic(key, (4,)),
    ],
    ids=[
        "uniform",
        "uniform_range",
        "normal",
        "randint",
        "randint_negative",
        "bernoulli",
        "permutation",
        "categorical",
        "truncated_normal",
        "exponential",
        "gumbel",
        "laplace",
        "logistic",
    ],
)
def test_distribution_matches_jax(threefry_mode, draw):
    """The sampling functions return the same values as JAX for a typed key."""
    assert_same_as_jax(draw, jax.random.key(7))


@pytest.mark.parametrize("bit_width", [8, 16, 32, 64])
def test_bits_match_jax(threefry_mode, bit_width):
    """`jax.random.bits` returns the same bits as JAX for each width."""
    with jax.enable_x64():
        assert_same_as_jax(
            lambda key: jax.random.bits(key, (5,), dtype=np.dtype(f"uint{bit_width}")),
            jax.random.key(11),
        )


def test_fold_in_matches_jax(threefry_mode):
    """`jax.random.fold_in` returns the same key as JAX."""
    assert_same_as_jax(lambda key, data: jax.random.fold_in(key, data), jax.random.key(5), 12345)


def test_fold_in_of_a_key_array_matches_jax(threefry_mode):
    """`jax.random.fold_in` broadcasts the data against an array of keys."""
    keys = jax.random.split(jax.random.key(5), 3)
    data = jnp.arange(3, dtype=jnp.uint32)
    assert_same_as_jax(lambda keys, data: jax.vmap(jax.random.fold_in)(keys, data), keys, data)


def test_seed_from_a_traced_integer_matches_jax(threefry_mode):
    """`jax.random.key` with a traced seed returns the same key as JAX."""
    assert_same_as_jax(lambda seed: jax.random.uniform(jax.random.key(seed), (3,)), 42)


@pytest.mark.parametrize("seed", [-1, 2**40 + 3])
def test_seed_with_64_bits_matches_jax(threefry_mode, seed):
    """`jax.random.key` accepts a 64 bit seed in 64 bit mode."""
    with jax.enable_x64():
        assert_same_as_jax(lambda seed: jax.random.key_data(jax.random.key(seed)), np.int64(seed))


def test_legacy_key_matches_jax(threefry_mode):
    """A key from `jax.random.PRNGKey` is an array of `uint32`, and the drawn values are the same as
    in JAX."""
    assert_same_as_jax(
        lambda key: (jax.random.uniform(key, (3,)), jax.random.split(key)),
        jax.random.PRNGKey(9),
    )


def test_key_data_round_trip_matches_jax(threefry_mode):
    """`jax.random.key_data` and `jax.random.wrap_key_data` return the same words."""
    words = np.array([[1, 2], [3, 4]], dtype=np.uint32)
    assert_same_as_jax(
        lambda words: jax.random.key_data(jax.random.split(jax.random.wrap_key_data(words)[0])),
        words,
    )


def test_key_closed_over_by_the_function_matches_jax(threefry_mode):
    """A key that the function closes over is a constant of the Jaxpr."""
    key = jax.random.key(3)
    assert_same_as_jax(lambda x: x + jax.random.uniform(key, (3,)), jnp.ones(3))


def test_key_closed_over_by_a_loop_body_matches_jax(threefry_mode):
    """A key constant in the Jaxpr of a loop body is passed as key words."""
    key = jax.random.key(3)

    def function(x):
        def body(carry, _):
            return carry, jax.random.uniform(key) + carry

        return jax.lax.scan(body, x, None, length=3)

    assert_same_as_jax(function, 1.0)


def test_key_array_indexing_matches_jax(threefry_mode):
    """Static and dynamic indexing of a key array return the same keys as JAX."""
    keys = jax.random.split(jax.random.key(1), 6)

    def function(keys, index):
        return keys[2], keys[index], keys[1:4], keys[::2], keys[::-1]

    assert_same_as_jax(function, keys, 3)


def test_key_array_shape_operations_match_jax(threefry_mode):
    """Reshape, transpose, broadcast, concatenate and squeeze of key arrays match JAX."""
    keys = jax.random.split(jax.random.key(1), 6)

    def function(keys):
        matrix = keys.reshape(2, 3)
        return (
            matrix.T,
            jnp.broadcast_to(matrix[:, :1], (2, 4)),
            jnp.concatenate([keys, keys[:2]]),
            keys[:1].squeeze(0),
            keys[None, :],
        )

    assert_same_as_jax(function, keys)


def test_key_array_update_matches_jax(threefry_mode):
    """`dynamic_update_slice` and `select_n` on key arrays match JAX."""
    keys = jax.random.split(jax.random.key(1), 4)
    other = jax.random.split(jax.random.key(2), 4)

    def function(keys, other, index, flag):
        updated = jax.lax.dynamic_update_slice(keys, other[:2], (index,))
        selected = jnp.where(jnp.array([True, False, True, False]), keys, other)
        return updated, selected, jnp.where(flag, keys, other)

    assert_same_as_jax(function, keys, other, 1, True)


def test_keys_in_a_scan_match_jax(threefry_mode):
    """A scan can carry a key and scan over an array of keys."""

    def function(key):
        def carry_body(carry, _):
            carry, subkey = jax.random.split(carry)
            return carry, jax.random.uniform(subkey)

        final_key, values = jax.lax.scan(carry_body, key, None, length=4)
        keys = jax.random.split(final_key, 3)
        _, more = jax.lax.scan(lambda c, k: (c, jax.random.normal(k)), 0, keys)
        return final_key, values, more

    assert_same_as_jax(function, jax.random.key(0))


def test_keys_in_a_loop_match_jax(threefry_mode):
    """A `fori_loop`, a `while_loop` and a `cond` can use keys."""

    def function(key, flag):
        def body(index, state):
            key, total = state
            key, subkey = jax.random.split(key)
            return key, total + jax.random.uniform(subkey)

        key, total = jax.lax.fori_loop(0, 5, body, (key, 0.0))
        picked = jax.lax.cond(
            flag,
            lambda k: jax.random.uniform(k),
            lambda k: jax.random.normal(k),
            key,
        )
        return key, total, picked

    assert_same_as_jax(function, jax.random.key(0), True)


def test_vmap_over_keys_matches_jax(threefry_mode):
    """`jax.vmap` over an array of keys draws one sample for each key."""
    keys = jax.random.split(jax.random.key(0), 5)
    assert_same_as_jax(jax.vmap(lambda key: jax.random.normal(key, (3,))), keys)


def test_gradient_with_dropout_matches_jax(threefry_mode):
    """A gradient that contains random dropout masks matches JAX."""

    def loss(weights, key):
        mask = jax.random.bernoulli(key, 0.5, weights.shape)
        return jnp.sum(jnp.where(mask, weights**2, 0.0))

    assert_same_as_jax(jax.grad(loss), jnp.arange(6.0), jax.random.key(4))


def test_large_draw_matches_jax(threefry_mode):
    """A draw with many values uses many counters."""
    assert_same_as_jax(lambda key: jax.random.bits(key, (1000, 33)), jax.random.key(8))


def test_reference_evaluation_accepts_keys(threefry_mode, monkeypatch):
    """With `reference_evaluation`, a key crosses the boundary unchanged."""
    monkeypatch.setattr(ojx.config, "reference_evaluation", True)
    result = ojx.jit(lambda key: jax.random.split(key))(jax.random.key(0))
    np.testing.assert_array_equal(as_numpy(result), as_numpy(jax.random.split(jax.random.key(0))))
