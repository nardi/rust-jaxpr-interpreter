"""Demonstrations of the steps that `jit` and `filter_jit` share."""

import jax
import jax.numpy as jnp
import numpy as np

from oxijax.tracing import (
    MAXIMUM_CACHED_TRACES,
    TraceCache,
    TracedComputation,
    compute_signature,
    contains_tracer,
    create_traced_computation,
)


class TestSignature:
    """`compute_signature` identifies the trace for a list of leaves."""

    def test_same_abstract_values(self) -> None:
        """Arrays with the same dtype and shape have the same signature."""
        first = compute_signature([np.zeros(3, dtype=np.float32)])
        second = compute_signature([np.ones(3, dtype=np.float32)])
        assert first == second
        assert hash(first) == hash(second)

    def test_different_abstract_values(self) -> None:
        """Values with a different shape, dtype or weak type have different signatures.

        A Python `float` has a weak type, so it does not share a trace with a `float32`
        array.
        """
        signatures = {
            compute_signature([np.zeros(3, dtype=np.float32)]),
            compute_signature([np.zeros(4, dtype=np.float32)]),
            compute_signature([np.zeros(3, dtype=np.int32)]),
            compute_signature([np.float32(1.0)]),
            compute_signature([1.0]),
        }
        assert len(signatures) == 5

    def test_numpy_and_jax_arrays_with_equal_abstract_values(self) -> None:
        """A NumPy array and a JAX array with the same shape and dtype share a signature."""
        assert compute_signature([np.zeros(3, dtype=np.float32)]) == compute_signature(
            [jnp.zeros(3, dtype=jnp.float32)]
        )

    def test_numpy_dtype_without_x64(self) -> None:
        """A `float64` NumPy array has the signature of a `float32` array when x64 is off."""
        assert compute_signature([np.zeros(3, dtype=np.float64)]) == compute_signature(
            [np.zeros(3, dtype=np.float32)]
        )

    def test_x64_setting(self) -> None:
        """The `jax_enable_x64` setting is part of the signature."""
        leaves = [np.zeros(3, dtype=np.float32)]
        with jax.enable_x64():
            signature_x64 = compute_signature(leaves)
        assert signature_x64 != compute_signature(leaves)


def test_contains_tracer() -> None:
    """A tracer is found among the leaves inside a JAX transformation."""
    assert not contains_tracer([np.zeros(3), 1.0])
    found: list[bool] = []

    def record(x: jax.Array) -> jax.Array:
        found.append(contains_tracer([x]))
        return x.sum()

    jax.grad(record)(jnp.ones(3))
    assert found == [True]


def test_traced_computation() -> None:
    """A `TracedComputation` casts the leaves and returns the outputs in their pytree.

    Without 64 bit mode, the trace expects `float32`, so a `float64` leaf is cast.
    """
    traced = jax.jit(lambda x: {"double": x * 2.0}).trace(np.zeros(2, dtype=np.float32))
    computation = create_traced_computation(traced)
    assert isinstance(computation, TracedComputation)
    outputs = computation.evaluate([np.array([1.0, 2.0])])
    assert outputs["double"].dtype == np.float32
    np.testing.assert_allclose(outputs["double"], [2.0, 4.0])


class TestTraceCache:
    """`TraceCache` removes the least recently used entry when it is full."""

    def test_get_returns_the_stored_value(self) -> None:
        """A missing key returns `None`, and a stored key returns its value."""
        cache: TraceCache[int] = TraceCache()
        assert cache.get("key") is None
        cache.put("key", 1)
        assert cache.get("key") == 1
        cache.clear()
        assert cache.get("key") is None

    def test_least_recently_used_entry_is_removed(self) -> None:
        """A `get` marks an entry as used, so the next oldest entry is removed first."""
        cache: TraceCache[int] = TraceCache()
        for number in range(MAXIMUM_CACHED_TRACES):
            cache.put(number, number)
        assert cache.get(0) == 0
        cache.put(-1, -1)
        assert cache.get(0) == 0
        assert cache.get(1) is None
        assert cache.get(2) == 2
