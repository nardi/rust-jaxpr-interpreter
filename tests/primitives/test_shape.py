"""Tests for the shape primitives, compared against `jax.core.eval_jaxpr`."""

import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize(
    "f, x",
    [
        # The broadcast of a row vector against a column vector uses `broadcast_in_dim` for both.
        (lambda a: jnp.broadcast_to(a, (3, 4)), np.arange(4, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([5.0], dtype=np.float32)),
        (lambda a: a[:, None] + a[None, :], np.arange(3, dtype=np.float32)),
        (lambda a: jnp.broadcast_to(a, (2, 3)), np.array([True, False, True])),
    ],
)
def test_broadcast_in_dim(f, x, assert_matches_jax):
    """The `broadcast_in_dim` primitive matches JAX for broadcasts and outer sums."""
    assert_matches_jax(f, x)
