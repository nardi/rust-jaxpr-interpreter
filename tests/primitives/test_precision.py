"""Tests for the `reduce_precision` primitive, compared against `jax.core.eval_jaxpr`."""

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("dtype, unsigned", [(np.float32, np.uint32), (np.float64, np.uint64)])
@pytest.mark.parametrize(
    "exponent_bits, mantissa_bits",
    [(5, 10), (8, 7), (4, 3), (8, 0), (2, 2), (1, 0), (8, 23), (11, 52), (11, 10), (5, 40)],
)
def test_reduce_precision_matches_jax_bit_for_bit(
    exponent_bits, mantissa_bits, dtype, unsigned, assert_matches_jax
):
    """The `reduce_precision` primitive returns the same bits as JAX for random bit patterns,
    which include NaN, infinities, subnormal values and both signs of zero."""
    generator = np.random.default_rng(0)
    top = 2 ** (8 * np.dtype(unsigned).itemsize)
    bits = generator.integers(0, top, 5000, dtype=unsigned)
    special = np.array([0, 1, top // 2, top // 2 + 1], dtype=unsigned)
    values = np.concatenate([bits, special]).view(dtype)
    assert_matches_jax(
        lambda x: jax.lax.reduce_precision(x, exponent_bits, mantissa_bits),
        values,
        enable_x64=True,
        exact=True,
    )


def test_reduce_precision_rounds_ties_to_even(assert_matches_jax):
    """The `reduce_precision` primitive rounds a tie to the even mantissa like JAX."""
    values = np.array([1.0 + 2.0**-11, 1.0 + 3 * 2.0**-11, 65519.0, 65520.0], dtype=np.float32)
    assert_matches_jax(lambda x: jax.lax.reduce_precision(x, 5, 10), values, exact=True)
