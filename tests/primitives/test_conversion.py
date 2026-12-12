"""Tests for the `convert_element_type` primitive, compared against `jax.core.eval_jaxpr`."""

import numpy as np
import pytest


@pytest.mark.parametrize(
    "source, target",
    [
        (np.array([0, 1, -3, 5], dtype=np.int32), np.float32),
        (np.array([0, 1, -3, 5], dtype=np.int32), np.int64),
        (np.array([0, 1, -3, 5], dtype=np.int32), np.bool_),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.int32),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.float64),
        (np.array([0.0, 1.5, -3.2, 5.0], dtype=np.float32), np.bool_),
        (np.array([True, False, True], dtype=np.bool_), np.int32),
        (np.array([True, False, True], dtype=np.bool_), np.float32),
    ],
)
def test_convert_element_type(source, target, assert_matches_jax):
    """The `convert_element_type` primitive matches JAX for each dtype pair."""
    enable_x64 = target in (np.int64, np.float64) or source.dtype in (
        np.int64,
        np.float64,
    )
    assert_matches_jax(lambda x: x.astype(target), source, enable_x64=enable_x64)
