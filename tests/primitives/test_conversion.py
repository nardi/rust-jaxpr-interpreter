"""Tests for the `convert_element_type` and `bitcast_convert_type` primitives, compared against
`jax.core.eval_jaxpr`.

The `bitcast_convert_type` tests compare the bytes of the results, so that NaN payloads and the
sign of each zero are checked as well.
"""

import contextlib

import jax
import numpy as np
import pytest
from jax import lax

import oxijax as ojx

NUMERIC_DTYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float32,
    np.float64,
]
"""The numeric dtypes that the tests use."""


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


def needs_x64(dtype):
    """Return whether `dtype` is 64 bits wide, so that JAX needs 64 bit mode for it."""
    return np.dtype(dtype).itemsize == 8


def random_bits_array(source, target):
    """Return a random array of dtype `source` with random bit patterns.

    The last axis has the length that a bitcast to `target` needs. A larger target item size
    needs an axis of that many source elements, so the shape is `(3, ratio)`.
    """
    source_size = np.dtype(source).itemsize
    target_size = np.dtype(target).itemsize
    shape = (3, target_size // source_size) if target_size > source_size else (3, 2)
    generator = np.random.default_rng(0)
    raw = generator.integers(0, 256, size=int(np.prod(shape)) * source_size, dtype=np.uint8)
    return raw.view(source).reshape(shape)


def assert_bytes_match_jax(function, argument, enable_x64):
    """Assert that oxijax returns the same dtype, shape and bytes as JAX for `function`."""
    context = jax.enable_x64() if enable_x64 else contextlib.nullcontext()
    with context:
        closed_jaxpr = jax.make_jaxpr(function)(argument)
        reference = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, argument)
    actual = ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, argument)

    assert len(actual) == len(reference) == 1
    actual_array = np.asarray(actual[0])
    reference_array = np.asarray(reference[0])
    assert actual_array.dtype == reference_array.dtype
    assert actual_array.shape == reference_array.shape
    assert actual_array.tobytes() == reference_array.tobytes()


@pytest.mark.parametrize("target", NUMERIC_DTYPES, ids=lambda dtype: np.dtype(dtype).name)
@pytest.mark.parametrize("source", NUMERIC_DTYPES, ids=lambda dtype: np.dtype(dtype).name)
def test_bitcast_convert_type_matches_jax_bytes(source, target):
    """The `bitcast_convert_type` primitive matches JAX for each pair of numeric dtypes."""

    def function(x):
        return lax.bitcast_convert_type(x, target)

    assert_bytes_match_jax(
        function,
        random_bits_array(source, target),
        enable_x64=needs_x64(source) or needs_x64(target),
    )


def test_bitcast_convert_type_keeps_boolean_operand():
    """The `bitcast_convert_type` primitive returns a boolean operand for a boolean target."""

    def function(x):
        return lax.bitcast_convert_type(x, np.bool_)

    assert_bytes_match_jax(function, np.array([True, False, True]), enable_x64=False)


def test_bitcast_convert_type_splits_scalar_into_axis():
    """The `bitcast_convert_type` primitive appends an axis to a scalar for a smaller item size."""

    def function(x):
        return lax.bitcast_convert_type(x, np.uint8)

    assert_bytes_match_jax(function, np.array(1.0, dtype=np.float32), enable_x64=False)


def test_bitcast_convert_type_keeps_nan_payload():
    """The `bitcast_convert_type` primitive keeps the payload of each NaN float32 element."""
    bits = np.array([0x7FC00001, 0xFFA00005, 0x80000000], dtype=np.uint32)

    def function(x):
        return lax.bitcast_convert_type(x, np.uint32)

    assert_bytes_match_jax(function, bits.view(np.float32), enable_x64=False)
