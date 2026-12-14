"""Shared fixtures for the primitive tests, which compare oxijax with `jax.core.eval_jaxpr`."""

import contextlib

import jax
import jax.core
import numpy as np
import pytest

import oxijax as ojx


def _check_matches_jax(
    f, *args, enable_x64: bool = False, absolute_tolerance: float = 1e-8, exact: bool = False
):
    """Trace `f` on `args`, evaluate the resulting Jaxpr with both JAX and the Rust interpreter,
    and assert that the outputs are equal. When `enable_x64` is set, tracing and the reference
    evaluation run in 64 bit mode so that 64 bit inputs match the Jaxpr type annotations.
    `absolute_tolerance` is the absolute tolerance for floating point outputs. When `exact` is
    set, floating point outputs must have the same bits, which distinguishes -0.0 from 0.0."""
    context = jax.enable_x64() if enable_x64 else contextlib.nullcontext()
    with context:
        closed_jaxpr = jax.make_jaxpr(f)(*args)
        y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
    y = ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)

    assert len(y) == len(y_ref)
    for actual, reference in zip(y, y_ref, strict=True):
        reference = np.asarray(reference)
        assert actual.dtype == reference.dtype
        if exact:
            assert actual.shape == reference.shape
            assert actual.tobytes() == reference.tobytes()
        elif np.issubdtype(actual.dtype, np.floating):
            # Transcendental functions may differ by a few ULP between Rust's standard library
            # and the implementation JAX uses, so we compare floating point outputs up to a
            # small tolerance rather than exactly.
            assert np.allclose(actual, reference, atol=absolute_tolerance, equal_nan=True)
        else:
            assert np.array_equal(actual, reference)


@pytest.fixture
def assert_matches_jax():
    """Return the function that asserts the Rust interpreter matches JAX on a traced function."""
    return _check_matches_jax
