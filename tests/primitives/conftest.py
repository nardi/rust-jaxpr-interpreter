"""Shared fixtures for the primitive tests, which compare oxijax with `jax.core.eval_jaxpr`."""

import contextlib

import jax
import jax.core
import numpy as np
import pytest

import oxijax as ojx


def _check_matches_jax(
    f,
    *args,
    enable_x64: bool = False,
    absolute_tolerance: float = 1e-8,
    relative_tolerance: float = 1e-5,
    exact: bool = False,
):
    """Trace `f` on `args`, evaluate the resulting Jaxpr with both JAX and the Rust interpreter,
    and assert that the outputs are equal. When `enable_x64` is set, tracing and the reference
    evaluation run in 64 bit mode so that 64 bit inputs match the Jaxpr type annotations.
    `absolute_tolerance` and `relative_tolerance` are the tolerances for floating point and
    complex outputs. When `exact` is set, floating point outputs must have the same bits, which
    distinguishes -0.0 from 0.0."""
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
        elif actual.dtype.kind in "fc" or actual.dtype.name == "bfloat16":
            # Transcendental functions may differ by a few ULP between Rust's standard library
            # and the implementation JAX uses, so we compare floating point outputs up to a
            # small tolerance rather than exactly.
            wide_dtype = np.complex128 if actual.dtype.kind == "c" else np.float64
            assert np.allclose(
                actual.astype(wide_dtype),
                reference.astype(wide_dtype),
                atol=absolute_tolerance,
                rtol=relative_tolerance,
                equal_nan=True,
            )
        else:
            assert np.array_equal(actual, reference)


@pytest.fixture
def assert_matches_jax():
    """Return the function that asserts the Rust interpreter matches JAX on a traced function."""
    return _check_matches_jax
