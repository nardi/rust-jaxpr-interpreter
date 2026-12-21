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
    ignore=None,
):
    """Assert that JAX and the Rust interpreter return equal outputs for the Jaxpr of `f` on `args`.

    When `enable_x64` is set, tracing and the reference evaluation run in 64 bit mode so that 64 bit
    inputs match the Jaxpr type annotations. `absolute_tolerance` and `relative_tolerance` are the
    tolerances for floating point and complex outputs. When `exact` is set, floating point outputs
    must have the same bits, which distinguishes -0.0 from 0.0.

    `ignore` is a function that receives `args` and returns a boolean array. The floating point
    outputs are not compared where the array is true. A test uses it for the inputs where the
    supported JAX versions return different values."""
    context = jax.enable_x64() if enable_x64 else contextlib.nullcontext()
    with context:
        closed_jaxpr = jax.make_jaxpr(f)(*args)
        y_ref = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)
        # The interpreter lowers primitives without a native implementation by tracing them, so
        # it runs in the same 64 bit mode as the tracing above.
        y = ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *args)

    assert len(y) == len(y_ref)
    for actual, reference in zip(y, y_ref, strict=True):
        reference = np.asarray(reference)
        assert actual.dtype == reference.dtype
        if exact:
            assert actual.shape == reference.shape
            assert actual.tobytes() == reference.tobytes()
        elif actual.dtype.kind in "fc" or actual.dtype.name == "bfloat16":
            # The transcendental functions in oxijax and XLA can differ by a few units in the last
            # place. Floating point outputs are therefore compared with a small tolerance.
            wide_dtype = np.complex128 if actual.dtype.kind == "c" else np.float64
            ignored = np.zeros(actual.shape, dtype=bool) if ignore is None else ignore(*args)
            assert np.allclose(
                actual.astype(wide_dtype)[~ignored],
                reference.astype(wide_dtype)[~ignored],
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
