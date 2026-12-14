"""Tests for the `fft` primitive, compared against `jax.core.eval_jaxpr`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REAL_DTYPES = [np.float32, np.float64]
"""The real dtypes that the `fft` primitive supports."""


def _real_array(dtype, shape, seed=0):
    """Return a random real array of `dtype`."""
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


def _complex_array(dtype, shape, seed=0):
    """Return a random complex array whose parts have the precision of `dtype`."""
    generator = np.random.default_rng(seed)
    values = generator.normal(size=shape) + 1j * generator.normal(size=shape)
    return values.astype(np.complex64 if dtype == np.float32 else np.complex128)


def _tolerances(dtype):
    """Return the tolerance arguments of `assert_matches_jax` for the real `dtype`."""
    if dtype == np.float32:
        return {"absolute_tolerance": 1e-4, "relative_tolerance": 1e-4}
    return {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-9}


@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("length", [1, 2, 7, 8, 12, 97])
@pytest.mark.parametrize("function", [jnp.fft.fft, jnp.fft.ifft])
def test_complex_transform(function, length, dtype, assert_matches_jax):
    """The `fft` primitive matches JAX for the forward and inverse complex transform, for
    lengths that are powers of two, composite and prime."""
    assert_matches_jax(
        function, _complex_array(dtype, (3, length)), enable_x64=True, **_tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("length", [1, 2, 7, 8, 12])
def test_real_transform_pair(length, dtype, assert_matches_jax):
    """The real forward transform matches JAX, and the real inverse transform of its result
    restores the input."""
    values = _real_array(dtype, (3, length))
    assert_matches_jax(jnp.fft.rfft, values, enable_x64=True, **_tolerances(dtype))
    assert_matches_jax(
        lambda x: jnp.fft.irfft(jnp.fft.rfft(x), n=length),
        values,
        enable_x64=True,
        **_tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        jnp.fft.fft2,
        jnp.fft.ifft2,
        jnp.fft.fftn,
        jnp.fft.ifftn,
        lambda x: jnp.fft.fft(x, axis=0),
        lambda x: jnp.fft.fft(x, n=3),
        lambda x: jnp.fft.fft(x, n=9),
    ],
)
def test_multidimensional_transform(function, dtype, assert_matches_jax):
    """The `fft` primitive matches JAX for transforms over several axes, along another axis
    and with a padded or truncated length."""
    assert_matches_jax(
        function, _complex_array(dtype, (4, 6, 5)), enable_x64=True, **_tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_real_multidimensional_transform(dtype, assert_matches_jax):
    """The real transforms over several axes match JAX and the inverse restores the input."""
    values = _real_array(dtype, (4, 6, 5))
    assert_matches_jax(jnp.fft.rfft2, values, enable_x64=True, **_tolerances(dtype))
    assert_matches_jax(jnp.fft.rfftn, values, enable_x64=True, **_tolerances(dtype))
    assert_matches_jax(
        lambda x: jnp.fft.irfftn(jnp.fft.rfftn(x), s=x.shape),
        values,
        enable_x64=True,
        **_tolerances(dtype),
    )
    assert_matches_jax(
        lambda x: jnp.fft.irfft2(jnp.fft.rfft2(x), s=x.shape[:2]),
        values,
        enable_x64=True,
        **_tolerances(dtype),
    )


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_inverse_real_transform_of_arbitrary_spectrum(dtype, assert_matches_jax):
    """The inverse real transform matches JAX for an input that is not Hermitian symmetric,
    for even and odd output lengths."""
    spectrum = _complex_array(dtype, (3, 5))
    for length in [8, 9]:
        assert_matches_jax(
            lambda x, n=length: jnp.fft.irfft(x, n=n),
            spectrum,
            enable_x64=True,
            **_tolerances(dtype),
        )


def test_gradient_of_transform(assert_matches_jax):
    """The gradient of a loss that contains a transform matches JAX."""
    values = _real_array(np.float32, (16,))
    assert_matches_jax(
        jax.grad(lambda x: jnp.sum(jnp.abs(jnp.fft.rfft(x)) ** 2)),
        values,
        absolute_tolerance=1e-3,
        relative_tolerance=1e-3,
    )
