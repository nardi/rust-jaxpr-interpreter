"""Demonstrations of the global settings in `oxijax.config`."""

from collections.abc import Iterator

import jax.numpy as jnp
import numpy as np
import pytest

from oxijax.config import Config, config
from oxijax.jit import jit


@pytest.fixture
def reference_evaluation() -> Iterator[None]:
    """Turn on reference evaluation for one test and turn it off after the test."""
    config.reference_evaluation = True
    yield
    config.reference_evaluation = False


def test_default_settings() -> None:
    """A new `Config` evaluates with the Rust interpreter."""
    assert Config().reference_evaluation is False
    assert config.reference_evaluation is False


def test_reference_evaluation(reference_evaluation: None) -> None:
    """With reference evaluation, a primitive that oxijax does not support still runs.

    The outputs are NumPy arrays, as with the Rust interpreter.
    """
    spectrum = jit(lambda x: jnp.abs(jnp.fft.rfft(x)))
    y = spectrum(np.ones(4, dtype=np.float32))
    assert isinstance(y, np.ndarray)
    np.testing.assert_allclose(y, [4.0, 0.0, 0.0], atol=1e-6)


def test_setting_change_after_compilation() -> None:
    """A change to the setting applies to a function that is already compiled."""
    spectrum = jit(lambda x: jnp.fft.rfft(x))
    x = np.ones(3, dtype=np.float32)
    config.reference_evaluation = True
    try:
        spectrum(x)
    finally:
        config.reference_evaluation = False
    with pytest.raises(NotImplementedError, match="fft"):
        spectrum(x)
