"""Demonstrations of the global settings in `oxijax.config`."""

from collections.abc import Iterator

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from oxijax.config import Config, config
from oxijax.jit import jit

unsupported_primitive = jax.extend.core.Primitive("unsupported_example")
"""A primitive whose `impl` rule reads the concrete value, so that it cannot be lowered."""
unsupported_primitive.def_impl(lambda x: jnp.asarray(np.asarray(x) + 1))
unsupported_primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))


def apply_unsupported_primitive(x: jax.Array) -> jax.Array:
    """Return `x` after a custom primitive named `unsupported_example`, which oxijax does not
    define. It has an abstract evaluation and a reference implementation. The implementation reads
    concrete values, so the parser cannot lower it."""
    return unsupported_primitive.bind(x)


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
    increment = jit(apply_unsupported_primitive)
    y = increment(np.ones(4, dtype=np.float32))
    assert isinstance(y, np.ndarray)
    np.testing.assert_allclose(y, [2.0, 2.0, 2.0, 2.0])


def test_setting_change_after_compilation() -> None:
    """A change to the setting applies to a function that is already compiled."""
    spectrum = jit(apply_unsupported_primitive)
    x = np.ones(3, dtype=np.float32)
    config.reference_evaluation = True
    try:
        spectrum(x)
    finally:
        config.reference_evaluation = False
    with pytest.raises(NotImplementedError, match="unsupported_example"):
        spectrum(x)
