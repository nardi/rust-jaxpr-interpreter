"""Demonstrations of `filter_jit`, the replacement for `equinox.filter_jit`."""

import sys

import equinox
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from oxijax.filter_jit import FilteredJittedFunction, filter_jit


class Linear(equinox.Module):
    """A module with an array and a static name, to use as a jitted function."""

    weight: jax.Array
    name: str

    def __call__(self, x: jax.Array, scale: float = 1.0) -> tuple[jax.Array, str]:
        return self.weight * x * scale, self.name


class TestBasicUse:
    """`filter_jit` is used in the same way as `equinox.filter_jit`."""

    def test_module(self) -> None:
        """A module can be jitted, and outputs that are not arrays are returned as they are."""
        linear = filter_jit(Linear(np.ones(3, dtype=np.float32), "linear"))
        assert isinstance(linear, FilteredJittedFunction)
        y, name = linear(np.arange(3.0, dtype=np.float32), scale=2.0)
        assert isinstance(y, np.ndarray)
        np.testing.assert_array_equal(y, [0.0, 2.0, 4.0])
        assert name == "linear"

    def test_decorator_with_arguments(self) -> None:
        """`filter_jit` with only keyword arguments returns a decorator."""

        @filter_jit(donate="none")
        def double(x: jax.Array) -> jax.Array:
            return x * 2

        np.testing.assert_array_equal(double(np.ones(2)), [2.0, 2.0])

    def test_static_values(self) -> None:
        """Values that are not arrays are static, and a new value causes a new trace.

        Positional and keyword arguments for the same parameter share a trace.
        """
        trace_count = 0

        def apply(x: jax.Array, activation: str) -> jax.Array:
            nonlocal trace_count
            trace_count += 1
            return jnp.tanh(x) if activation == "tanh" else jnp.sin(x)

        jitted_apply = filter_jit(apply)
        x = np.zeros(2, dtype=np.float32)
        jitted_apply(x, "tanh")
        jitted_apply(x, activation="tanh")
        assert trace_count == 1
        jitted_apply(x, "sin")
        assert trace_count == 2
        jitted_apply.clear_cache()
        jitted_apply(x, "sin")
        assert trace_count == 3

    def test_method(self) -> None:
        """A function jitted with `filter_jit` can be a method."""

        class Doubler:
            @filter_jit
            def double(self, x: jax.Array) -> jax.Array:
                return x * 2

        np.testing.assert_array_equal(Doubler().double(np.ones(2)), [2.0, 2.0])
        assert isinstance(Doubler.double, FilteredJittedFunction)


class TestTransformations:
    """Inside a JAX transformation, `equinox.filter_jit` evaluates the call."""

    def test_grad(self) -> None:
        """`jax.grad` differentiates through a function jitted with `filter_jit`."""
        total_sine = filter_jit(lambda x: jnp.sin(x).sum())
        gradient = jax.grad(total_sine)(jnp.arange(3.0))
        np.testing.assert_allclose(gradient, np.cos(np.arange(3.0)), rtol=1e-6)


class TestArgumentChecks:
    """Arguments that Equinox rejects raise, and ignored arguments show a warning."""

    def test_donation_warning(self) -> None:
        """Buffer donation has no effect in oxijax and shows a warning."""
        with pytest.warns(UserWarning, match="`donate`"):
            filter_jit(lambda x: x, donate="all")

    def test_forbidden_argument(self) -> None:
        """`static_argnums` raises `ValueError`, as in `equinox.filter_jit`."""
        with pytest.raises(ValueError, match="static_argnums"):
            filter_jit(lambda x: x, static_argnums=0)

    def test_missing_equinox(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without Equinox, `filter_jit` raises `ImportError` with the install command."""
        monkeypatch.setitem(sys.modules, "equinox", None)
        with pytest.raises(ImportError, match=r"oxijax\[equinox\]"):
            filter_jit(lambda x: x)

    def test_unhashable_static_value(self) -> None:
        """A value that is not an array and is not hashable raises `ValueError`."""

        class Unhashable:
            __hash__ = None

        first_element = filter_jit(lambda x, unused: x[0])
        with pytest.raises(ValueError, match="hashable"):
            first_element(np.ones(2), Unhashable())
