"""Demonstrations of `jit`, the replacement for `jax.jit`."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from oxijax.jit import JittedFunction, jit, warn_about_ignored_arguments


class TestBasicUse:
    """`jit` is used in the same way as `jax.jit`."""

    def test_decorator(self) -> None:
        """A decorated function returns NumPy arrays in the pytree of its outputs."""

        @jit
        def scale(x: jax.Array, factor: float) -> dict[str, jax.Array]:
            return {"scaled": jnp.sin(x) * factor, "input": x}

        assert isinstance(scale, JittedFunction)
        outputs = scale(np.arange(3.0, dtype=np.float32), 2.0)
        assert isinstance(outputs["scaled"], np.ndarray)
        np.testing.assert_allclose(outputs["scaled"], np.sin(np.arange(3.0)) * 2.0, rtol=1e-6)
        np.testing.assert_array_equal(outputs["input"], [0.0, 1.0, 2.0])

    def test_decorator_with_arguments(self) -> None:
        """`jit` with only keyword arguments returns a decorator."""

        @jit(static_argnames="power")
        def raise_to(x: jax.Array, power: int) -> jax.Array:
            return x**power

        np.testing.assert_array_equal(raise_to(np.arange(3.0), power=3), [0.0, 1.0, 8.0])

    def test_trace_reuse(self) -> None:
        """A second call with the same abstract values reuses the trace."""
        trace_count = 0

        def double(x: jax.Array) -> jax.Array:
            nonlocal trace_count
            trace_count += 1
            return x * 2

        jitted_double = jit(double)
        jitted_double(np.zeros(3, dtype=np.float32))
        jitted_double(np.ones(3, dtype=np.float32))
        assert trace_count == 1
        jitted_double(np.ones(4, dtype=np.float32))
        assert trace_count == 2
        jitted_double.clear_cache()
        jitted_double(np.ones(4, dtype=np.float32))
        assert trace_count == 3

    def test_trace_reuse_between_numpy_and_jax_arrays(self) -> None:
        """A NumPy array and a JAX array with the same abstract value share a trace."""
        trace_count = 0

        def double(x: jax.Array) -> jax.Array:
            nonlocal trace_count
            trace_count += 1
            return x * 2

        jitted_double = jit(double)
        jitted_double(np.zeros(3, dtype=np.float32))
        jitted_double(jnp.zeros(3, dtype=jnp.float32))
        assert trace_count == 1

    def test_method(self) -> None:
        """A jitted function can be a method, with `self` as a static argument.

        As with `jax.jit`, `self` must be static or a pytree.
        """

        class Scaler:
            factor = 3.0

            @jit(static_argnums=0)
            def scale(self, x: jax.Array) -> jax.Array:
                return x * self.factor

        np.testing.assert_array_equal(Scaler().scale(np.ones(2)), [3.0, 3.0])
        assert isinstance(Scaler.scale, JittedFunction)


class TestStaticArguments:
    """Static arguments select a trace and are not traced."""

    def test_static_argnums(self) -> None:
        """A static argument can be given by position or by name."""
        power = jit(lambda x, n: x**n, static_argnums=1)
        x = np.arange(3.0, dtype=np.float32)
        np.testing.assert_array_equal(power(x, 3), [0.0, 1.0, 8.0])
        np.testing.assert_array_equal(power(x, n=2), [0.0, 1.0, 4.0])

    def test_negative_static_argnums(self) -> None:
        """A negative position counts from the last positional argument."""
        power = jit(lambda x, n: x**n, static_argnums=-1)
        np.testing.assert_array_equal(power(np.arange(3.0), 2), [0.0, 1.0, 4.0])

    def test_static_argument_sequences(self) -> None:
        """Positions and names can be given as sequences, and both can be given together."""
        x = np.arange(3.0)
        by_numbers = jit(lambda x, n, m: x**n + m, static_argnums=[1, 2])
        np.testing.assert_array_equal(by_numbers(x, 2, m=1), [1.0, 2.0, 5.0])
        by_names = jit(lambda x, n, m: x**n + m, static_argnames=["n", "m"])
        np.testing.assert_array_equal(by_names(x, 2, 1), [1.0, 2.0, 5.0])
        by_both = jit(lambda x, n, m: x**n + m, static_argnums=1, static_argnames="m")
        np.testing.assert_array_equal(by_both(x, 2, m=1), [1.0, 2.0, 5.0])

    def test_function_without_signature(self) -> None:
        """A built-in function without a signature can have static positions."""
        maximum = jit(max, static_argnums=(0, 1))
        assert maximum(3, 5) == 5

    def test_static_argument_types(self) -> None:
        """Equal static arguments of different types have different traces, as in `jax.jit`."""
        x = np.arange(3)
        for by_position in (True, False):
            for transformation in (jax.jit, jit):
                scale = transformation(lambda x, factor: x * factor, static_argnames="factor")
                products = [
                    scale(x, factor) if by_position else scale(x, factor=factor)
                    for factor in (1, 1.0)
                ]
                assert [product.dtype.kind for product in products] == ["i", "f"]

    def test_unhashable_static_argument(self) -> None:
        """A static argument that is not hashable raises `ValueError`."""
        index = jit(lambda x, positions: x[positions[0]], static_argnums=1)
        with pytest.raises(ValueError, match="hashable"):
            index(np.arange(3.0), [1])


class TestTransformations:
    """Inside a JAX transformation, `jax.jit` evaluates the call."""

    def test_grad(self) -> None:
        """`jax.grad` differentiates through a jitted function."""
        total_sine = jit(lambda x: jnp.sin(x).sum())
        gradient = jax.grad(total_sine)(jnp.arange(3.0))
        np.testing.assert_allclose(gradient, np.cos(np.arange(3.0)), rtol=1e-6)

    def test_grad_with_static_argument(self) -> None:
        """`jax.grad` also works for a function with a static argument."""
        total_power = jit(lambda x, n: (x**n).sum(), static_argnums=1)
        gradient = jax.grad(total_power)(jnp.arange(3.0), 2)
        np.testing.assert_allclose(gradient, [0.0, 2.0, 4.0])

    def test_stages(self) -> None:
        """`trace`, `lower` and `eval_shape` return the same results as for `jax.jit`."""
        double = jit(lambda x: x * 2)
        x = np.zeros(3, dtype=np.float32)
        assert double.trace(x).out_info.shape == (3,)
        assert "multiply" in double.lower(x).as_text()
        assert double.eval_shape(x).dtype == np.float32


class TestIgnoredArguments:
    """`jax.jit` arguments without an effect in oxijax show a warning."""

    def test_warning(self) -> None:
        """Buffer donation shows a warning, and the function still works."""
        with pytest.warns(UserWarning, match="`donate_argnums`"):
            double = jit(lambda x: x * 2, donate_argnums=0)
        np.testing.assert_array_equal(double(np.ones(2)), [2.0, 2.0])

    def test_no_warning(self) -> None:
        """Arguments that oxijax uses do not show a warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_about_ignored_arguments({"keep_unused": True, "inline": True})
