"""Demonstrations of the evaluation of a single Jaxpr with `eval_jaxpr`.

The arguments are the same as for `jax.core.eval_jaxpr`, so a Jaxpr from
`jax.make_jaxpr` can be evaluated directly.
"""

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from oxijax.config import config
from oxijax.interpreter import PreparedJaxpr, eval_jaxpr

unsupported_primitive = jax.extend.core.Primitive("unsupported_example")
"""A primitive whose `impl` rule reads the concrete value, so that it cannot be lowered."""
unsupported_primitive.def_impl(lambda x: jnp.asarray(np.asarray(x) + 1))
unsupported_primitive.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))


def apply_unsupported_primitive(x: jax.Array) -> jax.Array:
    """Return `x` after a custom primitive named `unsupported_example`, which oxijax does not
    define. It has an abstract evaluation, a reference implementation and no lowering."""
    return unsupported_primitive.bind(x)


def scale_and_shift(x: jax.Array) -> jax.Array:
    """Return a function of `x` that contains a constant array."""
    return (np.array([2.0, 4, 6]) * jnp.sin(x)) ** 2 + 5


class TestEvaluation:
    """`eval_jaxpr` returns the same outputs as `jax.core.eval_jaxpr`."""

    def test_float64(self) -> None:
        """A Jaxpr traced in 64 bit mode accepts `float64` arrays.

        The interpreter does not cast inputs, so the Jaxpr must expect the dtype that is
        passed in.
        """
        x = np.array([1.0, 2, 3])
        with jax.enable_x64():
            closed_jaxpr = jax.make_jaxpr(scale_and_shift)(x)
            y_reference = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        y = eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        assert all(np.allclose(a, b) for a, b in zip(y_reference, y, strict=True))

    def test_float32(self) -> None:
        """Without 64 bit mode, a function of a `float32` input returns a `float32` output."""
        x = np.array([1.0, 2, 3], dtype=np.float32)
        closed_jaxpr = jax.make_jaxpr(lambda x: (jnp.sin(x) * 2.0) ** 2 + 5.0)(x)
        y_reference = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        y = eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        assert y[0].dtype == np.float32
        assert all(np.allclose(a, b) for a, b in zip(y_reference, y, strict=True))

    def test_int64(self) -> None:
        """The results of integer arithmetic are exact."""
        x = np.array([1, 2, 3], dtype=np.int64)
        with jax.enable_x64():
            closed_jaxpr = jax.make_jaxpr(lambda x: x**2 * x + 2)(x)
            y_reference = jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        y = eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
        assert y[0].dtype == np.int64
        assert all(np.array_equal(a, b) for a, b in zip(y_reference, y, strict=True))

    def test_bool_passthrough(self) -> None:
        """A boolean array that is returned unchanged keeps its dtype."""
        mask = np.array([True, False, True])
        closed_jaxpr = jax.make_jaxpr(lambda mask: mask)(mask)
        y = eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, mask)
        assert y[0].dtype == np.bool_
        assert np.array_equal(y[0], mask)


class TestPreparedJaxpr:
    """`PreparedJaxpr` evaluates one Jaxpr many times."""

    def test_repeated_evaluation(self) -> None:
        """Each evaluation uses the new arguments."""
        x = np.array([1.0, 2, 3], dtype=np.float32)
        prepared_jaxpr = PreparedJaxpr(jax.make_jaxpr(lambda x: x * 2.0)(x))
        np.testing.assert_allclose(prepared_jaxpr.evaluate(x)[0], [2.0, 4.0, 6.0])
        np.testing.assert_allclose(prepared_jaxpr.evaluate(x + 1)[0], [4.0, 6.0, 8.0])

    def test_debug_output(
        self, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """If `OXIJAX_PRINT_JAXPR` is set, the parsed Jaxpr is printed at the first evaluation.

        The output shows the Rust representation, which helps to find a parse error.
        """
        monkeypatch.setenv("OXIJAX_PRINT_JAXPR", "1")
        x = np.ones(2, dtype=np.float32)
        PreparedJaxpr(jax.make_jaxpr(lambda x: x * 2.0)(x)).evaluate(x)
        assert "ClosedJaxpr" in capfd.readouterr().out

    def test_reference_evaluation(self) -> None:
        """With `config.reference_evaluation`, JAX evaluates the Jaxpr.

        The outputs are NumPy arrays, and an unsupported primitive does not raise.
        """
        x = np.ones(4, dtype=np.float32)
        prepared_jaxpr = PreparedJaxpr(jax.make_jaxpr(lambda x: jnp.abs(jnp.fft.rfft(x)))(x))
        config.reference_evaluation = True
        try:
            y = prepared_jaxpr.evaluate(x)
        finally:
            config.reference_evaluation = False
        assert isinstance(y[0], np.ndarray)
        np.testing.assert_allclose(y[0], [4.0, 0.0, 0.0], atol=1e-6)


class TestErrors:
    """Wrong inputs and unsupported primitives raise an exception."""

    def test_dtype_mismatch(self) -> None:
        """A `float64` argument for a `float32` input raises instead of a cast."""
        x_float32 = np.array([1.0, 2, 3], dtype=np.float32)
        closed_jaxpr = jax.make_jaxpr(lambda x: x + 1.0)(x_float32)
        x_float64 = x_float32.astype(np.float64)
        with pytest.raises(TypeError, match="dtype"):
            eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x_float64)

    def test_shape_mismatch(self) -> None:
        """An argument with a different shape than its input variable raises."""
        x = np.array([1.0, 2, 3], dtype=np.float32)
        closed_jaxpr = jax.make_jaxpr(lambda x: x + 1.0)(x)
        with pytest.raises(ValueError, match="shape"):
            eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x[:2])

    def test_unsupported_primitive(self) -> None:
        """A Jaxpr with an unsupported primitive raises `NotImplementedError`."""
        x = np.ones(3, dtype=np.float32)
        closed_jaxpr = jax.make_jaxpr(apply_unsupported_primitive)(x)
        with pytest.raises(NotImplementedError, match="`unsupported_example`"):
            eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
