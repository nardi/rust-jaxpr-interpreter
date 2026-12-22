"""Evaluation of a closed Jaxpr with the Rust interpreter or with JAX.

This module is the only module that calls the Rust extension. The other modules
receive a `PreparedJaxpr` and do not need to know which evaluator runs.
"""

from collections.abc import Sequence

import jax.core
import jax.extend.core
import jax.random
import numpy as np

from . import _compat
from ._keys import is_key_dtype
from ._native import NativeJaxpr
from .config import config

__all__ = ["PreparedJaxpr", "eval_jaxpr"]


class PreparedJaxpr:
    """Contains a closed Jaxpr, ready for repeated evaluation.

    The Rust interpreter parses the Jaxpr at the first evaluation and keeps the parsed
    form. If `config.reference_evaluation` is `True`, the Jaxpr is not parsed, so a Jaxpr
    with an unsupported primitive can still be evaluated with JAX.

    The Rust interpreter stores a typed key array as its `uint32` words. A key array that is
    an input or an output of the Jaxpr crosses this boundary as a JAX key array. The outputs
    that are not key arrays are NumPy arrays.
    """

    closed_jaxpr: jax.extend.core.ClosedJaxpr
    """The Jaxpr and the values of its constant variables."""

    def __init__(self, closed_jaxpr: jax.extend.core.ClosedJaxpr) -> None:
        self.closed_jaxpr = closed_jaxpr
        self._native_jaxpr: NativeJaxpr | None = None
        self._key_input_positions = tuple(
            position
            for position, variable in enumerate(closed_jaxpr.jaxpr.invars)
            if is_key_dtype(variable.aval.dtype)
        )
        self._key_output_dtypes = tuple(
            (position, variable.aval.dtype)
            for position, variable in enumerate(closed_jaxpr.jaxpr.outvars)
            if is_key_dtype(variable.aval.dtype)
        )

    def evaluate(self, *arguments: np.ndarray) -> list[np.ndarray]:
        """Evaluate the Jaxpr on `arguments` and return the outputs as NumPy arrays.

        Each argument must have the dtype and shape of the matching input variable.

        Raises:
            NotImplementedError: If the Jaxpr contains a primitive that oxijax does not
                support, and `config.reference_evaluation` is `False`.
        """
        if config.reference_evaluation:
            outputs = jax.core.eval_jaxpr(
                self.closed_jaxpr.jaxpr, self.closed_jaxpr.consts, *arguments
            )
            return [
                output if is_key_dtype(output.dtype) else np.asarray(output) for output in outputs
            ]
        if self._native_jaxpr is None:
            self._native_jaxpr = NativeJaxpr(
                self.closed_jaxpr.jaxpr,
                [_to_numpy(constant) for constant in self.closed_jaxpr.consts],
            )
        if self._key_input_positions:
            arguments = list(arguments)
            for position in self._key_input_positions:
                arguments[position] = np.asarray(jax.random.key_data(arguments[position]))
        outputs = self._native_jaxpr.evaluate(*arguments)
        for position, dtype in self._key_output_dtypes:
            outputs[position] = jax.random.wrap_key_data(
                outputs[position], impl=_compat.read_key_implementation_name(dtype)
            )
        return outputs


def _to_numpy(value: object) -> np.ndarray:
    """Return `value` as a NumPy array. A key array becomes its `uint32` words."""
    if is_key_dtype(getattr(value, "dtype", None)):
        return np.asarray(jax.random.key_data(value))
    return np.asarray(value)


def eval_jaxpr(
    jaxpr: jax.extend.core.Jaxpr, consts: Sequence[object], *args: np.ndarray
) -> list[np.ndarray]:
    """Evaluate `jaxpr` once, with the same arguments as `jax.core.eval_jaxpr`.

    The outputs are NumPy arrays. The arguments are not cast, so each argument must have
    the dtype of the matching input variable.

    Raises:
        TypeError: If an argument has a different dtype than its input variable.
        ValueError: If an argument has a different shape than its input variable.
        NotImplementedError: If `jaxpr` contains a primitive that oxijax does not
            support, and `config.reference_evaluation` is `False`.
    """
    closed_jaxpr = jax.extend.core.ClosedJaxpr(jaxpr, list(consts))
    return PreparedJaxpr(closed_jaxpr).evaluate(*args)
