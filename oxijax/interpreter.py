"""Evaluation of a closed Jaxpr with the Rust interpreter or with JAX.

This module is the only module that calls the Rust extension. The other modules
receive a `PreparedJaxpr` and do not need to know which evaluator runs.
"""

from collections.abc import Sequence

import jax.core
import jax.extend.core
import numpy as np

from ._native import NativeJaxpr
from .config import config

__all__ = ["PreparedJaxpr", "eval_jaxpr"]


class PreparedJaxpr:
    """Contains a closed Jaxpr, ready for repeated evaluation.

    The Rust interpreter parses the Jaxpr at the first evaluation and keeps the parsed
    form. If `config.reference_evaluation` is `True`, the Jaxpr is not parsed, so a Jaxpr
    with an unsupported primitive can still be evaluated with JAX.
    """

    closed_jaxpr: jax.extend.core.ClosedJaxpr
    """The Jaxpr and the values of its constant variables."""

    def __init__(self, closed_jaxpr: jax.extend.core.ClosedJaxpr) -> None:
        self.closed_jaxpr = closed_jaxpr
        self._native_jaxpr: NativeJaxpr | None = None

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
            return [np.asarray(output) for output in outputs]
        if self._native_jaxpr is None:
            self._native_jaxpr = NativeJaxpr(
                self.closed_jaxpr.jaxpr,
                [np.asarray(constant) for constant in self.closed_jaxpr.consts],
            )
        return self._native_jaxpr.evaluate(*arguments)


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
