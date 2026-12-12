"""Type stubs for the Rust extension that parses and evaluates Jaxprs."""

from collections.abc import Sequence

import jax.extend.core
import numpy as np

class NativeJaxpr:
    """Contains a closed Jaxpr in the representation of the Rust interpreter."""

    def __init__(self, jaxpr: jax.extend.core.Jaxpr, consts: Sequence[np.ndarray]) -> None: ...
    def evaluate(self, *args: np.ndarray) -> list[np.ndarray]:
        """Evaluate the Jaxpr on `args` and return the outputs."""

def eval_jaxpr(
    jaxpr: jax.extend.core.Jaxpr, consts: Sequence[np.ndarray], *args: np.ndarray
) -> list[np.ndarray]:
    """Parse `jaxpr` and evaluate it once on `args`."""
