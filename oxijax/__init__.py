"""Evaluation of JAX functions with a Jaxpr interpreter written in Rust.

`jit` and `filter_jit` replace `jax.jit` and `equinox.filter_jit`. They trace a
function with JAX once for each input signature, and the Rust interpreter evaluates
the trace at each call. `eval_jaxpr` evaluates a single Jaxpr.
"""

from .config import config
from .filter_jit import filter_jit
from .interpreter import eval_jaxpr
from .jit import jit

__all__ = ["config", "eval_jaxpr", "filter_jit", "jit"]
