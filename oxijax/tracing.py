"""Conversion between flat pytree leaves and the inputs and outputs of a traced Jaxpr.

`jit` and `filter_jit` split their arguments in different ways, but both evaluate a
traced Jaxpr on a flat list of array leaves. This module contains the steps that they
share.
"""

from collections import OrderedDict
from collections.abc import Hashable, Sequence
from typing import Any, Generic, TypeVar

import jax
import jax.core
import numpy as np

from ._keys import is_key_dtype
from .interpreter import PreparedJaxpr

__all__ = [
    "MAXIMUM_CACHED_TRACES",
    "TraceCache",
    "TracedComputation",
    "compute_signature",
    "contains_tracer",
    "create_traced_computation",
]


def contains_tracer(leaves: Sequence[object]) -> bool:
    """Return `True` if one of `leaves` is a JAX tracer.

    A tracer is an argument during an outer JAX transformation, such as `jax.grad` or
    `jax.vmap`. The Rust interpreter cannot evaluate a tracer.
    """
    return any(isinstance(leaf, jax.core.Tracer) for leaf in leaves)


def compute_signature(leaves: Sequence[object]) -> tuple[Hashable, ...]:
    """Return a hashable key that identifies the trace for `leaves`.

    The key contains the abstract value of each leaf, which is the shape, the dtype and
    the weak type flag that JAX uses for tracing. Two leaves with the same abstract value
    have the same key, also if one is a NumPy array and the other is a JAX array. The key
    also contains the `jax_enable_x64` setting, because the setting changes the dtypes in
    the trace.

    Raises:
        TypeError: If a leaf is not a valid JAX type.
    """
    abstract_values = []
    for leaf in leaves:
        if type(leaf) is np.ndarray:
            # A NumPy array never has a weak type, so its shape and canonical dtype identify
            # its abstract value. This is faster than `jax.typeof`.
            abstract_values.append((leaf.shape, jax.dtypes.canonicalize_dtype(leaf.dtype), False))
        else:
            aval = jax.typeof(leaf)
            abstract_values.append((aval.shape, aval.dtype, aval.weak_type))
    return (bool(jax.config.jax_enable_x64), tuple(abstract_values))


Value = TypeVar("Value")
"""The type of the values in a `TraceCache`."""

MAXIMUM_CACHED_TRACES = 256
"""The number of traces that a `TraceCache` contains at most."""


class TraceCache(Generic[Value]):
    """Contains the most recently used values, with at most `MAXIMUM_CACHED_TRACES` entries.

    Without a limit, a function that receives arrays of growing length would store a parsed Jaxpr
    for each shape.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[Hashable, Value] = OrderedDict()

    def get(self, key: Hashable) -> Value | None:
        """Return the value for `key` and mark it as recently used, or return `None`.

        Raises:
            TypeError: If `key` is not hashable.
        """
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def put(self, key: Hashable, value: Value) -> None:
        """Store `value` for `key`. A full cache first removes its least recently used entry."""
        self._entries[key] = value
        if len(self._entries) > MAXIMUM_CACHED_TRACES:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all entries."""
        self._entries.clear()


class TracedComputation:
    """Contains a traced Jaxpr and the information to call it on pytree leaves."""

    prepared_jaxpr: PreparedJaxpr
    """The traced Jaxpr."""

    input_dtypes: tuple[np.dtype, ...]
    """The dtype of each input variable. Each leaf is cast to its dtype before the
    evaluation, because the Rust interpreter does not cast inputs."""

    output_tree: jax.tree_util.PyTreeDef
    """The pytree structure of the outputs."""

    def __init__(
        self,
        prepared_jaxpr: PreparedJaxpr,
        input_dtypes: tuple[np.dtype, ...],
        output_tree: jax.tree_util.PyTreeDef,
    ) -> None:
        self.prepared_jaxpr = prepared_jaxpr
        self.input_dtypes = input_dtypes
        self.output_tree = output_tree

    def evaluate(self, leaves: Sequence[object]) -> Any:
        """Evaluate the Jaxpr on `leaves` and return the outputs in their pytree.

        The return type is `Any` because the outputs have the pytree structure that the
        traced function returns.
        """
        arguments = [
            leaf if is_key_dtype(dtype) else np.asarray(leaf, dtype=dtype)
            for leaf, dtype in zip(leaves, self.input_dtypes, strict=True)
        ]
        outputs = self.prepared_jaxpr.evaluate(*arguments)
        return jax.tree.unflatten(self.output_tree, outputs)


def create_traced_computation(traced: jax.stages.Traced) -> TracedComputation:
    """Create a `TracedComputation` from the result of `jax.jit(...).trace(...)`."""
    # The lojax Jaxpr contains only the standard JAX types, and has the same inputs and outputs.
    jaxpr = traced.lojax.jaxpr
    input_dtypes = tuple(variable.aval.dtype for variable in jaxpr.jaxpr.invars)
    return TracedComputation(PreparedJaxpr(jaxpr), input_dtypes, traced.out_tree)
