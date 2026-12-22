"""The `filter_jit` transformation, a replacement for `equinox.filter_jit`.

The module is separate from `jit` because it needs Equinox, which is an optional
dependency. Equinox is imported when `filter_jit` is called.

The arguments and results of the jitted functions have the type `Any`, because they can be
arbitrary pytrees.
"""

import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any, Literal

import jax

from .jit import warn_about_ignored_arguments
from .tracing import (
    TraceCache,
    TracedComputation,
    compute_signature,
    contains_tracer,
    create_traced_computation,
)

__all__ = ["FilteredJittedFunction", "filter_jit"]

DonationMode = Literal["all", "all-except-first", "warn", "warn-except-first", "none"]
"""The values of the `donate` argument of `equinox.filter_jit`."""

FORBIDDEN_ARGUMENTS: tuple[str, ...] = (
    "static_argnums",
    "static_argnames",
    "donate_argnums",
    "in_shardings",
    "out_shardings",
)
"""The `jax.jit` arguments that `equinox.filter_jit` does not accept."""


def import_equinox() -> Any:
    """Import Equinox and return the module.

    The return type is `Any` because Equinox is an optional dependency.

    Raises:
        ImportError: If Equinox is not installed.
    """
    try:
        import equinox
    except ImportError as error:
        raise ImportError(
            "`oxijax.filter_jit` needs Equinox. Install it with `pip install oxijax[equinox]`."
        ) from error
    return equinox


class FilteredJittedFunction:
    """Contains a function that is traced once for each input signature.

    `filter_jit` creates objects of this class. The arguments are split as in
    `equinox.filter_jit`. All arrays are traced, and all other values are static and
    must be hashable. The outputs that are arrays are NumPy arrays, and the other
    outputs are the values that the function returned during the trace.

    If an array is a JAX tracer, `equinox.filter_jit` evaluates the call instead.
    """

    def __init__(self, fun: Callable[..., Any], equinox_function: Any) -> None:
        self._equinox = import_equinox()
        self._signature = inspect.signature(fun)
        self._dynamic_fun, self._static_fun = self._equinox.partition(fun, self._equinox.is_array)
        # The type is `Any` because the class that `equinox.filter_jit` returns is private.
        self._equinox_function = equinox_function
        self._cache: TraceCache[tuple[TracedComputation, Any]] = TraceCache()
        functools.update_wrapper(self, fun)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the function on `args` and `kwargs`."""
        equinox = self._equinox
        bound_arguments = self._signature.bind(*args, **kwargs)
        inputs = (self._dynamic_fun, bound_arguments.args, bound_arguments.kwargs)
        dynamic_inputs, static_inputs = equinox.partition(inputs, equinox.is_array)
        leaves, input_tree = jax.tree.flatten(dynamic_inputs)
        if contains_tracer(leaves):
            return self._equinox_function(*args, **kwargs)
        static_leaves, static_tree = jax.tree.flatten(static_inputs)
        key = (input_tree, static_tree, tuple(static_leaves), compute_signature(leaves))
        try:
            entry = self._cache.get(key)
        except TypeError as error:
            raise ValueError(
                "All arguments that are not arrays must be hashable, but at least one is not."
            ) from error
        if entry is None:
            entry = self._trace(leaves, input_tree, static_inputs)
            self._cache.put(key, entry)
        computation, static_outputs = entry
        return equinox.combine(computation.evaluate(leaves), static_outputs)

    def _trace(
        self, leaves: list[Any], input_tree: jax.tree_util.PyTreeDef, static_inputs: Any
    ) -> tuple[TracedComputation, Any]:
        """Trace the function and return the trace and the outputs that are not arrays."""
        equinox = self._equinox
        static_fun = self._static_fun
        static_outputs: list[Any] = []

        def evaluate_with_leaves(*dynamic_leaves: Any) -> Any:
            """Evaluate the function and store its outputs that are not arrays."""
            dynamic_inputs = jax.tree.unflatten(input_tree, dynamic_leaves)
            fun, args, kwargs = equinox.combine(dynamic_inputs, static_inputs)
            fun = equinox.combine(fun, static_fun)
            outputs = fun(*args, **kwargs)
            dynamic_outputs, static_output_values = equinox.partition(outputs, equinox.is_array)
            static_outputs.append(static_output_values)
            return dynamic_outputs

        traced = jax.jit(evaluate_with_leaves).trace(*leaves)
        return create_traced_computation(traced), static_outputs[0]

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        """Bind the function to `instance`, so that it can be used as a method."""
        if instance is None:
            return self
        return functools.partial(self, instance)

    def clear_cache(self) -> None:
        """Remove all traces of this function."""
        self._cache.clear()


def filter_jit(
    fun: Callable[..., Any] | None = None,
    *,
    donate: DonationMode = "none",
    **jit_arguments: Any,
) -> Any:
    """Return a version of `fun` that is traced by JAX and evaluated by oxijax.

    The arguments are the same as for `equinox.filter_jit`. Array outputs are NumPy
    arrays instead of JAX arrays. Buffer donation has no effect in oxijax, so a
    `donate` value other than `"none"` shows a warning. The `jax.jit` arguments in
    `jit_arguments` show the same warnings as in `jit`.

    The return type is `Any` because `filter_jit` returns a decorator if `fun` is not
    given.

    Raises:
        ValueError: If `jit_arguments` contains an argument that
            `equinox.filter_jit` does not accept.
        ImportError: If Equinox is not installed.
    """
    if fun is None:
        return functools.partial(filter_jit, donate=donate, **jit_arguments)
    forbidden = [name for name in FORBIDDEN_ARGUMENTS if name in jit_arguments]
    if forbidden:
        raise ValueError(f"`filter_jit` does not accept the arguments {forbidden}.")
    if donate != "none":
        warnings.warn(
            "The argument `donate` has no effect in oxijax and is ignored.",
            UserWarning,
            stacklevel=2,
        )
    warn_about_ignored_arguments(jit_arguments)
    equinox = import_equinox()
    equinox_function = equinox.filter_jit(fun, donate=donate, **jit_arguments)
    return FilteredJittedFunction(fun, equinox_function)
