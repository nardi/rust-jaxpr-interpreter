"""The `jit` transformation, a replacement for `jax.jit` that evaluates with oxijax.

The module also contains the check for `jax.jit` arguments that oxijax ignores,
because `filter_jit` accepts the same arguments.

The arguments and results of the jitted functions have the type `Any`, because they can be
arbitrary pytrees.
"""

import functools
import inspect
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

import jax

from .tracing import (
    TraceCache,
    TracedComputation,
    compute_signature,
    contains_tracer,
    create_traced_computation,
)

__all__ = ["JittedFunction", "jit", "warn_about_ignored_arguments"]

IGNORED_ARGUMENTS: tuple[str, ...] = (
    "in_shardings",
    "out_shardings",
    "donate_argnums",
    "donate_argnames",
    "device",
    "backend",
    "compiler_options",
)
"""The `jax.jit` arguments that have no effect in oxijax. The Rust interpreter runs on
the CPU and does not reuse input buffers, so these arguments do not change the
outputs."""


def warn_about_ignored_arguments(jit_arguments: Mapping[str, object]) -> None:
    """Show a warning for each argument in `jit_arguments` that oxijax ignores."""
    for name in IGNORED_ARGUMENTS:
        if name in jit_arguments:
            warnings.warn(
                f"The argument `{name}` has no effect in oxijax and is ignored.",
                UserWarning,
                stacklevel=3,
            )


def normalize_argument_numbers(argument_numbers: int | Sequence[int] | None) -> tuple[int, ...]:
    """Return `argument_numbers` as a tuple."""
    if argument_numbers is None:
        return ()
    if isinstance(argument_numbers, int):
        return (argument_numbers,)
    return tuple(argument_numbers)


def normalize_argument_names(argument_names: str | Iterable[str] | None) -> tuple[str, ...]:
    """Return `argument_names` as a tuple."""
    if argument_names is None:
        return ()
    if isinstance(argument_names, str):
        return (argument_names,)
    return tuple(argument_names)


def infer_static_arguments(
    fun: Callable[..., Any],
    static_argnums: tuple[int, ...],
    static_argnames: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Return the positions and names of the static arguments, as `jax.jit` does.

    If only the positions or only the names are given, the other set is found from the
    parameters of `fun`. If both are given, both are used as they are.
    """
    if static_argnums and static_argnames:
        return static_argnums, static_argnames
    try:
        parameters = list(inspect.signature(fun).parameters.values())
    except (TypeError, ValueError):
        return static_argnums, static_argnames
    positional_parameters = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if static_argnums:
        inferred_names = tuple(
            positional_parameters[number].name
            for number in static_argnums
            if -len(positional_parameters) <= number < len(positional_parameters)
            and positional_parameters[number].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        return static_argnums, inferred_names
    inferred_numbers = tuple(
        position
        for position, parameter in enumerate(positional_parameters)
        if parameter.name in static_argnames
        and parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    return inferred_numbers, static_argnames


class JittedFunction:
    """Contains a function that is traced once for each input signature.

    `jit` creates objects of this class. A call traces the function with `jax.jit` if
    no trace exists for the abstract values and static arguments of the call. Then
    the Rust interpreter evaluates the trace and returns NumPy arrays.

    If an argument is a JAX tracer, for example inside `jax.grad`, the call is evaluated by
    `jax.jit` instead. The outputs are then JAX values.
    """

    def __init__(
        self,
        fun: Callable[..., Any],
        static_argnums: tuple[int, ...],
        static_argnames: tuple[str, ...],
        jax_function: Any,
    ) -> None:
        self._fun = fun
        self._static_argnums = static_argnums
        self._static_argnames = frozenset(static_argnames)
        # The type is `Any` because the class that `jax.jit` returns is private.
        self._jax_function = jax_function
        self._cache: TraceCache[TracedComputation] = TraceCache()
        functools.update_wrapper(self, fun)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the function on `args` and `kwargs`."""
        if not self._static_argnums and not self._static_argnames:
            leaves, input_tree = jax.tree.flatten((args, kwargs))
            if contains_tracer(leaves):
                return self._jax_function(*args, **kwargs)
            return self._evaluate_cached(
                args, kwargs, leaves, (input_tree, compute_signature(leaves))
            )
        static_positions = {
            number % len(args)
            for number in self._static_argnums
            if -len(args) <= number < len(args)
        }
        dynamic_args = tuple(
            argument for position, argument in enumerate(args) if position not in static_positions
        )
        dynamic_kwargs = {
            name: value for name, value in kwargs.items() if name not in self._static_argnames
        }
        # The type is a part of the key, because `1`, `1.0` and `True` are equal.
        static_values = (
            tuple(
                (position, type(args[position]), args[position])
                for position in sorted(static_positions)
            ),
            tuple(
                (name, type(kwargs[name]), kwargs[name])
                for name in sorted(kwargs)
                if name in self._static_argnames
            ),
        )
        leaves, input_tree = jax.tree.flatten((dynamic_args, dynamic_kwargs))
        if contains_tracer(leaves):
            return self._jax_function(*args, **kwargs)
        key = (input_tree, static_values, compute_signature(leaves))
        return self._evaluate_cached(args, kwargs, leaves, key)

    def _evaluate_cached(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], leaves: list[Any], key: Hashable
    ) -> Any:
        """Evaluate the trace for `key` on `leaves`, and trace the function if needed."""
        try:
            computation = self._cache.get(key)
        except TypeError as error:
            raise ValueError(
                "Static arguments must be hashable, but at least one is not."
            ) from error
        if computation is None:
            # The static arguments are found in the same way as in `jax.jit`. The leaves are
            # therefore in the order of the input variables in the trace.
            traced = self._jax_function.trace(*args, **kwargs)
            computation = create_traced_computation(traced)
            self._cache.put(key, computation)
        return computation.evaluate(leaves)

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        """Bind the function to `instance`, so that it can be used as a method."""
        if instance is None:
            return self
        return functools.partial(self, instance)

    def trace(self, *args: Any, **kwargs: Any) -> jax.stages.Traced:
        """Trace the function with `jax.jit` and return the result of `jax.jit(...).trace`."""
        return self._jax_function.trace(*args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> jax.stages.Lowered:
        """Lower the function with `jax.jit`. The result is for XLA, not for oxijax."""
        return self._jax_function.lower(*args, **kwargs)

    def eval_shape(self, *args: Any, **kwargs: Any) -> Any:
        """Return the shapes and dtypes of the outputs, as `jax.jit(...).eval_shape` does."""
        return self._jax_function.eval_shape(*args, **kwargs)

    def clear_cache(self) -> None:
        """Remove all traces of this function."""
        self._cache.clear()
        self._jax_function.clear_cache()


def jit(
    fun: Callable[..., Any] | None = None,
    /,
    *,
    static_argnums: int | Sequence[int] | None = None,
    static_argnames: str | Iterable[str] | None = None,
    **jit_arguments: Any,
) -> Any:
    """Return a version of `fun` that is traced by JAX and evaluated by oxijax.

    The arguments are the same as for `jax.jit`, and `jit` can also be used as a
    decorator with or without arguments. The outputs are NumPy arrays instead of JAX
    arrays. A warning is shown for each argument that has no effect in oxijax, which
    are `in_shardings`, `out_shardings`, `donate_argnums`, `donate_argnames`,
    `device`, `backend` and `compiler_options`.

    The return type is `Any` because `jit` returns a decorator if `fun` is not given.
    """
    if fun is None:
        return functools.partial(
            jit, static_argnums=static_argnums, static_argnames=static_argnames, **jit_arguments
        )
    warn_about_ignored_arguments(jit_arguments)
    jax_function = jax.jit(
        fun, static_argnums=static_argnums, static_argnames=static_argnames, **jit_arguments
    )
    static_numbers, static_names = infer_static_arguments(
        fun,
        normalize_argument_numbers(static_argnums),
        normalize_argument_names(static_argnames),
    )
    return JittedFunction(fun, static_numbers, static_names, jax_function)
