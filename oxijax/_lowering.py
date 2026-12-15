"""Lowering of primitives without a native implementation to Jaxprs of other primitives.

Libraries such as Equinox, Lineax and `klujax` create primitives that JAX evaluates by calling
the `impl` rule of the primitive, which traces ordinary JAX operations. `lower_equation` traces
the same `impl` rule for the input shapes of one equation. The Rust parser then evaluates the
resulting Jaxpr as a nested call, so the interpreter needs no code for these primitives. The
parser lowers each equation whose primitive it does not know.
"""

from collections.abc import Iterator

import jax
import numpy as np
from jax.extend.core import Jaxpr, JaxprEqn, Literal, Primitive

__all__ = ["lower_equation", "split_bind_parameters"]


def split_bind_parameters(equation: JaxprEqn) -> tuple[list, dict]:
    """Return the subfunctions and the keyword parameters that bind the primitive of `equation`.

    JAX 0.9 returns both from `Primitive.get_bind_params`. Later versions return only the
    parameters, so the list of subfunctions is empty.
    """
    result = equation.primitive.get_bind_params(equation.params)
    if isinstance(result, dict):
        return [], result
    subfunctions, bind_parameters = result
    return list(subfunctions), bind_parameters


def lower_equation(equation: JaxprEqn) -> jax.extend.core.ClosedJaxpr:
    """Return a Jaxpr that computes the outputs of `equation` from its inputs.

    The Jaxpr applies the `impl` rule of the primitive of `equation` to arguments with the
    shapes and dtypes of the inputs of `equation`.
    """
    primitive = equation.primitive
    subfunctions, bind_parameters = split_bind_parameters(equation)
    abstract_inputs = [
        jax.ShapeDtypeStruct(variable.aval.shape, variable.aval.dtype)
        for variable in equation.invars
    ]
    # Some rules read the concrete value of a literal input, such as the index in `noinline`.
    literal_values = {
        position: np.asarray(variable.val)
        for position, variable in enumerate(equation.invars)
        if isinstance(variable, Literal)
    }

    def apply_implementation(*arguments):
        arguments = [
            literal_values.get(position, argument) for position, argument in enumerate(arguments)
        ]
        return primitive.impl(*subfunctions, *arguments, **bind_parameters)

    lowered = jax.make_jaxpr(apply_implementation)(*abstract_inputs)
    # The `impl` rule of a primitive without a rule of its own binds the primitive again, so the
    # lowered Jaxpr would contain the same equation and the parser would lower it again.
    if _binds_primitive(lowered.jaxpr, primitive):
        raise NotImplementedError(
            f"The `impl` rule of the primitive `{primitive.name}` binds the primitive again, so "
            "the primitive cannot be lowered."
        )
    return lowered


def _iterate_nested_jaxprs(value: object) -> Iterator[Jaxpr]:
    """Yield each Jaxpr in a parameter value, including the Jaxprs in tuples and lists."""
    match value:
        case Jaxpr():
            yield value
        case jax.extend.core.ClosedJaxpr():
            yield value.jaxpr
        case tuple() | list():
            for element in value:
                yield from _iterate_nested_jaxprs(element)


def _binds_primitive(jaxpr: Jaxpr, primitive: Primitive) -> bool:
    """Return whether an equation in the Jaxpr or in a nested Jaxpr uses `primitive`."""
    for equation in jaxpr.eqns:
        if equation.primitive is primitive:
            return True
        for value in equation.params.values():
            if any(_binds_primitive(nested, primitive) for nested in _iterate_nested_jaxprs(value)):
                return True
    return False
