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

__all__ = ["lower_equation"]


def lower_equation(equation: JaxprEqn) -> jax.extend.core.ClosedJaxpr:
    """Return a Jaxpr that computes the outputs of `equation` from its inputs.

    The Jaxpr applies the `impl` rule of the primitive of `equation` to arguments with the
    shapes and dtypes of the inputs of `equation`.
    """
    primitive = equation.primitive
    bind_parameters = primitive.get_bind_params(equation.params)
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
        """Apply the `impl` rule, with the concrete values of the literal inputs."""
        arguments = [
            literal_values.get(position, argument) for position, argument in enumerate(arguments)
        ]
        return primitive.impl(*arguments, **bind_parameters)

    lowered = jax.make_jaxpr(apply_implementation)(*abstract_inputs)
    # If JAX has no evaluation rule for a primitive, its `impl` rule binds the primitive again. The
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
