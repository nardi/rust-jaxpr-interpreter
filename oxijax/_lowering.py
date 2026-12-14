"""Lowering of library primitives to Jaxprs that contain only primitives of JAX.

Equinox and Lineax create primitives that JAX evaluates by calling the `impl` rule of the
primitive, which traces ordinary JAX operations. `lower_equation` traces the same `impl` rule
for the input shapes of one equation. The Rust parser then evaluates the resulting Jaxpr as a
nested call, so the interpreter needs no code for these primitives.
"""

import jax
import numpy as np
from jax.extend.core import JaxprEqn, Literal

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

    return jax.make_jaxpr(apply_implementation)(*abstract_inputs)
