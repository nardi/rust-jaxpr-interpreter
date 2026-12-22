"""Lowering of primitives without a native implementation to Jaxprs of other primitives.

Libraries such as Equinox, Lineax and `klujax` create primitives that JAX evaluates by calling
the `impl` rule of the primitive, which traces ordinary JAX operations. `lower_equation` traces
the same `impl` rule for the input shapes of one equation. The Rust parser then evaluates the
resulting Jaxpr as a nested call, so the interpreter needs no code for these primitives. The
parser lowers each equation whose primitive it does not know.

The `impl` rule of a few primitives binds the primitive again, so the module has an explicit
rule for each of them. The primitives `one_minus_square` and `fma` exist only in newer JAX
versions. Explicit rules let them run without XLA.
"""

from collections.abc import Callable, Iterator

import jax
import numpy as np
from jax import lax
from jax.extend.core import Jaxpr, JaxprEqn, Literal, Primitive

__all__ = ["lower_equation"]


def _unstack(operand, *, axis: int) -> list:
    """Return the slices of `operand` along `axis`, each without that axis."""
    return [
        lax.index_in_dim(operand, position, axis, keepdims=False)
        for position in range(operand.shape[axis])
    ]


def _one_minus_square(operand):
    """Return `1 - operand * operand`."""
    return 1 - operand * operand


def _fused_multiply_add(first, second, third):
    """Return `first * second + third`."""
    return first * second + third


_EXPLICIT_RULES: dict[str, Callable[..., object]] = {
    "unstack": _unstack,
    "one_minus_square": _one_minus_square,
    "fma": _fused_multiply_add,
}
"""The rules for the primitives that have no `impl` rule that traces other primitives. The key is
the name of the primitive. A rule receives the same arguments as `Primitive.impl`."""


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
        rule = _EXPLICIT_RULES.get(primitive.name, primitive.impl)
        return rule(*arguments, **bind_parameters)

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
        case Jaxpr() | jax.extend.core.ClosedJaxpr():
            # A `ClosedJaxpr` has a `Jaxpr` as its attribute `jaxpr`. In JAX 0.12, both names are
            # the same class. In earlier versions, a `Jaxpr` does not have this attribute.
            yield getattr(value, "jaxpr", value)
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
