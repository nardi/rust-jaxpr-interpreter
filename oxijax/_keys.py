"""Lowering of typed random keys to arrays of `uint32` words.

A key array of shape `S` that uses the Threefry implementation contains two `uint32` words for
each key. The interpreter stores such an array as a `uint32` array of shape `S + (2,)`, which is
the data that `jax.random.key_data` returns. The structural primitives of JAX, such as `slice`,
operate on the shape `S` and have parameters that do not describe the trailing axis. This module
creates a Jaxpr for each equation that has key operands. The Jaxpr applies the primitive to the
words and contains only primitives that the interpreter evaluates natively.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import core
from jax.extend.core import ClosedJaxpr, JaxprEqn

try:
    from jax._src.random import prng
except ImportError:
    from jax._src import prng

__all__ = ["KEY_LOWERED_PRIMITIVES", "is_key_dtype", "lower_key_equation"]

KEY_LOWERED_PRIMITIVES: tuple[str, ...] = (
    "random_seed",
    "random_split",
    "random_fold_in",
    "random_bits",
    "slice",
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "dynamic_slice",
    "dynamic_update_slice",
    "select_n",
    "gather",
    "eq",
    "ne",
    "pad",
    "sort",
)
"""The names of the primitives that `lower_key_equation` handles when an operand or a result is
a key array. The parser calls `lower_key_equation` only for these names."""


def is_key_dtype(dtype: object) -> bool:
    """Return whether `dtype` is the dtype of a typed key."""
    return jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key)


def _key_word_count(key_dtype: object) -> int:
    """Return the number of `uint32` words in a key, or raise for an unsupported implementation."""
    implementation = key_dtype._impl  # type: ignore[attr-defined]
    if implementation.name != "threefry2x32":
        raise NotImplementedError(
            f"The key implementation `{implementation.name}` is not supported. "
            "Only `threefry2x32` is supported."
        )
    return implementation.key_shape[0]


def _lower_dynamic_slice(equation: JaxprEqn, word_count: int, operand, *indices):
    """Apply `dynamic_slice` to the key words, with the trailing axis taken whole."""
    zero = jnp.zeros((), indices[0].dtype if indices else np.int32)
    slice_sizes = (*equation.params["slice_sizes"], word_count)
    return equation.primitive.bind(operand, *indices, zero, slice_sizes=slice_sizes)


def _lower_dynamic_update_slice(equation: JaxprEqn, word_count: int, operand, update, *indices):
    """Apply `dynamic_update_slice` to the key words, with the trailing axis taken whole."""
    zero = jnp.zeros((), indices[0].dtype if indices else np.int32)
    return equation.primitive.bind(operand, update, *indices, zero)


def _lower_select_n(equation: JaxprEqn, word_count: int, which, *cases):
    """Apply `select_n` to the key words, with the selector broadcast along the trailing axis."""
    if which.ndim > 0:
        which = lax.broadcast_in_dim(which, cases[0].shape, tuple(range(which.ndim)))
    return equation.primitive.bind(which, *cases)


def _lower_slice(equation: JaxprEqn, word_count: int, operand):
    """Apply `slice` to the key words, with the trailing axis taken whole."""
    parameters = dict(equation.params)
    parameters["start_indices"] = (*parameters["start_indices"], 0)
    parameters["limit_indices"] = (*parameters["limit_indices"], word_count)
    if parameters["strides"] is not None:
        parameters["strides"] = (*parameters["strides"], 1)
    return equation.primitive.bind(operand, **parameters)


def _lower_reshape(equation: JaxprEqn, word_count: int, operand):
    """Apply `reshape` to the key words, with the trailing axis kept."""
    parameters = dict(equation.params)
    parameters["new_sizes"] = (*parameters["new_sizes"], word_count)
    return equation.primitive.bind(operand, **parameters)


def _lower_broadcast_in_dim(equation: JaxprEqn, word_count: int, operand):
    """Apply `broadcast_in_dim` to the key words, with the trailing axis kept."""
    parameters = dict(equation.params)
    shape = parameters["shape"]
    parameters["shape"] = (*shape, word_count)
    parameters["broadcast_dimensions"] = (*parameters["broadcast_dimensions"], len(shape))
    return equation.primitive.bind(operand, **parameters)


def _lower_transpose(equation: JaxprEqn, word_count: int, operand):
    """Apply `transpose` to the key words, with the trailing axis kept last."""
    permutation = equation.params["permutation"]
    return equation.primitive.bind(operand, permutation=(*permutation, len(permutation)))


def _lower_random_seed(equation: JaxprEqn, word_count: int, seeds):
    """Create the key words for an array of integer seeds."""
    return prng.random_seed_impl_base(seeds, impl=equation.params["impl"])


def _lower_random_split(equation: JaxprEqn, word_count: int, keys):
    """Split each key into `shape` keys."""
    key_aval = equation.invars[0].aval
    implementation = key_aval.dtype._impl
    return prng.random_split_impl_base(
        implementation, keys, key_aval.ndim, shape=equation.params["shape"]
    )


def _lower_random_fold_in(equation: JaxprEqn, word_count: int, keys, messages):
    """Mix each message into the matching key."""
    key_aval = equation.invars[0].aval
    return prng.random_fold_in_impl_base(key_aval.dtype._impl, keys, messages, key_aval.shape)


def _lower_random_bits(equation: JaxprEqn, word_count: int, keys):
    """Draw random bits of `bit_width` bits for each key."""
    key_aval = equation.invars[0].aval
    return prng.random_bits_impl_base(
        key_aval.dtype._impl,
        keys,
        key_aval.ndim,
        bit_width=equation.params["bit_width"],
        shape=equation.params["shape"],
    )


_RULES: dict[str, Callable[..., object]] = {
    "random_seed": _lower_random_seed,
    "random_split": _lower_random_split,
    "random_fold_in": _lower_random_fold_in,
    "random_bits": _lower_random_bits,
    "slice": _lower_slice,
    "reshape": _lower_reshape,
    "broadcast_in_dim": _lower_broadcast_in_dim,
    "transpose": _lower_transpose,
    "dynamic_slice": _lower_dynamic_slice,
    "dynamic_update_slice": _lower_dynamic_update_slice,
    "select_n": _lower_select_n,
}


def lower_key_equation(equation: JaxprEqn) -> ClosedJaxpr:
    """Return a Jaxpr that applies `equation` to key words and returns key words.

    The Jaxpr has one input for each input of `equation`, and one output for each output. A key
    array is an array of `uint32` words with one more axis than the key array.

    Raises:
        NotImplementedError: If the primitive of `equation` has no rule for key arrays, or if a
            key uses an implementation other than Threefry.
    """
    name = equation.primitive.name
    key_dtypes = [
        variable.aval.dtype
        for variable in (*equation.invars, *equation.outvars)
        if is_key_dtype(variable.aval.dtype)
    ]
    rule = _RULES.get(name)
    if rule is None:
        raise NotImplementedError(f"The primitive `{name}` is not supported for key arrays.")
    word_count = _key_word_count(key_dtypes[0])
    abstract_inputs = [
        jax.ShapeDtypeStruct(*_physical_shape_and_dtype(variable.aval))
        for variable in equation.invars
    ]
    return jax.make_jaxpr(lambda *arguments: rule(equation, word_count, *arguments))(
        *abstract_inputs
    )


def _physical_shape_and_dtype(aval: core.AbstractValue) -> tuple[Sequence[int], np.dtype]:
    """Return the shape and dtype of the words that store an array of the type `aval`."""
    physical = core.physical_aval(aval)
    return physical.shape, physical.dtype
