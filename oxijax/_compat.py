"""Access to the parts of JAX and `jaxlib` that have no public interface.

This is the only module in `oxijax` that imports from `jax._src` or `jaxlib`, or that reads a
private attribute of a JAX object. The private parts differ between the supported JAX versions, so
this module contains the only code that depends on the version. The parser in Rust calls
`normalize_parameters` and `find_key_word_shape` and does not read these parts itself.
"""

from collections.abc import Mapping
from typing import Any

import jax
import numpy as np
from jax._src import core
from jax._src.lib import _jax
from jax._src.random import prng
from jax.extend.core import ClosedJaxpr

__all__ = [
    "read_custom_call_targets",
    "draw_bits_words",
    "find_key_word_shape",
    "fold_in_words",
    "read_key_implementation",
    "read_key_implementation_name",
    "read_key_word_shape",
    "normalize_parameters",
    "read_physical_shape_and_dtype",
    "create_seed_words",
    "split_words",
]


def read_custom_call_targets(platform: str) -> Mapping[str, object]:
    """Return the custom call targets that `jaxlib` and other libraries registered for a platform.

    The value of a target is a dictionary with a capsule for each stage of the handler.
    """
    return _jax.custom_call_targets(platform)


def read_key_implementation(key_dtype: object) -> Any:
    """Return the implementation object of a typed key dtype.

    The object has the attributes `name` and `key_shape`. `Any` is the narrowest type, because
    JAX does not export the class of the object.
    """
    return key_dtype._impl  # type: ignore[attr-defined]


def read_key_implementation_name(key_dtype: object) -> str:
    """Return the name of the algorithm that a typed key dtype uses, such as `threefry2x32`."""
    return read_key_implementation(key_dtype).name


def read_key_word_shape(key_dtype: object) -> tuple[int, ...]:
    """Return the shape of the `uint32` words that store one key of a typed key dtype."""
    return tuple(read_key_implementation(key_dtype).key_shape)


def find_key_word_shape(dtype: object) -> tuple[int, ...] | None:
    """Return `read_key_word_shape(dtype)` for a typed key dtype, and `None` for any other dtype."""
    return read_key_word_shape(dtype) if hasattr(dtype, "_impl") else None


def read_physical_shape_and_dtype(aval: core.AbstractValue) -> tuple[tuple[int, ...], np.dtype]:
    """Return the shape and dtype of the words that store an array of the type `aval`."""
    physical = core.physical_aval(aval)
    return tuple(physical.shape), physical.dtype


def create_seed_words(seeds: jax.Array, implementation: Any) -> jax.Array:
    """Return the key words for an array of integer seeds, as `random_seed` computes them.

    `implementation` is an object that `read_key_implementation` returns.
    """
    return prng.random_seed_impl_base(seeds, impl=implementation)


def split_words(
    key_dtype: object, words: jax.Array, key_rank: int, shape: tuple[int, ...]
) -> jax.Array:
    """Return the words of `shape` keys for each key, as `random_split` computes them."""
    return prng.random_split_impl_base(
        read_key_implementation(key_dtype), words, key_rank, shape=shape
    )


def fold_in_words(
    key_dtype: object, words: jax.Array, messages: jax.Array, key_shape: tuple[int, ...]
) -> jax.Array:
    """Return the words of the keys that mix each message into the matching key."""
    return prng.random_fold_in_impl_base(
        read_key_implementation(key_dtype), words, messages, key_shape
    )


def draw_bits_words(
    key_dtype: object,
    words: jax.Array,
    key_rank: int,
    bit_width: int,
    shape: tuple[int, ...],
    num_streams: int = 1,
) -> jax.Array:
    """Return random bits of `bit_width` bits for each key, as `random_bits` computes them.

    JAX 0.12 added the parameter `num_streams` to `random_bits`. The interpreter supports only
    the value 1, which is the only value that JAX 0.10 and JAX 0.11 have.

    Raises:
        NotImplementedError: If `num_streams` is not 1.
    """
    if num_streams != 1:
        raise NotImplementedError(
            "The primitive `random_bits` with several streams is not supported."
        )
    bits = prng.random_bits_impl_base(
        read_key_implementation(key_dtype), words, key_rank, bit_width=bit_width, shape=shape
    )
    # JAX 0.12 returns a tuple with the bits of each stream.
    return bits[0] if isinstance(bits, tuple) else bits


def normalize_parameters(primitive_name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Return the parameters of an equation in the form that the Rust parser reads.

    The names and the meaning of the parameters of a primitive can differ between JAX versions.
    This function adds the parameters of the oldest supported version when a newer version
    describes the same information in another way. The primitive `scan` has the parameters
    `num_consts` and `num_carry` in JAX 0.10. JAX 0.11 and later contain the same counts in the
    parameter `ft_in`. The primitive `composite` has a closed Jaxpr in the parameter `jaxpr` in
    JAX 0.10 and an open Jaxpr in the parameter `call_jaxpr` in JAX 0.12.

    The values of the parameters have the type `Any`, because each primitive has parameters of its
    own types.
    """
    normalized = dict(parameters)
    if primitive_name == "composite" and "jaxpr" not in normalized:
        normalized["jaxpr"] = ClosedJaxpr(normalized["call_jaxpr"], ())
    if primitive_name == "scan" and "num_consts" not in normalized:
        constants, carry, _ = parameters["ft_in"].unpack()
        normalized["num_consts"] = len(constants)
        normalized["num_carry"] = len(carry)
    return normalized
