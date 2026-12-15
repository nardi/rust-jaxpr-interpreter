"""Lookup of the native handlers that `ffi_call` equations call.

JAX stores each handler that a library registers with `jax.ffi.register_ffi_target` in the
registry of `jaxlib`. The Rust interpreter calls such a handler directly, so this module reads the
registry. It is in Python because the registry is a private part of `jaxlib`, and the parser calls
this module when it creates the primitive of an `ffi_call` equation.
"""

import jax
from jax._src.lib import _jax

__all__ = ["find_handler_capsule"]


def find_handler_capsule(target_name: str) -> object:
    """Return the capsule with the handler for the `execute` stage of a CPU target.

    A target that no library registered raises `ValueError`. `jaxlib` registers the targets of
    its own handlers when JAX initializes its CPU backend. The lookup therefore initializes the
    backend when it does not find the target.
    """
    targets = _jax.custom_call_targets("cpu")
    if target_name not in targets:
        jax.devices("cpu")
        targets = _jax.custom_call_targets("cpu")
    if target_name not in targets:
        raise ValueError(f"The FFI target `{target_name}` is not registered for the CPU platform.")
    target = targets[target_name]
    # A handler with more than one stage is registered as a dictionary with a capsule for each
    # stage. The interpreter calls only the stage that computes the results.
    if isinstance(target, dict):
        return target["execute"]
    return target
