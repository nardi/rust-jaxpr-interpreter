"""Lookup of the native handlers that `ffi_call` equations call.

JAX stores each handler that a library registers with `jax.ffi.register_ffi_target` in the
registry of `jaxlib`. The Rust interpreter calls such a handler directly, so this module reads the
registry. The parser calls this module when it creates the primitive of an `ffi_call` equation.
"""

import jax

from . import _compat

__all__ = ["find_handler_capsule"]


def find_handler_capsule(target_name: str) -> object:
    """Return the capsule with the handler for the `execute` stage of a CPU target.

    A target that no library registered raises `ValueError`. A target without a dictionary of stages
    uses the legacy custom call API, which the interpreter cannot call, and also raises
    `ValueError`. `jaxlib` registers the targets of its own handlers when JAX initializes its CPU
    backend. The lookup therefore initializes the backend when it does not find the target.
    """
    targets = _compat.read_custom_call_targets("cpu")
    if target_name not in targets:
        jax.devices("cpu")
        targets = _compat.read_custom_call_targets("cpu")
    if target_name not in targets:
        raise ValueError(f"The FFI target `{target_name}` is not registered for the CPU platform.")
    target = targets[target_name]
    # The interpreter calls only the stage that computes the results.
    if not isinstance(target, dict):
        raise ValueError(
            f"The FFI target `{target_name}` uses the legacy custom call API, "
            "which is not supported."
        )
    return target["execute"]
