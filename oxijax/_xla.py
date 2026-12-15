"""Compilation of single equations to XLA programs that the interpreter runs through `cyxla`.

The interpreter has no native implementation for some primitives, such as the sparse solvers in
other libraries. The `impl` rule of these primitives cannot be lowered to other primitives. XLA can
run these primitives, because JAX has a lowering rule for each primitive that it can compile.
`compile_equation` lowers one equation with `cyxla.lower`, compiles it with `cyxla` and returns what
the Rust code needs to run the program without the Python interpreter. The `cyxla` runtime executes
a program from native code without the GIL. Only Cython code can read the handle of a compiled
program, so this module reads the handle from the memory of the `Executable` object.
"""

import ctypes
from typing import NamedTuple

import jax
import numpy as np
from jax.extend.core import JaxprEqn

__all__ = ["CompiledEquation", "compile_equation"]

SUPPORTED_ABI_VERSION = 5
"""The `ABI_VERSION` of the `cyxla` runtime for which the size and the offsets below are valid."""
EXECUTABLE_SIZE = 72
"""The size in bytes of an `Executable` object. The object contains the object header, a pointer to
the table of C methods, the handle, the number of outputs and four object pointers."""
HANDLE_OFFSET = 24
"""The offset in bytes of the handle in an `Executable` object."""
OUTPUT_COUNT_OFFSET = 32
"""The offset in bytes of the number of outputs in an `Executable` object."""
MAXIMUM_INPUTS = 8
"""The largest number of inputs that `cyxla.ProgramSpec` supports."""
MAXIMUM_OUTPUTS = 8
"""The largest number of outputs that `cyxla.ProgramSpec` supports."""


class CompiledEquation(NamedTuple):
    """The result of `compile_equation`."""

    executable: object
    """The `cyxla` executable, which destroys the compiled program when it is released."""
    handle: int
    """The address of the loaded executable in the PJRT plugin."""
    execute: object
    """The capsule that contains the function `cyxla._runtime.execute`."""
    input_codes: tuple[int, ...]
    """The PJRT element type of each input."""


def read_handle(executable: object) -> int:
    """Return the address of the loaded executable in a `cyxla` `Executable` object.

    The function checks the layout that it relies on, and raises `NotImplementedError` for a
    `cyxla` version with another layout.
    """
    from cyxla import _runtime

    if (
        ctypes.sizeof(ctypes.c_void_p) != 8
        or _runtime.abi_version() != SUPPORTED_ABI_VERSION
        or type(executable).__basicsize__ != EXECUTABLE_SIZE
        or ctypes.c_int32.from_address(id(executable) + OUTPUT_COUNT_OFFSET).value
        != executable.num_outputs
    ):
        raise NotImplementedError(
            "The installed version of `cyxla` has an `Executable` layout that oxijax does not "
            f"support. oxijax supports the ABI version {SUPPORTED_ABI_VERSION}."
        )
    return ctypes.c_uint64.from_address(id(executable) + HANDLE_OFFSET).value


def compile_equation(equation: JaxprEqn) -> CompiledEquation:
    """Compile the primitive of an equation to an XLA program for the CPU.

    The program takes the inputs of the equation, including its literals, and returns its outputs.
    `cyxla` stores the compiled program on disk, so a later run of the same equation does not
    compile it again. The function raises `NotImplementedError` if a dtype, the number of inputs or
    the number of outputs is outside the limits of `cyxla`. It raises `ImportError` if `cyxla` is
    not installed.
    """
    import cyxla
    from cyxla import _runtime

    primitive = equation.primitive
    if len(equation.invars) > MAXIMUM_INPUTS or len(equation.outvars) > MAXIMUM_OUTPUTS:
        raise NotImplementedError(
            f"The primitive `{primitive.name}` has {len(equation.invars)} inputs and "
            f"{len(equation.outvars)} outputs, but `cyxla` runs programs with at most "
            f"{MAXIMUM_INPUTS} inputs and {MAXIMUM_OUTPUTS} outputs."
        )
    bind_parameters = primitive.get_bind_params(equation.params)
    shapes = [
        jax.ShapeDtypeStruct(variable.aval.shape, variable.aval.dtype)
        for variable in equation.invars
    ]

    def apply_primitive(*arguments):
        """Apply the primitive and return its outputs as a tuple."""
        results = primitive.bind(*arguments, **bind_parameters)
        return tuple(results) if primitive.multiple_results else (results,)

    program = cyxla.lower(apply_primitive, shapes, platform="cpu", custom_calls="detect")
    executable, _ = cyxla.compile_program(program)
    expected_outputs = tuple(
        (np.dtype(variable.aval.dtype), tuple(variable.aval.shape)) for variable in equation.outvars
    )
    expected_inputs = tuple((np.dtype(shape.dtype), tuple(shape.shape)) for shape in shapes)
    if (
        tuple((type_.dtype, type_.shape) for type_ in program.input_types) != expected_inputs
        or tuple((type_.dtype, type_.shape) for type_ in executable.output_types)
        != expected_outputs
    ):
        raise NotImplementedError(
            f"The program for the primitive `{primitive.name}` has other types than the "
            "equation. The types differ when a 64-bit dtype is used while `jax_enable_x64` is "
            "off."
        )
    return CompiledEquation(
        executable=executable,
        handle=read_handle(executable),
        execute=_runtime.__pyx_capi__["execute"],
        input_codes=tuple(_runtime.CODES[dtype] for dtype, _ in expected_inputs),
    )
