//! The native extension module `oxijax._native`, which evaluates Jaxprs in Rust.
//!
//! The crate converts a Jaxpr to its own representation in `parse`, and evaluates it with the
//! interpreter in `interpreter`. The primitives are in `primitives`, with one module for each
//! family. The Python interface is in `native_jaxpr`, and this module registers it.

mod dtype;
mod interpreter;
mod jaxpr;
mod native_jaxpr;
mod parse;
mod primitives;
mod simd;
#[cfg(test)]
mod test_support;
mod xla_ffi;

use pyo3::prelude::*;

use crate::native_jaxpr::NativeJaxpr;

/// Register the classes of the extension module.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeJaxpr>()
}
