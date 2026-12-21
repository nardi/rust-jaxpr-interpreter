//! Helpers for the Rust unit tests that parse Python objects.
//!
//! The embedded interpreter in the tests has no JAX, so it cannot import the Python package
//! `oxijax`. The tests use a replacement of the module `oxijax._compat` instead.

use pyo3::{
    prelude::*,
    sync::PyOnceLock,
    types::{PyDict, PyModule, PyTuple},
};

/// The replacement for `oxijax._compat`, which is in `sys.modules` during all tests.
static FAKE_COMPAT: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// Python code for a module that has the functions of `oxijax._compat` that the parser calls. No
/// dtype is a key dtype, and the parameters of a primitive are not changed.
const FAKE_COMPAT_CODE: &std::ffi::CStr = pyo3::ffi::c_str!(
    r#"
def find_key_word_shape(dtype):
    return None

def normalize_parameters(primitive_name, parameters):
    return parameters
"#
);

/// Add the replacement for `oxijax._compat` to `sys.modules`, unless a test added it already.
///
/// The function creates the package `oxijax` as well, so that the import of the module finds a
/// parent. A test that replaces `oxijax` temporarily does not remove the module `oxijax._compat`.
pub(crate) fn install_fake_compat(py: Python<'_>) {
    FAKE_COMPAT.get_or_init(py, || {
        let modules = py.import("sys").unwrap().getattr("modules").unwrap();
        let compat =
            PyModule::from_code(py, FAKE_COMPAT_CODE, c"fake_compat.py", c"oxijax._compat")
                .unwrap();
        if !modules.contains("oxijax").unwrap() {
            modules
                .set_item("oxijax", PyModule::new(py, "oxijax").unwrap())
                .unwrap();
        }
        modules.set_item("oxijax._compat", &compat).unwrap();
        compat.unbind()
    });
}

/// Create an object with the attributes of a JAX `Jaxpr` that has no variables and no equations.
///
/// The object has no attribute `consts`, like an open Jaxpr in JAX 0.10 and JAX 0.11.
pub(crate) fn create_empty_open_jaxpr(py: Python<'_>) -> Bound<'_, PyAny> {
    let attributes = PyDict::new(py);
    for name in ["constvars", "invars", "eqns", "outvars"] {
        attributes.set_item(name, PyTuple::empty(py)).unwrap();
    }
    let namespace = py.import("types").unwrap().getattr("SimpleNamespace");
    namespace.unwrap().call((), Some(&attributes)).unwrap()
}

#[cfg(test)]
mod tests {
    //! Tests for the helpers of the unit tests.

    use super::{create_empty_open_jaxpr, install_fake_compat};
    use pyo3::{Python, types::PyAnyMethods};

    /// After the installation, the module `oxijax._compat` returns no key shape for a dtype.
    #[test]
    fn install_fake_compat_makes_the_module_importable() {
        Python::initialize();
        Python::attach(|py| {
            install_fake_compat(py);
            install_fake_compat(py);
            let compat = py.import("oxijax._compat").unwrap();
            let result = compat.call_method1("find_key_word_shape", (py.None(),));
            assert!(result.unwrap().is_none());
        });
    }

    /// The object for an open Jaxpr has equations and no constants.
    #[test]
    fn create_empty_open_jaxpr_has_no_constants() {
        Python::initialize();
        Python::attach(|py| {
            let jaxpr = create_empty_open_jaxpr(py);
            assert!(jaxpr.hasattr("eqns").unwrap());
            assert!(!jaxpr.hasattr("consts").unwrap());
        });
    }
}
