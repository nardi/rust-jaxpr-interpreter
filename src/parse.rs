//! Conversion from the Python Jaxpr objects to the Rust representation in `jaxpr`.
//!
//! The conversion reads the attributes of the JAX objects and copies all values, so the result
//! contains no references to Python objects. This module also contains `PyDynArray`, which reads a
//! NumPy array argument as a view without a copy. The parameters of each primitive are parsed in
//! its own module in `primitives`.

use std::collections::HashMap;

use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::{
    exceptions::{PyNotImplementedError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::dtype::{DType, DynValue, with_dtypes};
use crate::jaxpr::{
    AbstractValue, Atom, ClosedJaxpr, Equation, InputVariable, Jaxpr, VariableIndex,
};
use crate::primitives::{Call, Callback, FfiCall, Primitive, XlaCall, parse_primitive};

/// Define `PyDynArray`, with one variant for each dtype in `with_dtypes`.
macro_rules! define_py_dyn_array {
    ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
        /// A NumPy array of one of the supported dtypes, read without a copy.
        ///
        /// Each variant contains a `PyReadonlyArrayDyn` whose element type is the dtype of the
        /// NumPy array.
        #[derive(Debug)]
        pub enum PyDynArray<'py> {
            $($variant(PyReadonlyArrayDyn<'py, $element>),)*
        }

        impl PyDynArray<'_> {
            /// Create a dtype-generic view of the NumPy array, without a copy.
            pub fn as_view(&self) -> DynValue<'_> {
                match self {
                    $(PyDynArray::$variant(array) => DynValue::$variant(array.as_array().into()),)*
                }
            }

            /// Read a NumPy array of the dtype `dtype` as the matching variant.
            fn extract_with_dtype<'py>(
                array_object: &Bound<'py, PyAny>,
                dtype: DType,
            ) -> PyResult<PyDynArray<'py>> {
                match dtype {
                    $(DType::$variant => Ok(PyDynArray::$variant(array_object.cast::<PyArrayDyn<$element>>()?.readonly())),)*
                }
            }
        }
    };
}

with_dtypes!(define_py_dyn_array);

impl<'a, 'py> FromPyObject<'a, 'py> for PyDynArray<'py> {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // JAX represents literals with a few custom scalar and array types, or with Python scalars.
        // Some (like TypedNdArray) act as empty iterators and must be converted with their
        // `__array__` method, while others (like TypedInt) have no `__array__` method. Both cases
        // become a NumPy array with the dtype of the object, so that a weakly typed literal does
        // not have the platform default dtype.
        let array_object = match object.getattr("__array__") {
            Ok(array_method) => array_method.call0()?,
            Err(_) => {
                let numpy = object.py().import("numpy")?;
                // A Python scalar such as `True` has no dtype, so NumPy chooses it.
                match object.getattr("dtype") {
                    Ok(dtype) => numpy.getattr("asarray")?.call1((object, dtype))?,
                    Err(_) => numpy.getattr("asarray")?.call1((object,))?,
                }
            }
        };

        // The variant follows from the dtype of the array.
        let dtype: DType = array_object.getattr("dtype")?.extract()?;
        PyDynArray::extract_with_dtype(&array_object, dtype)
    }
}

/// Copy a NumPy array or a JAX value into an owned dtype-generic value.
pub fn parse_owned_value(object: &Bound<'_, PyAny>) -> PyResult<DynValue<'static>> {
    let array: PyDynArray = object.extract()?;
    Ok(array.as_view().into_owned())
}

/// Return whether a dtype object is the dtype of typed keys, which has an `_impl` attribute.
fn is_key_dtype(dtype: &Bound<'_, PyAny>) -> bool {
    dtype.hasattr("_impl").unwrap_or(false)
}

/// Read the shape and dtype of a JAX `ShapedArray`.
///
/// An array of typed keys has the shape and dtype of its `uint32` words. The shape has one more
/// axis, which contains the words of one key.
pub fn parse_abstract_value(object: &Bound<'_, PyAny>) -> PyResult<AbstractValue> {
    let mut shape: Vec<usize> = object.getattr("shape")?.extract()?;
    let dtype_object = object.getattr("dtype")?;
    let dtype = if is_key_dtype(&dtype_object) {
        let word_shape: Vec<usize> = dtype_object
            .getattr("_impl")?
            .getattr("key_shape")?
            .extract()?;
        shape.extend(word_shape);
        DType::U32
    } else {
        dtype_object.extract()?
    };
    Ok(AbstractValue {
        shape: shape.into_boxed_slice(),
        dtype,
    })
}

/// Read a parameter of a primitive from the `params` dictionary of an equation.
pub fn parse_parameter<'py, T>(parameters: &Bound<'py, PyDict>, name: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    parameters.as_any().get_item(name)?.extract()
}

/// Read a parameter that contains a `ClosedJaxpr`.
pub fn parse_closed_jaxpr_parameter(
    parameters: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<ClosedJaxpr> {
    parse_closed_jaxpr(&parameters.as_any().get_item(name)?)
}

/// Convert a JAX `ClosedJaxpr` to the Rust representation.
pub fn parse_closed_jaxpr(object: &Bound<'_, PyAny>) -> PyResult<ClosedJaxpr> {
    let jaxpr = parse_jaxpr(&object.getattr("jaxpr")?)?;
    let constants = parse_constants(&object.getattr("consts")?)?;
    Ok(ClosedJaxpr { jaxpr, constants })
}

/// Copy a sequence of constant values.
pub fn parse_constants(object: &Bound<'_, PyAny>) -> PyResult<Box<[DynValue<'static>]>> {
    object
        .try_iter()?
        .map(|constant| parse_owned_value(&constant?))
        .collect()
}

/// Convert a JAX `Jaxpr` to the Rust representation.
pub fn parse_jaxpr(object: &Bound<'_, PyAny>) -> PyResult<Jaxpr> {
    let mut numbering = VariableNumbering::default();
    let constant_variables = numbering.parse_input_variables(&object.getattr("constvars")?)?;
    let argument_variables = numbering.parse_input_variables(&object.getattr("invars")?)?;
    let equations = object
        .getattr("eqns")?
        .try_iter()?
        .map(|equation| numbering.parse_equation(&equation?))
        .collect::<PyResult<Box<[Equation]>>>()?;
    let outputs = numbering.parse_atoms(&object.getattr("outvars")?)?;
    Ok(Jaxpr {
        constant_variables,
        argument_variables,
        outputs,
        equations,
        variable_count: numbering.indices.len(),
    })
}

/// The names of the primitives that need a different Jaxpr when an operand or a result is a key
/// array. Their parameters describe the key array and not its words.
///
/// `lower_key_equation` in `oxijax/_keys.py` creates this Jaxpr. It raises `NotImplementedError`
/// for the primitives that do not support key arrays, such as `gather`.
const KEY_LOWERED_PRIMITIVES: [&str; 16] = [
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
];

/// Return a primitive that computes an equation whose primitive has no native implementation.
///
/// The function first creates a call of the Jaxpr that `oxijax._lowering.lower_equation`
/// returns, which applies the `impl` rule of the primitive. If the lowering fails, the function
/// creates an `XlaCall`, which runs the primitive with XLA. If both fail, the function returns
/// `error`, which reports the unsupported primitive. The exception of the lowering is its cause,
/// and a note contains the exception of the XLA compilation.
fn lower_unsupported_equation(equation: &Bound<'_, PyAny>, error: PyErr) -> PyResult<Primitive> {
    let py = equation.py();
    let lowered = py
        .import("oxijax._lowering")
        .and_then(|module| module.getattr("lower_equation"))
        .and_then(|function| function.call1((equation,)));
    match lowered {
        Ok(lowered) => Ok(Primitive::Call(Call {
            callee: parse_closed_jaxpr(&lowered)?,
        })),
        Err(cause) => match XlaCall::parse(equation) {
            Ok(call) => Ok(Primitive::XlaCall(call)),
            Err(xla_error) => {
                error.set_cause(py, Some(cause));
                error.value(py).call_method1(
                    "add_note",
                    (format!(
                        "The XLA program for the primitive failed: {xla_error}"
                    ),),
                )?;
                Err(error)
            }
        },
    }
}

/// Return whether an equation has an operand or a result with the dtype of typed keys.
fn involves_keys(equation: &Bound<'_, PyAny>) -> PyResult<bool> {
    for attribute in ["invars", "outvars"] {
        for variable in equation.getattr(attribute)?.try_iter()? {
            if is_key_dtype(&variable?.getattr("aval")?.getattr("dtype")?) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The mapping from the JAX `Var` objects in one Jaxpr to variable indices.
///
/// A `Var` is identified by the address of the Python object. The objects exist while the Jaxpr is
/// parsed, because the Jaxpr contains them, so an address cannot be reused.
#[derive(Debug, Default)]
struct VariableNumbering {
    indices: HashMap<usize, VariableIndex>,
}

impl VariableNumbering {
    /// Return the index of a `Var`, and assign the next free index if the `Var` is new.
    fn index_variable(&mut self, variable: &Bound<'_, PyAny>) -> VariableIndex {
        let next_index = self.indices.len();
        *self
            .indices
            .entry(variable.as_ptr() as usize)
            .or_insert(next_index)
    }

    /// Convert a sequence of constant or argument variables.
    fn parse_input_variables(
        &mut self,
        variables: &Bound<'_, PyAny>,
    ) -> PyResult<Box<[InputVariable]>> {
        variables
            .try_iter()?
            .map(|variable| {
                let variable = variable?;
                Ok(InputVariable {
                    index: self.index_variable(&variable),
                    abstract_value: parse_abstract_value(&variable.getattr("aval")?)?,
                })
            })
            .collect()
    }

    /// Convert a JAX `Var` or `Literal`.
    fn parse_atom(&mut self, atom: &Bound<'_, PyAny>) -> PyResult<Atom> {
        // A `Literal` has a `val` attribute, and a `Var` does not.
        let Ok(literal_value) = atom.getattr("val") else {
            return Ok(Atom::Variable(self.index_variable(atom)));
        };
        let value = parse_owned_value(&literal_value)?;

        // In a valid Jaxpr the literal value always has the dtype of its abstract value.
        let declared_dtype: DType = atom.getattr("aval")?.getattr("dtype")?.extract()?;
        if value.dtype() != declared_dtype {
            return Err(PyTypeError::new_err(format!(
                "A literal has dtype `{}`, but its abstract value has dtype `{}`.",
                value.dtype().name(),
                declared_dtype.name()
            )));
        }
        Ok(Atom::Literal(value))
    }

    /// Convert a sequence of atoms.
    fn parse_atoms(&mut self, atoms: &Bound<'_, PyAny>) -> PyResult<Box<[Atom]>> {
        atoms
            .try_iter()?
            .map(|atom| self.parse_atom(&atom?))
            .collect()
    }

    /// Convert a JAX `JaxprEqn`.
    fn parse_equation(&mut self, equation: &Bound<'_, PyAny>) -> PyResult<Equation> {
        let primitive_name: String = equation.getattr("primitive")?.getattr("name")?.extract()?;
        let parameters = equation.getattr("params")?.cast_into::<PyDict>()?;
        let primitive = if KEY_LOWERED_PRIMITIVES.contains(&primitive_name.as_str())
            && involves_keys(equation)?
        {
            let lowered = equation
                .py()
                .import("oxijax._keys")?
                .getattr("lower_key_equation")?
                .call1((equation,))?;
            Primitive::Call(Call {
                callee: parse_closed_jaxpr(&lowered)?,
            })
        } else {
            let primitive_object = equation.getattr("primitive")?;
            if let Some(callback) =
                Callback::parse(&primitive_name, &primitive_object, &parameters)?
            {
                Primitive::Callback(callback)
            } else if let Some(call) = FfiCall::parse(&primitive_name, &parameters)? {
                Primitive::FfiCall(call)
            } else {
                match parse_primitive(&primitive_name, &parameters) {
                    Err(error) if error.is_instance_of::<PyNotImplementedError>(equation.py()) => {
                        lower_unsupported_equation(equation, error)?
                    }
                    parsed => parsed?,
                }
            }
        };
        let inputs = self.parse_atoms(&equation.getattr("invars")?)?;
        let outputs = equation
            .getattr("outvars")?
            .try_iter()?
            .map(|variable| Ok(self.index_variable(&variable?)))
            .collect::<PyResult<Box<[VariableIndex]>>>()?;
        if outputs.len() != primitive.output_count(inputs.len()) {
            return Err(PyValueError::new_err(format!(
                "Primitive `{}` has {} outputs, but the equation declares {}.",
                primitive_name,
                primitive.output_count(inputs.len()),
                outputs.len()
            )));
        }
        Ok(Equation {
            inputs,
            outputs,
            primitive,
        })
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the conversion from Python Jaxpr objects.

    use pyo3::{ffi::c_str, types::PyModule};

    use super::{
        Atom, Bound, DType, PyAny, PyDict, PyDictMethods, PyModuleMethods, PyTypeError,
        PyValueError, Python, involves_keys, parse_abstract_value, parse_closed_jaxpr,
        parse_closed_jaxpr_parameter, parse_constants, parse_jaxpr, parse_owned_value,
        parse_parameter,
    };

    /// Python code that creates objects with the attributes of the JAX Jaxpr types.
    ///
    /// The embedded Python interpreter in the tests has no JAX, so the tests use these objects
    /// in place of real Jaxprs.
    const FAKE_JAX_CODE: &std::ffi::CStr = c_str!(
        r#"
from types import SimpleNamespace as Namespace
import numpy as np

def create_variable(dtype="float32"):
    return Namespace(aval=Namespace(shape=(2,), dtype=np.dtype(dtype)))

def create_literal(value, dtype):
    return Namespace(val=np.asarray(value), aval=Namespace(shape=(), dtype=np.dtype(dtype)))

def create_equation(name, invars, outvars):
    return Namespace(primitive=Namespace(name=name), invars=invars, outvars=outvars, params={})

def create_jaxpr(constvars, invars, eqns, outvars):
    return Namespace(constvars=constvars, invars=invars, eqns=eqns, outvars=outvars)

x = create_variable()
y = create_variable()
z = create_variable()
constant = create_variable()
"#
    );

    /// Run `body` with the module that `FAKE_JAX_CODE` defines.
    fn with_fake_jax(body: impl for<'py> FnOnce(Python<'py>, &Bound<'py, PyModule>)) {
        Python::initialize();
        Python::attach(|py| {
            let module =
                PyModule::from_code(py, FAKE_JAX_CODE, c"fake_jax.py", c"fake_jax").unwrap();
            body(py, &module);
        });
    }

    /// Evaluate a Python expression in the namespace of the fake JAX module.
    fn evaluate_expression<'py>(
        module: &Bound<'py, PyModule>,
        expression: &str,
    ) -> Bound<'py, PyAny> {
        let code = std::ffi::CString::new(expression).unwrap();
        module.py().eval(&code, Some(&module.dict()), None).unwrap()
    }

    /// A parameter is read from the `params` dictionary with the type that the caller names.
    #[test]
    fn parse_parameter_reads_a_typed_value_and_reports_a_missing_name() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("axis", 3).unwrap();
            assert_eq!(parse_parameter::<usize>(&parameters, "axis").unwrap(), 3);
            assert!(parse_parameter::<usize>(&parameters, "missing").is_err());
        });
    }

    /// A `ClosedJaxpr` parameter is read from the `params` dictionary.
    #[test]
    fn parse_closed_jaxpr_parameter_reads_a_nested_jaxpr() {
        with_fake_jax(|py, module| {
            let closed_jaxpr = evaluate_expression(
                module,
                "Namespace(jaxpr=create_jaxpr([], [x], [], [x]), consts=[])",
            );
            let parameters = PyDict::new(py);
            parameters.set_item("jaxpr", closed_jaxpr).unwrap();
            let parsed = parse_closed_jaxpr_parameter(&parameters, "jaxpr").unwrap();
            assert_eq!(parsed.jaxpr.argument_variables.len(), 1);
            assert!(parse_closed_jaxpr_parameter(&parameters, "missing").is_err());
        });
    }

    /// A sequence of constants is copied into one value for each element.
    #[test]
    fn parse_constants_copies_each_element() {
        with_fake_jax(|_, module| {
            let constants = evaluate_expression(
                module,
                "[np.ones(2, dtype=np.float32), np.zeros(3, dtype=np.int32)]",
            );
            let parsed = parse_constants(&constants).unwrap();
            assert_eq!(parsed.len(), 2);
            assert_eq!(parsed[1].shape(), &[3]);
        });
    }

    /// Each `Var` has one index, in the order of its first appearance.
    #[test]
    fn parse_closed_jaxpr_numbers_variables() {
        with_fake_jax(|_, module| {
            let closed_jaxpr = evaluate_expression(
                module,
                "Namespace(\
                    jaxpr=create_jaxpr([constant], [x], \
                        [create_equation('add', [constant, x], [y])], \
                        [y, x, create_literal(np.float32(1.0), 'float32')]), \
                    consts=[np.ones(2, dtype=np.float32)])",
            );
            let closed_jaxpr = parse_closed_jaxpr(&closed_jaxpr).unwrap();
            let jaxpr = &closed_jaxpr.jaxpr;
            assert_eq!(jaxpr.variable_count, 3);
            assert_eq!(jaxpr.constant_variables[0].index, 0);
            assert_eq!(jaxpr.argument_variables[0].index, 1);
            assert_eq!(&*jaxpr.equations[0].outputs, &[2]);
            assert!(matches!(jaxpr.outputs[0], Atom::Variable(2)));
            assert!(matches!(jaxpr.outputs[2], Atom::Literal(_)));
            assert_eq!(closed_jaxpr.constants.len(), 1);
        });
    }

    /// An array of keys has the shape of its words, and the dtype `uint32`.
    #[test]
    fn parse_abstract_value_expands_key_arrays() {
        with_fake_jax(|_, module| {
            let key_aval = evaluate_expression(
                module,
                "Namespace(shape=(3,), dtype=Namespace(_impl=Namespace(key_shape=(2,))))",
            );
            let parsed = parse_abstract_value(&key_aval).unwrap();
            assert_eq!(parsed.shape.as_ref(), [3, 2]);
            assert_eq!(parsed.dtype, DType::U32);
            let key_variable = evaluate_expression(
                module,
                "create_equation('slice', [Namespace(aval=Namespace(\
                    shape=(), dtype=Namespace(_impl=1)))], [])",
            );
            assert!(involves_keys(&key_variable).unwrap());
            let plain_variable = evaluate_expression(module, "create_equation('add', [x], [y])");
            assert!(!involves_keys(&plain_variable).unwrap());
        });
    }

    /// A literal whose value has a different dtype than its abstract value raises a `TypeError`.
    #[test]
    fn parse_jaxpr_rejects_literal_with_wrong_dtype() {
        with_fake_jax(|py, module| {
            let jaxpr = evaluate_expression(
                module,
                "create_jaxpr([], [], [], [create_literal(np.float64(1.0), 'float32')])",
            );
            let error = parse_jaxpr(&jaxpr).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// An equation with a different number of outputs than its primitive raises a `ValueError`.
    #[test]
    fn parse_jaxpr_rejects_wrong_output_count() {
        with_fake_jax(|py, module| {
            let jaxpr = evaluate_expression(
                module,
                "create_jaxpr([], [x], [create_equation('add', [x, x], [y, z])], [y])",
            );
            let error = parse_jaxpr(&jaxpr).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// `parse_owned_value` copies a NumPy array into a value with the same dtype and elements.
    #[test]
    fn parse_owned_value_copies_a_numpy_array() {
        Python::initialize();
        Python::attach(|py| {
            let array = py
                .eval(
                    c_str!("__import__('numpy').arange(3, dtype='int32')"),
                    None,
                    None,
                )
                .unwrap();
            let value = parse_owned_value(&array).unwrap();
            assert_eq!(value.dtype(), crate::dtype::DType::I32);
            assert_eq!(value.shape(), &[3]);
        });
    }
}
