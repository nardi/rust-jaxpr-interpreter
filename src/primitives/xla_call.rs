//! The `XlaCall` primitive, which runs a primitive without a native implementation as an XLA
//! program.
//!
//! The parser compiles the equation with `cyxla`, whose runtime executes a compiled program
//! without the Python interpreter. The interpreter calls the function `execute` of the runtime
//! directly. The runtime has global state, so one thread at a time can call it.
//!
//! The runtime copies the data of each input into a buffer of the plugin and copies each result
//! into the memory that the interpreter allocated. The interpreter passes an input without a
//! copy of its own when the array has the standard layout.

use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::{Mutex, PoisonError};

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyCapsule,
};

use super::ffi_call::{allocate_with_layout, has_layout, read_data_pointer};
use crate::dtype::DynValue;
use crate::jaxpr::AbstractValue;
use crate::parse::parse_abstract_value;

/// The number of inputs and outputs that a `cyxla` program can have.
const MAXIMUM_ARGUMENTS: usize = 8;

/// The structure `ProgramSpec` of the `cyxla` runtime, which describes a compiled program.
#[repr(C)]
pub(crate) struct ProgramSpec {
    /// The address of the loaded executable in the plugin.
    handle: *mut c_void,
    /// The number of inputs.
    input_count: c_int,
    /// The number of outputs.
    output_count: c_int,
    /// The size in bytes of each output.
    output_bytes: [i64; MAXIMUM_ARGUMENTS],
}

/// The structure `Input` of the `cyxla` runtime, which describes one input array.
#[repr(C)]
pub(crate) struct Input {
    /// The address of the first element.
    host: *mut c_void,
    /// A buffer of the plugin that shares the memory of the array, or null to copy the array.
    buffer: *mut c_void,
    /// The element type of the array in `PJRT_Buffer_Type`.
    element_type: c_int,
    /// The number of elements.
    size: i64,
}

/// The type of the function `execute` of the `cyxla` runtime. It returns 0 on success.
pub(crate) type ExecuteFunction =
    unsafe extern "C" fn(*mut ProgramSpec, *mut Input, *mut *mut c_void, c_int) -> c_int;

/// The lock that a thread holds while it calls the `cyxla` runtime.
static RUNTIME_LOCK: Mutex<()> = Mutex::new(());

/// A primitive that runs a compiled XLA program.
#[derive(Debug)]
pub struct XlaCall {
    /// The name of the JAX primitive, which error messages contain.
    name: String,
    /// The `cyxla` executable. It destroys the compiled program when the primitive is released.
    _executable: Py<PyAny>,
    /// The function that runs the program.
    execute: ExecuteFunction,
    /// The address of the loaded executable in the plugin.
    handle: usize,
    /// The element type of each input in `PJRT_Buffer_Type`.
    input_codes: Box<[c_int]>,
    /// The shape and dtype of each input.
    input_values: Box<[AbstractValue]>,
    /// The shape and dtype of each result.
    result_values: Box<[AbstractValue]>,
}

impl XlaCall {
    /// Compile the primitive of the equation with `oxijax._xla.compile_equation` and create the
    /// primitive that runs the program.
    ///
    /// The function returns an error when `cyxla` is not installed or cannot compile the
    /// equation.
    pub fn parse(equation: &Bound<'_, PyAny>) -> PyResult<Self> {
        let compiled = equation
            .py()
            .import("oxijax._xla")?
            .getattr("compile_equation")?
            .call1((equation,))?;
        let capsule = compiled.getattr("execute")?.cast_into::<PyCapsule>()?;
        // SAFETY: The name is a static string or has the lifetime of the capsule, and the
        // reference does not outlive this statement.
        let capsule_name = capsule
            .name()?
            .map(|name| unsafe { name.as_cstr() }.to_owned());
        let pointer = capsule.pointer_checked(capsule_name.as_deref())?;
        // SAFETY: The capsule is the entry `execute` of the table `__pyx_capi__` of the module
        // `cyxla._runtime`, which contains the address of the function with this signature. The
        // check of the ABI version in `compile_equation` confirms the layout of its structures.
        let execute =
            unsafe { std::mem::transmute::<*mut c_void, ExecuteFunction>(pointer.as_ptr()) };
        let parse_values = |attribute: &str| -> PyResult<Box<[AbstractValue]>> {
            equation
                .getattr(attribute)?
                .try_iter()?
                .map(|variable| parse_abstract_value(&variable?.getattr("aval")?))
                .collect()
        };
        Ok(XlaCall {
            name: equation.getattr("primitive")?.getattr("name")?.extract()?,
            _executable: compiled.getattr("executable")?.unbind(),
            execute,
            handle: compiled.getattr("handle")?.extract()?,
            input_codes: compiled.getattr("input_codes")?.extract::<Vec<_>>()?.into(),
            input_values: parse_values("invars")?,
            result_values: parse_values("outvars")?,
        })
    }

    /// Return the number of results of the program.
    pub fn output_count(&self) -> usize {
        self.result_values.len()
    }

    /// Run the program on the inputs and return its results.
    ///
    /// The function returns `ValueError` when an input does not have the shape and dtype of the
    /// equation, and `RuntimeError` when the runtime reports an error.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        if inputs.len() != self.input_values.len() {
            return Err(PyValueError::new_err(format!(
                "The XLA program for the primitive `{}` expects {} inputs, but received {}.",
                self.name,
                self.input_values.len(),
                inputs.len()
            )));
        }
        // The copies of the inputs must exist until the program returns.
        let mut copies = Vec::new();
        let mut program_inputs = Vec::with_capacity(inputs.len());
        for (position, ((input, expected), &element_type)) in inputs
            .iter()
            .zip(&self.input_values)
            .zip(&self.input_codes)
            .enumerate()
        {
            if input.dtype() != expected.dtype || input.shape() != &*expected.shape {
                return Err(PyValueError::new_err(format!(
                    "The XLA program for the primitive `{}` expects the input {position} to have \
                     dtype `{}` and shape {:?}, but it has dtype `{}` and shape {:?}.",
                    self.name,
                    expected.dtype.name(),
                    expected.shape,
                    input.dtype().name(),
                    input.shape()
                )));
            }
            let layout = create_standard_layout(input.shape().len());
            let host = if has_layout(input, &layout) {
                read_data_pointer(input)
            } else {
                let (copy, host) =
                    allocate_with_layout(input.dtype(), input.shape(), &layout, Some(input));
                copies.push(copy);
                host
            };
            program_inputs.push(Input {
                host,
                buffer: null_mut(),
                element_type,
                size: input.shape().iter().product::<usize>() as i64,
            });
        }

        let mut results = Vec::with_capacity(self.result_values.len());
        let mut result_pointers = Vec::with_capacity(self.result_values.len());
        let mut specification = ProgramSpec {
            handle: self.handle as *mut c_void,
            input_count: inputs.len() as c_int,
            output_count: self.result_values.len() as c_int,
            output_bytes: [0; MAXIMUM_ARGUMENTS],
        };
        for (position, result) in self.result_values.iter().enumerate() {
            let layout = create_standard_layout(result.shape.len());
            let (value, data) = allocate_with_layout(result.dtype, &result.shape, &layout, None);
            let bytes = result.shape.iter().product::<usize>() * result.dtype.item_size();
            specification.output_bytes[position] = bytes as i64;
            // The runtime drops an output with a null destination, which an empty result needs.
            result_pointers.push(if bytes == 0 { null_mut() } else { data });
            results.push(value);
        }

        let status = {
            let _guard = RUNTIME_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            // SAFETY: The specification and the arrays describe the inputs and the outputs of the
            // program, which the checks above confirm. The memory exists until the function
            // returns, and this thread holds the lock of the runtime.
            unsafe {
                (self.execute)(
                    &mut specification,
                    program_inputs.as_mut_ptr(),
                    result_pointers.as_mut_ptr(),
                    0,
                )
            }
        };
        if status != 0 {
            return Err(PyRuntimeError::new_err(format!(
                "The XLA program for the primitive `{}` failed: {}",
                self.name,
                read_last_error_message()
            )));
        }
        Ok(results)
    }
}

/// Return the layout of an array with the given number of axes in row-major order. The layout is
/// the list of axes from the minor axis to the major axis.
fn create_standard_layout(rank: usize) -> Vec<usize> {
    (0..rank).rev().collect()
}

/// Return the message of the last error that the `cyxla` runtime recorded, or the reason why the
/// message is not available.
fn read_last_error_message() -> String {
    Python::attach(|py| -> PyResult<String> {
        py.import("cyxla._runtime")?
            .getattr("error_info")?
            .call0()?
            .getattr("last_message")?
            .extract()
    })
    .unwrap_or_else(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    //! Tests for the primitive with functions that replace the `cyxla` runtime.

    use std::cell::RefCell;
    use std::ptr::NonNull;

    use ndarray::{arr1, arr2};
    use pyo3::{ffi::c_str, types::PyModule};

    use super::{ExecuteFunction, Input, ProgramSpec, XlaCall};
    use crate::dtype::{DType, DynValue, assert_value_eq};
    use crate::jaxpr::AbstractValue;
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::{Bound, PyAny, PyAnyMethods, PyErr, Python};
    use pyo3::types::PyCapsule;
    use std::ffi::{c_int, c_void};

    thread_local! {
        /// The lines that the last call of a replacement function recorded.
        static RECORD: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// A replacement for `execute` that records its arguments and writes twice the first input to
    /// the first output.
    unsafe extern "C" fn double_first_input(
        specification: *mut ProgramSpec,
        inputs: *mut Input,
        outputs: *mut *mut c_void,
        zero_copy: c_int,
    ) -> c_int {
        // SAFETY: The tests call the function through `XlaCall::evaluate`, which passes valid
        // pointers to one input and one output.
        let (specification, input, destination) = unsafe { (&*specification, &*inputs, *outputs) };
        let elements = input.size as usize;
        // SAFETY: The input points to `size` elements of `float32`.
        let source = unsafe { std::slice::from_raw_parts(input.host.cast::<f32>(), elements) };
        RECORD.with_borrow_mut(|record| {
            record.push(format!(
                "handle={:?} inputs={} outputs={} bytes={} type={} size={} buffer={:?} \
                 zero_copy={zero_copy} elements={source:?}",
                specification.handle,
                specification.input_count,
                specification.output_count,
                specification.output_bytes[0],
                input.element_type,
                input.size,
                input.buffer,
            ));
            record.push(format!("destination_is_null={}", destination.is_null()));
        });
        if !destination.is_null() {
            // SAFETY: The destination has room for the bytes in `output_bytes`.
            let target =
                unsafe { std::slice::from_raw_parts_mut(destination.cast::<f32>(), elements) };
            for (target_element, source_element) in target.iter_mut().zip(source) {
                *target_element = 2.0 * source_element;
            }
        }
        0
    }

    /// A replacement for `execute` that reports an error.
    unsafe extern "C" fn fail(
        _specification: *mut ProgramSpec,
        _inputs: *mut Input,
        _outputs: *mut *mut c_void,
        _zero_copy: c_int,
    ) -> c_int {
        -1
    }

    /// Create a primitive with one `float32` input and one `float32` result for a replacement of
    /// `execute`.
    fn create_call(
        execute: ExecuteFunction,
        input_shape: &[usize],
        result_shape: &[usize],
    ) -> XlaCall {
        let value = |shape: &[usize]| AbstractValue {
            shape: shape.into(),
            dtype: DType::F32,
        };
        XlaCall {
            name: "fake".to_owned(),
            _executable: Python::attach(|py| py.None()),
            execute,
            handle: 7,
            input_codes: Box::new([11]),
            input_values: Box::new([value(input_shape)]),
            result_values: Box::new([value(result_shape)]),
        }
    }

    /// Return the lines that the last call of `double_first_input` recorded.
    fn recorded_lines() -> Vec<String> {
        RECORD.take()
    }

    /// Return the message of the error that a call returned.
    fn error_message(error: PyErr) -> String {
        Python::attach(|py| error.value(py).to_string())
    }

    /// Replace modules in `sys.modules` while the function runs, and restore them afterwards. The
    /// parent package of a module needs an entry as well, because the import of a submodule imports
    /// its parent first. The real package can be missing, or it can import the module again.
    fn with_modules<'py, T>(
        py: Python<'py>,
        replacements: &[(&str, Bound<'py, PyAny>)],
        body: impl FnOnce() -> T,
    ) -> T {
        let modules = py.import("sys").unwrap().getattr("modules").unwrap();
        let originals: Vec<_> = replacements
            .iter()
            .map(|(name, _)| modules.get_item(name).ok())
            .collect();
        for (name, module) in replacements {
            modules.set_item(name, module).unwrap();
        }
        let result = body();
        for ((name, _), original) in replacements.iter().zip(originals) {
            modules.del_item(name).unwrap();
            original
                .into_iter()
                .for_each(|module| modules.set_item(name, module).unwrap());
        }
        result
    }

    /// An input with the standard layout is passed to the program, and the program writes the
    /// result.
    #[test]
    fn evaluate_runs_the_program_on_an_input() {
        let call = create_call(double_first_input, &[3], &[3]);
        assert_eq!(call.output_count(), 1);
        let input = DynValue::F32(arr1(&[1.0f32, 2.0, 3.0]).into_dyn().into());
        let outputs = call.evaluate(&[input]).unwrap();
        assert_value_eq!(outputs[0], F32, arr1(&[2.0f32, 4.0, 6.0]).into_dyn());
        let lines = recorded_lines();
        assert_eq!(
            lines[0],
            "handle=0x7 inputs=1 outputs=1 bytes=12 type=11 size=3 buffer=0x0 zero_copy=0 \
             elements=[1.0, 2.0, 3.0]"
        );
        assert_eq!(lines[1], "destination_is_null=false");
    }

    /// An input that is a transposed view reaches the program in row-major order.
    #[test]
    fn evaluate_copies_an_input_without_the_standard_layout() {
        let call = create_call(double_first_input, &[3, 2], &[3, 2]);
        let matrix = arr2(&[[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let input = DynValue::F32(matrix.t().into_dyn().into());
        let outputs = call.evaluate(&[input]).unwrap();
        assert_value_eq!(
            outputs[0],
            F32,
            arr2(&[[2.0f32, 8.0], [4.0, 10.0], [6.0, 12.0]]).into_dyn()
        );
        assert!(recorded_lines()[0].ends_with("elements=[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]"));
    }

    /// An empty result has a null destination.
    #[test]
    fn evaluate_passes_a_null_destination_for_an_empty_result() {
        let call = create_call(double_first_input, &[0], &[0]);
        let input = DynValue::F32(arr1::<f32>(&[]).into_dyn().into());
        let outputs = call.evaluate(&[input]).unwrap();
        assert_eq!(outputs[0].shape(), &[0]);
        assert_eq!(recorded_lines()[1], "destination_is_null=true");
    }

    /// An input with the wrong count, shape or dtype raises `ValueError`.
    #[test]
    fn evaluate_checks_the_inputs() {
        Python::initialize();
        let call = create_call(double_first_input, &[3], &[3]);
        let message = error_message(call.evaluate(&[]).unwrap_err());
        assert_eq!(
            message,
            "The XLA program for the primitive `fake` expects 1 inputs, but received 0."
        );
        let wrong_shape = DynValue::F32(arr1(&[1.0f32]).into_dyn().into());
        let message = error_message(call.evaluate(&[wrong_shape]).unwrap_err());
        assert!(message.contains("shape [3], but it has dtype `float32` and shape [1]"));
        let wrong_dtype = DynValue::I32(arr1(&[1, 2, 3]).into_dyn().into());
        let message = error_message(call.evaluate(&[wrong_dtype]).unwrap_err());
        assert!(message.contains("dtype `float32` and shape [3], but it has dtype `int32`"));
    }

    /// A failed program raises `RuntimeError` with the message of the `cyxla` runtime, or with the
    /// reason why the runtime has no message.
    #[test]
    fn evaluate_reports_the_error_of_the_runtime() {
        Python::initialize();
        Python::attach(|py| {
            let call = create_call(fail, &[1], &[1]);
            let input = || DynValue::F32(arr1(&[1.0f32]).into_dyn().into());
            let package = PyModule::new(py, "cyxla").unwrap().into_any();

            // A `None` entry makes the import of the module fail.
            let error = with_modules(
                py,
                &[
                    ("cyxla", package.clone()),
                    ("cyxla._runtime", py.None().into_bound(py)),
                ],
                || call.evaluate(&[input()]).unwrap_err(),
            );
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert!(error_message(error).contains("cyxla._runtime"));

            let runtime = PyModule::from_code(
                py,
                c_str!(
                    "from types import SimpleNamespace\n\
                     def error_info():\n    return SimpleNamespace(last_message='plugin failure')\n"
                ),
                c_str!("runtime.py"),
                c_str!("cyxla_runtime"),
            )
            .unwrap()
            .into_any();
            let error = with_modules(
                py,
                &[("cyxla", package), ("cyxla._runtime", runtime)],
                || call.evaluate(&[input()]).unwrap_err(),
            );
            assert_eq!(
                error_message(error),
                "The XLA program for the primitive `fake` failed: plugin failure"
            );
        });
    }

    /// `parse` reads the result of `oxijax._xla.compile_equation` and the function in its
    /// capsule.
    #[test]
    fn parse_creates_a_primitive_from_a_compiled_equation() {
        Python::initialize();
        Python::attach(|py| {
            crate::test_support::install_fake_compat(py);
            let pointer = NonNull::new(double_first_input as *mut c_void).unwrap();
            // SAFETY: The pointer is the address of a function that has the type of `execute`.
            let capsule =
                unsafe { PyCapsule::new_with_pointer(py, pointer, c"int (fake)") }.unwrap();
            let module = PyModule::from_code(
                py,
                c_str!(
                    r#"
from types import SimpleNamespace as Namespace
import numpy as np

def variable():
    return Namespace(aval=Namespace(shape=(3,), dtype=np.dtype("float32")))

equation = Namespace(
    primitive=Namespace(name="fake"), invars=[variable()], outvars=[variable()]
)

def compile_equation(equation):
    return Namespace(executable=None, handle=7, execute=capsule, input_codes=(11,))
"#
                ),
                c_str!("compiler.py"),
                c_str!("fake_compiler"),
            )
            .unwrap();
            module.setattr("capsule", capsule).unwrap();
            let package = PyModule::new(py, "oxijax").unwrap().into_any();
            let equation = module.getattr("equation").unwrap();
            let call = with_modules(
                py,
                &[("oxijax", package), ("oxijax._xla", module.into_any())],
                || XlaCall::parse(&equation),
            );

            let call = call.unwrap();
            assert_eq!(call.output_count(), 1);
            let input = DynValue::F32(arr1(&[1.0f32, 2.0, 3.0]).into_dyn().into());
            let outputs = call.evaluate(&[input]).unwrap();
            assert_value_eq!(outputs[0], F32, arr1(&[2.0f32, 4.0, 6.0]).into_dyn());
        });
    }
}
