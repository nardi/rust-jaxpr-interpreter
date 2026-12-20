//! The `ffi_call` primitive, which calls a native handler of the typed XLA FFI.
//!
//! JAX creates the primitive for `jax.ffi.ffi_call`. The interpreter reads the handler that a
//! library registered with `jax.ffi.register_ffi_target` and calls it directly, without XLA. Only
//! the CPU platform and the API version 4 of the custom call are supported. A handler can call
//! the functions that `xla_ffi::API` implements, and fails with an error for the other functions
//! of the C API. The interpreter calls only the `execute` stage of a handler.
//!
//! The handler reads and writes the data of the arrays in the layout that the equation requests.
//! An input with this layout is not copied. The interpreter allocates each output with the
//! requested layout, so the result needs no copy either. An input that is aliased to an output is
//! copied into the buffer of the output, and the handler receives the same pointer for both.

use std::ffi::{CString, c_int, c_void};
use std::ptr::null_mut;

use ndarray::{ArrayD, IxDyn};
use pyo3::{
    exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyCapsule, PyDict, PyFloat, PyInt, PyString},
};

use crate::dtype::{DType, DynValue, with_dtypes};
use crate::jaxpr::AbstractValue;
use crate::parse::{parse_abstract_value, parse_owned_value, parse_parameter};
use crate::xla_ffi::{
    API, ATTRIBUTE_TYPE_ARRAY, ATTRIBUTE_TYPE_DICTIONARY, ATTRIBUTE_TYPE_SCALAR,
    ATTRIBUTE_TYPE_STRING, Args, Array, Attrs, BUFFER_TYPE, Buffer, ByteSpan, CallFrame,
    ERROR_CODE_INVALID_ARGUMENT, EXECUTION_STAGE_EXECUTE, Error, Handler, Rets, Scalar,
};

/// The name of the capsules that contain a handler.
const CAPSULE_NAME: &std::ffi::CStr = c"xla._CUSTOM_CALL_TARGET";

/// The alignment in bytes that each buffer must have. XLA allocates buffers on the CPU with at
/// least this alignment, and a handler can rely on it.
const BUFFER_ALIGNMENT: usize = 16;

/// The value of an attribute of a call.
#[derive(Debug)]
enum AttributeValue {
    /// A value without axes, which is a Python `bool`, `int` or `float` or a NumPy scalar.
    Scalar(DynValue<'static>),
    /// A one-dimensional NumPy array.
    Array(DynValue<'static>),
    /// A Python `str`.
    String(String),
    /// A Python `dict`, with the entries sorted by name.
    Dictionary(Box<[(String, AttributeValue)]>),
}

/// The type of the attributes that a call frame contains. The names are sorted.
type Attributes = Box<[(String, AttributeValue)]>;

/// A primitive that calls a native handler of the typed XLA FFI.
#[derive(Debug)]
pub struct FfiCall {
    /// The name that the library registered the handler with, which error messages contain.
    target_name: String,
    /// The capsule that contains the handler. It keeps the handler registered while the
    /// primitive exists.
    _capsule: Py<PyCapsule>,
    /// The function that computes the results.
    handler: Handler,
    /// The attributes of the call, sorted by name.
    attributes: Attributes,
    /// For each input, the order of its axes in memory from the minor axis to the major axis.
    input_layouts: Box<[Box<[usize]>]>,
    /// For each output, the order of its axes in memory from the minor axis to the major axis.
    output_layouts: Box<[Box<[usize]>]>,
    /// The shape and dtype of each output.
    result_values: Box<[AbstractValue]>,
    /// The pairs of the position of an input and the position of the output that shares its
    /// buffer.
    aliases: Box<[(usize, usize)]>,
}

/// The data that the call frame needs for one buffer.
struct BufferDescription {
    /// The dtype in `XLA_FFI_DataType`.
    dtype: c_int,
    /// The size of each axis.
    dimensions: Vec<i64>,
    /// The address of the first element.
    data: *mut c_void,
}

/// Define the functions that read or create the memory of an array of any dtype.
macro_rules! define_memory_functions {
    ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
        /// Return the address of the first element of the array in a value.
        pub(super) fn read_data_pointer(value: &DynValue) -> *mut c_void {
            match value {
                $(DynValue::$variant(array) => array.as_ptr().cast_mut().cast(),)*
            }
        }

        /// Return the strides of the array in a value, in elements.
        fn read_array_strides<'v>(value: &'v DynValue<'_>) -> &'v [isize] {
            match value {
                $(DynValue::$variant(array) => array.strides(),)*
            }
        }

        /// Create an array with the layout, filled with the default element of the dtype. If
        /// `source` is a value with the same dtype and shape, the array contains its elements.
        /// The result is the value and the address of its first element.
        pub(super) fn allocate_with_layout<'a>(
            dtype: DType,
            shape: &[usize],
            layout: &[usize],
            source: Option<&DynValue>,
        ) -> (DynValue<'a>, *mut c_void) {
            match dtype {
                $(DType::$variant => {
                    let mut array: ArrayD<$element> = create_with_layout(shape, layout);
                    if let Some(DynValue::$variant(source_array)) = source {
                        array.assign(source_array);
                    }
                    let data = array.as_mut_ptr().cast();
                    (DynValue::$variant(array.into()), data)
                })*
            }
        }
    };
}

with_dtypes!(define_memory_functions);

/// Create an array of default elements with the given layout. `layout` lists the axes from the
/// minor axis to the major axis, so its last axis has the largest stride.
fn create_with_layout<T: Default + Clone>(shape: &[usize], layout: &[usize]) -> ArrayD<T> {
    let physical_shape: Vec<usize> = layout.iter().rev().map(|&axis| shape[axis]).collect();
    // The array is created in row-major order with the axes in memory order. The permutation
    // moves each axis to its logical position and keeps the memory order.
    let mut logical_to_physical = vec![0; shape.len()];
    for (physical_axis, &logical_axis) in layout.iter().rev().enumerate() {
        logical_to_physical[logical_axis] = physical_axis;
    }
    ArrayD::<T>::default(IxDyn(&physical_shape)).permuted_axes(IxDyn(&logical_to_physical))
}

/// Return whether the memory of the value has the layout and the alignment that a handler expects.
/// The interpreter passes such a value without a copy.
pub(super) fn has_layout(value: &DynValue, layout: &[usize]) -> bool {
    if value.shape().contains(&0) {
        return true;
    }
    if !(read_data_pointer(value) as usize).is_multiple_of(BUFFER_ALIGNMENT) {
        return false;
    }
    let strides = read_array_strides(value);
    let mut expected_stride: isize = 1;
    for &axis in layout {
        let length = value.shape()[axis];
        // The stride of an axis with one element does not change an address.
        if length > 1 && strides[axis] != expected_stride {
            return false;
        }
        expected_stride *= length as isize;
    }
    true
}

/// Return the value of `XLA_FFI_DataType` for a dtype.
fn xla_data_type(dtype: DType) -> c_int {
    match dtype {
        DType::Bool => 1,
        DType::I8 => 2,
        DType::I16 => 3,
        DType::I32 => 4,
        DType::I64 => 5,
        DType::U8 => 6,
        DType::U16 => 7,
        DType::U32 => 8,
        DType::U64 => 9,
        DType::F16 => 10,
        DType::F32 => 11,
        DType::F64 => 12,
        DType::C64 => 15,
        DType::BF16 => 16,
        DType::C128 => 18,
    }
}

/// Return whether the sequence is a permutation of the numbers from zero to its length.
fn is_permutation(sequence: &[usize]) -> bool {
    let mut sorted = sequence.to_vec();
    sorted.sort_unstable();
    sorted
        .iter()
        .enumerate()
        .all(|(index, &value)| index == value)
}

/// Read a layout parameter, which contains one layout for each array.
fn parse_layouts(parameters: &Bound<'_, PyDict>, name: &str) -> PyResult<Box<[Box<[usize]>]>> {
    let layouts: Vec<Vec<usize>> = parse_parameter(parameters, name)?;
    layouts
        .into_iter()
        .map(|layout| {
            if is_permutation(&layout) {
                Ok(layout.into_boxed_slice())
            } else {
                Err(PyValueError::new_err(format!(
                    "The layout {layout:?} in `{name}` is not a permutation of the axes."
                )))
            }
        })
        .collect()
}

/// Convert the Python value of an attribute.
///
/// A `HashableArray` and a `FrozenDict` are the types that JAX uses to store a NumPy array and a
/// dictionary in the parameters of an equation.
fn parse_attribute(value: &Bound<'_, PyAny>) -> PyResult<AttributeValue> {
    if value.is_instance_of::<PyBool>() {
        let scalar = ArrayD::from_elem(IxDyn(&[]), value.extract::<bool>()?);
        return Ok(AttributeValue::Scalar(DynValue::Bool(scalar.into())));
    }
    if value.is_instance_of::<PyInt>() {
        let scalar = ArrayD::from_elem(IxDyn(&[]), value.extract::<i64>()?);
        return Ok(AttributeValue::Scalar(DynValue::I64(scalar.into())));
    }
    if value.is_instance_of::<PyFloat>() {
        let scalar = ArrayD::from_elem(IxDyn(&[]), value.extract::<f64>()?);
        return Ok(AttributeValue::Scalar(DynValue::F64(scalar.into())));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(AttributeValue::String(value.extract()?));
    }
    if value.hasattr("items")? {
        return Ok(AttributeValue::Dictionary(parse_attributes(
            value.call_method0("items")?.try_iter()?,
        )?));
    }
    // A `HashableArray` contains the array in the attribute `val`.
    let array = match value.getattr("val") {
        Ok(array) => array,
        Err(_) => value.clone(),
    };
    let array = parse_owned_value(&array)?;
    match array.shape().len() {
        0 => Ok(AttributeValue::Scalar(array)),
        1 => Ok(AttributeValue::Array(array)),
        rank => Err(PyTypeError::new_err(format!(
            "An attribute that is an array must have one axis, but the array has {rank}."
        ))),
    }
}

/// Convert the pairs of a name and a value, and sort them by name.
fn parse_attributes<'py>(
    pairs: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<Attributes> {
    let mut attributes = pairs
        .map(|pair| {
            let (name, value): (String, Bound<'py, PyAny>) = pair?.extract()?;
            Ok((name, parse_attribute(&value)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    attributes.sort_by(|(left, _), (right, _)| left.cmp(right));
    Ok(attributes.into_boxed_slice())
}

/// The value of one attribute in the layout that the call frame expects.
enum EncodedValue {
    Scalar(Scalar),
    Array(Array),
    String(ByteSpan),
    Dictionary(Box<EncodedAttributes>),
}

impl EncodedValue {
    /// Return the type in `XLA_FFI_AttrType`.
    fn find_attribute_type(&self) -> c_int {
        match self {
            EncodedValue::Scalar(_) => ATTRIBUTE_TYPE_SCALAR,
            EncodedValue::Array(_) => ATTRIBUTE_TYPE_ARRAY,
            EncodedValue::String(_) => ATTRIBUTE_TYPE_STRING,
            EncodedValue::Dictionary(_) => ATTRIBUTE_TYPE_DICTIONARY,
        }
    }

    /// Return the address of the structure that a call frame contains for the value.
    fn find_pointer(&mut self) -> *mut c_void {
        match self {
            EncodedValue::Scalar(scalar) => std::ptr::from_mut(scalar).cast(),
            EncodedValue::Array(array) => std::ptr::from_mut(array).cast(),
            EncodedValue::String(string) => std::ptr::from_mut(string).cast(),
            EncodedValue::Dictionary(dictionary) => {
                std::ptr::from_mut(&mut dictionary.frame).cast()
            }
        }
    }
}

/// The attributes of a call in the layout that the call frame expects.
///
/// The structure contains pointers into the `AttributeValue`s that it was created from, and into
/// its own vectors. The vectors do not change after the creation, so the pointers are still valid
/// when the structure moves.
struct EncodedAttributes {
    /// The values of the attributes.
    values: Vec<EncodedValue>,
    /// The name of each attribute.
    names: Vec<ByteSpan>,
    /// The pointer to each name.
    name_pointers: Vec<*mut ByteSpan>,
    /// The type of each attribute.
    types: Vec<c_int>,
    /// The pointer to the value of each attribute.
    value_pointers: Vec<*mut c_void>,
    /// The structure that contains the pointers to the vectors above.
    frame: Attrs,
}

impl EncodedAttributes {
    /// Encode the attributes. The result is valid while `attributes` exists and does not move.
    fn new(attributes: &[(String, AttributeValue)]) -> Box<Self> {
        let values: Vec<EncodedValue> = attributes
            .iter()
            .map(|(_, value)| match value {
                AttributeValue::Scalar(scalar) => EncodedValue::Scalar(Scalar {
                    dtype: xla_data_type(scalar.dtype()),
                    value: read_data_pointer(scalar),
                }),
                AttributeValue::Array(array) => EncodedValue::Array(Array {
                    dtype: xla_data_type(array.dtype()),
                    size: array.shape()[0],
                    data: read_data_pointer(array),
                }),
                AttributeValue::String(string) => EncodedValue::String(ByteSpan {
                    ptr: string.as_ptr().cast(),
                    len: string.len(),
                }),
                AttributeValue::Dictionary(entries) => {
                    EncodedValue::Dictionary(EncodedAttributes::new(entries))
                }
            })
            .collect();
        let names: Vec<ByteSpan> = attributes
            .iter()
            .map(|(name, _)| ByteSpan {
                ptr: name.as_ptr().cast(),
                len: name.len(),
            })
            .collect();
        let mut encoded = Box::new(EncodedAttributes {
            types: values
                .iter()
                .map(EncodedValue::find_attribute_type)
                .collect(),
            values,
            names,
            name_pointers: Vec::new(),
            value_pointers: Vec::new(),
            frame: Attrs {
                struct_size: size_of::<Attrs>(),
                extension_start: null_mut(),
                size: 0,
                types: null_mut(),
                names: null_mut(),
                attrs: null_mut(),
            },
        });
        encoded.name_pointers = encoded.names.iter_mut().map(std::ptr::from_mut).collect();
        encoded.value_pointers = encoded
            .values
            .iter_mut()
            .map(EncodedValue::find_pointer)
            .collect();
        encoded.frame = encoded.create_frame();
        encoded
    }

    /// Return the structure that contains the pointers to the encoded attributes.
    fn create_frame(&mut self) -> Attrs {
        Attrs {
            struct_size: size_of::<Attrs>(),
            extension_start: null_mut(),
            size: self.values.len() as i64,
            types: self.types.as_mut_ptr(),
            names: self.name_pointers.as_mut_ptr(),
            attrs: self.value_pointers.as_mut_ptr(),
        }
    }
}

impl FfiCall {
    /// Create the primitive for the equation with the given name, or return `None` when the name
    /// is not `ffi_call`.
    ///
    /// A custom call API version other than 4 raises `NotImplementedError`. A target that no
    /// library registered raises `ValueError`.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        if name != "ffi_call" {
            return Ok(None);
        }
        let api_version: i64 = parse_parameter(parameters, "custom_call_api_version")?;
        if api_version != 4 {
            return Err(PyNotImplementedError::new_err(format!(
                "The custom call API version {api_version} is not supported by oxijax. Only \
                 version 4, the typed FFI, is supported."
            )));
        }
        let target_name: String = parse_parameter(parameters, "target_name")?;
        let py = parameters.py();
        let capsule = py
            .import("oxijax._ffi")?
            .getattr("find_handler_capsule")?
            .call1((&target_name,))?
            .cast_into::<PyCapsule>()?;
        // The capsules that `jaxlib` creates for the handlers have no name, and the capsules that
        // `jax.ffi.pycapsule` creates have the name `CAPSULE_NAME`.
        // SAFETY: The name is a static string or has the lifetime of the capsule, and the
        // reference does not outlive this block.
        let capsule_name: Option<CString> = capsule
            .name()?
            .map(|name| unsafe { name.as_cstr() }.to_owned());
        if let Some(name) = &capsule_name
            && name.as_c_str() != CAPSULE_NAME
        {
            return Err(PyTypeError::new_err(format!(
                "The capsule for the target `{target_name}` has the name {name:?}, but a handler \
                 has no name or the name {CAPSULE_NAME:?}."
            )));
        }
        let handler = capsule.pointer_checked(capsule_name.as_deref())?;
        // SAFETY: The registry of handlers contains capsules of handlers with the type
        // `XLA_FFI_Handler`, and the check of the capsule name above confirms the type.
        let handler = unsafe { std::mem::transmute::<*mut c_void, Handler>(handler.as_ptr()) };
        let result_values = parameters
            .as_any()
            .get_item("result_avals")?
            .try_iter()?
            .map(|value| parse_abstract_value(&value?))
            .collect::<PyResult<Box<[AbstractValue]>>>()?;
        let input_layouts = parse_layouts(parameters, "input_layouts")?;
        let output_layouts = parse_layouts(parameters, "output_layouts")?;
        let aliases: Vec<(usize, usize)> = parse_parameter(parameters, "input_output_aliases")?;
        let attributes = parse_attributes(parameters.as_any().get_item("attributes")?.try_iter()?)?;
        let call = FfiCall {
            target_name,
            _capsule: capsule.unbind(),
            handler,
            attributes,
            input_layouts,
            output_layouts,
            result_values,
            aliases: aliases.into_boxed_slice(),
        };
        call.check_parameters()?;
        Ok(Some(call))
    }

    /// Check that the layouts and the aliases match the shapes in the equation.
    fn check_parameters(&self) -> PyResult<()> {
        if self.output_layouts.len() != self.result_values.len() {
            return Err(PyValueError::new_err(format!(
                "The call of the target `{}` has {} output layouts for {} results.",
                self.target_name,
                self.output_layouts.len(),
                self.result_values.len()
            )));
        }
        for (layout, result) in self.output_layouts.iter().zip(&self.result_values) {
            if layout.len() != result.shape.len() {
                return Err(PyValueError::new_err(format!(
                    "The call of the target `{}` has the output layout {layout:?} for a result \
                     with {} axes.",
                    self.target_name,
                    result.shape.len()
                )));
            }
        }
        for &(input, output) in &self.aliases {
            if input >= self.input_layouts.len() || output >= self.result_values.len() {
                return Err(PyValueError::new_err(format!(
                    "The call of the target `{}` aliases the input {input} to the output \
                     {output}, but the equation has {} inputs and {} outputs.",
                    self.target_name,
                    self.input_layouts.len(),
                    self.result_values.len()
                )));
            }
        }
        Ok(())
    }

    /// Return the number of results of the call.
    pub fn output_count(&self) -> usize {
        self.result_values.len()
    }

    /// Call the handler on the inputs and return the results.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        if inputs.len() != self.input_layouts.len() {
            return Err(PyValueError::new_err(format!(
                "The call of the target `{}` expects {} inputs, but received {}.",
                self.target_name,
                self.input_layouts.len(),
                inputs.len()
            )));
        }
        let mut outputs = Vec::with_capacity(self.result_values.len());
        for (position, (result, layout)) in self
            .result_values
            .iter()
            .zip(&self.output_layouts)
            .enumerate()
        {
            let source = self
                .aliases
                .iter()
                .find(|&&(_, output)| output == position)
                .map(|&(input, _)| &inputs[input]);
            if let Some(source) = source
                && (source.dtype() != result.dtype || source.shape() != &*result.shape)
            {
                return Err(PyValueError::new_err(format!(
                    "The call of the target `{}` aliases the output {position} to an input with \
                     dtype `{}` and shape {:?}, but the output has dtype `{}` and shape {:?}.",
                    self.target_name,
                    source.dtype().name(),
                    source.shape(),
                    result.dtype.name(),
                    result.shape
                )));
            }
            outputs.push(allocate_with_layout(
                result.dtype,
                &result.shape,
                layout,
                source,
            ));
        }

        // The copies of the inputs must exist until the handler returns.
        let mut copies = Vec::new();
        let mut buffers = Vec::with_capacity(inputs.len() + outputs.len());
        for (position, (input, layout)) in inputs.iter().zip(&self.input_layouts).enumerate() {
            if layout.len() != input.shape().len() {
                return Err(PyValueError::new_err(format!(
                    "The call of the target `{}` expects the layout {layout:?} for the input \
                     {position}, but the input has {} axes.",
                    self.target_name,
                    input.shape().len()
                )));
            }
            let aliased_output = self
                .aliases
                .iter()
                .find(|&&(alias_input, _)| alias_input == position)
                .map(|&(_, output)| output);
            let data = if let Some(output) = aliased_output {
                outputs[output].1
            } else if has_layout(input, layout) {
                read_data_pointer(input)
            } else {
                let (copy, data) =
                    allocate_with_layout(input.dtype(), input.shape(), layout, Some(input));
                copies.push(copy);
                data
            };
            buffers.push(BufferDescription {
                dtype: xla_data_type(input.dtype()),
                dimensions: input.shape().iter().map(|&length| length as i64).collect(),
                data,
            });
        }
        for (result, (_, data)) in self.result_values.iter().zip(&outputs) {
            buffers.push(BufferDescription {
                dtype: xla_data_type(result.dtype),
                dimensions: result.shape.iter().map(|&length| length as i64).collect(),
                data: *data,
            });
        }
        self.call_handler(&mut buffers, inputs.len())?;
        Ok(outputs.into_iter().map(|(value, _)| value).collect())
    }

    /// Call the handler with a call frame for the buffers. The first `input_count` buffers are
    /// the arguments, and the other buffers are the results.
    fn call_handler(
        &self,
        descriptions: &mut [BufferDescription],
        input_count: usize,
    ) -> PyResult<()> {
        let mut buffers: Vec<Buffer> = descriptions
            .iter_mut()
            .map(|description| Buffer {
                struct_size: size_of::<Buffer>(),
                extension_start: null_mut(),
                dtype: description.dtype,
                data: description.data,
                rank: description.dimensions.len() as i64,
                dims: description.dimensions.as_mut_ptr(),
            })
            .collect();
        let mut pointers: Vec<*mut c_void> = buffers
            .iter_mut()
            .map(|buffer| std::ptr::from_mut(buffer).cast())
            .collect();
        let (argument_pointers, result_pointers) = pointers.split_at_mut(input_count);
        let mut argument_types = vec![BUFFER_TYPE; argument_pointers.len()];
        let mut result_types = vec![BUFFER_TYPE; result_pointers.len()];
        let mut attributes = EncodedAttributes::new(&self.attributes);
        let mut frame = CallFrame {
            // The structure size of the header ends after the field `attrs`, so it excludes
            // the field `future`.
            struct_size: std::mem::offset_of!(CallFrame, attrs) + size_of::<Attrs>(),
            extension_start: null_mut(),
            api: &API,
            context: null_mut(),
            stage: EXECUTION_STAGE_EXECUTE,
            args: Args {
                struct_size: size_of::<Args>(),
                extension_start: null_mut(),
                size: argument_pointers.len() as i64,
                types: argument_types.as_mut_ptr(),
                args: argument_pointers.as_mut_ptr(),
            },
            rets: Rets {
                struct_size: size_of::<Rets>(),
                extension_start: null_mut(),
                size: result_pointers.len() as i64,
                types: result_types.as_mut_ptr(),
                rets: result_pointers.as_mut_ptr(),
            },
            attrs: attributes.create_frame(),
            future: null_mut(),
        };
        // SAFETY: The frame contains pointers to vectors and to the data of the inputs and the
        // outputs, which exist until the handler returns. The handler is a function that the
        // library registered for the target, and it follows the protocol of the typed FFI.
        let error = unsafe { (self.handler)(&mut frame) };
        if error.is_null() {
            return Ok(());
        }
        // SAFETY: The handler returned a non-null error. It created the error with the function
        // `error_create` in the table, so the pointer is valid and nothing else uses it.
        let (code, message) = unsafe { Error::consume(error) };
        let message = format!(
            "The handler of the target `{}` returned the error: {message}",
            self.target_name
        );
        Err(if code == ERROR_CODE_INVALID_ARGUMENT {
            PyValueError::new_err(message)
        } else {
            PyRuntimeError::new_err(message)
        })
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `ffi_call` primitive with a handler that records its call frame.

    use std::cell::{Cell, RefCell};
    use std::ffi::CStr;

    use ndarray::{arr1, arr2};
    use pyo3::ffi::c_str;

    use super::{
        ATTRIBUTE_TYPE_ARRAY, ATTRIBUTE_TYPE_SCALAR, ATTRIBUTE_TYPE_STRING, AbstractValue, Array,
        ArrayD, AttributeValue, Attributes, Attrs, BUFFER_ALIGNMENT, Buffer, ByteSpan, CallFrame,
        DType, DynValue, ERROR_CODE_INVALID_ARGUMENT, Error, FfiCall, IxDyn, PyAnyMethods,
        PyCapsule, PyErr, PyTypeError, PyValueError, Python, Scalar, allocate_with_layout, c_int,
        c_void, create_with_layout, has_layout, is_permutation, null_mut, parse_attribute,
        parse_attributes, read_array_strides, read_data_pointer, with_dtypes, xla_data_type,
    };
    use crate::dtype::assert_value_eq;
    use crate::xla_ffi::{ERROR_CODE_INTERNAL, ERROR_CODE_UNIMPLEMENTED};

    thread_local! {
        /// The lines that the handler wrote for the last call on this thread.
        static RECORD: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        /// The error code that the handler returns, or `None` when the handler succeeds.
        static ERROR_CODE: Cell<Option<c_int>> = const { Cell::new(None) };
        /// The address of the data of each argument in the last call on this thread.
        static ARGUMENT_ADDRESSES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        /// Whether the handler writes the numbers 1, 2, ... in the memory of each result.
        static FILL_RESULTS: Cell<bool> = const { Cell::new(false) };
    }

    /// Return the text of a byte span.
    ///
    /// # Safety
    ///
    /// The span must point to valid memory.
    unsafe fn span_text(span: &ByteSpan) -> String {
        // SAFETY: The caller guarantees that the span is valid.
        let bytes = unsafe { std::slice::from_raw_parts(span.ptr.cast::<u8>(), span.len) };
        String::from_utf8_lossy(bytes).into_owned()
    }

    /// Return the text of the elements of a one-dimensional attribute or of a scalar.
    ///
    /// # Safety
    ///
    /// `data` must point to `size` elements of the type that `dtype` names.
    unsafe fn elements_text(dtype: c_int, data: *const c_void, size: usize) -> String {
        // SAFETY: The caller guarantees that the data is valid.
        unsafe {
            match dtype {
                1 | 6 => format!("{:?}", std::slice::from_raw_parts(data.cast::<u8>(), size)),
                4 => format!("{:?}", std::slice::from_raw_parts(data.cast::<i32>(), size)),
                5 => format!("{:?}", std::slice::from_raw_parts(data.cast::<i64>(), size)),
                11 => format!("{:?}", std::slice::from_raw_parts(data.cast::<f32>(), size)),
                12 => format!("{:?}", std::slice::from_raw_parts(data.cast::<f64>(), size)),
                other => format!("dtype{other}"),
            }
        }
    }

    /// Describe the attributes of a call frame as text.
    ///
    /// # Safety
    ///
    /// The attributes must be valid.
    unsafe fn describe_attributes(attributes: &Attrs) -> String {
        let mut parts = Vec::new();
        for index in 0..attributes.size as usize {
            // SAFETY: The caller guarantees that the attributes are valid.
            unsafe {
                let name = span_text(&**attributes.names.add(index));
                let value = *attributes.attrs.add(index);
                let text = match *attributes.types.add(index) {
                    ATTRIBUTE_TYPE_SCALAR => {
                        let scalar = &*value.cast::<Scalar>();
                        format!("scalar{}", elements_text(scalar.dtype, scalar.value, 1))
                    }
                    ATTRIBUTE_TYPE_ARRAY => {
                        let array = &*value.cast::<Array>();
                        format!(
                            "array{}",
                            elements_text(array.dtype, array.data, array.size)
                        )
                    }
                    ATTRIBUTE_TYPE_STRING => format!("string:{}", span_text(&*value.cast())),
                    _ => format!("dictionary{{{}}}", describe_attributes(&*value.cast())),
                };
                parts.push(format!("{name}={text}"));
            }
        }
        parts.join(",")
    }

    /// Return the buffer that a pointer in a call frame refers to.
    ///
    /// # Safety
    ///
    /// The pointer must refer to a valid buffer.
    unsafe fn buffer_at<'a>(pointers: *mut *mut c_void, index: usize) -> &'a Buffer {
        // SAFETY: The caller guarantees that the pointers are valid.
        unsafe { &*(*pointers.add(index)).cast::<Buffer>() }
    }

    /// Write a description of the call frame to `RECORD`, optionally fill the results, and return
    /// the error that `ERROR_CODE` selects.
    unsafe extern "C" fn recording_handler(frame: *mut CallFrame) -> *mut Error {
        // SAFETY: The interpreter passes a valid call frame.
        let frame = unsafe { &*frame };
        ARGUMENT_ADDRESSES.take();
        let mut lines = vec![
            format!(
                "stage={} size_matches={} version={}.{}",
                frame.stage,
                frame.struct_size == std::mem::offset_of!(CallFrame, attrs) + size_of::<Attrs>(),
                // SAFETY: The frame contains a valid table.
                unsafe { (*frame.api).api_version.major_version },
                unsafe { (*frame.api).api_version.minor_version },
            ),
            // SAFETY: The attributes of the frame are valid.
            format!("attributes={}", unsafe {
                describe_attributes(&frame.attrs)
            }),
        ];
        for index in 0..frame.args.size as usize {
            // SAFETY: The frame contains valid buffers.
            unsafe {
                let buffer = buffer_at(frame.args.args, index);
                let dimensions = std::slice::from_raw_parts(buffer.dims, buffer.rank as usize);
                let count: i64 = dimensions.iter().product();
                ARGUMENT_ADDRESSES
                    .with_borrow_mut(|addresses| addresses.push(buffer.data as usize));
                lines.push(format!(
                    "argument{index} dtype={} dimensions={dimensions:?} elements={}",
                    buffer.dtype,
                    elements_text(buffer.dtype, buffer.data, count as usize)
                ));
                if index < frame.rets.size as usize {
                    let result = buffer_at(frame.rets.rets, index);
                    lines.push(format!("same_data={}", result.data == buffer.data));
                }
            }
        }
        if FILL_RESULTS.get() {
            for index in 0..frame.rets.size as usize {
                // SAFETY: The frame contains valid `float32` buffers.
                unsafe {
                    let buffer = buffer_at(frame.rets.rets, index);
                    let dimensions = std::slice::from_raw_parts(buffer.dims, buffer.rank as usize);
                    let count: i64 = dimensions.iter().product();
                    for element in 0..count {
                        buffer
                            .data
                            .cast::<f32>()
                            .add(element as usize)
                            .write(element as f32 + 1.0);
                    }
                }
            }
        }
        RECORD.set(lines);
        match ERROR_CODE.get() {
            Some(code) => Error::create(code, "The handler failed."),
            None => null_mut(),
        }
    }

    /// Create an `FfiCall` for `recording_handler` with `float32` inputs and results.
    fn recording_call(
        py: Python<'_>,
        input_layouts: &[&[usize]],
        results: &[(&[usize], &[usize])],
        aliases: &[(usize, usize)],
        attributes: Attributes,
    ) -> FfiCall {
        ERROR_CODE.set(None);
        FILL_RESULTS.set(false);
        FfiCall {
            target_name: "recording".to_owned(),
            _capsule: PyCapsule::new(py, 0usize, None).unwrap().unbind(),
            handler: recording_handler,
            attributes,
            input_layouts: input_layouts.iter().map(|&layout| layout.into()).collect(),
            output_layouts: results.iter().map(|&(_, layout)| layout.into()).collect(),
            result_values: results
                .iter()
                .map(|&(shape, _)| AbstractValue {
                    shape: shape.into(),
                    dtype: DType::F32,
                })
                .collect(),
            aliases: aliases.into(),
        }
    }

    /// Return the lines that the last call of the handler recorded.
    fn recorded_lines() -> Vec<String> {
        RECORD.take()
    }

    /// Create a `float32` input from a two-dimensional array.
    fn matrix_input(values: ndarray::Array2<f32>) -> DynValue<'static> {
        DynValue::F32(values.into_dyn().into())
    }

    /// Return the message of the error that a call returned.
    fn error_message(error: PyErr) -> String {
        Python::attach(|py| error.value(py).to_string())
    }

    /// The call frame contains the stage, the table, the buffers and the attributes in the layout
    /// of the header.
    ///
    /// `output_count` returns the number of results.
    #[test]
    fn evaluate_passes_a_call_frame_to_the_handler() {
        Python::initialize();
        Python::attach(|py| {
            let attributes = parse_attributes(
                py.eval(
                    c_str!(
                        "iter([('flag', True), ('count', 7), ('scale', 0.5), ('name', 'abc'), \
                         ('options', {'inner': 3, 'values': __import__('numpy').array([1, 2], \
                         dtype='int32')}), ('other', __import__('numpy').float32(1.5)), \
                         ('unusual', __import__('numpy').uint16(2))])"
                    ),
                    None,
                    None,
                )
                .unwrap()
                .try_iter()
                .unwrap(),
            )
            .unwrap();
            let call = recording_call(py, &[&[1, 0]], &[(&[2, 2], &[1, 0])], &[], attributes);
            assert_eq!(call.output_count(), 1);
            let input = matrix_input(arr2(&[[1.0, 2.0], [3.0, 4.0]]));
            let outputs = call.evaluate(&[input]).unwrap();
            assert_value_eq!(
                outputs[0],
                F32,
                arr2(&[[0.0f32, 0.0], [0.0, 0.0]]).into_dyn()
            );
            let lines = recorded_lines();
            assert_eq!(lines[0], "stage=3 size_matches=true version=0.3");
            assert_eq!(
                lines[1],
                "attributes=count=scalar[7],flag=scalar[1],name=string:abc,\
                 options=dictionary{inner=scalar[3],values=array[1, 2]},other=scalar[1.5],\
                 scale=scalar[0.5],unusual=scalardtype7"
            );
            assert_eq!(
                lines[2],
                "argument0 dtype=11 dimensions=[2, 2] elements=[1.0, 2.0, 3.0, 4.0]"
            );
        });
    }

    /// An input is passed without a copy only when its layout and address match.
    ///
    /// An input with another layout is copied, and the result has the requested layout.
    #[test]
    fn evaluate_copies_an_input_only_for_a_different_layout() {
        Python::initialize();
        Python::attach(|py| {
            let input = matrix_input(arr2(&[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]));
            let address = read_data_pointer(&input) as usize;
            let row_major =
                recording_call(py, &[&[1, 0]], &[(&[2, 3], &[0, 1])], &[], Box::new([]));
            FILL_RESULTS.set(true);
            let outputs = row_major.evaluate(std::slice::from_ref(&input)).unwrap();
            let lines = recorded_lines();
            assert_eq!(
                lines[2],
                "argument0 dtype=11 dimensions=[2, 3] elements=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]"
            );
            // The handler wrote 1 to 6 in the memory of the result, whose first axis is the minor
            // axis.
            assert_value_eq!(
                outputs[0],
                F32,
                arr2(&[[1.0f32, 3.0, 5.0], [2.0, 4.0, 6.0]]).into_dyn()
            );
            // The handler receives the address of the input only when the address is aligned.
            let received = ARGUMENT_ADDRESSES.with_borrow(|addresses| addresses[0]);
            assert_eq!(
                received == address,
                address.is_multiple_of(BUFFER_ALIGNMENT)
            );

            let column_major =
                recording_call(py, &[&[0, 1]], &[(&[2, 3], &[1, 0])], &[], Box::new([]));
            column_major.evaluate(&[input]).unwrap();
            let lines = recorded_lines();
            assert_eq!(
                lines[2],
                "argument0 dtype=11 dimensions=[2, 3] elements=[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]"
            );
            let received = ARGUMENT_ADDRESSES.with_borrow(|addresses| addresses[0]);
            assert_ne!(received, address);
        });
    }

    /// `has_layout` rejects a misaligned address, accepts an empty array and ignores the stride of
    /// an axis with one element.
    #[test]
    fn has_layout_checks_alignment_strides_and_empty_arrays() {
        let base = arr1(&[0.0f32; 8]);
        let mut aligned_offset = None;
        let mut misaligned_offset = None;
        for offset in 0..4 {
            let address = base.as_ptr() as usize + offset * size_of::<f32>();
            if address.is_multiple_of(BUFFER_ALIGNMENT) {
                aligned_offset = Some(offset);
            } else {
                misaligned_offset = Some(offset);
            }
        }
        let view = |offset: usize| base.slice(ndarray::s![offset..offset + 4]);
        let aligned = view(aligned_offset.unwrap());
        assert!(has_layout(&DynValue::F32(aligned.into_dyn().into()), &[0]));
        let misaligned = view(misaligned_offset.unwrap());
        assert!(!has_layout(
            &DynValue::F32(misaligned.into_dyn().into()),
            &[0]
        ));

        let empty = DynValue::F32(ArrayD::zeros(IxDyn(&[0, 3])).into());
        assert!(has_layout(&empty, &[0, 1]));

        // The stride of the first axis does not matter, because the axis has one element.
        let single = view(aligned_offset.unwrap())
            .into_shape_with_order((1, 4))
            .unwrap();
        assert!(has_layout(
            &DynValue::F32(single.into_dyn().into()),
            &[1, 0]
        ));
        let wrong: ArrayD<f32> = create_with_layout(&[3, 4], &[0, 1]);
        assert!(!has_layout(&DynValue::F32(wrong.into()), &[1, 0]));
    }

    /// An input that is aliased to an output shares its buffer with the output, and the output
    /// receives a copy of the input.
    #[test]
    fn evaluate_aliases_an_input_to_an_output() {
        Python::initialize();
        Python::attach(|py| {
            let call = recording_call(
                py,
                &[&[1, 0], &[0]],
                &[(&[2, 2], &[1, 0])],
                &[(0, 0)],
                Box::new([]),
            );
            let input = matrix_input(arr2(&[[1.0, 2.0], [3.0, 4.0]]));
            let other = DynValue::F32(arr1(&[9.0f32]).into_dyn().into());
            let outputs = call.evaluate(&[input, other]).unwrap();
            assert_value_eq!(
                outputs[0],
                F32,
                arr2(&[[1.0f32, 2.0], [3.0, 4.0]]).into_dyn()
            );
            assert!(recorded_lines().contains(&"same_data=true".to_owned()));
        });
    }

    /// An input that is not aliased has a buffer that differs from the buffer of the result.
    #[test]
    fn evaluate_uses_separate_buffers_without_an_alias() {
        Python::initialize();
        Python::attach(|py| {
            let call = recording_call(py, &[&[1, 0]], &[(&[2, 2], &[1, 0])], &[], Box::new([]));
            call.evaluate(&[matrix_input(arr2(&[[1.0, 2.0], [3.0, 4.0]]))])
                .unwrap();
            assert!(recorded_lines().contains(&"same_data=false".to_owned()));
        });
    }

    /// The call raises a `ValueError` for the error code `INVALID_ARGUMENT` and a `RuntimeError`
    /// for other codes.
    ///
    /// The message names the target and contains the message of the handler.
    #[test]
    fn evaluate_converts_handler_errors() {
        Python::initialize();
        Python::attach(|py| {
            let call = recording_call(py, &[&[1, 0]], &[(&[2, 2], &[1, 0])], &[], Box::new([]));
            let input = matrix_input(arr2(&[[1.0, 2.0], [3.0, 4.0]]));
            for (code, is_value_error) in [
                (ERROR_CODE_INVALID_ARGUMENT, true),
                (ERROR_CODE_INTERNAL, false),
                (ERROR_CODE_UNIMPLEMENTED, false),
            ] {
                ERROR_CODE.set(Some(code));
                let error = call.evaluate(std::slice::from_ref(&input)).unwrap_err();
                assert_eq!(error.is_instance_of::<PyValueError>(py), is_value_error);
                assert_eq!(
                    error.value(py).to_string(),
                    "The handler of the target `recording` returned the error: The handler \
                     failed."
                );
            }
        });
    }

    /// The call raises a `ValueError` when the inputs, the aliases or the layouts do not match
    /// the call.
    #[test]
    fn evaluate_checks_inputs_aliases_and_layouts() {
        Python::initialize();
        Python::attach(|py| {
            let input = matrix_input(arr2(&[[1.0, 2.0], [3.0, 4.0]]));
            let call = recording_call(py, &[&[1, 0]], &[(&[2, 2], &[1, 0])], &[], Box::new([]));
            let error = call.evaluate(&[]).unwrap_err();
            assert_eq!(
                error_message(error),
                "The call of the target `recording` expects 1 inputs, but received 0."
            );

            let call = recording_call(
                py,
                &[&[1, 0]],
                &[(&[2, 3], &[1, 0])],
                &[(0, 0)],
                Box::new([]),
            );
            let error = call.evaluate(std::slice::from_ref(&input)).unwrap_err();
            assert!(error_message(error).contains("aliases the output 0 to an input"));

            let call = recording_call(py, &[&[0]], &[(&[2, 2], &[1, 0])], &[], Box::new([]));
            let error = call.evaluate(&[input]).unwrap_err();
            assert!(error_message(error).contains("expects the layout [0] for the input 0"));
        });
    }

    /// `check_parameters` rejects a layout count, a layout rank or an alias that does not match
    /// the equation.
    #[test]
    fn check_parameters_rejects_inconsistent_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let call = recording_call(py, &[&[0]], &[(&[2], &[0])], &[], Box::new([]));
            assert!(call.check_parameters().is_ok());

            let mut call = recording_call(py, &[&[0]], &[(&[2], &[0])], &[], Box::new([]));
            call.output_layouts = Box::new([]);
            let message = error_message(call.check_parameters().unwrap_err());
            assert!(message.contains("has 0 output layouts for 1 results"));

            let mut call = recording_call(py, &[&[0]], &[(&[2], &[0])], &[], Box::new([]));
            call.output_layouts = Box::new([Box::new([1, 0])]);
            let message = error_message(call.check_parameters().unwrap_err());
            assert!(message.contains("for a result with 1 axes"));

            let call = recording_call(py, &[&[0]], &[(&[2], &[0])], &[(1, 0)], Box::new([]));
            let message = error_message(call.check_parameters().unwrap_err());
            assert!(message.contains("aliases the input 1 to the output 0"));
        });
    }

    /// `parse_attribute` reads the Python types that JAX stores in the attributes of an equation
    /// and raises a `TypeError` for an array with two axes.
    #[test]
    fn parse_attribute_reads_python_values() {
        Python::initialize();
        Python::attach(|py| {
            let evaluate = |source: &CStr| py.eval(source, None, None).unwrap();
            assert!(matches!(
                parse_attribute(&evaluate(c_str!("True"))).unwrap(),
                AttributeValue::Scalar(DynValue::Bool(_))
            ));
            assert!(matches!(
                parse_attribute(&evaluate(c_str!("3"))).unwrap(),
                AttributeValue::Scalar(DynValue::I64(_))
            ));
            assert!(matches!(
                parse_attribute(&evaluate(c_str!("2.5"))).unwrap(),
                AttributeValue::Scalar(DynValue::F64(_))
            ));
            assert!(matches!(
                parse_attribute(&evaluate(c_str!("'text'"))).unwrap(),
                AttributeValue::String(text) if text == "text"
            ));
            let numpy = "__import__('numpy')";
            let hashable = format!(
                "type('HashableArray', (), {{'val': {numpy}.arange(3, dtype='float64')}})()"
            );
            let hashable = std::ffi::CString::new(hashable).unwrap();
            assert!(matches!(
                parse_attribute(&evaluate(&hashable)).unwrap(),
                AttributeValue::Array(DynValue::F64(_))
            ));
            let array = std::ffi::CString::new(format!("{numpy}.uint8(3)")).unwrap();
            assert!(matches!(
                parse_attribute(&evaluate(&array)).unwrap(),
                AttributeValue::Scalar(DynValue::U8(_))
            ));
            let matrix = std::ffi::CString::new(format!("{numpy}.zeros((2, 2))")).unwrap();
            let error = parse_attribute(&evaluate(&matrix)).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert_eq!(
                error.value(py).to_string(),
                "An attribute that is an array must have one axis, but the array has 2."
            );
        });
    }

    /// `parse_attribute` raises a `TypeError` for an invalid value inside a dictionary.
    #[test]
    fn parse_attribute_rejects_invalid_values_in_dictionaries() {
        Python::initialize();
        Python::attach(|py| {
            let value = py
                .eval(
                    c_str!("{'matrix': __import__('numpy').zeros((2, 2))}"),
                    None,
                    None,
                )
                .unwrap();
            let error = parse_attribute(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The memory functions create arrays with the requested strides for each dtype.
    ///
    /// They copy the elements of a source and return the address of the first element.
    #[test]
    fn memory_functions_support_each_dtype() {
        macro_rules! check_dtype {
            ($($variant:ident: $element:ty, $name:literal, $kind:literal, $size:literal;)*) => {
                $(
                    let (value, data) =
                        allocate_with_layout(DType::$variant, &[2, 3], &[0, 1], None);
                    assert_eq!(value.dtype(), DType::$variant);
                    assert_eq!(read_array_strides(&value), &[1, 2]);
                    assert_eq!(read_data_pointer(&value), data);
                    let (copy, _) = allocate_with_layout(
                        DType::$variant, &[2, 3], &[1, 0], Some(&value),
                    );
                    assert_eq!(read_array_strides(&copy), &[3, 1]);
                )*
            };
        }
        with_dtypes!(check_dtype);
    }

    /// `create_with_layout` creates an array with the strides that the layout requires.
    #[test]
    fn create_with_layout_orders_the_strides() {
        let row_major: ArrayD<f32> = create_with_layout(&[2, 3, 4], &[2, 1, 0]);
        assert_eq!(row_major.strides(), &[12, 4, 1]);
        let column_major: ArrayD<f32> = create_with_layout(&[2, 3, 4], &[0, 1, 2]);
        assert_eq!(column_major.strides(), &[1, 2, 6]);
        let mixed: ArrayD<f32> = create_with_layout(&[2, 3, 4], &[1, 2, 0]);
        assert_eq!(mixed.strides(), &[12, 1, 3]);
    }

    /// `is_permutation` accepts the permutations of the axes only.
    #[test]
    fn is_permutation_checks_the_values() {
        assert!(is_permutation(&[]));
        assert!(is_permutation(&[2, 0, 1]));
        assert!(!is_permutation(&[0, 0]));
        assert!(!is_permutation(&[1, 2]));
    }

    /// `xla_data_type` returns the values of the enumeration in the header.
    #[test]
    fn xla_data_type_returns_header_values() {
        let expected = [
            (DType::Bool, 1),
            (DType::I8, 2),
            (DType::I16, 3),
            (DType::I32, 4),
            (DType::I64, 5),
            (DType::U8, 6),
            (DType::U16, 7),
            (DType::U32, 8),
            (DType::U64, 9),
            (DType::F16, 10),
            (DType::F32, 11),
            (DType::F64, 12),
            (DType::C64, 15),
            (DType::BF16, 16),
            (DType::C128, 18),
        ];
        for (dtype, value) in expected {
            assert_eq!(xla_data_type(dtype), value);
        }
    }
}
