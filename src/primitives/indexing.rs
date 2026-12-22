//! The primitives that read or write elements of an array at positions from an index array.
//!
//! `gather` copies a window of the operand for each row of the index array. The `scatter`
//! primitives combine a window of the updates into a copy of the operand for each row. Both follow
//! the XLA definition with dimension numbers, so that one implementation covers every form of
//! indexing in `jax.numpy`. The index vector is always the last axis of the index array, as in JAX.
//!
//! The implementation creates the offsets of the elements of one window once, and adds them to the
//! offset of the start of each window. A scalar window is the case `x[i, j]`, and a window with
//! the whole trailing axes is the case `x[i]`. These cases need no special code.

use std::borrow::Cow;

use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{
    PyResult,
    exceptions::{PyNotImplementedError, PyTypeError},
    prelude::*,
    types::{PyBool, PyDict},
};

use super::arithmetic::XlaArithmetic;
use super::binary::{select_maximum, select_minimum};
use super::create_invalid_parameter_error;
use crate::dtype::{DynValue, dispatch_all};
use crate::parse::parse_parameter;

/// The treatment of a window that is not inside the operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexMode {
    /// The start of the window is moved to the nearest start for which the window is inside the
    /// operand.
    Clip,
    /// A window that is not inside the operand is filled with the fill value by `gather` and is
    /// skipped by `scatter`.
    FillOrDrop,
}

impl IndexMode {
    /// Read the `mode` parameter, which is a `GatherScatterMode` of JAX.
    ///
    /// The mode `PROMISE_IN_BOUNDS` has no defined result for an index outside the operand. XLA
    /// clamps the index in `gather` and skips the window in `scatter`, so the same results are
    /// used here. The mode `ONE_HOT` raises `NotImplementedError`.
    fn parse(parameters: &Bound<'_, PyDict>, is_gather: bool) -> PyResult<Self> {
        let mode = parameters.as_any().get_item("mode")?;
        let name: String = mode.getattr("name")?.extract()?;
        match (name.as_str(), is_gather) {
            ("CLIP", _) | ("PROMISE_IN_BOUNDS", true) => Ok(IndexMode::Clip),
            ("FILL_OR_DROP", _) | ("PROMISE_IN_BOUNDS", false) => Ok(IndexMode::FillOrDrop),
            _ => Err(PyNotImplementedError::new_err(format!(
                "The index mode `{name}` is not supported by oxijax."
            ))),
        }
    }
}

/// The value that `gather` writes for a window that is not inside the operand. The value still has
/// the Python type of the parameter, and not the dtype of the operand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FillValue {
    /// A Python `bool`.
    Boolean(bool),
    /// An integer, such as a Python `int`.
    Integer(i128),
    /// A floating point number, such as a Python `float`.
    Float(f64),
}

impl FillValue {
    /// Read a Python scalar, which is a `bool`, an integer or a floating point number.
    fn parse(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        if object.is_instance_of::<PyBool>() {
            return Ok(FillValue::Boolean(object.extract()?));
        }
        match object.extract::<i128>() {
            Ok(integer) => Ok(FillValue::Integer(integer)),
            Err(_) => Ok(FillValue::Float(object.extract()?)),
        }
    }
}

/// An element type that `gather` and `scatter` support, with the fill value that JAX uses when the
/// parameters have none.
trait Indexable: Copy {
    /// Return the fill value for a `gather` without the `fill_value` parameter. This is NaN for a
    /// floating point type and `true` for `bool`. It is the smallest value for a signed integer
    /// type and the largest value for an unsigned integer type.
    fn create_default_fill() -> Self;

    /// Convert a `fill_value` parameter to this element type.
    fn from_fill(fill: FillValue) -> Self;
}

/// Implement `Indexable` for an integer type with the given default fill value.
macro_rules! implement_indexable_integer {
    ($($element:ty => $default:expr),+ $(,)?) => {
        $(impl Indexable for $element {
            fn create_default_fill() -> Self {
                $default
            }

            // The conversions truncate, as the conversion of a NumPy scalar to an integer dtype
            // does.
            fn from_fill(fill: FillValue) -> Self {
                match fill {
                    FillValue::Boolean(value) => value as $element,
                    FillValue::Integer(value) => value as $element,
                    FillValue::Float(value) => value as $element,
                }
            }
        })+
    };
}

implement_indexable_integer!(
    i8 => i8::MIN, i16 => i16::MIN, i32 => i32::MIN, i64 => i64::MIN,
    u8 => u8::MAX, u16 => u16::MAX, u32 => u32::MAX, u64 => u64::MAX,
);

/// Implement `Indexable` for a floating point type.
macro_rules! implement_indexable_float {
    ($($element:ty),+) => {
        $(impl Indexable for $element {
            fn create_default_fill() -> Self {
                <$element>::NAN
            }

            fn from_fill(fill: FillValue) -> Self {
                match fill {
                    FillValue::Boolean(value) => f64::from(u8::from(value)) as $element,
                    FillValue::Integer(value) => value as $element,
                    FillValue::Float(value) => value as $element,
                }
            }
        })+
    };
}

implement_indexable_float!(f32, f64);

/// Implement `Indexable` for a half-precision floating point type.
macro_rules! implement_indexable_half {
    ($($element:ty),+) => {
        $(impl Indexable for $element {
            fn create_default_fill() -> Self {
                <$element>::NAN
            }

            fn from_fill(fill: FillValue) -> Self {
                match fill {
                    FillValue::Boolean(value) => <$element>::from_f64(f64::from(u8::from(value))),
                    FillValue::Integer(value) => <$element>::from_f64(value as f64),
                    FillValue::Float(value) => <$element>::from_f64(value),
                }
            }
        })+
    };
}

implement_indexable_half!(half::f16, half::bf16);

/// Implement `Indexable` for a complex type, where a fill value is the real part.
macro_rules! implement_indexable_complex {
    ($($element:ty),+) => {
        $(impl Indexable for num_complex::Complex<$element> {
            fn create_default_fill() -> Self {
                num_complex::Complex::new(<$element>::NAN, <$element>::NAN)
            }

            fn from_fill(fill: FillValue) -> Self {
                num_complex::Complex::new(<$element>::from_fill(fill), 0.0)
            }
        })+
    };
}

implement_indexable_complex!(f32, f64);

impl Indexable for bool {
    fn create_default_fill() -> Self {
        true
    }

    fn from_fill(fill: FillValue) -> Self {
        match fill {
            FillValue::Boolean(value) => value,
            FillValue::Integer(value) => value != 0,
            FillValue::Float(value) => value != 0.0,
        }
    }
}

/// The dimension numbers of a `gather`, which are the fields of `GatherDimensionNumbers` in JAX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherDimensionNumbers {
    /// The axes of the result that hold the elements of a window.
    pub offset_dims: Box<[usize]>,
    /// The axes of the operand that a window has with size 1 and that the result does not have.
    pub collapsed_slice_dims: Box<[usize]>,
    /// The axis of the operand for each entry of an index vector.
    pub start_index_map: Box<[usize]>,
    /// The axes of the operand that are paired with axes of the index array.
    pub operand_batching_dims: Box<[usize]>,
    /// The axes of the index array that are paired with `operand_batching_dims`.
    pub start_indices_batching_dims: Box<[usize]>,
}

/// The dimension numbers of a `scatter`, which are the fields of `ScatterDimensionNumbers` in JAX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScatterDimensionNumbers {
    /// The axes of the updates that hold the elements of a window.
    pub update_window_dims: Box<[usize]>,
    /// The axes of the operand that a window has with size 1 and that the updates do not have.
    pub inserted_window_dims: Box<[usize]>,
    /// The axis of the operand for each entry of an index vector.
    pub scatter_dims_to_operand_dims: Box<[usize]>,
    /// The axes of the operand that are paired with axes of the index array.
    pub operand_batching_dims: Box<[usize]>,
    /// The axes of the index array that are paired with `operand_batching_dims`.
    pub scatter_indices_batching_dims: Box<[usize]>,
}

/// Read a field of a dimension numbers object as a list of axes.
fn parse_axes(numbers: &Bound<'_, PyAny>, field: &str) -> PyResult<Box<[usize]>> {
    let axes: Vec<usize> = numbers.getattr(field)?.extract()?;
    Ok(axes.into_boxed_slice())
}

/// The `gather` primitive, which copies a window of the operand for each index vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Gather {
    /// The assignment of the axes of the operand and the result.
    pub dimension_numbers: GatherDimensionNumbers,
    /// The size of a window along each axis of the operand.
    pub slice_sizes: Box<[usize]>,
    /// The treatment of a window that is not inside the operand.
    pub mode: IndexMode,
    /// The value in a window that is not inside the operand, when the mode is `FillOrDrop`.
    pub fill_value: Option<FillValue>,
}

impl Gather {
    /// Read the `dimension_numbers`, `slice_sizes`, `mode` and `fill_value` parameters. The
    /// parameters `indices_are_sorted` and `unique_indices` do not change the results and are
    /// ignored.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let numbers = parameters.as_any().get_item("dimension_numbers")?;
        let dimension_numbers = GatherDimensionNumbers {
            offset_dims: parse_axes(&numbers, "offset_dims")?,
            collapsed_slice_dims: parse_axes(&numbers, "collapsed_slice_dims")?,
            start_index_map: parse_axes(&numbers, "start_index_map")?,
            operand_batching_dims: parse_axes(&numbers, "operand_batching_dims")?,
            start_indices_batching_dims: parse_axes(&numbers, "start_indices_batching_dims")?,
        };
        let slice_sizes: Vec<usize> = parse_parameter(parameters, "slice_sizes")?;
        let fill_object = parameters.as_any().get_item("fill_value")?;
        let fill_value = if fill_object.is_none() {
            None
        } else {
            Some(FillValue::parse(&fill_object)?)
        };
        Ok(Gather {
            dimension_numbers,
            slice_sizes: slice_sizes.into_boxed_slice(),
            mode: IndexMode::parse(parameters, true)?,
            fill_value,
        })
    }

    /// Copy the windows of `operand` that the rows of `indices` select.
    pub fn evaluate<'r>(&self, operand: &DynValue, indices: &DynValue) -> PyResult<DynValue<'r>> {
        let indices = IndexArray::read("gather", indices)?;
        dispatch_all!(operand, |array| self.gather(array, &indices))
    }

    /// Copy the windows of an array that the rows of an index array select.
    fn gather<T: Indexable>(
        &self,
        operand: &CowArray<T, IxDyn>,
        indices: &IndexArray,
    ) -> PyResult<ArrayD<T>> {
        let numbers = &self.dimension_numbers;
        let operand_shape = operand.shape();
        let rank = operand_shape.len();
        let batch_shape = indices.read_batch_shape("gather", numbers.start_index_map.len())?;
        let slice_sizes = &self.slice_sizes;
        if slice_sizes.len() != rank
            || slice_sizes
                .iter()
                .zip(operand_shape)
                .any(|(size, operand_size)| size > operand_size)
        {
            return Err(create_invalid_parameter_error(
                "gather",
                format!(
                    "The slice sizes {slice_sizes:?} do not fit the operand shape \
                     {operand_shape:?}."
                ),
            ));
        }
        let skipped_dims: Vec<usize> = numbers
            .collapsed_slice_dims
            .iter()
            .chain(&numbers.operand_batching_dims)
            .copied()
            .collect();
        let window_dims = find_window_axes("gather", rank, &skipped_dims)?;
        for &dimension in &skipped_dims {
            if slice_sizes[dimension] > 1 {
                return Err(create_invalid_parameter_error(
                    "gather",
                    format!("A collapsed or batching axis {dimension} must have the slice size 1."),
                ));
            }
        }
        check_axes("gather", &numbers.start_index_map, rank)?;
        check_batching(
            "gather",
            operand_shape,
            &numbers.operand_batching_dims,
            batch_shape,
            &numbers.start_indices_batching_dims,
        )?;
        if numbers.offset_dims.len() != window_dims.len() {
            return Err(create_invalid_parameter_error(
                "gather",
                format!(
                    "There are {} offset axes, but the windows have {} axes.",
                    numbers.offset_dims.len(),
                    window_dims.len()
                ),
            ));
        }

        // The result has the axes of the windows at the offset axes and the axes of the index
        // array in the other positions.
        let result_rank = batch_shape.len() + window_dims.len();
        check_axes("gather", &numbers.offset_dims, result_rank)?;
        check_increasing("gather", &numbers.offset_dims)?;
        let batch_result_dims: Vec<usize> = (0..result_rank)
            .filter(|dimension| !numbers.offset_dims.contains(dimension))
            .collect();
        let mut result_shape = vec![0; result_rank];
        for (&dimension, &size) in batch_result_dims.iter().zip(batch_shape) {
            result_shape[dimension] = size;
        }
        for (&dimension, &window_dim) in numbers.offset_dims.iter().zip(&window_dims) {
            result_shape[dimension] = slice_sizes[window_dim];
        }

        let operand_strides = compute_row_major_strides(operand_shape);
        let result_strides = compute_row_major_strides(&result_shape);
        let window_shape: Vec<usize> = window_dims
            .iter()
            .map(|&dimension| slice_sizes[dimension])
            .collect();
        let window_operand_strides: Vec<usize> = window_dims
            .iter()
            .map(|&dimension| operand_strides[dimension])
            .collect();
        let window_result_strides: Vec<usize> = numbers
            .offset_dims
            .iter()
            .map(|&dimension| result_strides[dimension])
            .collect();
        let runs = WindowRuns::new(
            &window_shape,
            &window_operand_strides,
            &window_result_strides,
        );
        let batch_result_strides: Vec<usize> = batch_result_dims
            .iter()
            .map(|&dimension| result_strides[dimension])
            .collect();

        let fill = self
            .fill_value
            .map_or_else(T::create_default_fill, T::from_fill);
        let mut result = vec![fill; result_shape.iter().product()];
        let operand_data = read_in_standard_layout(operand);
        let resolver = StartResolver::new(
            self.mode,
            operand_shape,
            &operand_strides,
            slice_sizes,
            &numbers.start_index_map,
            &numbers.operand_batching_dims,
            &numbers.start_indices_batching_dims,
        );
        let vector_size = numbers.start_index_map.len();
        // The window starts are resolved before any element is copied. The copies then read the
        // operand at independent random offsets, so the processor can overlap the loads.
        let mut windows: Vec<(usize, usize)> = Vec::with_capacity(batch_shape.iter().product());
        for_each_position(
            batch_shape,
            &batch_result_strides,
            !numbers.operand_batching_dims.is_empty(),
            |flat_index, result_start, position| {
                let index_vector = &indices.values[flat_index * vector_size..][..vector_size];
                // A window that is not inside the operand keeps the fill value.
                if let Some(operand_start) = resolver.resolve(index_vector, position) {
                    windows.push((operand_start, result_start));
                }
            },
        );
        if let Some((operand_offset, result_offset)) = runs.read_single_element() {
            for &(operand_start, result_start) in &windows {
                result[result_start + result_offset] = operand_data[operand_start + operand_offset];
            }
        } else {
            for &(operand_start, result_start) in &windows {
                for (&operand_offset, &result_offset) in
                    runs.first_starts.iter().zip(&runs.second_starts)
                {
                    let source = &operand_data[operand_start + operand_offset..][..runs.length];
                    let target = &mut result[result_start + result_offset..][..runs.length];
                    target.copy_from_slice(source);
                }
            }
        }
        Ok(ArrayD::from_shape_vec(IxDyn(&result_shape), result)
            .expect("The result has the number of elements of its shape."))
    }
}

/// The way that `scatter` combines an update with the element of the operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterOperation {
    /// The update replaces the element. For equal positions, the last update is stored.
    Replace,
    /// The element and the update are added.
    Add,
    /// The update is subtracted from the element.
    Subtract,
    /// The element and the update are multiplied.
    Multiply,
    /// The result is the smaller value of the element and the update.
    Minimum,
    /// The result is the larger value of the element and the update.
    Maximum,
}

/// An element type that `scatter` supports, with the result of each combination.
trait Scattered: Indexable {
    /// Combine an element of the operand with an update.
    fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self;
}

/// Implement `Scattered` for an integer type, where the arithmetic wraps around on overflow.
macro_rules! implement_scattered_integer {
    ($($element:ty),+) => {
        $(impl Scattered for $element {
            fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self {
                match operation {
                    ScatterOperation::Replace => update,
                    ScatterOperation::Add => current.xla_add(update),
                    ScatterOperation::Subtract => current.xla_sub(update),
                    ScatterOperation::Multiply => current.xla_mul(update),
                    ScatterOperation::Minimum => current.min(update),
                    ScatterOperation::Maximum => current.max(update),
                }
            }
        })+
    };
}

implement_scattered_integer!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Implement `Scattered` for a floating point type. The minimum and the maximum return NaN when an
/// operand is NaN, as the JAX primitives `min` and `max` do.
macro_rules! implement_scattered_float {
    ($($element:ty),+) => {
        $(impl Scattered for $element {
            fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self {
                match operation {
                    ScatterOperation::Replace => update,
                    ScatterOperation::Add => current + update,
                    ScatterOperation::Subtract => current - update,
                    ScatterOperation::Multiply => current * update,
                    ScatterOperation::Minimum => select_minimum(current, update),
                    ScatterOperation::Maximum => select_maximum(current, update),
                }
            }
        })+
    };
}

implement_scattered_float!(f32, f64);

/// Implement `Scattered` for a half-precision floating point type. The arithmetic rounds to the
/// half-precision type after each operation, as XLA does.
macro_rules! implement_scattered_half {
    ($($element:ty),+) => {
        $(impl Scattered for $element {
            fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self {
                let (current_wide, update_wide) = (current.to_f32(), update.to_f32());
                let combined = match operation {
                    ScatterOperation::Replace => return update,
                    ScatterOperation::Add => current_wide + update_wide,
                    ScatterOperation::Subtract => current_wide - update_wide,
                    ScatterOperation::Multiply => current_wide * update_wide,
                    ScatterOperation::Minimum => select_minimum(current_wide, update_wide),
                    ScatterOperation::Maximum => select_maximum(current_wide, update_wide),
                };
                <$element>::from_f32(combined)
            }
        })+
    };
}

implement_scattered_half!(half::f16, half::bf16);

/// Implement `Scattered` for a complex type. The minimum and the maximum use the order of `sort`.
macro_rules! implement_scattered_complex {
    ($($element:ty),+) => {
        $(impl Scattered for num_complex::Complex<$element> {
            fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self {
                match operation {
                    ScatterOperation::Replace => update,
                    ScatterOperation::Add => current + update,
                    ScatterOperation::Subtract => current - update,
                    ScatterOperation::Multiply => current * update,
                    ScatterOperation::Minimum => {
                        if update.re < current.re
                            || (update.re == current.re && update.im < current.im)
                        {
                            update
                        } else {
                            current
                        }
                    }
                    ScatterOperation::Maximum => {
                        if update.re > current.re
                            || (update.re == current.re && update.im > current.im)
                        {
                            update
                        } else {
                            current
                        }
                    }
                }
            }
        })+
    };
}

implement_scattered_complex!(f32, f64);

/// The elements of `bool` are combined as XLA combines the type `PRED`. The sum is the logical
/// or, the product is the logical and, and the difference is the exclusive or.
impl Scattered for bool {
    fn combine(operation: ScatterOperation, current: Self, update: Self) -> Self {
        match operation {
            ScatterOperation::Replace => update,
            ScatterOperation::Add | ScatterOperation::Maximum => current || update,
            ScatterOperation::Subtract => current ^ update,
            ScatterOperation::Multiply | ScatterOperation::Minimum => current && update,
        }
    }
}

/// The primitives `scatter`, `scatter-add`, `scatter-sub`, `scatter-mul`, `scatter-min` and
/// `scatter-max`, which combine a window of the updates into the operand for each index vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Scatter {
    /// The combination of an update with an element of the operand.
    pub operation: ScatterOperation,
    /// The assignment of the axes of the operand and the updates.
    pub dimension_numbers: ScatterDimensionNumbers,
    /// The treatment of a window that is not inside the operand.
    pub mode: IndexMode,
}

impl Scatter {
    /// Read the parameters of the primitive with the given name, or return `None` when the name
    /// is not a scatter primitive. The parameters `update_jaxpr`, `update_consts`,
    /// `indices_are_sorted` and `unique_indices` are ignored, because the name of the primitive
    /// defines the combination.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "scatter" => ScatterOperation::Replace,
            "scatter-add" => ScatterOperation::Add,
            "scatter-sub" => ScatterOperation::Subtract,
            "scatter-mul" => ScatterOperation::Multiply,
            "scatter-min" => ScatterOperation::Minimum,
            "scatter-max" => ScatterOperation::Maximum,
            _ => return Ok(None),
        };
        let numbers = parameters.as_any().get_item("dimension_numbers")?;
        Ok(Some(Scatter {
            operation,
            dimension_numbers: ScatterDimensionNumbers {
                update_window_dims: parse_axes(&numbers, "update_window_dims")?,
                inserted_window_dims: parse_axes(&numbers, "inserted_window_dims")?,
                scatter_dims_to_operand_dims: parse_axes(&numbers, "scatter_dims_to_operand_dims")?,
                operand_batching_dims: parse_axes(&numbers, "operand_batching_dims")?,
                scatter_indices_batching_dims: parse_axes(
                    &numbers,
                    "scatter_indices_batching_dims",
                )?,
            },
            mode: IndexMode::parse(parameters, false)?,
        }))
    }

    /// Combine the windows of `updates` into a copy of `operand` at the positions that the rows
    /// of `indices` select.
    pub fn evaluate<'r>(
        &self,
        operand: &DynValue,
        indices: &DynValue,
        updates: &DynValue,
    ) -> PyResult<DynValue<'r>> {
        let indices = IndexArray::read("scatter", indices)?;
        // The arms pair an operand with updates of the same dtype. Any other pair is an error.
        macro_rules! scatter_pair {
            ($($variant:ident),+) => {
                match (operand, updates) {
                    $((DynValue::$variant(operand), DynValue::$variant(updates)) => {
                        Ok(DynValue::$variant(self.scatter(operand, &indices, updates)?.into()))
                    })+
                    (operand, updates) => Err(PyTypeError::new_err(format!(
                        "The operand has the dtype `{}`, but the updates have the dtype `{}`.",
                        operand.dtype().name(),
                        updates.dtype().name()
                    ))),
                }
            };
        }
        scatter_pair!(
            Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128
        )
    }

    /// Combine the windows of an array of updates into a copy of an array.
    fn scatter<T: Scattered>(
        &self,
        operand: &CowArray<T, IxDyn>,
        indices: &IndexArray,
        updates: &CowArray<T, IxDyn>,
    ) -> PyResult<ArrayD<T>> {
        let numbers = &self.dimension_numbers;
        let operand_shape = operand.shape();
        let update_shape = updates.shape();
        let rank = operand_shape.len();
        let batch_shape =
            indices.read_batch_shape("scatter", numbers.scatter_dims_to_operand_dims.len())?;
        let skipped_dims: Vec<usize> = numbers
            .inserted_window_dims
            .iter()
            .chain(&numbers.operand_batching_dims)
            .copied()
            .collect();
        let window_dims = find_window_axes("scatter", rank, &skipped_dims)?;
        if numbers.update_window_dims.len() != window_dims.len() {
            return Err(create_invalid_parameter_error(
                "scatter",
                format!(
                    "There are {} update window axes, but the windows have {} axes.",
                    numbers.update_window_dims.len(),
                    window_dims.len()
                ),
            ));
        }
        check_axes("scatter", &numbers.scatter_dims_to_operand_dims, rank)?;
        check_batching(
            "scatter",
            operand_shape,
            &numbers.operand_batching_dims,
            batch_shape,
            &numbers.scatter_indices_batching_dims,
        )?;
        check_axes("scatter", &numbers.update_window_dims, update_shape.len())?;
        check_increasing("scatter", &numbers.update_window_dims)?;

        // The axes of the updates that are not window axes enumerate the index vectors.
        let batch_update_dims: Vec<usize> = (0..update_shape.len())
            .filter(|dimension| !numbers.update_window_dims.contains(dimension))
            .collect();
        let batch_matches = batch_update_dims.len() == batch_shape.len()
            && batch_update_dims
                .iter()
                .zip(batch_shape)
                .all(|(&dimension, &size)| update_shape[dimension] == size);
        if !batch_matches {
            return Err(create_invalid_parameter_error(
                "scatter",
                format!(
                    "The shape {update_shape:?} of the updates does not agree with the index \
                     array, which has the batch shape {batch_shape:?}."
                ),
            ));
        }

        // The window has the size 1 along the axes that are not window axes.
        let mut window_sizes = vec![1; rank];
        for (&update_dim, &operand_dim) in numbers.update_window_dims.iter().zip(&window_dims) {
            window_sizes[operand_dim] = update_shape[update_dim];
        }
        if window_sizes
            .iter()
            .zip(operand_shape)
            .any(|(window_size, operand_size)| window_size > operand_size)
        {
            return Err(create_invalid_parameter_error(
                "scatter",
                format!(
                    "The windows {window_sizes:?} do not fit the operand shape {operand_shape:?}."
                ),
            ));
        }

        let operand_strides = compute_row_major_strides(operand_shape);
        let update_strides = compute_row_major_strides(update_shape);
        let window_shape: Vec<usize> = window_dims
            .iter()
            .map(|&dimension| window_sizes[dimension])
            .collect();
        let window_operand_strides: Vec<usize> = window_dims
            .iter()
            .map(|&dimension| operand_strides[dimension])
            .collect();
        let window_update_strides: Vec<usize> = numbers
            .update_window_dims
            .iter()
            .map(|&dimension| update_strides[dimension])
            .collect();
        let runs = WindowRuns::new(
            &window_shape,
            &window_operand_strides,
            &window_update_strides,
        );
        let batch_update_strides: Vec<usize> = batch_update_dims
            .iter()
            .map(|&dimension| update_strides[dimension])
            .collect();

        let mut result = read_in_standard_layout(operand).into_owned();
        let update_data = read_in_standard_layout(updates);
        let resolver = StartResolver::new(
            self.mode,
            operand_shape,
            &operand_strides,
            &window_sizes,
            &numbers.scatter_dims_to_operand_dims,
            &numbers.operand_batching_dims,
            &numbers.scatter_indices_batching_dims,
        );
        let vector_size = numbers.scatter_dims_to_operand_dims.len();
        // The window starts are resolved before any element is combined, as in `gather`. The
        // windows are in the order of the updates, so `Replace` still stores the last update.
        let mut windows: Vec<(usize, usize)> = Vec::with_capacity(batch_shape.iter().product());
        for_each_position(
            batch_shape,
            &batch_update_strides,
            !numbers.operand_batching_dims.is_empty(),
            |flat_index, update_start, position| {
                let index_vector = &indices.values[flat_index * vector_size..][..vector_size];
                // A window that is not inside the operand is skipped.
                if let Some(operand_start) = resolver.resolve(index_vector, position) {
                    windows.push((operand_start, update_start));
                }
            },
        );
        if let Some((operand_offset, update_offset)) = runs.read_single_element() {
            for &(operand_start, update_start) in &windows {
                let target = &mut result[operand_start + operand_offset];
                let update = update_data[update_start + update_offset];
                *target = T::combine(self.operation, *target, update);
            }
        } else {
            for &(operand_start, update_start) in &windows {
                for (&operand_offset, &update_offset) in
                    runs.first_starts.iter().zip(&runs.second_starts)
                {
                    let target = &mut result[operand_start + operand_offset..][..runs.length];
                    let source = &update_data[update_start + update_offset..][..runs.length];
                    combine_run(self.operation, target, source);
                }
            }
        }
        Ok(ArrayD::from_shape_vec(IxDyn(operand_shape), result)
            .expect("The result has the number of elements of the operand."))
    }
}

/// An index array in a common integer type, with the index vectors along its last axis.
struct IndexArray {
    /// The elements in row-major order.
    values: Vec<i64>,
    /// The shape, including the axis of the index vectors.
    shape: Vec<usize>,
}

impl IndexArray {
    /// Convert the elements of an integer value to `i64`. An unsigned element above `i64::MAX`
    /// becomes `i64::MAX`, which is outside every operand. A value of another dtype raises
    /// `TypeError`.
    fn read(primitive: &str, value: &DynValue) -> PyResult<Self> {
        // The slice of a contiguous array converts faster than the iterator of an array, because
        // the compiler can vectorize the loop.
        macro_rules! convert {
            ($array:expr, $conversion:expr) => {
                match $array.as_slice() {
                    Some(slice) => slice.iter().map($conversion).collect(),
                    None => {
                        // An array in column-major order is read along its memory order and written
                        // with a stride. This is faster than iterating over the elements in
                        // row-major order.
                        let convert = $conversion;
                        let mut values = vec![0; $array.len()];
                        let transposed = $array.view().reversed_axes();
                        match (transposed.as_slice(), $array.shape()) {
                            (Some(slice), &[rows, columns]) if rows > 0 => {
                                for (column, source) in slice.chunks(rows).enumerate() {
                                    for (row, element) in source.iter().enumerate() {
                                        values[row * columns + column] = convert(element);
                                    }
                                }
                            }
                            _ => {
                                for (target, element) in values.iter_mut().zip($array.iter()) {
                                    *target = convert(element);
                                }
                            }
                        }
                        values
                    }
                }
            };
        }
        let values: Vec<i64> = match value {
            DynValue::I8(array) => convert!(array, |&index| i64::from(index)),
            DynValue::I16(array) => convert!(array, |&index| i64::from(index)),
            DynValue::I32(array) => convert!(array, |&index| i64::from(index)),
            DynValue::I64(array) => convert!(array, |&index| index),
            DynValue::U8(array) => convert!(array, |&index| i64::from(index)),
            DynValue::U16(array) => convert!(array, |&index| i64::from(index)),
            DynValue::U32(array) => convert!(array, |&index| i64::from(index)),
            DynValue::U64(array) => {
                convert!(array, |&index| i64::try_from(index).unwrap_or(i64::MAX))
            }
            DynValue::Bool(_)
            | DynValue::F16(_)
            | DynValue::BF16(_)
            | DynValue::F32(_)
            | DynValue::F64(_)
            | DynValue::C64(_)
            | DynValue::C128(_) => {
                return Err(PyTypeError::new_err(format!(
                    "The primitive `{primitive}` expects indices of an integer dtype, but \
                     received `{}`.",
                    value.dtype().name()
                )));
            }
        };
        Ok(IndexArray {
            values,
            shape: value.shape().to_vec(),
        })
    }

    /// Return the shape without the axis of the index vectors, after a check that the index
    /// vectors have `vector_size` entries.
    fn read_batch_shape(&self, primitive: &str, vector_size: usize) -> PyResult<&[usize]> {
        match self.shape.split_last() {
            Some((&last, batch_shape)) if last == vector_size => Ok(batch_shape),
            _ => Err(create_invalid_parameter_error(
                primitive,
                format!(
                    "The index array has the shape {:?}, but its last axis must have {vector_size} \
                     entries.",
                    self.shape
                ),
            )),
        }
    }
}

/// The calculation of the offset of the start of a window from an index vector.
struct StartResolver {
    /// The treatment of a window that is not inside the operand.
    mode: IndexMode,
    /// The largest start of a window and the row-major stride of the operand along the axis of
    /// each entry of an index vector.
    starts: Vec<(i64, usize)>,
    /// The axis of the index array and the stride of the operand for each pair of batching axes.
    batching: Vec<(usize, usize)>,
}

impl StartResolver {
    /// Create the calculation for an operand and windows. The `index_map` contains the axis of the
    /// operand for each entry of an index vector. The batching axes of the operand are paired with
    /// the axes of the index array in the same order. The validation of the parameters guarantees
    /// that a window is not larger than the operand.
    fn new(
        mode: IndexMode,
        operand_shape: &[usize],
        operand_strides: &[usize],
        window_sizes: &[usize],
        index_map: &[usize],
        batching_operand_dims: &[usize],
        batching_index_dims: &[usize],
    ) -> Self {
        StartResolver {
            mode,
            starts: index_map
                .iter()
                .map(|&dimension| {
                    let largest_start = (operand_shape[dimension] - window_sizes[dimension]) as i64;
                    (largest_start, operand_strides[dimension])
                })
                .collect(),
            batching: batching_index_dims
                .iter()
                .zip(batching_operand_dims)
                .map(|(&index_dim, &dimension)| (index_dim, operand_strides[dimension]))
                .collect(),
        }
    }

    /// Return the operand offset of the first element in the window for an index vector, and the
    /// position of this vector in the index array. The result is `None` for a window that is not
    /// inside the operand in the mode `FillOrDrop`.
    #[inline(always)]
    fn resolve(&self, index_vector: &[i64], position: &[usize]) -> Option<usize> {
        let mut offset = 0;
        match self.mode {
            IndexMode::Clip => {
                for (&index, &(largest_start, stride)) in index_vector.iter().zip(&self.starts) {
                    offset += index.clamp(0, largest_start) as usize * stride;
                }
            }
            IndexMode::FillOrDrop => {
                for (&index, &(largest_start, stride)) in index_vector.iter().zip(&self.starts) {
                    if !(0..=largest_start).contains(&index) {
                        return None;
                    }
                    offset += index as usize * stride;
                }
            }
        }
        for &(index_dim, stride) in &self.batching {
            offset += position[index_dim] * stride;
        }
        Some(offset)
    }
}

/// Return the axes of an operand that are not in `skipped_dims`, which are the axes of a window.
/// An axis in `skipped_dims` that is out of range or has a duplicate raises `ValueError`.
fn find_window_axes(primitive: &str, rank: usize, skipped_dims: &[usize]) -> PyResult<Vec<usize>> {
    check_axes(primitive, skipped_dims, rank)?;
    let mut sorted = skipped_dims.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(create_invalid_parameter_error(
            primitive,
            format!("The axes {skipped_dims:?} contain a duplicate."),
        ));
    }
    Ok((0..rank)
        .filter(|dimension| !skipped_dims.contains(dimension))
        .collect())
}

/// Check that each axis in a list is smaller than `rank`.
fn check_axes(primitive: &str, axes: &[usize], rank: usize) -> PyResult<()> {
    match axes.iter().find(|&&axis| axis >= rank) {
        Some(axis) => Err(create_invalid_parameter_error(
            primitive,
            format!("The axis {axis} is out of range for an array with {rank} axes."),
        )),
        None => Ok(()),
    }
}

/// Check that the axes in a list are in increasing order, without duplicates.
fn check_increasing(primitive: &str, axes: &[usize]) -> PyResult<()> {
    if axes.windows(2).all(|pair| pair[0] < pair[1]) {
        Ok(())
    } else {
        Err(create_invalid_parameter_error(
            primitive,
            format!("The axes {axes:?} must be in increasing order."),
        ))
    }
}

/// Check that the batching axes of the operand and the index array are valid and have the same
/// sizes in pairs.
fn check_batching(
    primitive: &str,
    operand_shape: &[usize],
    operand_dims: &[usize],
    batch_shape: &[usize],
    index_dims: &[usize],
) -> PyResult<()> {
    check_axes(primitive, operand_dims, operand_shape.len())?;
    check_axes(primitive, index_dims, batch_shape.len())?;
    let sizes_agree = operand_dims.len() == index_dims.len()
        && operand_dims
            .iter()
            .zip(index_dims)
            .all(|(&operand_dim, &index_dim)| operand_shape[operand_dim] == batch_shape[index_dim]);
    if sizes_agree {
        Ok(())
    } else {
        Err(create_invalid_parameter_error(
            primitive,
            format!(
                "The batching axes {operand_dims:?} of the operand do not have the sizes of the \
                 batching axes {index_dims:?} of the index array."
            ),
        ))
    }
}

/// Return the row-major strides of a shape, in elements.
fn compute_row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1].max(1);
    }
    strides
}

/// Return the elements of an array in row-major order. The data is borrowed when the array has
/// the standard layout.
pub(super) fn read_in_standard_layout<'a, T: Clone>(array: &'a CowArray<T, IxDyn>) -> Cow<'a, [T]> {
    match array.as_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(array.iter().cloned().collect()),
    }
}

/// Call `action` for each position in an array of the given shape, in row-major order. The
/// arguments are the flat index, the offset of the position for the given strides and the
/// position. A shape without axes has one position, and a shape with an axis of size 0 has none.
///
/// The position is only valid when `needs_position` is `true`. Otherwise the argument is an empty
/// slice, so that a loop over positions with consecutive offsets can skip the calculation of the
/// position.
fn for_each_position(
    shape: &[usize],
    strides: &[usize],
    needs_position: bool,
    mut action: impl FnMut(usize, usize, &[usize]),
) {
    if shape.contains(&0) {
        return;
    }
    let count: usize = shape.iter().product();
    // The offsets are multiples of one stride when the strides of the axes are consistent with a
    // row-major order of the positions.
    let consistent = strides
        .windows(2)
        .zip(shape.iter().skip(1))
        .all(|(pair, &next_size)| pair[0] == pair[1] * next_size);
    if !needs_position && consistent {
        let unit = strides.last().copied().unwrap_or(0);
        for flat_index in 0..count {
            action(flat_index, flat_index * unit, &[]);
        }
        return;
    }
    let mut position = vec![0; shape.len()];
    let mut offset = 0;
    for flat_index in 0..count {
        action(flat_index, offset, &position);
        // Move to the next position in row-major order and update the offset. If an index reaches
        // the end of its axis, it returns to zero and the index of the previous axis is
        // incremented.
        for axis in (0..shape.len()).rev() {
            position[axis] += 1;
            offset += strides[axis];
            if position[axis] < shape[axis] {
                break;
            }
            offset -= strides[axis] * shape[axis];
            position[axis] = 0;
        }
    }
}

/// The elements of a window in row-major order, as runs of consecutive elements.
///
/// A run is consecutive in two arrays at once, for example the operand and the result of a
/// `gather`. Each run has the same length, so that one list of lengths is not needed. A window of
/// whole trailing axes is one run for each leading position, and a scalar window has runs of
/// length 1.
struct WindowRuns {
    /// The number of elements in each run.
    length: usize,
    /// The offset of the first element of each run in the first array.
    first_starts: Vec<usize>,
    /// The offset of the first element of each run in the second array.
    second_starts: Vec<usize>,
}

impl WindowRuns {
    /// Return the offsets of the element in both arrays when the window has one element.
    #[inline(always)]
    fn read_single_element(&self) -> Option<(usize, usize)> {
        match (self.first_starts.as_slice(), self.second_starts.as_slice()) {
            (&[first], &[second]) if self.length == 1 => Some((first, second)),
            _ => None,
        }
    }

    /// Create the runs of a window. The first array has the strides `first_strides` and the second
    /// array has the strides `second_strides`, with one stride for each axis of the window.
    fn new(window_shape: &[usize], first_strides: &[usize], second_strides: &[usize]) -> Self {
        let count: usize = window_shape.iter().product();
        let mut first_offsets = Vec::with_capacity(count);
        let mut second_offsets = Vec::with_capacity(count);
        for_each_position(window_shape, first_strides, false, |_, offset, _| {
            first_offsets.push(offset);
        });
        for_each_position(window_shape, second_strides, false, |_, offset, _| {
            second_offsets.push(offset);
        });

        // An element continues the run of its predecessor when both offsets increase by 1.
        let continues_run = |index: usize| {
            first_offsets[index] == first_offsets[index - 1] + 1
                && second_offsets[index] == second_offsets[index - 1] + 1
        };
        let first_run_length = (1..count)
            .find(|&index| !continues_run(index))
            .unwrap_or(count);
        // Equal runs need the first run length to divide the count and to start each later run
        // at a multiple of it. Otherwise each element is a run.
        let length = if first_run_length > 0
            && count.is_multiple_of(first_run_length)
            && (1..count).all(|index| continues_run(index) == (index % first_run_length != 0))
        {
            first_run_length
        } else {
            1
        };
        WindowRuns {
            length,
            first_starts: first_offsets.iter().copied().step_by(length).collect(),
            second_starts: second_offsets.iter().copied().step_by(length).collect(),
        }
    }
}

/// Combine a run of elements of the operand with the update elements that have the same
/// positions in the window.
fn combine_run<T: Scattered>(operation: ScatterOperation, target: &mut [T], updates: &[T]) {
    // The operation is a constant in each loop, so that the compiler can vectorize the loop.
    macro_rules! combine_with {
        ($operation:expr) => {
            for (element, &update) in target.iter_mut().zip(updates) {
                *element = T::combine($operation, *element, update);
            }
        };
    }
    match operation {
        ScatterOperation::Replace => target.copy_from_slice(updates),
        ScatterOperation::Add => combine_with!(ScatterOperation::Add),
        ScatterOperation::Subtract => combine_with!(ScatterOperation::Subtract),
        ScatterOperation::Multiply => combine_with!(ScatterOperation::Multiply),
        ScatterOperation::Minimum => combine_with!(ScatterOperation::Minimum),
        ScatterOperation::Maximum => combine_with!(ScatterOperation::Maximum),
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the gather and scatter primitives.

    use super::{
        ArrayD, Cow, CowArray, DynValue, FillValue, Gather, GatherDimensionNumbers, IndexArray,
        IndexMode, Indexable, IntoPyObject, IxDyn, PyAnyMethods, PyBool, PyDict, PyDictMethods,
        PyNotImplementedError, PyResult, PyTypeError, Python, Scatter, ScatterDimensionNumbers,
        ScatterOperation, Scattered, compute_row_major_strides, read_in_standard_layout,
    };
    use crate::dtype::assert_value_eq;
    use crate::primitives::Primitive;
    use ndarray::array;
    use pyo3::exceptions::PyValueError;

    /// `read_in_standard_layout` borrows the elements of a standard-layout array and copies the
    /// elements of a transposed array in row-major order.
    #[test]
    fn standard_data_returns_row_major_elements() {
        let array = CowArray::from(array![[1, 2], [3, 4]].into_dyn());
        assert!(matches!(read_in_standard_layout(&array), Cow::Borrowed(_)));
        let transposed = CowArray::from(array![[1, 2], [3, 4]].reversed_axes().into_dyn());
        let data = read_in_standard_layout(&transposed);
        assert!(matches!(data, Cow::Owned(_)));
        assert_eq!(&*data, &[1, 3, 2, 4]);
    }

    /// Create a `float32` matrix with the values 0 up to 12 and the shape 3 by 4.
    fn matrix() -> DynValue<'static> {
        let values: Vec<f32> = (0..12).map(|value| value as f32).collect();
        DynValue::F32(
            ArrayD::from_shape_vec(IxDyn(&[3, 4]), values)
                .unwrap()
                .into(),
        )
    }

    /// Create an `int32` index array with one index vector for each row.
    fn indices(rows: &[i32]) -> DynValue<'static> {
        DynValue::I32(
            ArrayD::from_shape_vec(IxDyn(&[rows.len(), 1]), rows.to_vec())
                .unwrap()
                .into(),
        )
    }

    /// Assert that the result is an error of the type `E`.
    fn assert_error<E: pyo3::type_object::PyTypeInfo>(result: PyResult<impl std::fmt::Debug>) {
        Python::initialize();
        Python::attach(|py| {
            assert!(result.unwrap_err().is_instance_of::<E>(py));
        });
    }

    /// Create a `gather` of whole rows, which has the given dimension numbers.
    fn row_gather(numbers: GatherDimensionNumbers, slice_sizes: &[usize]) -> Gather {
        Gather {
            dimension_numbers: numbers,
            slice_sizes: slice_sizes.into(),
            mode: IndexMode::Clip,
            fill_value: None,
        }
    }

    /// Return the dimension numbers of `x[i]` for a matrix.
    fn row_numbers() -> GatherDimensionNumbers {
        GatherDimensionNumbers {
            offset_dims: Box::new([1]),
            collapsed_slice_dims: Box::new([0]),
            start_index_map: Box::new([0]),
            operand_batching_dims: Box::new([]),
            start_indices_batching_dims: Box::new([]),
        }
    }

    /// Return the dimension numbers of `x.at[i].set(updates)` for a matrix.
    fn row_scatter_numbers() -> ScatterDimensionNumbers {
        ScatterDimensionNumbers {
            update_window_dims: Box::new([1]),
            inserted_window_dims: Box::new([0]),
            scatter_dims_to_operand_dims: Box::new([0]),
            operand_batching_dims: Box::new([]),
            scatter_indices_batching_dims: Box::new([]),
        }
    }

    /// Create a `scatter` with the given operation and dimension numbers.
    fn scatter_of(operation: ScatterOperation, numbers: ScatterDimensionNumbers) -> Scatter {
        Scatter {
            operation,
            dimension_numbers: numbers,
            mode: IndexMode::FillOrDrop,
        }
    }

    /// A `gather` of rows copies them, and clamps an index that is outside the operand.
    #[test]
    fn gather_copies_rows() {
        let gather = row_gather(row_numbers(), &[1, 4]);
        let result = gather.evaluate(&matrix(), &indices(&[2, 0, 7])).unwrap();
        let expected = array![
            [8.0f32, 9.0, 10.0, 11.0],
            [0.0, 1.0, 2.0, 3.0],
            [8.0, 9.0, 10.0, 11.0]
        ];
        assert_value_eq!(result, F32, expected.into_dyn());
    }

    /// A `gather` in the mode `FillOrDrop` writes the fill value for an index outside the operand.
    ///
    /// It converts the `fill_value` parameter to the dtype of the operand.
    #[test]
    fn gather_fills_windows_outside_operand() {
        let mut gather = row_gather(row_numbers(), &[1, 4]);
        gather.mode = IndexMode::FillOrDrop;
        let result = gather.evaluate(&matrix(), &indices(&[-1])).unwrap();
        assert!(matches!(
            result,
            DynValue::F32(array) if array.iter().all(|element| element.is_nan())
        ));
        for (fill, expected) in [
            (FillValue::Float(2.5), 2.5f32),
            (FillValue::Integer(3), 3.0),
            (FillValue::Boolean(true), 1.0),
        ] {
            gather.fill_value = Some(fill);
            let result = gather.evaluate(&matrix(), &indices(&[3])).unwrap();
            assert_value_eq!(result, F32, ndarray::arr2(&[[expected; 4]]).into_dyn());
        }
    }

    /// The fill value converts to each dtype, and the default fill value depends on the dtype.
    #[test]
    fn fill_values_convert_to_element_types() {
        assert_eq!(i8::from_fill(FillValue::Float(-3.9)), -3);
        assert_eq!(u8::from_fill(FillValue::Boolean(true)), 1);
        assert_eq!(f64::from_fill(FillValue::Integer(4)), 4.0);
        assert!(bool::from_fill(FillValue::Integer(2)));
        assert!(!bool::from_fill(FillValue::Float(0.0)));
        assert!(bool::from_fill(FillValue::Boolean(true)));
        assert_eq!(i32::create_default_fill(), i32::MIN);
        assert_eq!(u16::create_default_fill(), u16::MAX);
        assert!(bool::create_default_fill());
        assert!(f32::create_default_fill().is_nan());
    }

    /// The parameters of a `gather` that do not fit the operand raise a `ValueError`.
    #[test]
    fn gather_rejects_invalid_parameters() {
        let result = row_gather(row_numbers(), &[1]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);
        let result = row_gather(row_numbers(), &[1, 5]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);
        let result = row_gather(row_numbers(), &[2, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.offset_dims = Box::new([1, 2]);
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.offset_dims = Box::new([5]);
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.collapsed_slice_dims = Box::new([0, 0]);
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.start_index_map = Box::new([0, 1]);
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.start_index_map = Box::new([4]);
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);
    }

    /// A `gather` with offset axes that are not in increasing order raises a `ValueError`.
    #[test]
    fn gather_rejects_unsorted_offset_axes() {
        let numbers = GatherDimensionNumbers {
            offset_dims: Box::new([2, 1]),
            collapsed_slice_dims: Box::new([]),
            start_index_map: Box::new([0]),
            operand_batching_dims: Box::new([]),
            start_indices_batching_dims: Box::new([]),
        };
        let result = row_gather(numbers, &[1, 4]).evaluate(&matrix(), &indices(&[0]));
        assert_error::<PyValueError>(result);
    }

    /// The batching axes of a `gather` must have the same sizes in pairs.
    #[test]
    fn gather_checks_batching_axes() {
        let mut numbers = row_numbers();
        numbers.operand_batching_dims = Box::new([1]);
        numbers.start_indices_batching_dims = Box::new([0]);
        numbers.offset_dims = Box::new([]);
        let result = row_gather(numbers, &[1, 1]).evaluate(&matrix(), &indices(&[0, 1, 2]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.operand_batching_dims = Box::new([1]);
        numbers.offset_dims = Box::new([]);
        let result = row_gather(numbers, &[1, 1]).evaluate(&matrix(), &indices(&[0, 1, 2]));
        assert_error::<PyValueError>(result);

        let mut numbers = row_numbers();
        numbers.operand_batching_dims = Box::new([1]);
        numbers.start_indices_batching_dims = Box::new([7]);
        numbers.offset_dims = Box::new([]);
        let result = row_gather(numbers, &[1, 1]).evaluate(&matrix(), &indices(&[0, 1, 2]));
        assert_error::<PyValueError>(result);
    }

    /// An index array with a float dtype raises a `TypeError`, and an array without a last axis
    /// of index vectors raises a `ValueError`.
    #[test]
    fn index_array_must_have_integer_dtype_and_vectors() {
        let gather = row_gather(row_numbers(), &[1, 4]);
        assert_error::<PyTypeError>(gather.evaluate(&matrix(), &matrix()));
        let scalar = DynValue::I32(ndarray::arr0(1).into_dyn().into());
        assert_error::<PyValueError>(gather.evaluate(&matrix(), &scalar));
        let boolean = DynValue::Bool(array![[true]].into_dyn().into());
        assert_error::<PyTypeError>(gather.evaluate(&matrix(), &boolean));
    }

    /// An index array in column-major order has the same values as one in row-major order.
    #[test]
    fn index_array_reads_column_major_order() {
        use ndarray::ShapeBuilder;
        let matrix =
            ndarray::Array2::from_shape_vec((3, 2).f(), vec![0i32, 1, 2, 3, 4, 5]).unwrap();
        let read = IndexArray::read("gather", &DynValue::I32(matrix.into_dyn().into())).unwrap();
        assert_eq!(read.values, vec![0, 3, 1, 4, 2, 5]);
        assert_eq!(read.shape, vec![3, 2]);
        let cube = ArrayD::from_shape_vec(IxDyn(&[2, 2, 2]).f(), (0i32..8).collect()).unwrap();
        let read = IndexArray::read("gather", &DynValue::I32(cube.into())).unwrap();
        assert_eq!(read.values, vec![0, 4, 2, 6, 1, 5, 3, 7]);
        let empty = ArrayD::<i32>::zeros(IxDyn(&[0, 2]).f());
        let read = IndexArray::read("gather", &DynValue::I32(empty.into())).unwrap();
        assert!(read.values.is_empty());
    }

    /// An unsigned index above the largest `i64` is outside every operand.
    #[test]
    fn large_unsigned_index_is_clamped() {
        let index = DynValue::U64(array![[u64::MAX]].into_dyn().into());
        let result = row_gather(row_numbers(), &[1, 4])
            .evaluate(&matrix(), &index)
            .unwrap();
        assert_value_eq!(result, F32, array![[8.0f32, 9.0, 10.0, 11.0]].into_dyn());
    }

    /// A `scatter` replaces rows, and skips a row with an index outside the operand.
    #[test]
    fn scatter_replaces_rows() {
        let scatter = scatter_of(ScatterOperation::Replace, row_scatter_numbers());
        let updates = DynValue::F32(ndarray::arr2(&[[-1.0f32; 4], [-2.0; 4]]).into_dyn().into());
        let result = scatter
            .evaluate(&matrix(), &indices(&[1, 5]), &updates)
            .unwrap();
        let expected = array![
            [0.0f32, 1.0, 2.0, 3.0],
            [-1.0, -1.0, -1.0, -1.0],
            [8.0, 9.0, 10.0, 11.0]
        ];
        assert_value_eq!(result, F32, expected.into_dyn());
    }

    /// A `scatter` in the mode `Clip` moves a window inside the operand.
    #[test]
    fn scatter_clips_windows() {
        let mut scatter = scatter_of(ScatterOperation::Add, row_scatter_numbers());
        scatter.mode = IndexMode::Clip;
        let updates = DynValue::F32(ndarray::arr2(&[[1.0f32; 4]]).into_dyn().into());
        let result = scatter
            .evaluate(&matrix(), &indices(&[9]), &updates)
            .unwrap();
        let expected = array![
            [0.0f32, 1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0, 7.0],
            [9.0, 10.0, 11.0, 12.0]
        ];
        assert_value_eq!(result, F32, expected.into_dyn());
    }

    /// The combinations on `bool` follow the type `PRED` of XLA.
    #[test]
    fn bool_combinations_follow_pred() {
        use super::ScatterOperation::{Add, Maximum, Minimum, Multiply, Replace, Subtract};
        assert!(bool::combine(Replace, false, true));
        assert!(bool::combine(Add, false, true));
        assert!(!bool::combine(Subtract, true, true));
        assert!(bool::combine(Subtract, true, false));
        assert!(!bool::combine(Multiply, true, false));
        assert!(!bool::combine(Minimum, true, false));
        assert!(bool::combine(Maximum, true, false));
    }

    /// A `scatter` with updates of another dtype than the operand raises a `TypeError`.
    #[test]
    fn scatter_rejects_mixed_dtypes() {
        let scatter = scatter_of(ScatterOperation::Replace, row_scatter_numbers());
        let updates = DynValue::F64(ndarray::arr2(&[[1.0f64; 4]]).into_dyn().into());
        let result = scatter.evaluate(&matrix(), &indices(&[0]), &updates);
        assert_error::<PyTypeError>(result);
    }

    /// The updates of a `scatter` must agree with the dimension numbers and the index array.
    #[test]
    fn scatter_rejects_invalid_shapes() {
        let scatter = scatter_of(ScatterOperation::Replace, row_scatter_numbers());
        let one_row = DynValue::F32(ndarray::arr2(&[[1.0f32; 4]]).into_dyn().into());
        let two_rows = DynValue::F32(ndarray::arr2(&[[1.0f32; 4], [1.0f32; 4]]).into_dyn().into());
        let wide_row = DynValue::F32(ndarray::arr2(&[[1.0f32; 5]]).into_dyn().into());
        // There are more index vectors than rows of updates.
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0, 1]), &one_row));
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &two_rows));
        // The window is wider than the operand.
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &wide_row));

        let mut numbers = row_scatter_numbers();
        numbers.update_window_dims = Box::new([1, 2]);
        let scatter = scatter_of(ScatterOperation::Replace, numbers);
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &one_row));

        let mut numbers = row_scatter_numbers();
        numbers.update_window_dims = Box::new([3]);
        let scatter = scatter_of(ScatterOperation::Replace, numbers);
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &one_row));

        let mut numbers = row_scatter_numbers();
        numbers.scatter_dims_to_operand_dims = Box::new([0, 1]);
        let scatter = scatter_of(ScatterOperation::Replace, numbers);
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &one_row));

        let mut numbers = row_scatter_numbers();
        numbers.operand_batching_dims = Box::new([1]);
        numbers.update_window_dims = Box::new([]);
        let scatter = scatter_of(ScatterOperation::Replace, numbers);
        assert_error::<PyValueError>(scatter.evaluate(&matrix(), &indices(&[0]), &one_row));
    }

    /// The row-major strides of an array with an axis of size zero do not contain a zero.
    #[test]
    fn strides_of_empty_shapes() {
        assert_eq!(compute_row_major_strides(&[2, 0, 3]), vec![3, 3, 1]);
        assert_eq!(compute_row_major_strides(&[]), Vec::<usize>::new());
    }

    /// A Python scalar converts to the matching `FillValue`, and the modes of JAX convert to the
    /// modes of the interpreter.
    #[test]
    fn parses_python_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let boolean = PyBool::new(py, true).to_owned().into_any();
            assert_eq!(
                FillValue::parse(&boolean).unwrap(),
                FillValue::Boolean(true)
            );
            let integer = 7i64.into_pyobject(py).unwrap().into_any();
            assert_eq!(FillValue::parse(&integer).unwrap(), FillValue::Integer(7));
            let float = 1.5f64.into_pyobject(py).unwrap().into_any();
            assert_eq!(FillValue::parse(&float).unwrap(), FillValue::Float(1.5));

            let namespace = PyDict::new(py);
            py.run(
                c"
import enum
class Mode(enum.Enum):
    CLIP = 0
    FILL_OR_DROP = 1
    PROMISE_IN_BOUNDS = 2
    ONE_HOT = 3
",
                Some(&namespace),
                Some(&namespace),
            )
            .unwrap();
            let mode_type = namespace.get_item("Mode").unwrap().unwrap();
            let parameters = PyDict::new(py);
            for (name, is_gather, expected) in [
                ("CLIP", true, IndexMode::Clip),
                ("FILL_OR_DROP", false, IndexMode::FillOrDrop),
                ("PROMISE_IN_BOUNDS", true, IndexMode::Clip),
                ("PROMISE_IN_BOUNDS", false, IndexMode::FillOrDrop),
            ] {
                parameters
                    .set_item("mode", mode_type.getattr(name).unwrap())
                    .unwrap();
                assert_eq!(IndexMode::parse(&parameters, is_gather).unwrap(), expected);
            }
            parameters
                .set_item("mode", mode_type.getattr("ONE_HOT").unwrap())
                .unwrap();
            assert!(
                IndexMode::parse(&parameters, true)
                    .unwrap_err()
                    .is_instance_of::<PyNotImplementedError>(py)
            );

            // A dimension numbers object without the last attribute is rejected.
            let numbers = py
                .import("types")
                .unwrap()
                .getattr("SimpleNamespace")
                .unwrap()
                .call(
                    (),
                    Some(&{
                        let attributes = PyDict::new(py);
                        for name in [
                            "update_window_dims",
                            "inserted_window_dims",
                            "scatter_dims_to_operand_dims",
                            "operand_batching_dims",
                        ] {
                            attributes.set_item(name, (0,)).unwrap();
                        }
                        attributes
                    }),
                )
                .unwrap();
            let scatter_parameters = PyDict::new(py);
            scatter_parameters
                .set_item("dimension_numbers", numbers)
                .unwrap();
            assert!(Scatter::parse("scatter-add", &scatter_parameters).is_err());
            assert!(
                Scatter::parse("add", &scatter_parameters)
                    .unwrap()
                    .is_none()
            );
        });
    }

    /// The primitives raise a `ValueError` when an equation has the wrong number of inputs.
    #[test]
    fn primitives_check_the_input_count() {
        let gather = Primitive::Gather(row_gather(row_numbers(), &[1, 4]));
        let scatter = Primitive::Scatter(scatter_of(ScatterOperation::Add, row_scatter_numbers()));
        for primitive in [gather, scatter] {
            let error = primitive.evaluate(&[matrix().view()]).unwrap_err();
            Python::attach(|py| assert!(error.is_instance_of::<PyValueError>(py)));
        }
    }

    /// An operand that is not stored in row-major order has the same windows.
    #[test]
    fn gather_reads_operand_in_column_major_order() {
        use ndarray::ShapeBuilder;
        let operand =
            ndarray::Array2::from_shape_vec((3, 2).f(), vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0])
                .unwrap();
        let result = row_gather(row_numbers(), &[1, 2])
            .evaluate(&DynValue::F32(operand.into_dyn().into()), &indices(&[2, 0]))
            .unwrap();
        assert_value_eq!(result, F32, array![[2.0f32, 5.0], [0.0, 3.0]].into_dyn());
    }

    /// Every integer dtype is a valid dtype of an index array.
    #[test]
    fn index_array_reads_every_integer_dtype() {
        macro_rules! read_all {
            ($($variant:ident: $type:ty),+) => {
                $(
                    let value = DynValue::$variant(array![[1 as $type], [2]].into_dyn().into());
                    let read = IndexArray::read("gather", &value).unwrap();
                    assert_eq!(read.values, vec![1, 2]);
                )+
            };
        }
        read_all!(I8: i8, I16: i16, I32: i32, I64: i64, U8: u8, U16: u16, U32: u32, U64: u64);
    }

    /// The fill values of half-precision and complex types convert from each kind of fill value.
    #[test]
    fn fill_values_convert_to_half_and_complex_elements() {
        use num_complex::Complex;
        assert_eq!(
            half::f16::from_fill(FillValue::Boolean(true)),
            half::f16::ONE
        );
        assert_eq!(
            half::bf16::from_fill(FillValue::Integer(-3)),
            half::bf16::from_f32(-3.0)
        );
        assert_eq!(
            half::f16::from_fill(FillValue::Float(0.5)),
            half::f16::from_f32(0.5)
        );
        assert!(half::f16::create_default_fill().is_nan());
        assert_eq!(
            Complex::<f32>::from_fill(FillValue::Integer(2)),
            Complex::new(2.0, 0.0)
        );
        assert!(Complex::<f64>::create_default_fill().im.is_nan());
    }

    /// Every scatter operation combines half-precision and complex elements.
    #[test]
    fn scatter_operations_combine_half_and_complex_elements() {
        use num_complex::Complex;
        let operations = [
            ScatterOperation::Replace,
            ScatterOperation::Add,
            ScatterOperation::Subtract,
            ScatterOperation::Multiply,
            ScatterOperation::Minimum,
            ScatterOperation::Maximum,
        ];
        let half_current = half::f16::from_f32(2.0);
        let half_update = half::f16::from_f32(3.0);
        let expected_half = [3.0, 5.0, -1.0, 6.0, 2.0, 3.0];
        for (operation, expected) in operations.into_iter().zip(expected_half) {
            let combined = half::f16::combine(operation, half_current, half_update);
            assert_eq!(combined.to_f32(), expected);
        }
        let current = Complex::new(2.0f64, 1.0);
        let update = Complex::new(2.0f64, 3.0);
        let expected_complex = [
            update,
            Complex::new(4.0, 4.0),
            Complex::new(0.0, -2.0),
            Complex::new(1.0, 8.0),
            current,
            update,
        ];
        for (operation, expected) in operations.into_iter().zip(expected_complex) {
            assert_eq!(Complex::combine(operation, current, update), expected);
        }
        // An update with the smaller real part is the minimum and the other is the maximum.
        let smaller = Complex::new(1.0f64, 9.0);
        assert_eq!(
            Complex::combine(ScatterOperation::Minimum, current, smaller),
            smaller
        );
        assert_eq!(
            Complex::combine(ScatterOperation::Maximum, smaller, current),
            current
        );
    }
}
