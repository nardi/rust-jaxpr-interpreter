//! The windowed primitives, which combine the elements in a sliding window over an array.
//!
//! The module contains the pooling operations `reduce_window_sum`, `reduce_window_max` and
//! `reduce_window_min`. It also contains `select_and_scatter_add` and `select_and_gather_add`,
//! which JAX emits for the derivatives of the maximum and minimum pooling. The convolution in
//! `convolution.rs` uses the same window geometry. A `WindowGeometry` describes the window, and a
//! `WindowPlan` lists for each output element the input elements in its window.

use std::borrow::Cow;

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::{Bounded, Float, Zero};
use pyo3::{PyResult, exceptions::PyNotImplementedError, prelude::*, types::PyDict};

use super::arithmetic::XlaArithmetic;
use super::binary::{select_maximum, select_minimum};
use super::create_invalid_parameter_error;
use super::indexing::read_in_standard_layout;
use super::reduction::dispatch_elementwise_reduction;
use crate::dtype::{DynValue, create_unsupported_dtype_error, create_unsupported_dtypes_error};
use crate::parse::parse_parameter;

/// The geometry of a window that slides over an array.
///
/// Each list contains one entry for each axis of the array. The base dilation inserts holes
/// between the elements of the array, and the padding is applied after that. A negative padding
/// removes elements. The window dilation inserts holes between the elements of the window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowGeometry {
    /// The size of the window along each axis.
    pub window_dimensions: Box<[usize]>,
    /// The distance between the windows along each axis.
    pub strides: Box<[usize]>,
    /// The padding before and after each axis.
    pub padding: Box<[(i64, i64)]>,
    /// The dilation of the array along each axis.
    pub base_dilation: Box<[usize]>,
    /// The dilation of the window along each axis.
    pub window_dilation: Box<[usize]>,
}

impl WindowGeometry {
    /// Check that all lists have the same length and that the sizes are positive.
    pub fn new(
        primitive: &str,
        window_dimensions: Vec<usize>,
        strides: Vec<usize>,
        padding: Vec<(i64, i64)>,
        base_dilation: Vec<usize>,
        window_dilation: Vec<usize>,
    ) -> PyResult<Self> {
        let rank = window_dimensions.len();
        let lengths = [
            strides.len(),
            padding.len(),
            base_dilation.len(),
            window_dilation.len(),
        ];
        if lengths.iter().any(|&length| length != rank) {
            return Err(create_invalid_parameter_error(
                primitive,
                format!(
                    "The window has {rank} dimensions, but the strides, padding and dilations \
                     have the lengths {lengths:?}."
                ),
            ));
        }
        let sizes = window_dimensions
            .iter()
            .chain(&strides)
            .chain(&base_dilation)
            .chain(&window_dilation);
        if sizes.clone().any(|&size| size == 0) {
            return Err(create_invalid_parameter_error(
                primitive,
                "The window dimensions, strides and dilations must be positive.".to_string(),
            ));
        }
        Ok(WindowGeometry {
            window_dimensions: window_dimensions.into(),
            strides: strides.into(),
            padding: padding.into(),
            base_dilation: base_dilation.into(),
            window_dilation: window_dilation.into(),
        })
    }

    /// Read the `window_dimensions`, `window_strides`, `padding`, `base_dilation` and
    /// `window_dilation` parameters. A dilation parameter that the primitive does not have is
    /// one on all axes.
    pub fn parse(primitive: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let window_dimensions: Vec<usize> = parse_parameter(parameters, "window_dimensions")?;
        let rank = window_dimensions.len();
        let strides = parse_parameter(parameters, "window_strides")?;
        let padding = parse_parameter(parameters, "padding")?;
        let base_dilation = parse_dilation(parameters, "base_dilation", rank)?;
        let window_dilation = parse_dilation(parameters, "window_dilation", rank)?;
        Self::new(
            primitive,
            window_dimensions,
            strides,
            padding,
            base_dilation,
            window_dilation,
        )
    }

    /// Raise a `ValueError` if the array with the shape `input_shape` has another number of axes
    /// than the window.
    pub fn check_rank(&self, primitive: &str, input_shape: &[usize]) -> PyResult<()> {
        if input_shape.len() != self.rank() {
            return Err(create_invalid_parameter_error(
                primitive,
                format!(
                    "The window has {} dimensions, but the operand has {}.",
                    self.rank(),
                    input_shape.len()
                ),
            ));
        }
        Ok(())
    }

    /// Return the number of axes of the array that the window slides over.
    pub fn rank(&self) -> usize {
        self.window_dimensions.len()
    }

    /// Compute the input coordinate in each window position along one axis.
    ///
    /// An entry is `None` if the position is in the padding or in a hole of the dilated array.
    pub fn compute_axis_positions(&self, axis: usize, input_size: usize) -> AxisPositions {
        let window = self.window_dimensions[axis];
        let stride = self.strides[axis] as i64;
        let (padding_before, padding_after) = self.padding[axis];
        let base_dilation = self.base_dilation[axis] as i64;
        let window_dilation = self.window_dilation[axis] as i64;
        let dilated_size = if input_size == 0 {
            0
        } else {
            (input_size as i64 - 1) * base_dilation + 1
        };
        let padded_size = dilated_size + padding_before + padding_after;
        let window_extent = (window as i64 - 1) * window_dilation + 1;
        let output_size = if padded_size < window_extent {
            0
        } else {
            ((padded_size - window_extent) / stride + 1) as usize
        };
        let mut positions = Vec::with_capacity(output_size * window);
        for output in 0..output_size as i64 {
            for offset in 0..window as i64 {
                let position = output * stride + offset * window_dilation - padding_before;
                let is_element = position >= 0
                    && position % base_dilation == 0
                    && position / base_dilation < input_size as i64;
                positions.push(is_element.then_some((position / base_dilation) as usize));
            }
        }
        AxisPositions {
            output_size,
            window,
            positions,
        }
    }
}

/// Read a dilation parameter, which is one on all axes if the parameter is absent.
fn parse_dilation(parameters: &Bound<'_, PyDict>, name: &str, rank: usize) -> PyResult<Vec<usize>> {
    match parameters.get_item(name)? {
        Some(value) => value.extract(),
        None => Ok(vec![1; rank]),
    }
}

/// The input coordinate for each output coordinate and window position along one axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisPositions {
    /// The number of output coordinates along the axis.
    pub output_size: usize,
    /// The number of window positions along the axis.
    pub window: usize,
    /// The input coordinates, with the window positions of one output coordinate in a row.
    positions: Vec<Option<usize>>,
}

impl AxisPositions {
    /// Return the input coordinate, or `None` if the position is not an element of the array.
    pub fn find_position(&self, output: usize, offset: usize) -> Option<usize> {
        self.positions[output * self.window + offset]
    }
}

/// The input elements in the window of each output element of a windowed primitive.
#[derive(Debug)]
pub struct WindowPlan {
    /// The shape of the output.
    pub output_shape: Vec<usize>,
    /// The offsets in the flattened input of the elements along each axis, for each output
    /// coordinate. The positions in padding and in holes are not in the lists.
    axis_offsets: Vec<Vec<Vec<usize>>>,
}

impl WindowPlan {
    /// Compute the plan for an operand with the given shape.
    pub fn new(
        primitive: &str,
        geometry: &WindowGeometry,
        input_shape: &[usize],
    ) -> PyResult<Self> {
        geometry.check_rank(primitive, input_shape)?;
        // The stride of each axis in the row-major layout of the input.
        let mut input_strides = vec![1; input_shape.len()];
        for axis in (0..input_shape.len().saturating_sub(1)).rev() {
            input_strides[axis] = input_strides[axis + 1] * input_shape[axis + 1];
        }
        let mut output_shape = Vec::with_capacity(input_shape.len());
        let mut axis_offsets = Vec::with_capacity(input_shape.len());
        for (axis, &input_size) in input_shape.iter().enumerate() {
            let positions = geometry.compute_axis_positions(axis, input_size);
            output_shape.push(positions.output_size);
            let offsets = (0..positions.output_size)
                .map(|output| {
                    (0..positions.window)
                        .filter_map(|offset| positions.find_position(output, offset))
                        .map(|coordinate| coordinate * input_strides[axis])
                        .collect()
                })
                .collect();
            axis_offsets.push(offsets);
        }
        Ok(WindowPlan {
            output_shape,
            axis_offsets,
        })
    }

    /// Call `visit` for each output element in row-major order. The arguments are the flat index of
    /// the output element and the flat indices of the input elements in its window. The indices are
    /// in the row-major order of the window.
    pub fn for_each_window(&self, mut visit: impl FnMut(usize, &[usize])) {
        let rank = self.output_shape.len();
        let output_count: usize = self.output_shape.iter().product();
        let mut coordinate = vec![0; rank];
        // The list at index `axis + 1` contains the offsets of the elements in the window along
        // the axes up to `axis`. The list at index 0 contains the offset 0.
        let mut prefixes: Vec<Vec<usize>> = vec![Vec::new(); rank + 1];
        prefixes[0].push(0);
        // The first axis whose coordinate changed since the last window. Only the lists from this
        // axis on are computed again.
        let mut first_changed = 0;
        for output_index in 0..output_count {
            for axis in first_changed..rank {
                let (shorter, longer) = prefixes.split_at_mut(axis + 1);
                let target = &mut longer[0];
                target.clear();
                for &base in &shorter[axis] {
                    for &offset in &self.axis_offsets[axis][coordinate[axis]] {
                        target.push(base + offset);
                    }
                }
            }
            visit(output_index, &prefixes[rank]);
            for axis in (0..rank).rev() {
                first_changed = axis;
                coordinate[axis] += 1;
                if coordinate[axis] < self.output_shape[axis] {
                    break;
                }
                coordinate[axis] = 0;
            }
        }
    }
}

/// The operation that combines the elements in a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowOperation {
    Sum,
    Max,
    Min,
}

/// The `reduce_window_sum`, `reduce_window_max` and `reduce_window_min` primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceWindow {
    /// The operation that combines the elements in a window.
    pub operation: WindowOperation,
    /// The geometry of the window.
    pub geometry: WindowGeometry,
}

impl ReduceWindow {
    /// Map a primitive name to a windowed reduction, or return `None` for a name of another
    /// family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "reduce_window_sum" => WindowOperation::Sum,
            "reduce_window_max" => WindowOperation::Max,
            "reduce_window_min" => WindowOperation::Min,
            _ => return Ok(None),
        };
        let geometry = WindowGeometry::parse(name, parameters)?;
        Ok(Some(ReduceWindow {
            operation,
            geometry,
        }))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(&self) -> &'static str {
        match self.operation {
            WindowOperation::Sum => "reduce_window_sum",
            WindowOperation::Max => "reduce_window_max",
            WindowOperation::Min => "reduce_window_min",
        }
    }

    /// Combine the elements in each window of `value` and return the owned result.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        self.geometry.check_rank(name, value.shape())?;
        let geometry = &self.geometry;
        match self.operation {
            // Integer sums wrap around on overflow, as in XLA.
            WindowOperation::Sum => dispatch_elementwise_reduction!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] =>
                    |array| reduce_windows(array, geometry, Zero::zero(), XlaArithmetic::xla_add),
            }),
            WindowOperation::Max => dispatch_elementwise_reduction!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_windows(array, geometry, Bounded::min_value(), Ord::max),
                [F32, F64] => |array| reduce_windows(
                    array, geometry, Float::neg_infinity(), select_maximum
                ),
            }),
            WindowOperation::Min => dispatch_elementwise_reduction!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_windows(array, geometry, Bounded::max_value(), Ord::min),
                [F32, F64] => |array| reduce_windows(
                    array, geometry, Float::infinity(), select_minimum
                ),
            }),
        }
    }
}

/// Combine the elements in each window with `combine`, starting from `init`. A window without
/// elements returns `init`.
///
/// The window is a box, so the reduction runs along one axis after the other. Each pass combines
/// whole rows of consecutive elements, and an axis that the window leaves unchanged is skipped. The
/// additions are not in the row-major order of the window. A floating-point sum can therefore
/// differ from a row-major reduction in the last digits.
fn reduce_windows<T>(
    array: &CowArray<T, IxDyn>,
    geometry: &WindowGeometry,
    init: T,
    combine: impl Fn(T, T) -> T,
) -> ArrayD<T>
where
    T: Copy,
{
    let mut data: Cow<[T]> = read_in_standard_layout(array);
    let mut shape = array.shape().to_vec();
    for axis in 0..shape.len() {
        let positions = geometry.compute_axis_positions(axis, shape[axis]);
        let is_unchanged = positions.window == 1
            && positions.output_size == shape[axis]
            && (0..shape[axis]).all(|index| positions.find_position(index, 0) == Some(index));
        if !is_unchanged {
            let outer: usize = shape[..axis].iter().product();
            let inner: usize = shape[axis + 1..].iter().product();
            let mut reduced = vec![init; outer * positions.output_size * inner];
            for index in 0..outer {
                for output in 0..positions.output_size {
                    let target =
                        &mut reduced[(index * positions.output_size + output) * inner..][..inner];
                    // A pass over the last axis combines single elements, so it avoids the
                    // slices of the general case.
                    if inner == 1 {
                        let mut accumulator = init;
                        for offset in 0..positions.window {
                            if let Some(position) = positions.find_position(output, offset) {
                                accumulator =
                                    combine(accumulator, data[index * shape[axis] + position]);
                            }
                        }
                        target[0] = accumulator;
                        continue;
                    }
                    for offset in 0..positions.window {
                        if let Some(position) = positions.find_position(output, offset) {
                            let source = &data[(index * shape[axis] + position) * inner..][..inner];
                            for (accumulator, &element) in target.iter_mut().zip(source) {
                                *accumulator = combine(*accumulator, element);
                            }
                        }
                    }
                }
            }
            data = Cow::Owned(reduced);
            shape[axis] = positions.output_size;
        }
    }
    ArrayD::from_shape_vec(IxDyn(&shape), data.into_owned())
        .expect("The number of results matches the output shape.")
}

/// The comparison that selects an element of a window in the primitives for the derivatives of
/// the maximum and minimum pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectComparison {
    GreaterEqual,
    Greater,
    LessEqual,
    Less,
}

impl SelectComparison {
    /// Read the name of the `select_prim` parameter, which is a JAX primitive.
    fn parse(primitive: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let select_primitive = parameters.as_any().get_item("select_prim")?;
        let name: String = select_primitive.getattr("name")?.extract()?;
        Self::from_name(primitive, &name)
    }

    /// Map the name of a comparison primitive to a comparison.
    fn from_name(primitive: &str, name: &str) -> PyResult<Self> {
        match name {
            "ge" => Ok(SelectComparison::GreaterEqual),
            "gt" => Ok(SelectComparison::Greater),
            "le" => Ok(SelectComparison::LessEqual),
            "lt" => Ok(SelectComparison::Less),
            _ => Err(PyNotImplementedError::new_err(format!(
                "The primitive `{primitive}` does not support the selection with `{name}`."
            ))),
        }
    }

    /// Return whether the selection keeps the current element and rejects a candidate.
    fn keeps_current<T: PartialOrd>(self, current: T, candidate: T) -> bool {
        match self {
            SelectComparison::GreaterEqual => current >= candidate,
            SelectComparison::Greater => current > candidate,
            SelectComparison::LessEqual => current <= candidate,
            SelectComparison::Less => current < candidate,
        }
    }

    /// Return the starting value of a selection, which is negative infinity or infinity.
    fn initial_value<T: Float>(self) -> T {
        match self {
            SelectComparison::GreaterEqual | SelectComparison::Greater => T::neg_infinity(),
            SelectComparison::LessEqual | SelectComparison::Less => T::infinity(),
        }
    }
}

/// The `select_and_scatter_add` primitive, which adds each element of its first operand to the
/// selected element of the corresponding window in the second operand.
///
/// The result has the shape of the second operand and contains zero where no window selected an
/// element. The padding and the holes of a dilated array are not selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectAndScatterAdd {
    /// The comparison that selects an element.
    pub comparison: SelectComparison,
    /// The geometry of the window.
    pub geometry: WindowGeometry,
}

impl SelectAndScatterAdd {
    /// Read the `select_prim` parameter and the window parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(SelectAndScatterAdd {
            comparison: SelectComparison::parse("select_and_scatter_add", parameters)?,
            geometry: WindowGeometry::parse("select_and_scatter_add", parameters)?,
        })
    }

    /// Scatter the elements of `source` and return the owned result.
    pub fn evaluate<'r>(&self, source: &DynValue, operand: &DynValue) -> PyResult<DynValue<'r>> {
        let name = "select_and_scatter_add";
        let plan = WindowPlan::new(name, &self.geometry, operand.shape())?;
        if source.shape() != plan.output_shape {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The source has the shape {:?}, but the windows have the shape {:?}.",
                    source.shape(),
                    plan.output_shape
                ),
            ));
        }
        match (source, operand) {
            (DynValue::F32(source), DynValue::F32(operand)) => Ok(DynValue::F32(
                scatter_selected(source, operand, &plan, self.comparison).into(),
            )),
            (DynValue::F64(source), DynValue::F64(operand)) => Ok(DynValue::F64(
                scatter_selected(source, operand, &plan, self.comparison).into(),
            )),
            _ => Err(create_unsupported_dtypes_error(name, source, operand)),
        }
    }
}

/// Add each element of `source` to the selected element of its window in a zero array with the
/// shape of `operand`.
///
/// The selection compares the elements of a window in order. An element is selected when no later
/// element of the window replaces it.
fn scatter_selected<T>(
    source: &CowArray<T, IxDyn>,
    operand: &CowArray<T, IxDyn>,
    plan: &WindowPlan,
    comparison: SelectComparison,
) -> ArrayD<T>
where
    T: Float,
{
    let source_data = read_in_standard_layout(source);
    let operand_data = read_in_standard_layout(operand);
    let mut result = vec![T::zero(); operand_data.len()];
    plan.for_each_window(|output_index, offsets| {
        let mut selected: Option<usize> = None;
        for &offset in offsets {
            let keeps_selected = selected.is_some_and(|current| {
                comparison.keeps_current(operand_data[current], operand_data[offset])
            });
            if !keeps_selected {
                selected = Some(offset);
            }
        }
        if let Some(offset) = selected {
            result[offset] = result[offset] + source_data[output_index];
        }
    });
    ArrayD::from_shape_vec(IxDyn(operand.shape()), result)
        .expect("The result has the shape of the operand.")
}

/// The `select_and_gather_add` primitive, which returns for each window the element of its first
/// operand at the position that the comparison selects in its second operand.
///
/// A window without elements returns zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectAndGatherAdd {
    /// The comparison that selects an element.
    pub comparison: SelectComparison,
    /// The geometry of the window.
    pub geometry: WindowGeometry,
}

impl SelectAndGatherAdd {
    /// Read the `select_prim` parameter and the window parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(SelectAndGatherAdd {
            comparison: SelectComparison::parse("select_and_gather_add", parameters)?,
            geometry: WindowGeometry::parse("select_and_gather_add", parameters)?,
        })
    }

    /// Gather the elements of `tangents` and return the owned result.
    pub fn evaluate<'r>(&self, tangents: &DynValue, operand: &DynValue) -> PyResult<DynValue<'r>> {
        let name = "select_and_gather_add";
        if tangents.shape() != operand.shape() {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The tangents have the shape {:?}, but the operand has the shape {:?}.",
                    tangents.shape(),
                    operand.shape()
                ),
            ));
        }
        let plan = WindowPlan::new(name, &self.geometry, operand.shape())?;
        match (tangents, operand) {
            (DynValue::F32(tangents), DynValue::F32(operand)) => Ok(DynValue::F32(
                gather_selected(tangents, operand, &plan, self.comparison).into(),
            )),
            (DynValue::F64(tangents), DynValue::F64(operand)) => Ok(DynValue::F64(
                gather_selected(tangents, operand, &plan, self.comparison).into(),
            )),
            _ => Err(create_unsupported_dtypes_error(name, tangents, operand)),
        }
    }
}

/// Return for each window the element of `tangents` at the position that the comparison selects
/// in `operand`.
///
/// The selection starts from the value that `initial_value` returns, with a tangent of zero. A
/// candidate replaces the selected element when the comparison returns false.
fn gather_selected<T: Float>(
    tangents: &CowArray<T, IxDyn>,
    operand: &CowArray<T, IxDyn>,
    plan: &WindowPlan,
    comparison: SelectComparison,
) -> ArrayD<T> {
    let tangent_data = read_in_standard_layout(tangents);
    let operand_data = read_in_standard_layout(operand);
    let mut result = Vec::with_capacity(plan.output_shape.iter().product());
    plan.for_each_window(|_, offsets| {
        let mut selected = (comparison.initial_value::<T>(), T::zero());
        for &offset in offsets {
            if !comparison.keeps_current(selected.0, operand_data[offset]) {
                selected = (operand_data[offset], tangent_data[offset]);
            }
        }
        result.push(selected.1);
    });
    ArrayD::from_shape_vec(IxDyn(&plan.output_shape), result)
        .expect("The number of results matches the output shape.")
}

#[cfg(test)]
mod tests {
    //! Tests for the windowed primitives.

    use super::{
        AxisPositions, ReduceWindow, SelectAndGatherAdd, SelectAndScatterAdd, SelectComparison,
        WindowGeometry, WindowOperation, WindowPlan,
    };
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::IxDyn;
    use ndarray::{ArrayD, array};
    use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
    use pyo3::prelude::{PyAnyMethods, PyDictMethods, Python};
    use pyo3::types::PyDict;

    /// Create a geometry with a window of two elements on each axis and no padding.
    fn simple_geometry(rank: usize) -> WindowGeometry {
        WindowGeometry::new(
            "test",
            vec![2; rank],
            vec![1; rank],
            vec![(0, 0); rank],
            vec![1; rank],
            vec![1; rank],
        )
        .unwrap()
    }

    /// `AxisPositions` contain the input coordinate of each window position, and `None` for a
    /// position in the padding.
    #[test]
    fn axis_positions_mark_the_padding() {
        let geometry =
            WindowGeometry::new("test", vec![2], vec![1], vec![(1, 0)], vec![1], vec![1]).unwrap();
        let positions: AxisPositions = geometry.compute_axis_positions(0, 3);
        assert_eq!(positions.output_size, 3);
        assert_eq!(positions.window, 2);
        assert_eq!(positions.find_position(0, 0), None);
        assert_eq!(positions.find_position(0, 1), Some(0));
        assert_eq!(positions.find_position(2, 1), Some(2));
    }

    /// Create a `float32` value with one axis.
    fn float_vector(elements: &[f32]) -> DynValue<'static> {
        DynValue::F32(
            ArrayD::from_shape_vec(IxDyn(&[elements.len()]), elements.to_vec())
                .unwrap()
                .into(),
        )
    }

    /// The geometry raises a `ValueError` for lists of different lengths and for a size of zero.
    #[test]
    fn geometry_rejects_invalid_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let different_lengths =
                WindowGeometry::new("test", vec![2, 2], vec![1], vec![(0, 0)], vec![1], vec![1]);
            assert!(
                different_lengths
                    .unwrap_err()
                    .is_instance_of::<PyValueError>(py)
            );
            let zero_stride =
                WindowGeometry::new("test", vec![2], vec![0], vec![(0, 0)], vec![1], vec![1]);
            assert!(zero_stride.unwrap_err().is_instance_of::<PyValueError>(py));
        });
    }

    /// A window plan raises a `ValueError` when the operand has another number of axes.
    #[test]
    fn plan_rejects_operand_with_other_rank() {
        Python::initialize();
        Python::attach(|py| {
            let error = WindowPlan::new("test", &simple_geometry(2), &[3]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// A window over an operand without axes contains the only element.
    #[test]
    fn plan_of_scalar_has_one_window() {
        let plan = WindowPlan::new("test", &simple_geometry(0), &[]).unwrap();
        let mut windows = Vec::new();
        plan.for_each_window(|output, offsets| windows.push((output, offsets.to_vec())));
        assert_eq!(windows, vec![(0, vec![0])]);
    }

    /// The padding, the strides and the dilations select the elements of each window.
    #[test]
    fn plan_lists_elements_of_dilated_padded_windows() {
        let geometry =
            WindowGeometry::new("test", vec![2], vec![2], vec![(1, 0)], vec![2], vec![1]).unwrap();
        // The dilated input is `a . b . c`, and the padded input is `_ a . b . c`. The holes are
        // not in the windows.
        let plan = WindowPlan::new("test", &geometry, &[3]).unwrap();
        let mut windows = Vec::new();
        plan.for_each_window(|_, offsets| windows.push(offsets.to_vec()));
        assert_eq!(windows, vec![vec![0], vec![1], vec![2]]);
    }

    /// The names of the comparison primitives map to comparisons, and another name raises a
    /// `NotImplementedError`.
    #[test]
    fn comparison_maps_names() {
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(
                SelectComparison::from_name("test", "ge").unwrap(),
                SelectComparison::GreaterEqual
            );
            assert_eq!(
                SelectComparison::from_name("test", "gt").unwrap(),
                SelectComparison::Greater
            );
            assert_eq!(
                SelectComparison::from_name("test", "le").unwrap(),
                SelectComparison::LessEqual
            );
            assert_eq!(
                SelectComparison::from_name("test", "lt").unwrap(),
                SelectComparison::Less
            );
            let error = SelectComparison::from_name("test", "eq").unwrap_err();
            assert!(error.is_instance_of::<PyNotImplementedError>(py));
        });
    }

    /// An axis of length zero has only windows in the padding.
    #[test]
    fn empty_axis_has_windows_in_padding_only() {
        let geometry =
            WindowGeometry::new("test", vec![1], vec![1], vec![(1, 1)], vec![2], vec![1]).unwrap();
        let positions = geometry.compute_axis_positions(0, 0);
        assert_eq!(positions.output_size, 2);
        assert_eq!(positions.find_position(0, 0), None);
        assert_eq!(positions.find_position(1, 0), None);
    }

    /// The parameter `select_prim` is read from the name of the primitive.
    #[test]
    fn comparison_is_read_from_primitive_name() {
        Python::initialize();
        Python::attach(|py| {
            let namespace = py
                .import("types")
                .unwrap()
                .getattr("SimpleNamespace")
                .unwrap();
            let kwargs = PyDict::new(py);
            kwargs.set_item("name", "lt").unwrap();
            let parameters = PyDict::new(py);
            parameters
                .set_item("select_prim", namespace.call((), Some(&kwargs)).unwrap())
                .unwrap();
            let comparison = SelectComparison::parse("test", &parameters).unwrap();
            assert_eq!(comparison, SelectComparison::Less);
        });
    }

    /// The strict comparisons replace the selected element when it is equal to a candidate.
    #[test]
    fn scatter_selects_first_or_last_of_equal_elements() {
        let operand = float_vector(&[3.0, 3.0]);
        let source = float_vector(&[10.0]);
        let expectations = [
            (SelectComparison::GreaterEqual, [10.0f32, 0.0]),
            (SelectComparison::Greater, [0.0, 10.0]),
            (SelectComparison::LessEqual, [10.0, 0.0]),
            (SelectComparison::Less, [0.0, 10.0]),
        ];
        for (comparison, expected) in expectations {
            let scatter = SelectAndScatterAdd {
                comparison,
                geometry: simple_geometry(1),
            };
            let output = scatter.evaluate(&source, &operand).unwrap();
            assert_value_eq!(output, F32, array![expected[0], expected[1]].into_dyn());
        }
    }

    /// The gather returns the tangent at the selected position, and zero for an empty window.
    #[test]
    fn gather_selects_tangent_of_first_or_last_of_equal_elements() {
        let operand = float_vector(&[3.0, 3.0]);
        let tangents = float_vector(&[1.0, 2.0]);
        let expectations = [
            (SelectComparison::GreaterEqual, 1.0f32),
            (SelectComparison::Greater, 2.0),
            (SelectComparison::LessEqual, 1.0),
            (SelectComparison::Less, 2.0),
        ];
        for (comparison, expected) in expectations {
            let gather = SelectAndGatherAdd {
                comparison,
                geometry: simple_geometry(1),
            };
            let output = gather.evaluate(&tangents, &operand).unwrap();
            assert_value_eq!(output, F32, array![expected].into_dyn());
        }
    }

    /// A window that contains only a hole of a dilated operand returns zero in the gather and the
    /// initial value in a reduction.
    #[test]
    fn empty_window_returns_initial_value() {
        let geometry =
            WindowGeometry::new("test", vec![1], vec![1], vec![(0, 0)], vec![2], vec![1]).unwrap();
        let operand = float_vector(&[5.0, 6.0]);
        let gather = SelectAndGatherAdd {
            comparison: SelectComparison::GreaterEqual,
            geometry: geometry.clone(),
        };
        // The tangents are equal to the operand, so the gather returns the selected operand.
        let output = gather.evaluate(&operand, &operand).unwrap();
        assert_value_eq!(output, F32, array![5.0f32, 0.0, 6.0].into_dyn());
        let reduction = ReduceWindow {
            operation: WindowOperation::Max,
            geometry,
        };
        let output = reduction.evaluate(&operand).unwrap();
        assert_value_eq!(
            output,
            F32,
            array![5.0f32, f32::NEG_INFINITY, 6.0].into_dyn()
        );
    }

    /// The primitives for the derivatives of a pooling raise errors for operands that do not fit.
    #[test]
    fn select_primitives_reject_operands_that_do_not_fit() {
        Python::initialize();
        Python::attach(|py| {
            let scatter = SelectAndScatterAdd {
                comparison: SelectComparison::GreaterEqual,
                geometry: simple_geometry(1),
            };
            let gather = SelectAndGatherAdd {
                comparison: SelectComparison::GreaterEqual,
                geometry: simple_geometry(1),
            };
            let double = DynValue::F64(array![1.0f64, 2.0].into_dyn().into());
            let source = float_vector(&[1.0]);
            let operand = float_vector(&[1.0, 2.0]);
            // The source has the wrong shape for the windows.
            let error = scatter.evaluate(&operand, &operand).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            // The tangents have another shape than the operand.
            let error = gather.evaluate(&source, &operand).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            // The operands have different dtypes.
            let error = scatter.evaluate(&source, &double).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            let error = gather.evaluate(&operand, &double).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The pooling raises a `TypeError` for a boolean operand.
    #[test]
    fn reduce_window_rejects_boolean_operand() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = ReduceWindow {
                operation: WindowOperation::Max,
                geometry: simple_geometry(1),
            };
            let operand = DynValue::Bool(array![true, false].into_dyn().into());
            let error = reduction.evaluate(&operand).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
