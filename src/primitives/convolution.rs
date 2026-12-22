//! The `conv_general_dilated` primitive, which computes a convolution with groups and dilations.
//!
//! The primitive transposes the operands to the layout (batch, feature, spatial) and (output
//! feature, input feature, spatial). It copies the input elements of each kernel position into a
//! matrix with one row for each output position. The product of this matrix with the kernel matrix
//! is the convolution, so the product uses `dot_general`. A group of features or of batch elements
//! is one batch entry of that product. The result is then transposed to the layout of the output.

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::Zero;
use pyo3::{PyResult, prelude::*, types::PyDict};
use rayon::prelude::*;

use super::create_invalid_parameter_error;
use super::dot_general::DotGeneral;
use super::reduction::dispatch_elementwise_reduction;
use super::window::WindowGeometry;
use crate::dtype::{DType, DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;

/// The `conv_general_dilated` primitive.
///
/// The convolution is a cross-correlation, so the kernel is not reversed. The `precision`
/// parameter of JAX has no effect, because the products use the full precision of the dtype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Convolution {
    /// The distance between the windows along each spatial axis.
    pub window_strides: Box<[usize]>,
    /// The padding before and after each spatial axis.
    pub padding: Box<[(i64, i64)]>,
    /// The dilation of the input along each spatial axis.
    pub lhs_dilation: Box<[usize]>,
    /// The dilation of the kernel along each spatial axis.
    pub rhs_dilation: Box<[usize]>,
    /// The input axes of the batch, the feature and the spatial dimensions, in this order.
    pub lhs_spec: Box<[usize]>,
    /// The kernel axes of the output feature, the input feature and the spatial dimensions.
    pub rhs_spec: Box<[usize]>,
    /// The output axes of the batch, the feature and the spatial dimensions, in this order.
    pub out_spec: Box<[usize]>,
    /// The number of groups that split the input features.
    pub feature_group_count: usize,
    /// The number of groups that split the batch.
    pub batch_group_count: usize,
    /// The dtype of the result. If it is `None`, the result has the dtype of the operands.
    pub preferred_element_type: Option<DType>,
}

/// The axes of a convolution operand or result, as the `ConvDimensionNumbers` of JAX lists them.
type DimensionSpecification = (Vec<usize>, Vec<usize>, Vec<usize>);

impl Convolution {
    /// Read the parameters of the primitive.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let (lhs_spec, rhs_spec, out_spec): DimensionSpecification =
            parse_parameter(parameters, "dimension_numbers")?;
        let window_strides: Vec<usize> = parse_parameter(parameters, "window_strides")?;
        let padding: Vec<(i64, i64)> = parse_parameter(parameters, "padding")?;
        Ok(Convolution {
            window_strides: window_strides.into(),
            padding: padding.into(),
            lhs_dilation: parse_parameter::<Vec<usize>>(parameters, "lhs_dilation")?.into(),
            rhs_dilation: parse_parameter::<Vec<usize>>(parameters, "rhs_dilation")?.into(),
            lhs_spec: lhs_spec.into(),
            rhs_spec: rhs_spec.into(),
            out_spec: out_spec.into(),
            feature_group_count: parse_parameter(parameters, "feature_group_count")?,
            batch_group_count: parse_parameter(parameters, "batch_group_count")?,
            preferred_element_type: parse_parameter(parameters, "preferred_element_type")?,
        })
    }

    /// Compute the convolution of the input with the kernel.
    pub fn evaluate<'r>(&self, operand: &DynValue, kernel: &DynValue) -> PyResult<DynValue<'r>> {
        let layout = self.compute_layout(operand.shape(), kernel.shape())?;
        let patches = copy_patches(operand, &layout)?;
        let kernel = copy_kernel(kernel, &layout)?;
        let product = DotGeneral {
            left_contracting: Box::new([2]),
            right_contracting: Box::new([1]),
            left_batch: Box::new([0]),
            right_batch: Box::new([0]),
            preferred_element_type: self.preferred_element_type,
        }
        .evaluate(&patches, &kernel)?;
        arrange_output(&product, &layout)
    }

    /// Check the parameters against the operand shapes and compute the layout of the convolution.
    fn compute_layout(
        &self,
        lhs_shape: &[usize],
        rhs_shape: &[usize],
    ) -> PyResult<ConvolutionLayout> {
        let name = "conv_general_dilated";
        let rank = lhs_shape.len();
        let is_permutation = |specification: &[usize]| {
            let mut sorted = specification.to_vec();
            sorted.sort_unstable();
            sorted.iter().copied().eq(0..rank)
        };
        if rank < 2
            || rhs_shape.len() != rank
            || [&self.lhs_spec, &self.rhs_spec, &self.out_spec]
                .iter()
                .any(|specification| !is_permutation(specification))
        {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The dimension numbers {:?}, {:?} and {:?} do not match operands with {} and \
                     {} dimensions.",
                    self.lhs_spec,
                    self.rhs_spec,
                    self.out_spec,
                    rank,
                    rhs_shape.len()
                ),
            ));
        }
        let (feature_groups, batch_groups) = (self.feature_group_count, self.batch_group_count);
        let canonical = |shape: &[usize], specification: &[usize]| -> Vec<usize> {
            specification.iter().map(|&axis| shape[axis]).collect()
        };
        let operand = canonical(lhs_shape, &self.lhs_spec);
        let kernel = canonical(rhs_shape, &self.rhs_spec);
        let (batch, features) = (operand[0], operand[1]);
        let (output_features, kernel_features) = (kernel[0], kernel[1]);
        let groups = feature_groups * batch_groups;
        let group_counts_fit = feature_groups >= 1
            && batch_groups >= 1
            && (feature_groups == 1 || batch_groups == 1)
            && batch % batch_groups == 0
            && features == kernel_features * feature_groups
            && output_features % groups == 0;
        if !group_counts_fit {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The operand shapes {lhs_shape:?} and {rhs_shape:?} do not fit the feature \
                     group count {feature_groups} and the batch group count {batch_groups}."
                ),
            ));
        }
        let geometry = WindowGeometry::new(
            name,
            kernel[2..].to_vec(),
            self.window_strides.to_vec(),
            self.padding.to_vec(),
            self.lhs_dilation.to_vec(),
            self.rhs_dilation.to_vec(),
        )?;
        let compute_axis_positions: Vec<_> = (0..rank - 2)
            .map(|axis| geometry.compute_axis_positions(axis, operand[2 + axis]))
            .collect();
        let output_spatial: Vec<usize> = compute_axis_positions
            .iter()
            .map(|positions| positions.output_size)
            .collect();
        let kernel_spatial = &kernel[2..];
        let input_spatial = &operand[2..];
        let output_count: usize = output_spatial.iter().product();
        let kernel_count: usize = kernel_spatial.iter().product();
        let mut input_strides = vec![1; input_spatial.len()];
        for axis in (0..input_spatial.len().saturating_sub(1)).rev() {
            input_strides[axis] = input_strides[axis + 1] * input_spatial[axis + 1];
        }
        let spatial_rank = rank - 2;
        let output_coordinates = create_coordinate_table(&output_spatial);
        let kernel_coordinates = create_coordinate_table(kernel_spatial);
        // The flat spatial index of the input element for each output position and kernel position.
        // It is `None` where the kernel position is in the padding or in a hole.
        let mut input_positions = Vec::with_capacity(output_count * kernel_count);
        for output_index in 0..output_count {
            let output = &output_coordinates[output_index * spatial_rank..][..spatial_rank];
            for kernel_index in 0..kernel_count {
                let kernel = &kernel_coordinates[kernel_index * spatial_rank..][..spatial_rank];
                let position = (0..spatial_rank).try_fold(0, |flat, axis| {
                    compute_axis_positions[axis]
                        .find_position(output[axis], kernel[axis])
                        .map(|coordinate| flat + coordinate * input_strides[axis])
                });
                input_positions.push(position);
            }
        }
        Ok(ConvolutionLayout {
            lhs_spec: self.lhs_spec.to_vec(),
            rhs_spec: self.rhs_spec.to_vec(),
            out_spec: self.out_spec.to_vec(),
            groups,
            feature_groups,
            batch: batch / batch_groups,
            features,
            output_features,
            kernel_features,
            input_spatial_count: input_spatial.iter().product(),
            kernel_count,
            output_count,
            output_spatial,
            input_positions,
        })
    }
}

/// The sizes and index tables of one convolution.
#[derive(Debug)]
struct ConvolutionLayout {
    /// The input axes of the batch, the feature and the spatial dimensions.
    lhs_spec: Vec<usize>,
    /// The kernel axes of the output feature, the input feature and the spatial dimensions.
    rhs_spec: Vec<usize>,
    /// The output axes of the batch, the feature and the spatial dimensions.
    out_spec: Vec<usize>,
    /// The number of entries in the batch of the matrix product.
    groups: usize,
    /// The number of groups that split the input features.
    feature_groups: usize,
    /// The size of the batch of the output.
    batch: usize,
    /// The number of input features.
    features: usize,
    /// The number of output features.
    output_features: usize,
    /// The number of input features that one kernel element covers.
    kernel_features: usize,
    /// The number of spatial positions in the input.
    input_spatial_count: usize,
    /// The number of spatial positions in the kernel.
    kernel_count: usize,
    /// The number of spatial positions in the output.
    output_count: usize,
    /// The spatial shape of the output.
    output_spatial: Vec<usize>,
    /// The flat spatial index of the input element for each output position and kernel position.
    input_positions: Vec<Option<usize>>,
}

/// Compute the coordinates of all positions in a row-major shape, with the coordinates of one
/// position in a row of the result. A shape without axes has one position and no coordinates.
pub(crate) fn create_coordinate_table(shape: &[usize]) -> Vec<usize> {
    let count: usize = shape.iter().product();
    let mut table = Vec::with_capacity(count * shape.len());
    let mut coordinates = vec![0; shape.len()];
    for _ in 0..count {
        table.extend(&coordinates);
        for axis in (0..shape.len()).rev() {
            coordinates[axis] += 1;
            if coordinates[axis] < shape[axis] {
                break;
            }
            coordinates[axis] = 0;
        }
    }
    table
}

/// Copy the input elements of the kernel positions into a matrix with one row for each output
/// position and one column for each kernel element. The result has the axes group, row and
/// column.
fn copy_patches<'r>(operand: &DynValue, layout: &ConvolutionLayout) -> PyResult<DynValue<'r>> {
    dispatch_elementwise_reduction!("conv_general_dilated", operand, {
        [I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128] =>
            |array| copy_patches_of(array, layout),
    })
}

/// Copy the patches of an array with a known dtype.
fn copy_patches_of<T>(array: &CowArray<T, IxDyn>, layout: &ConvolutionLayout) -> ArrayD<T>
where
    T: Copy + Zero + Send + Sync,
{
    let canonical = array.view().permuted_axes(IxDyn(&layout.lhs_spec));
    let (data, _) = super::copy_to_standard_layout(canonical).into_raw_vec_and_offset();
    let columns = layout.kernel_features * layout.kernel_count;
    let rows = layout.batch * layout.output_count;
    let mut patches = vec![T::zero(); layout.groups * rows * columns];
    // Each chunk contains the patches of one batch element in one group, so the chunks are
    // filled in parallel. The chunk size is at least 1, because a chunk size of 0 is invalid.
    let chunk_size = (layout.output_count * columns).max(1);
    patches
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(index, chunk)| {
            let (group, batch) = (index / layout.batch, index % layout.batch);
            let feature_start = (group % layout.feature_groups) * layout.kernel_features;
            let batch_start = (group / layout.feature_groups) * layout.batch;
            let rows = chunk.chunks_exact_mut(columns);
            for (output_positions, row) in layout
                .input_positions
                .chunks_exact(layout.kernel_count)
                .zip(rows)
            {
                for (feature, row_part) in row.chunks_exact_mut(layout.kernel_count).enumerate() {
                    let start = ((batch_start + batch) * layout.features + feature_start + feature)
                        * layout.input_spatial_count;
                    let plane = &data[start..start + layout.input_spatial_count];
                    for (element, position) in row_part.iter_mut().zip(output_positions) {
                        if let Some(spatial) = position {
                            *element = plane[*spatial];
                        }
                    }
                }
            }
        });
    ArrayD::from_shape_vec(IxDyn(&[layout.groups, rows, columns]), patches)
        .expect("The number of patch elements matches the shape.")
}

/// Copy the kernel into a matrix with one row for each kernel element and one column for each
/// output feature of a group. The result has the axes group, row and column.
fn copy_kernel<'r>(kernel: &DynValue, layout: &ConvolutionLayout) -> PyResult<DynValue<'r>> {
    dispatch_elementwise_reduction!("conv_general_dilated", kernel, {
        [I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128] =>
            |array| copy_kernel_of(array, layout),
    })
}

/// Copy the kernel of an array with a known dtype.
fn copy_kernel_of<T>(array: &CowArray<T, IxDyn>, layout: &ConvolutionLayout) -> ArrayD<T>
where
    T: Copy,
{
    let canonical = array.view().permuted_axes(IxDyn(&layout.rhs_spec));
    let (data, _) = super::copy_to_standard_layout(canonical).into_raw_vec_and_offset();
    let rows = layout.kernel_features * layout.kernel_count;
    let columns = layout.output_features / layout.groups;
    let mut kernel = Vec::with_capacity(layout.groups * rows * columns);
    for group in 0..layout.groups {
        for row in 0..rows {
            for column in 0..columns {
                kernel.push(data[(group * columns + column) * rows + row]);
            }
        }
    }
    ArrayD::from_shape_vec(IxDyn(&[layout.groups, rows, columns]), kernel)
        .expect("The number of kernel elements matches the shape.")
}

/// Move the product of the patches and the kernel to the layout of the output.
fn arrange_output<'r>(product: &DynValue, layout: &ConvolutionLayout) -> PyResult<DynValue<'r>> {
    dispatch_elementwise_reduction!("conv_general_dilated", product, {
        [I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128] =>
            |array| arrange_output_of(array, layout),
    })
}

/// Arrange the product of an array with a known dtype.
fn arrange_output_of<T: Copy>(array: &CowArray<T, IxDyn>, layout: &ConvolutionLayout) -> ArrayD<T> {
    let (data, _) = super::copy_to_standard_layout(array.view()).into_raw_vec_and_offset();
    let columns = layout.output_features / layout.groups;
    let rows = layout.batch * layout.output_count;
    let mut canonical = Vec::with_capacity(data.len());
    for batch in 0..layout.batch {
        for feature in 0..layout.output_features {
            let (group, column) = (feature / columns, feature % columns);
            for output_index in 0..layout.output_count {
                let row = batch * layout.output_count + output_index;
                canonical.push(data[(group * rows + row) * columns + column]);
            }
        }
    }
    let mut canonical_shape = vec![layout.batch, layout.output_features];
    canonical_shape.extend(&layout.output_spatial);
    let canonical = ArrayD::from_shape_vec(IxDyn(&canonical_shape), canonical)
        .expect("The number of output elements matches the shape.");
    // The axis `out_spec[i]` of the output is the axis `i` of the canonical layout.
    let mut order = vec![0; canonical_shape.len()];
    for (canonical_axis, &output_axis) in layout.out_spec.iter().enumerate() {
        order[output_axis] = canonical_axis;
    }
    super::copy_to_standard_layout(canonical.view().permuted_axes(IxDyn(&order)))
}

#[cfg(test)]
mod tests {
    //! Tests for the `conv_general_dilated` primitive.

    use super::{Convolution, create_coordinate_table};
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::IxDyn;
    use ndarray::{ArrayD, array};
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::Python;

    /// Create a `float32` value that counts up from one.
    fn counting_value(shape: &[usize]) -> DynValue<'static> {
        let count: usize = shape.iter().product();
        let elements: Vec<f32> = (1..=count).map(|n| n as f32).collect();
        DynValue::F32(
            ArrayD::from_shape_vec(IxDyn(shape), elements)
                .unwrap()
                .into(),
        )
    }

    /// Create a convolution with one spatial axis and the layouts `NCW`, `OIW` and `NCW`.
    fn one_dimensional_convolution() -> Convolution {
        Convolution {
            window_strides: Box::new([1]),
            padding: Box::new([(0, 0)]),
            lhs_dilation: Box::new([1]),
            rhs_dilation: Box::new([1]),
            lhs_spec: Box::new([0, 1, 2]),
            rhs_spec: Box::new([0, 1, 2]),
            out_spec: Box::new([0, 1, 2]),
            feature_group_count: 1,
            batch_group_count: 1,
            preferred_element_type: None,
        }
    }

    /// A convolution with one spatial axis is a cross-correlation without a reversed kernel.
    #[test]
    fn evaluate_computes_cross_correlation() {
        let operand = DynValue::F32(array![[[1.0f32, 2.0, 3.0, 4.0]]].into_dyn().into());
        let kernel = DynValue::F32(array![[[1.0f32, 10.0]]].into_dyn().into());
        let output = one_dimensional_convolution()
            .evaluate(&operand, &kernel)
            .unwrap();
        assert_value_eq!(output, F32, array![[[21.0f32, 32.0, 43.0]]].into_dyn());
    }

    /// The convolution raises a `ValueError` when the parameters do not fit the operands.
    #[test]
    fn evaluate_rejects_parameters_that_do_not_fit() {
        Python::initialize();
        Python::attach(|py| {
            let operand = counting_value(&[4, 2, 5]);
            let kernel = counting_value(&[6, 2, 3]);
            let mut wrong_specification = one_dimensional_convolution();
            wrong_specification.out_spec = Box::new([0, 1, 1]);
            let mut wrong_groups = one_dimensional_convolution();
            wrong_groups.feature_group_count = 2;
            let mut both_groups = one_dimensional_convolution();
            both_groups.feature_group_count = 2;
            both_groups.batch_group_count = 2;
            let mut zero_groups = one_dimensional_convolution();
            zero_groups.batch_group_count = 0;
            let mut wrong_strides = one_dimensional_convolution();
            wrong_strides.window_strides = Box::new([1, 1]);
            for convolution in [
                wrong_specification,
                wrong_groups,
                both_groups,
                zero_groups,
                wrong_strides,
            ] {
                let error = convolution.evaluate(&operand, &kernel).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
            let error = one_dimensional_convolution()
                .evaluate(&operand, &counting_value(&[6, 2]))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            let error = one_dimensional_convolution()
                .evaluate(&counting_value(&[4]), &counting_value(&[4]))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The convolution raises a `TypeError` for operands of a dtype that it does not support.
    #[test]
    fn evaluate_rejects_boolean_operands() {
        Python::initialize();
        Python::attach(|py| {
            let boolean = |shape: &[usize]| {
                let count: usize = shape.iter().product();
                DynValue::Bool(
                    ArrayD::from_shape_vec(IxDyn(shape), vec![true; count])
                        .unwrap()
                        .into(),
                )
            };
            let convolution = one_dimensional_convolution();
            let error = convolution
                .evaluate(&boolean(&[1, 1, 3]), &boolean(&[1, 1, 2]))
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
            let error = convolution
                .evaluate(&counting_value(&[1, 1, 3]), &boolean(&[1, 1, 2]))
                .unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `create_coordinate_table` function lists the coordinates of all positions in row-major
    /// order.
    #[test]
    fn coordinate_table_returns_row_major_coordinates() {
        assert_eq!(
            create_coordinate_table(&[2, 2]),
            vec![0, 0, 0, 1, 1, 0, 1, 1]
        );
        assert_eq!(create_coordinate_table(&[]), Vec::<usize>::new());
        assert_eq!(create_coordinate_table(&[0, 3]), Vec::<usize>::new());
    }
}
