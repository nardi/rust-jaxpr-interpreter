//! The reduction primitives, such as `reduce_sum`, which combine the elements along axes.
//!
//! The reduced axes are removed from the result. A reduction over an empty axis returns the
//! identity element of the operation, for example zero for `reduce_sum`.

use std::ops::Not;

use ndarray::{ArrayD, Axis, CowArray, IxDyn, Zip};
use num_traits::{Bounded, Float, One, Zero};
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::arithmetic::XlaArithmetic;
use super::binary::{select_maximum, select_minimum};
use crate::dtype::{DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;
use crate::simd;

/// The length below which a lane is reduced with a plain loop.
const SHORT_LANE_LENGTH: usize = 64;

/// The operation that combines the elements in a reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionOperation {
    Sum,
    Prod,
    Max,
    Min,
    And,
    Or,
    Xor,
}

/// A reduction primitive with the axes that it reduces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reduction {
    /// The operation that combines the elements.
    pub operation: ReductionOperation,
    /// The axes to reduce, which are removed from the result.
    pub axes: Box<[usize]>,
}

impl Reduction {
    /// Map a primitive name to a reduction, or return `None` for a name of another family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "reduce_sum" => ReductionOperation::Sum,
            "reduce_prod" => ReductionOperation::Prod,
            "reduce_max" => ReductionOperation::Max,
            "reduce_min" => ReductionOperation::Min,
            "reduce_and" => ReductionOperation::And,
            "reduce_or" => ReductionOperation::Or,
            "reduce_xor" => ReductionOperation::Xor,
            _ => return Ok(None),
        };
        let axes: Vec<usize> = parse_parameter(parameters, "axes")?;
        Ok(Some(Reduction {
            operation,
            axes: axes.into_boxed_slice(),
        }))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(&self) -> &'static str {
        match self.operation {
            ReductionOperation::Sum => "reduce_sum",
            ReductionOperation::Prod => "reduce_prod",
            ReductionOperation::Max => "reduce_max",
            ReductionOperation::Min => "reduce_min",
            ReductionOperation::And => "reduce_and",
            ReductionOperation::Or => "reduce_or",
            ReductionOperation::Xor => "reduce_xor",
        }
    }

    /// Reduce `value` over the axes and return the owned result.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let axes = &self.axes;
        let name = self.name();
        match self.operation {
            // Integer sums and products wrap around on overflow, as in XLA.
            ReductionOperation::Sum => dispatch_elementwise_reduction!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, Zero::zero(), XlaArithmetic::xla_add),
                [F32, F64] => |array| reduce_axes_with_lane_fold(
                    array, axes, Zero::zero(), &XlaArithmetic::xla_add, compute_pairwise_sum
                ),
                [C64, C128] =>
                    |array| reduce_axes(array, axes, Zero::zero(), XlaArithmetic::xla_add),
            }),
            ReductionOperation::Prod => dispatch_elementwise_reduction!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] =>
                    |array| reduce_axes(array, axes, One::one(), XlaArithmetic::xla_mul),
            }),
            // Integer extrema start from the extreme value of the type. Floating point extrema
            // start from infinity and propagate NaN. A boolean maximum is a logical or.
            ReductionOperation::Max => dispatch_elementwise_reduction!(name, value, {
                [Bool] => |array| reduce_axes(array, axes, false, |a, b| a || b),
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, Bounded::min_value(), Ord::max),
                [F32, F64] =>
                    |array| reduce_axes(array, axes, Float::neg_infinity(), select_maximum),
            }),
            ReductionOperation::Min => dispatch_elementwise_reduction!(name, value, {
                [Bool] => |array| reduce_axes(array, axes, true, |a, b| a && b),
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, Bounded::max_value(), Ord::min),
                [F32, F64] =>
                    |array| reduce_axes(array, axes, Float::infinity(), select_minimum),
            }),
            ReductionOperation::And => dispatch_elementwise_reduction!(name, value, {
                [Bool] => |array| reduce_axes(array, axes, true, |a, b| a && b),
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, all_bits_set(), |a, b| a & b),
            }),
            ReductionOperation::Or => dispatch_elementwise_reduction!(name, value, {
                [Bool] => |array| reduce_axes(array, axes, false, |a, b| a || b),
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, Zero::zero(), |a, b| a | b),
            }),
            ReductionOperation::Xor => dispatch_elementwise_reduction!(name, value, {
                [Bool] => |array| reduce_axes(array, axes, false, |a, b| a ^ b),
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| reduce_axes(array, axes, Zero::zero(), |a, b| a ^ b),
            }),
        }
    }
}

/// Apply a reduction expression to the array in a value, and return the result in the same
/// variant. Each arm lists a group of variants, and a value of a dtype that no arm lists raises
/// `TypeError`.
macro_rules! dispatch_elementwise_reduction {
    (
        $primitive_name:expr, $value:expr,
        { $([$($variant:ident),+ $(,)?] => |$array:ident| $body:expr),+ $(,)? }
    ) => {
        match $value {
            $($(DynValue::$variant($array) => Ok(DynValue::$variant(($body).into())),)+)+
            #[allow(unreachable_patterns)]
            other => Err(create_unsupported_dtype_error($primitive_name, other)),
        }
    };
}

pub(super) use dispatch_elementwise_reduction;

/// Return the integer with all bits set, which is the identity of a bitwise and. For a signed type
/// this is -1, and `Bounded::max_value` would be wrong.
fn all_bits_set<T: Zero + Not<Output = T>>() -> T {
    !T::zero()
}

/// Reduce an array over the given axes by repeatedly combining elements, starting from an
/// identity value. The identity is used so that reducing over an empty axis returns it. The
/// reduced axes are removed from the result, matching the JAX reduction primitives.
fn reduce_axes<T>(
    array: &CowArray<T, IxDyn>,
    axes: &[usize],
    identity: T,
    combine: impl Fn(T, T) -> T,
) -> ArrayD<T>
where
    T: Copy,
{
    reduce_axes_with_lane_fold(array, axes, identity, &combine, |lane| {
        fold_chunked(lane, identity, &combine)
    })
}

/// Reduce an array over the given axes like `reduce_axes`. The function `fold_lane` combines all
/// elements of a contiguous lane along the last axis in one call.
fn reduce_axes_with_lane_fold<T>(
    array: &CowArray<T, IxDyn>,
    axes: &[usize],
    identity: T,
    combine: &impl Fn(T, T) -> T,
    fold_lane: impl Fn(&[T]) -> T,
) -> ArrayD<T>
where
    T: Copy,
{
    // Remove axes from highest to lowest, so that removing one does not shift the indices of the
    // axes still to be removed.
    let mut sorted_axes = axes.to_vec();
    sorted_axes.sort_unstable_by(|left, right| right.cmp(left));

    // The first reduction reads the operand directly, and the later ones read the owned result of
    // the previous reduction.
    let mut owned: Option<ArrayD<T>> = None;
    for axis in sorted_axes {
        let current = match &owned {
            Some(result) => result.view(),
            None => array.view(),
        };
        let reduced = if axis + 1 == current.ndim() {
            current.map_axis(Axis(axis), |lane| match lane.as_slice() {
                Some(slice) => fold_lane(slice),
                None => lane.iter().copied().fold(identity, combine),
            })
        } else {
            // The elements along an axis that is not the last are far apart in memory. The loop
            // therefore combines whole slices of the other axes, which reads the memory in order
            // and vectorizes.
            let mut reduced_shape = current.shape().to_vec();
            reduced_shape.remove(axis);
            let mut accumulator = ArrayD::from_elem(reduced_shape, identity);
            for slice in current.axis_iter(Axis(axis)) {
                Zip::from(&mut accumulator)
                    .and(&slice)
                    .for_each(|total, &element| *total = combine(*total, element));
            }
            accumulator
        };
        owned = Some(reduced);
    }
    // A reduction over no axes returns a copy of the operand.
    owned.unwrap_or_else(|| array.to_owned())
}

/// Combine the elements of a slice with a function that is associative and commutative and has
/// `identity` as its neutral element.
pub(super) fn fold_chunked<T: Copy>(values: &[T], identity: T, combine: &impl Fn(T, T) -> T) -> T {
    // For a short slice, the selection of the instruction set takes longer than the loop.
    if values.len() < SHORT_LANE_LENGTH {
        return values.iter().copied().fold(identity, combine);
    }
    simd::fold_elements(values, identity, combine)
}

/// Sum a slice of floating point values with pairwise summation.
///
/// A long slice is divided into blocks of 1024 elements. The sum of a list of blocks is the sum of
/// its two halves, which is computed recursively. The rounding error then grows with the logarithm
/// of the length and not with the length itself.
fn compute_pairwise_sum<T: Float>(values: &[T]) -> T {
    if values.len() < SHORT_LANE_LENGTH {
        return values
            .iter()
            .copied()
            .fold(T::zero(), |total, value| total + value);
    }
    add_sums_pairwise(&simd::sum_blocks(values))
}

/// Add a slice of block sums by adding the sums of its two halves.
fn add_sums_pairwise<T: Float>(sums: &[T]) -> T {
    if sums.len() <= 4 {
        return sums
            .iter()
            .copied()
            .fold(T::zero(), |total, value| total + value);
    }
    let (left, right) = sums.split_at(sums.len() / 2);
    add_sums_pairwise(left) + add_sums_pairwise(right)
}

#[cfg(test)]
mod tests {
    //! Tests for the reduction primitives.

    use super::{
        DynValue, Python, Reduction, ReductionOperation, compute_pairwise_sum, fold_chunked,
    };
    use crate::dtype::assert_value_eq;
    use ndarray::{arr0, array};
    use pyo3::exceptions::PyTypeError;

    /// The `name` method returns the JAX primitive name of each reduction.
    #[test]
    fn reduction_name_returns_jax_names() {
        let names = [
            ReductionOperation::Sum,
            ReductionOperation::Prod,
            ReductionOperation::Max,
            ReductionOperation::Min,
            ReductionOperation::And,
            ReductionOperation::Or,
            ReductionOperation::Xor,
        ]
        .map(|operation| {
            Reduction {
                operation,
                axes: Box::new([0]),
            }
            .name()
        });
        assert_eq!(
            names,
            [
                "reduce_sum",
                "reduce_prod",
                "reduce_max",
                "reduce_min",
                "reduce_and",
                "reduce_or",
                "reduce_xor"
            ]
        );
    }

    /// The `reduce_sum` reduction adds the `int64` elements along an axis.
    #[test]
    fn reduce_sum_adds_int64_elements_along_axis() {
        let reduction = Reduction {
            operation: ReductionOperation::Sum,
            axes: Box::new([0]),
        };
        let value = DynValue::I64(array![[1, 2], [3, 4]].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![4, 6].into_dyn());
    }

    /// The `reduce_sum` reduction adds all `float64` elements of a vector to a scalar.
    #[test]
    fn reduce_sum_adds_float64_elements() {
        let reduction = Reduction {
            operation: ReductionOperation::Sum,
            axes: Box::new([0]),
        };
        let value = DynValue::F64(array![1.5, 2.5].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, F64, arr0(4.0).into_dyn());
    }

    /// The `reduce_max` reduction takes the largest `int64` element along an axis.
    #[test]
    fn reduce_max_takes_largest_int64_element() {
        let reduction = Reduction {
            operation: ReductionOperation::Max,
            axes: Box::new([1]),
        };
        let value = DynValue::I64(array![[1, 7], [3, 2]].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert_value_eq!(result, I64, array![7, 3].into_dyn());
    }

    /// The `reduce_max` reduction returns NaN when a reduced `float64` element is NaN.
    #[test]
    fn reduce_max_propagates_nan_for_float64() {
        let reduction = Reduction {
            operation: ReductionOperation::Max,
            axes: Box::new([0]),
        };
        let value = DynValue::F64(array![1.0, f64::NAN, 2.0].into_dyn().into());
        let result = reduction.evaluate(&value).unwrap();
        assert!(matches!(
            &result,
            DynValue::F64(array) if array.iter().map(|element| element.is_nan()).eq([true])
        ));
    }

    /// The `reduce_sum` reduction raises a `TypeError` for a boolean array.
    #[test]
    fn reduce_sum_rejects_boolean_array() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = Reduction {
                operation: ReductionOperation::Sum,
                axes: Box::new([0]),
            };
            let value = DynValue::Bool(array![true, false].into_dyn().into());
            let error = reduction.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The bitwise reductions of integers start from the identity of their operation.
    #[test]
    fn bitwise_reductions_of_int8_start_from_identity() {
        let value = DynValue::I8(array![[0b0110i8, -1], [0b0011, 0b0101]].into_dyn().into());
        let evaluate = |operation| {
            Reduction {
                operation,
                axes: Box::new([1]),
            }
            .evaluate(&value)
            .unwrap()
        };
        assert_value_eq!(
            evaluate(ReductionOperation::And),
            I8,
            array![0b0110i8, 0b0001].into_dyn()
        );
        assert_value_eq!(
            evaluate(ReductionOperation::Or),
            I8,
            array![-1i8, 0b0111].into_dyn()
        );
        assert_value_eq!(
            evaluate(ReductionOperation::Xor),
            I8,
            array![!0b0110i8, 0b0110].into_dyn()
        );
    }

    /// The `reduce_prod` and `reduce_min` reductions work on a `float32` matrix.
    #[test]
    fn product_and_minimum_reduce_float32_matrix() {
        let value = DynValue::F32(array![[2.0f32, 3.0], [4.0, f32::NAN]].into_dyn().into());
        let product = Reduction {
            operation: ReductionOperation::Prod,
            axes: Box::new([0]),
        };
        let minimum = Reduction {
            operation: ReductionOperation::Min,
            axes: Box::new([0, 1]),
        };
        assert!(matches!(
            &product.evaluate(&value).unwrap(),
            DynValue::F32(array) if array[0] == 8.0 && array[1].is_nan()
        ));
        assert!(matches!(
            &minimum.evaluate(&value).unwrap(),
            DynValue::F32(array) if array[[]].is_nan()
        ));
    }

    /// A reduction over no axes returns the operand, and a bitwise reduction rejects a float.
    #[test]
    fn reduction_without_axes_returns_operand() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = Reduction {
                operation: ReductionOperation::Sum,
                axes: Box::new([]),
            };
            let value = DynValue::I32(array![1, 2].into_dyn().into());
            assert_value_eq!(
                reduction.evaluate(&value).unwrap(),
                I32,
                array![1, 2].into_dyn()
            );
            let xor = Reduction {
                operation: ReductionOperation::Xor,
                axes: Box::new([0]),
            };
            let floats = DynValue::F32(array![1.0f32].into_dyn().into());
            assert!(
                xor.evaluate(&floats)
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );
        });
    }

    /// The `compute_pairwise_sum` function adds a short slice, a slice of one block with a
    /// remainder and a slice of many blocks.
    #[test]
    fn pairwise_sum_adds_slices_of_different_lengths() {
        for (length, expected) in [(10, 5.0f32), (1003, 501.5), (20_011, 10_005.5)] {
            assert_eq!(compute_pairwise_sum(&vec![0.5f32; length]), expected);
        }
    }

    /// The `fold_chunked` function combines a short and a long slice.
    #[test]
    fn fold_chunked_combines_short_and_long_slices() {
        let long: Vec<i32> = (0..1000).collect();
        assert_eq!(fold_chunked(&long, i32::MIN, &Ord::max), 999);
        assert_eq!(fold_chunked(&long[..5], i32::MIN, &Ord::max), 4);
    }

    /// The product reduction supports every integer and floating point dtype.
    #[test]
    fn product_supports_every_numeric_dtype() {
        let reduction = Reduction {
            operation: ReductionOperation::Prod,
            axes: Box::new([0]),
        };
        macro_rules! check {
            ($variant:ident, $type:ty) => {
                let value = DynValue::$variant(array![2 as $type, 3 as $type].into_dyn().into());
                let result = reduction.evaluate(&value).unwrap();
                assert_value_eq!(result, $variant, arr0(6 as $type).into_dyn());
            };
        }
        check!(I8, i8);
        check!(I16, i16);
        check!(I32, i32);
        check!(I64, i64);
        check!(U8, u8);
        check!(U16, u16);
        check!(U32, u32);
        check!(U64, u64);
        check!(F32, f32);
        check!(F64, f64);
    }

    /// A reduction along the last axis of a transposed array reads lanes that are not
    /// contiguous in memory.
    #[test]
    fn reduction_handles_non_contiguous_lanes() {
        let matrix = array![[1i32, 2], [3, 4], [5, 6]];
        let transposed = DynValue::I32(matrix.t().into_dyn().into());
        let reduction = Reduction {
            operation: ReductionOperation::Max,
            axes: Box::new([1]),
        };
        let result = reduction.evaluate(&transposed).unwrap();
        assert_value_eq!(result, I32, array![5i32, 6].into_dyn());
    }
}
