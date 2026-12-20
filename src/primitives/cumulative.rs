//! The cumulative primitives, such as `cumsum`, which combine each element with the elements
//! before it along one axis.
//!
//! The result has the shape of the operand. With `reverse` set, each element is combined with the
//! elements after it instead.

use ndarray::{ArrayD, Axis, CowArray, IxDyn, Zip};
use num_traits::Float;
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::arithmetic::XlaArithmetic;
use super::binary::{select_maximum, select_minimum};
use super::{copy_to_standard_layout, create_invalid_parameter_error};
use crate::dtype::{DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;

/// The operation that combines the elements in a cumulative primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulativeOperation {
    Sum,
    Prod,
    Max,
    Min,
    LogSumExp,
}

/// A cumulative primitive with its axis and direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cumulative {
    /// The operation that combines the elements.
    pub operation: CumulativeOperation,
    /// The axis along which the elements are combined.
    pub axis: usize,
    /// Whether the elements are combined from the end of the axis to the start.
    pub reverse: bool,
}

impl Cumulative {
    /// Map a primitive name to a `Cumulative`, or return `None` for a name of another family.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        let operation = match name {
            "cumsum" => CumulativeOperation::Sum,
            "cumprod" => CumulativeOperation::Prod,
            "cummax" => CumulativeOperation::Max,
            "cummin" => CumulativeOperation::Min,
            "cumlogsumexp" => CumulativeOperation::LogSumExp,
            _ => return Ok(None),
        };
        Ok(Some(Cumulative {
            operation,
            axis: parse_parameter(parameters, "axis")?,
            reverse: parse_parameter(parameters, "reverse")?,
        }))
    }

    /// Return the JAX name of the primitive, for error messages.
    pub fn name(&self) -> &'static str {
        match self.operation {
            CumulativeOperation::Sum => "cumsum",
            CumulativeOperation::Prod => "cumprod",
            CumulativeOperation::Max => "cummax",
            CumulativeOperation::Min => "cummin",
            CumulativeOperation::LogSumExp => "cumlogsumexp",
        }
    }

    /// Combine the elements of `value` along the axis and return the owned result.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let name = self.name();
        if self.axis >= value.shape().len() {
            return Err(create_invalid_parameter_error(
                name,
                format!(
                    "The axis {} does not exist in the shape {:?}.",
                    self.axis,
                    value.shape()
                ),
            ));
        }
        let (axis, reverse) = (self.axis, self.reverse);
        // Integer sums and products wrap around on overflow, as in XLA.
        match self.operation {
            CumulativeOperation::Sum => dispatch_cumulative!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] =>
                    |array| accumulate(array, axis, reverse, XlaArithmetic::xla_add),
            }),
            CumulativeOperation::Prod => dispatch_cumulative!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, C64, C128] =>
                    |array| accumulate(array, axis, reverse, XlaArithmetic::xla_mul),
            }),
            CumulativeOperation::Max => dispatch_cumulative!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| accumulate(array, axis, reverse, Ord::max),
                [F32, F64] =>
                    |array| accumulate(array, axis, reverse, select_maximum),
            }),
            CumulativeOperation::Min => dispatch_cumulative!(name, value, {
                [I8, I16, I32, I64, U8, U16, U32, U64] =>
                    |array| accumulate(array, axis, reverse, Ord::min),
                [F32, F64] =>
                    |array| accumulate(array, axis, reverse, select_minimum),
            }),
            CumulativeOperation::LogSumExp => dispatch_cumulative!(name, value, {
                [F32, F64] => |array| accumulate(array, axis, reverse, add_exponentials),
            }),
        }
    }
}

/// Apply an accumulation to the array in a value, and return the result in the same variant.
/// Each arm lists a group of variants, and a value of a dtype that no arm lists raises
/// `TypeError`.
macro_rules! dispatch_cumulative {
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

use dispatch_cumulative;

/// Return the logarithm of the sum of the exponentials of two elements, without overflow. Two
/// equal infinite elements return that infinity, and a NaN returns NaN.
fn add_exponentials<T: Float>(left: T, right: T) -> T {
    if left.is_nan() || right.is_nan() {
        return T::nan();
    }
    if left == right {
        // The sum of two equal terms is twice the term, which also covers equal infinities.
        return left + T::from(std::f64::consts::LN_2).expect("The constant fits a float type.");
    }
    let (larger, smaller) = if left > right {
        (left, right)
    } else {
        (right, left)
    };
    larger + (smaller - larger).exp().ln_1p()
}

/// Replace each element by its combination with the elements before it along an axis, or after
/// it when `reverse` is set. The combination is `combine(previous, current)`.
fn accumulate<T: Copy>(
    array: &CowArray<T, IxDyn>,
    axis: usize,
    reverse: bool,
    combine: impl Fn(T, T) -> T,
) -> ArrayD<T> {
    let mut result = copy_to_standard_layout(array.view());
    let length = result.len_of(Axis(axis));
    if axis + 1 == result.ndim() {
        // The elements of a lane along the last axis are next to each other, so each lane is a
        // sequential scan.
        for mut lane in result.lanes_mut(Axis(axis)) {
            let elements = lane
                .as_slice_mut()
                .expect("A lane along the last axis of a standard layout array is contiguous.");
            if reverse {
                for index in (0..elements.len().saturating_sub(1)).rev() {
                    elements[index] = combine(elements[index + 1], elements[index]);
                }
            } else {
                for index in 1..elements.len() {
                    elements[index] = combine(elements[index - 1], elements[index]);
                }
            }
        }
        return result;
    }
    // Each step combines the slice at one index with the already combined slice next to it. The
    // slices are contiguous in the inner axes, so the loop over them vectorizes.
    for step in 1..length {
        if reverse {
            let split = length - step;
            let (mut first, second) = result.view_mut().split_at(Axis(axis), split);
            Zip::from(first.index_axis_mut(Axis(axis), split - 1))
                .and(second.index_axis(Axis(axis), 0))
                .for_each(|target, &source| *target = combine(source, *target));
        } else {
            let (first, mut second) = result.view_mut().split_at(Axis(axis), step);
            Zip::from(second.index_axis_mut(Axis(axis), 0))
                .and(first.index_axis(Axis(axis), step - 1))
                .for_each(|target, &source| *target = combine(source, *target));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    //! Tests for the cumulative primitives.

    use super::{
        Bound, Cumulative, CumulativeOperation, DynValue, PyDict, PyDictMethods, Python,
        add_exponentials,
    };
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::exceptions::PyTypeError;

    /// Create the parameters of a cumulative equation.
    fn cumulative_parameters<'py>(py: Python<'py>) -> Bound<'py, PyDict> {
        let parameters = PyDict::new(py);
        parameters.set_item("axis", 1usize).unwrap();
        parameters.set_item("reverse", true).unwrap();
        parameters
    }

    /// The `parse` method reads the axis and the direction, and `name` returns the JAX names.
    #[test]
    fn parse_reads_parameters_and_names() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = cumulative_parameters(py);
            let names = ["cumsum", "cumprod", "cummax", "cummin", "cumlogsumexp"].map(|name| {
                let cumulative = Cumulative::parse(name, &parameters).unwrap().unwrap();
                assert_eq!((cumulative.axis, cumulative.reverse), (1, true));
                cumulative.name()
            });
            assert_eq!(
                names,
                ["cumsum", "cumprod", "cummax", "cummin", "cumlogsumexp"]
            );
            assert_eq!(Cumulative::parse("reduce_sum", &parameters).unwrap(), None);
        });
    }

    /// The `evaluate` method raises a `ValueError` for an axis that the operand does not have.
    #[test]
    fn evaluate_rejects_missing_axis() {
        Python::initialize();
        Python::attach(|py| {
            let cumulative = Cumulative {
                operation: CumulativeOperation::Sum,
                axis: 1,
                reverse: false,
            };
            let value = DynValue::F32(array![1.0f32].into_dyn().into());
            let error = cumulative.evaluate(&value).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    /// The `cumsum` primitive raises a `TypeError` for a boolean operand and `cumlogsumexp` for
    /// an integer operand.
    #[test]
    fn evaluate_rejects_unsupported_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let sum = Cumulative {
                operation: CumulativeOperation::Sum,
                axis: 0,
                reverse: false,
            };
            let booleans = DynValue::Bool(array![true].into_dyn().into());
            assert!(
                sum.evaluate(&booleans)
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );
            let logsumexp = Cumulative {
                operation: CumulativeOperation::LogSumExp,
                ..sum
            };
            let integers = DynValue::I32(array![1].into_dyn().into());
            assert!(
                logsumexp
                    .evaluate(&integers)
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );
        });
    }

    /// The `evaluate` method of `cumsum` accumulates a matrix along its first axis in both
    /// directions.
    #[test]
    fn cumsum_accumulates_along_first_axis() {
        let value = DynValue::I32(array![[1, 2], [3, 4], [5, 6]].into_dyn().into());
        let forward = Cumulative {
            operation: CumulativeOperation::Sum,
            axis: 0,
            reverse: false,
        };
        let backward = Cumulative {
            reverse: true,
            ..forward
        };
        assert_value_eq!(
            forward.evaluate(&value).unwrap(),
            I32,
            array![[1, 2], [4, 6], [9, 12]].into_dyn()
        );
        assert_value_eq!(
            backward.evaluate(&value).unwrap(),
            I32,
            array![[9, 12], [8, 10], [5, 6]].into_dyn()
        );
    }

    /// The `add_exponentials` function returns a NaN for a NaN and infinity for equal infinities.
    #[test]
    fn add_exponentials_handles_special_values() {
        assert!(add_exponentials(f32::NAN, 1.0).is_nan());
        assert_eq!(
            add_exponentials(f64::INFINITY, f64::INFINITY),
            f64::INFINITY
        );
        assert_eq!(add_exponentials(f64::NEG_INFINITY, 1.0), 1.0);
        assert!((add_exponentials(0.0f64, 0.0) - std::f64::consts::LN_2).abs() < 1e-15);
    }
}
