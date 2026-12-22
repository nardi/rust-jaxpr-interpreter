//! The `clamp` primitive, which limits each element of an array to a range.
//!
//! The operands are the lower bound, the value and the upper bound, in that order. Each bound is
//! either a scalar or an array with the shape of the value. The result is `min(max(value, lower),
//! upper)`, which is the definition that XLA uses. A NaN in any operand results in NaN for the
//! element. If the lower bound is above the upper bound, the result is the upper bound.

use ndarray::{ArrayD, ArrayView, CowArray, IxDyn, Zip};
use num_traits::Float;
use pyo3::{
    PyResult,
    exceptions::{PyTypeError, PyValueError},
};

use super::binary::{select_maximum, select_minimum};
use crate::dtype::DynValue;

/// The `clamp` primitive, which has no parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clamp;

/// Apply `clamp_element` to each dtype group that the `clamp` primitive supports.
///
/// Each arm lists a group of variants and the function that clamps one element of them. An operand
/// pair with different dtypes raises `TypeError`.
macro_rules! clamp_each_dtype {
    (
        $lower:expr, $value:expr, $upper:expr,
        { $([$($variant:ident),+ $(,)?] => $clamp_element:expr),+ $(,)? }
    ) => {
        match ($lower, $value, $upper) {
            $($(
                (
                    DynValue::$variant(lower),
                    DynValue::$variant(value),
                    DynValue::$variant(upper),
                ) => {
                    Ok(DynValue::$variant(
                        clamp_array(lower, value, upper, $clamp_element)?.into(),
                    ))
                }
            )+)+
            (lower, value, upper) => Err(PyTypeError::new_err(format!(
                "The primitive `clamp` received operands with the dtypes `{}`, `{}` and `{}`, \
                 which are not all equal.",
                lower.dtype().name(),
                value.dtype().name(),
                upper.dtype().name()
            ))),
        }
    };
}

impl Clamp {
    /// Limit each element of `value` to the range from `lower` to `upper`.
    pub fn evaluate<'r>(
        self,
        lower: &DynValue,
        value: &DynValue,
        upper: &DynValue,
    ) -> PyResult<DynValue<'r>> {
        clamp_each_dtype!(lower, value, upper, {
            [Bool] => |lower, value, upper| (value | lower) & upper,
            [I8, I16, I32, I64, U8, U16, U32, U64] => |lower, value, upper| {
                value.max(lower).min(upper)
            },
            [F32, F64] => clamp_float,
        })
    }
}

/// Clamp each element of `value` with the matching element of `lower` and `upper`.
///
/// A bound is either a scalar or an array with the shape of `value`. The `clamp_element` function
/// receives the lower bound, the value and the upper bound of one element.
fn clamp_array<T: Copy>(
    lower: &CowArray<T, IxDyn>,
    value: &CowArray<T, IxDyn>,
    upper: &CowArray<T, IxDyn>,
    clamp_element: impl Fn(T, T, T) -> T,
) -> PyResult<ArrayD<T>> {
    let lower = broadcast_bound(lower, value.shape())?;
    let upper = broadcast_bound(upper, value.shape())?;
    Ok(Zip::from(&lower).and(value).and(&upper).map_collect(
        |&lower_element, &value_element, &upper_element| {
            clamp_element(lower_element, value_element, upper_element)
        },
    ))
}

/// Broadcast a bound to the shape of the value. Only a scalar or an array with the same shape is a
/// valid bound, so a bound of another shape raises `ValueError`.
fn broadcast_bound<'a, T>(
    bound: &'a CowArray<T, IxDyn>,
    shape: &[usize],
) -> PyResult<ArrayView<'a, T, IxDyn>> {
    if !bound.shape().is_empty() && bound.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "The primitive `clamp` requires each bound to be a scalar or to have the shape of the \
             operand, but got the shapes {:?} and {:?}.",
            bound.shape(),
            shape
        )));
    }
    Ok(bound
        .broadcast(shape)
        .expect("A scalar or an array with the same shape broadcasts to the shape."))
}

/// Clamp a float with the rules of the `clamp` primitive.
///
/// The result is NaN if any operand is NaN. Zeros of different sign are equal. The sign of a zero
/// result is the same as for the `max` and `min` primitives, which match JAX on CPU.
fn clamp_float<T: Float>(lower: T, value: T, upper: T) -> T {
    select_minimum(select_maximum(value, lower), upper)
}

#[cfg(test)]
mod tests {
    //! Tests for the `clamp` primitive.

    use super::{Clamp, DynValue, PyTypeError};
    use crate::dtype::assert_value_eq;
    use ndarray::{arr0, array};
    use pyo3::{Python, exceptions::PyValueError};

    /// The `clamp` primitive limits `int64` elements to the range of scalar bounds.
    #[test]
    fn clamp_limits_int64_to_scalar_bounds() {
        let lower = DynValue::I64(arr0(0).into_dyn().into());
        let value = DynValue::I64(array![-3, 2, 9].into_dyn().into());
        let upper = DynValue::I64(arr0(5).into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert_value_eq!(result, I64, array![0, 2, 5].into_dyn());
    }

    /// The `clamp` primitive limits `float64` elements to the range of array bounds.
    #[test]
    fn clamp_limits_float64_to_array_bounds() {
        let lower = DynValue::F64(array![0.0, 1.0].into_dyn().into());
        let value = DynValue::F64(array![-1.0, 0.5].into_dyn().into());
        let upper = DynValue::F64(array![2.0, 0.75].into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert_value_eq!(result, F64, array![0.0, 0.75].into_dyn());
    }

    /// The `clamp` primitive returns the upper bound when the lower bound is above it.
    #[test]
    fn clamp_gives_upper_bound_for_inverted_bounds() {
        let lower = DynValue::I32(arr0(5).into_dyn().into());
        let value = DynValue::I32(array![0, 9].into_dyn().into());
        let upper = DynValue::I32(arr0(2).into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert_value_eq!(result, I32, array![2, 2].into_dyn());
    }

    /// The `clamp` primitive combines boolean bounds with `or` and `and`.
    #[test]
    fn clamp_combines_boolean_bounds_with_or_and_and() {
        let lower = DynValue::Bool(arr0(false).into_dyn().into());
        let value = DynValue::Bool(array![false, true].into_dyn().into());
        let upper = DynValue::Bool(arr0(true).into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert_value_eq!(result, Bool, array![false, true].into_dyn());
    }

    /// The `clamp` primitive returns NaN for an element when its value or one of its bounds is NaN.
    #[test]
    fn clamp_propagates_nan_from_each_operand() {
        let lower = DynValue::F32(array![0.0, f32::NAN, 0.0].into_dyn().into());
        let value = DynValue::F32(array![1.0, 1.0, f32::NAN].into_dyn().into());
        let upper = DynValue::F32(array![2.0, 2.0, 2.0].into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert!(matches!(
            &result,
            DynValue::F32(array)
                if array.iter().map(|element| element.is_nan()).eq([false, true, true])
        ));
    }

    /// The `clamp` primitive returns zeros with the same sign as JAX.
    #[test]
    fn clamp_keeps_sign_of_zero_as_jax_does() {
        let lower = DynValue::F64(array![-0.0, 0.0, -0.0].into_dyn().into());
        let value = DynValue::F64(array![-0.0, 0.0, 0.0].into_dyn().into());
        let upper = DynValue::F64(array![0.0, -0.0, -0.0].into_dyn().into());
        let result = Clamp.evaluate(&lower, &value, &upper).unwrap();
        assert!(matches!(
            &result,
            DynValue::F64(array)
                if array.iter().map(|element| element.is_sign_negative()).eq([true, true, true])
        ));
    }

    /// The `clamp` primitive raises `ValueError` for a bound with a shape other than the value.
    #[test]
    fn clamp_rejects_bound_with_another_shape() {
        Python::initialize();
        Python::attach(|py| {
            let lower = DynValue::I32(array![0, 1].into_dyn().into());
            let value = DynValue::I32(array![0, 1, 2].into_dyn().into());
            let upper = DynValue::I32(array![2].into_dyn().into());
            let error = Clamp.evaluate(&lower, &value, &upper).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `clamp` primitive raises `TypeError` for operands with different dtypes.
    #[test]
    fn clamp_rejects_operands_with_different_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let lower = DynValue::I32(array![0].into_dyn().into());
            let value = DynValue::I64(array![1].into_dyn().into());
            let upper = DynValue::I32(array![2].into_dyn().into());
            let error = Clamp.evaluate(&lower, &value, &upper).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }
}
