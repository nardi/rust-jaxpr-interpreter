//! The `select_n` primitive, which chooses each element from one of several cases.
//!
//! The first operand is the predicate, and the other operands are the cases. Only a boolean
//! predicate with two cases is supported, which is the form that `jax.numpy.where` creates.

use ndarray::{ArrayD, CowArray, IxDyn, Zip};
use pyo3::{
    PyResult,
    exceptions::{PyNotImplementedError, PyTypeError, PyValueError},
};

use crate::dtype::DynValue;

/// The `select_n` primitive, which has no parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectN;

impl SelectN {
    /// Select each element from the case that the predicate names.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        let [predicate, case_false, case_true] = inputs else {
            return Err(PyNotImplementedError::new_err(format!(
                "The primitive `select_n` is only supported for a boolean predicate with two \
                 cases, but the equation has {} operands.",
                inputs.len()
            )));
        };
        let DynValue::Bool(predicate) = predicate else {
            return Err(PyNotImplementedError::new_err(format!(
                "The primitive `select_n` with a predicate of dtype `{}` is not supported.",
                predicate.dtype().name()
            )));
        };
        select_between_two_cases(predicate, case_false, case_true)
    }
}

/// Select elementwise between two cases of the same dtype according to a boolean predicate.
fn select_between_two_cases<'r>(
    predicate: &CowArray<bool, IxDyn>,
    case_false: &DynValue,
    case_true: &DynValue,
) -> PyResult<DynValue<'r>> {
    match (case_false, case_true) {
        (DynValue::Bool(case_false), DynValue::Bool(case_true)) => Ok(DynValue::Bool(
            select_elementwise(predicate, case_false, case_true)?.into(),
        )),
        (DynValue::I32(case_false), DynValue::I32(case_true)) => Ok(DynValue::I32(
            select_elementwise(predicate, case_false, case_true)?.into(),
        )),
        (DynValue::I64(case_false), DynValue::I64(case_true)) => Ok(DynValue::I64(
            select_elementwise(predicate, case_false, case_true)?.into(),
        )),
        (DynValue::F32(case_false), DynValue::F32(case_true)) => Ok(DynValue::F32(
            select_elementwise(predicate, case_false, case_true)?.into(),
        )),
        (DynValue::F64(case_false), DynValue::F64(case_true)) => Ok(DynValue::F64(
            select_elementwise(predicate, case_false, case_true)?.into(),
        )),
        (case_false_other, case_true_other) => Err(PyTypeError::new_err(format!(
            "The primitive `select_n` received cases with the different dtypes `{}` and `{}`.",
            case_false_other.dtype().name(),
            case_true_other.dtype().name()
        ))),
    }
}

/// Select elementwise between two arrays according to a boolean predicate array, taking the value
/// from `case_true` where the predicate is true and from `case_false` where it is false. All three
/// arrays must have the same shape, which the `select_n` primitive guarantees.
fn select_elementwise<T>(
    predicate: &CowArray<bool, IxDyn>,
    case_false: &CowArray<T, IxDyn>,
    case_true: &CowArray<T, IxDyn>,
) -> PyResult<ArrayD<T>>
where
    T: Copy,
{
    if predicate.shape() != case_false.shape() || case_false.shape() != case_true.shape() {
        return Err(PyValueError::new_err(format!(
            "select_n requires all operands to have the same shape, got {:?}, {:?} and {:?}",
            predicate.shape(),
            case_false.shape(),
            case_true.shape()
        )));
    }
    Ok(Zip::from(predicate)
        .and(case_false)
        .and(case_true)
        .map_collect(
            |&chosen, &false_value, &true_value| {
                if chosen { true_value } else { false_value }
            },
        ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;

    /// The `select_n` primitive chooses int64 elements from the case that the predicate names.
    #[test]
    fn select_n_selects_between_int64_cases() {
        let inputs = [
            DynValue::Bool(array![true, false].into_dyn().into()),
            DynValue::I64(array![10, 20].into_dyn().into()),
            DynValue::I64(array![1, 2].into_dyn().into()),
        ];
        let result = SelectN.evaluate(&inputs).unwrap();
        assert_value_eq!(result, I64, array![1, 20].into_dyn());
    }

    /// The `select_n` primitive chooses boolean elements from the case that the predicate names.
    #[test]
    fn select_n_selects_between_boolean_cases() {
        let inputs = [
            DynValue::Bool(array![false, true].into_dyn().into()),
            DynValue::Bool(array![true, false].into_dyn().into()),
            DynValue::Bool(array![false, true].into_dyn().into()),
        ];
        let result = SelectN.evaluate(&inputs).unwrap();
        assert_value_eq!(result, Bool, array![true, true].into_dyn());
    }

    /// The `select_n` primitive chooses float64 elements from the case that the predicate names.
    #[test]
    fn select_n_selects_between_float64_cases() {
        let inputs = [
            DynValue::Bool(array![true, false].into_dyn().into()),
            DynValue::F64(array![1.5, 2.5].into_dyn().into()),
            DynValue::F64(array![3.5, 4.5].into_dyn().into()),
        ];
        let result = SelectN.evaluate(&inputs).unwrap();
        assert_value_eq!(result, F64, array![3.5, 2.5].into_dyn());
    }

    /// The `select_n` primitive raises a `NotImplementedError` for three cases.
    #[test]
    fn select_n_rejects_three_cases() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::Bool(array![true].into_dyn().into()),
                DynValue::I64(array![1].into_dyn().into()),
                DynValue::I64(array![2].into_dyn().into()),
                DynValue::I64(array![3].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyNotImplementedError>(py));
        });
    }

    /// The `select_n` primitive raises a `NotImplementedError` for an integer predicate.
    #[test]
    fn select_n_rejects_integer_predicate() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::I32(array![1].into_dyn().into()),
                DynValue::I64(array![1].into_dyn().into()),
                DynValue::I64(array![2].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyNotImplementedError>(py));
        });
    }

    /// The `select_n` primitive raises a `TypeError` for cases of different dtypes.
    #[test]
    fn select_n_rejects_mismatched_case_dtypes() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::Bool(array![true].into_dyn().into()),
                DynValue::F32(array![1.0].into_dyn().into()),
                DynValue::I32(array![2].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `select_n` primitive raises a `ValueError` when the operands have different shapes.
    #[test]
    fn select_n_rejects_mismatched_shapes() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::Bool(array![true, false].into_dyn().into()),
                DynValue::F32(array![1.0, 2.0, 3.0].into_dyn().into()),
                DynValue::F32(array![4.0, 5.0, 6.0].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
