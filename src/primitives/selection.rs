//! The `select_n` primitive, which chooses each element from one of several cases.
//!
//! The first operand is the predicate, and the other operands are the cases. A boolean predicate
//! chooses between two cases, which is the form that `jax.numpy.where` creates. An integer
//! predicate chooses between any number of cases. The predicate is either a scalar or has the
//! shape of the cases.

use ndarray::{ArrayD, CowArray, IxDyn, Zip};
use pyo3::{
    PyResult,
    exceptions::{PyTypeError, PyValueError},
};

use crate::dtype::{DynValue, dispatch_all_same_dtype};

/// The `select_n` primitive, which has no parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectN;

impl SelectN {
    /// Select each element from the case that the predicate names. An integer predicate outside
    /// the range of the cases selects the first or the last case.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<DynValue<'r>> {
        let Some((predicate, cases)) = inputs.split_first() else {
            return Err(PyValueError::new_err(
                "The primitive `select_n` expects a predicate and at least one case.",
            ));
        };
        if cases.is_empty() {
            return Err(PyValueError::new_err(
                "The primitive `select_n` expects at least one case.",
            ));
        }
        let case_count = cases.len();
        let indices: ArrayD<usize> = match predicate {
            DynValue::Bool(predicate) => {
                let [case_false, case_true] = cases else {
                    return Err(PyValueError::new_err(format!(
                        "The primitive `select_n` with a boolean predicate expects two cases, but \
                         the equation has {case_count}."
                    )));
                };
                return select_between_two_cases(predicate, case_false, case_true);
            }
            DynValue::I8(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::I16(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::I32(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::I64(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::U8(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::U16(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::U32(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::U64(predicate) => predicate.mapv(|value| clamp_to_case(value, case_count)),
            DynValue::F16(_)
            | DynValue::BF16(_)
            | DynValue::F32(_)
            | DynValue::F64(_)
            | DynValue::C64(_)
            | DynValue::C128(_) => {
                return Err(PyTypeError::new_err(format!(
                    "The primitive `select_n` received a predicate of the dtype `{}`, which is \
                     neither boolean nor an integer.",
                    predicate.dtype().name()
                )));
            }
        };
        dispatch_all_same_dtype!(cases, |arrays| select_among_cases(&indices, &arrays))
    }
}

/// Convert an integer to the index of a case. A value below 0 selects the first case, and a value
/// above the last index selects the last case.
fn clamp_to_case<T>(value: T, case_count: usize) -> usize
where
    T: Into<i128>,
{
    value.into().clamp(0, case_count as i128 - 1) as usize
}

/// Select elementwise among cases of the same dtype according to an array of case indices. The
/// array of indices is a scalar or has the shape of the cases.
fn select_among_cases<T>(
    indices: &ArrayD<usize>,
    cases: &[&CowArray<T, IxDyn>],
) -> PyResult<ArrayD<T>>
where
    T: Copy,
{
    let shape = cases[0].shape();
    let indices = if indices.ndim() == 0 {
        indices.broadcast(IxDyn(shape))
    } else {
        Some(indices.view())
    };
    let indices = indices
        .filter(|view| view.shape() == shape && cases.iter().all(|case| case.shape() == shape))
        .ok_or_else(|| {
            PyValueError::new_err(
                "select_n requires the cases to have the same shape, and the predicate to be a \
                 scalar or to have this shape.",
            )
        })?;
    // Start from the first case, and overwrite the elements that select a later case.
    let mut result = cases[0].to_owned();
    for (case_index, case) in cases.iter().enumerate().skip(1) {
        Zip::from(&mut result)
            .and(&indices)
            .and(*case)
            .for_each(|element, &chosen, &candidate| {
                if chosen == case_index {
                    *element = candidate;
                }
            });
    }
    Ok(result)
}

/// Select elementwise between two cases of the same dtype according to a boolean predicate.
fn select_between_two_cases<'r>(
    predicate: &CowArray<bool, IxDyn>,
    case_false: &DynValue,
    case_true: &DynValue,
) -> PyResult<DynValue<'r>> {
    select_between_cases_of_each_dtype!(
        predicate,
        case_false,
        case_true,
        [
            Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128
        ]
    )
}

/// Match the pair of cases on their dtype and call `select_elementwise` for each pair of equal
/// dtypes in the list. Other pairs raise `TypeError`.
macro_rules! select_between_cases_of_each_dtype {
    ($predicate:expr, $case_false:expr, $case_true:expr, [$($variant:ident),+ $(,)?]) => {
        match ($case_false, $case_true) {
            $((DynValue::$variant(case_false), DynValue::$variant(case_true)) => Ok(
                DynValue::$variant(select_elementwise($predicate, case_false, case_true)?.into()),
            ),)+
            (case_false_other, case_true_other) => Err(PyTypeError::new_err(format!(
                "The primitive `select_n` received cases with the different dtypes `{}` and `{}`.",
                case_false_other.dtype().name(),
                case_true_other.dtype().name()
            ))),
        }
    };
}

use select_between_cases_of_each_dtype;

/// Select elementwise between two arrays according to a boolean predicate array. The value is from
/// `case_true` where the predicate is true and from `case_false` where it is false. The predicate
/// is a scalar or has the shape of the cases.
fn select_elementwise<T: Copy>(
    predicate: &CowArray<bool, IxDyn>,
    case_false: &CowArray<T, IxDyn>,
    case_true: &CowArray<T, IxDyn>,
) -> PyResult<ArrayD<T>> {
    let shape = case_false.shape();
    let predicate = if predicate.ndim() == 0 {
        predicate.broadcast(IxDyn(shape))
    } else {
        Some(predicate.view())
    };
    let predicate = predicate
        .filter(|view| view.shape() == shape && case_true.shape() == shape)
        .ok_or_else(|| {
            PyValueError::new_err(
                "select_n requires the cases to have the same shape, and the predicate to be a \
                 scalar or to have this shape.",
            )
        })?;
    Ok(Zip::from(&predicate)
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
    //! Tests for the `select_n` primitive.

    use super::{DynValue, PyTypeError, PyValueError, SelectN};
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;

    /// The `select_n` primitive chooses `int64` elements from the case that the predicate names.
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

    /// The `select_n` primitive chooses `float64` elements from the case that the predicate names.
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

    /// The `select_n` primitive raises a `ValueError` for a boolean predicate with three cases.
    #[test]
    fn select_n_rejects_boolean_predicate_with_three_cases() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::Bool(array![true].into_dyn().into()),
                DynValue::I64(array![1].into_dyn().into()),
                DynValue::I64(array![2].into_dyn().into()),
                DynValue::I64(array![3].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `select_n` primitive raises a `ValueError` for an equation without operands, and for an
    /// equation without cases.
    #[test]
    fn select_n_rejects_missing_operands() {
        Python::initialize();
        Python::attach(|py| {
            let error = SelectN.evaluate(&[]).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            let predicate = [DynValue::I32(array![0].into_dyn().into())];
            let error = SelectN.evaluate(&predicate).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `select_n` primitive raises a `TypeError` for a floating point predicate.
    #[test]
    fn select_n_rejects_float_predicate() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::F32(array![1.0].into_dyn().into()),
                DynValue::I64(array![1].into_dyn().into()),
                DynValue::I64(array![2].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// The `select_n` primitive chooses among three cases with an integer predicate of each
    /// signedness, and clamps a predicate that is out of range.
    #[test]
    fn select_n_selects_among_integer_cases() {
        let cases = [
            DynValue::F32(array![1.0f32, 1.0, 1.0, 1.0].into_dyn().into()),
            DynValue::F32(array![2.0f32, 2.0, 2.0, 2.0].into_dyn().into()),
            DynValue::F32(array![3.0f32, 3.0, 3.0, 3.0].into_dyn().into()),
        ];
        let expected = array![1.0f32, 2.0, 3.0, 3.0].into_dyn();
        let predicates = [
            DynValue::I8(array![0i8, 1, 2, 100].into_dyn().into()),
            DynValue::I16(array![0i16, 1, 2, 100].into_dyn().into()),
            DynValue::I32(array![0i32, 1, 2, 100].into_dyn().into()),
            DynValue::I64(array![0i64, 1, 2, 100].into_dyn().into()),
            DynValue::U8(array![0u8, 1, 2, 100].into_dyn().into()),
            DynValue::U16(array![0u16, 1, 2, 100].into_dyn().into()),
            DynValue::U32(array![0u32, 1, 2, 100].into_dyn().into()),
            DynValue::U64(array![0u64, 1, 2, 100].into_dyn().into()),
        ];
        for predicate in predicates {
            let mut inputs = vec![predicate];
            inputs.extend(cases.iter().map(DynValue::view));
            let result = SelectN.evaluate(&inputs).unwrap();
            assert_value_eq!(result, F32, expected);
        }
        let negative = [
            DynValue::I32(array![-5, 0, 1, 2].into_dyn().into()),
            cases[0].view(),
            cases[1].view(),
            cases[2].view(),
        ];
        let result = SelectN.evaluate(&negative).unwrap();
        assert_value_eq!(result, F32, array![1.0f32, 1.0, 2.0, 3.0].into_dyn());
    }

    /// The `select_n` primitive broadcasts a scalar predicate, both boolean and integer.
    #[test]
    fn select_n_broadcasts_scalar_predicate() {
        let boolean = [
            DynValue::Bool(ndarray::arr0(true).into_dyn().into()),
            DynValue::I32(array![1, 2].into_dyn().into()),
            DynValue::I32(array![3, 4].into_dyn().into()),
        ];
        let result = SelectN.evaluate(&boolean).unwrap();
        assert_value_eq!(result, I32, array![3, 4].into_dyn());
        let integer = [
            DynValue::I32(ndarray::arr0(1).into_dyn().into()),
            DynValue::I32(array![1, 2].into_dyn().into()),
            DynValue::I32(array![3, 4].into_dyn().into()),
            DynValue::I32(array![5, 6].into_dyn().into()),
        ];
        let result = SelectN.evaluate(&integer).unwrap();
        assert_value_eq!(result, I32, array![3, 4].into_dyn());
    }

    /// The `select_n` primitive raises a `ValueError` when an integer predicate and the cases
    /// have different shapes.
    #[test]
    fn select_n_rejects_mismatched_integer_predicate_shape() {
        Python::initialize();
        Python::attach(|py| {
            let inputs = [
                DynValue::I32(array![0, 1, 0].into_dyn().into()),
                DynValue::I32(array![1, 2].into_dyn().into()),
                DynValue::I32(array![3, 4].into_dyn().into()),
                DynValue::I32(array![5, 6].into_dyn().into()),
            ];
            let error = SelectN.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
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
