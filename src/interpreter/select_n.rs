use ndarray::{CowArray, IxDyn};
use pyo3::{
    PyErr, PyResult,
    exceptions::{PyNotImplementedError, PyTypeError},
};

use crate::dtype::{DynValue, select_elementwise};
use crate::jaxpr::select_n::SelectNJaxprEqn;

use super::{EvalJaxprEqn, Interpreter};

impl<'py> EvalJaxprEqn<'py> for SelectNJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        let output_value = {
            let input_values = interpreter.read_or_resolve(&self.invars)?;

            // Only the boolean-predicate, two-case form is supported for now. The integer-index
            // form with more than two cases can be added later.
            if input_values.len() != 3 {
                return Err(PyNotImplementedError::new_err(format!(
                    "select_n is only implemented for a boolean predicate with two cases, but \
                     received {} operands",
                    input_values.len()
                )));
            }

            let predicate = match &input_values[0] {
                DynValue::Bool(predicate) => predicate,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "select_n with a non-boolean predicate of dtype `{}` is not supported",
                        other.dtype().name()
                    )));
                }
            };

            select_between_two_cases(predicate, &input_values[1], &input_values[2])?
        };
        interpreter.write_one(&self.outvars[0], output_value);
        Ok(())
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
            "select_n received cases with mismatched dtypes `{}` and `{}`",
            case_false_other.dtype().name(),
            case_true_other.dtype().name()
        ))),
    }
}
