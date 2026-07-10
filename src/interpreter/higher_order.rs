use pyo3::PyErr;

use crate::jaxpr::higher_order::HigherOrderJaxprEqn;

use super::{EvalJaxprEqn, Interpreter};

impl<'py> EvalJaxprEqn<'py> for HigherOrderJaxprEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        let args = interpreter.read(&self.invars).map(|arg| Ok(arg?.view()));
        let consts = self
            .params
            .consts
            .iter()
            .map(|py_array| Ok(py_array.as_view()));
        let outvals = Interpreter::eval_jaxpr(&self.params.jaxpr, consts, args)?;
        interpreter.write(&self.outvars, outvals.into_iter().map(Ok))?;
        Ok(())
    }
}
