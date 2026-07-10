use std::{collections::HashMap, iter::zip};

use enum_dispatch::enum_dispatch;
use pyo3::{
    PyErr,
    exceptions::{PyKeyError, PyTypeError},
};

use crate::dtype::DynValue;
use crate::jaxpr::{Atom, Jaxpr, UnknownEqn, Var};

#[enum_dispatch(JaxprEqn)]
pub trait EvalJaxprEqn<'py> {
    /// Evaluate a JaxprEqn, taking and storing values using the interpreter.
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr>;
}

/// A simple Jaxpr interpreter. Stores in- and output values in a HashMap.
///
/// The environment is keyed by the variable count rather than the full `Var`. Variable counts are
/// unique within a single Jaxpr, and every (nested) Jaxpr is evaluated with a fresh interpreter,
/// so the count alone identifies a variable. This avoids cloning the `Var` (including the heap
/// allocated shape inside its abstract value) on every write.
#[derive(Debug)]
pub struct Interpreter<'py> {
    env: HashMap<isize, DynValue<'py>>,
}

impl<'py> Interpreter<'py> {
    /// Create a new interpreter with empty environment.
    pub fn new() -> Interpreter<'py> {
        Interpreter {
            env: HashMap::new(),
        }
    }

    /// Read a single value from the interpreter environment and return a read-only reference.
    fn read_one(&self, var: &Var) -> Result<&DynValue<'py>, PyErr> {
        self.env
            .get(&var.count)
            .ok_or(PyKeyError::new_err("Tried to read unknown variable"))
    }

    /// Read multiple values from the interpreter environment, returning an iterator of read-only
    /// references. The iterator is lazy, so no intermediate collection is allocated.
    fn read<'s>(
        &'s self,
        vars: &'s [Var],
    ) -> impl Iterator<Item = Result<&'s DynValue<'py>, PyErr>> {
        vars.iter().map(|var| self.read_one(var))
    }

    /// Depending on the value of `atom`, either read the associated value from the interpreter
    /// environment or return a view on the literal value stored within.
    fn read_or_resolve_one(&self, atom: &'py Atom<'py>) -> Result<DynValue<'_>, PyErr> {
        match atom {
            Atom::Var(var) => Ok(self.read_one(var)?.view()),
            Atom::Literal(literal) => Ok(literal.val.as_view()),
        }
    }

    /// Read/resolve multiple atoms (see `read_or_resolve_one` for details).
    fn read_or_resolve(&self, atoms: &'py [Atom<'py>]) -> Result<Box<[DynValue<'_>]>, PyErr> {
        Ok(atoms
            .iter()
            .map(|atom| self.read_or_resolve_one(atom))
            .collect::<Result<Vec<_>, _>>()?
            .into_boxed_slice())
    }

    /// Read/resolve multiple atoms and return owned copies of their values, without removing
    /// anything from the environment. The output lifetime is generic because the copies own their
    /// data. This is used by control-flow primitives that need to keep the values across nested
    /// Jaxpr evaluations while still writing back into the environment afterwards.
    fn read_or_resolve_owned<'out>(
        &self,
        atoms: &'py [Atom<'py>],
    ) -> Result<Box<[DynValue<'out>]>, PyErr> {
        Ok(self
            .read_or_resolve(atoms)?
            .into_vec()
            .into_iter()
            .map(|value| value.into_owned())
            .collect())
    }

    /// Take a single value from the interpreter environment (with ownership).
    fn take_one(&mut self, var: &Var) -> Result<DynValue<'py>, PyErr> {
        self.env
            .remove(&var.count)
            .ok_or(PyKeyError::new_err("Tried to take unknown variable"))
    }

    /// Depending on the value of `atom`, either take the associated value from the interpreter
    /// environment or return an owned copy of the literal value stored within. The output
    /// lifetime is generic because the output owns its data and `DynValue` is invariant over its
    /// lifetime parameter.
    fn take_or_resolve_one<'out>(&mut self, atom: &'py Atom<'py>) -> Result<DynValue<'out>, PyErr> {
        match atom {
            Atom::Var(var) => Ok(self.take_one(var)?.into_owned()),
            Atom::Literal(literal) => Ok(literal.val.as_view().into_owned()),
        }
    }

    /// Take/resolve multiple atoms (see `take_or_resolve_one` for details).
    fn take_or_resolve<'out>(
        &mut self,
        atoms: &'py [Atom<'py>],
    ) -> Result<Box<[DynValue<'out>]>, PyErr> {
        Ok(atoms
            .iter()
            .map(|atom| self.take_or_resolve_one(atom))
            .collect::<Result<Vec<_>, _>>()?
            .into_boxed_slice())
    }

    /// Write a single value into the interpreter environment, giving up ownership.
    fn write_one(&mut self, var: &Var, val: DynValue<'py>) {
        self.env.insert(var.count, val);
    }

    /// Write multiple values into the interpreter environment, giving up ownership. The values
    /// are allowed to be fallible so that lazy iterators of read results can be passed in
    /// directly, and the first error encountered is returned.
    fn write(
        &mut self,
        vars: &[Var],
        vals: impl Iterator<Item = Result<DynValue<'py>, PyErr>>,
    ) -> Result<(), PyErr> {
        for (var, val) in zip(vars, vals) {
            self.write_one(var, val?);
        }
        Ok(())
    }

    /// Write multiple values into the interpreter environment like `write`, but also check that
    /// the dtype of each value matches the dtype expected by the corresponding variable. This is
    /// used for values entering a Jaxpr from outside, which are not produced by our own
    /// primitives and therefore cannot be trusted to match the type annotations of the Jaxpr.
    fn write_checked(
        &mut self,
        vars: &[Var],
        vals: impl Iterator<Item = Result<DynValue<'py>, PyErr>>,
        value_description: &str,
    ) -> Result<(), PyErr> {
        for (index, (var, val)) in zip(vars, vals).enumerate() {
            let val = val?;
            if val.dtype() != var.aval.dtype() {
                return Err(PyTypeError::new_err(format!(
                    "{} {} has dtype `{}`, but the Jaxpr expects dtype `{}`",
                    value_description,
                    index,
                    val.dtype().name(),
                    var.aval.dtype().name()
                )));
            }
            self.write_one(var, val);
        }
        Ok(())
    }

    /// Evaluate a Jaxpr using a new interpreter, and return the output values. This creates its
    /// own fresh interpreter and does not touch `self`, so the input lifetime `'input` is
    /// independent of any outer interpreter. The outputs own their data, so their lifetime `'out`
    /// is independent of the inputs as well.
    pub fn eval_jaxpr<'input, 'out>(
        jaxpr: &'input Jaxpr<'input>,
        consts: impl Iterator<Item = Result<DynValue<'input>, PyErr>>,
        args: impl Iterator<Item = Result<DynValue<'input>, PyErr>>,
    ) -> Result<Box<[DynValue<'out>]>, PyErr> {
        let mut interpreter: Interpreter<'input> = Interpreter::new();

        // Write args and consts into the env, checking that their dtypes match the type
        // annotations of the Jaxpr.
        interpreter.write_checked(&jaxpr.constvars, consts, "Constant")?;
        interpreter.write_checked(&jaxpr.invars, args, "Argument")?;

        // Loop over equations, executing each one.
        for eqn in jaxpr.eqns.iter() {
            eqn.eval_eqn(&mut interpreter)?;
        }

        // Take out the outputs (with ownership).
        interpreter.take_or_resolve(&jaxpr.outvars)
    }
}

impl<'py> EvalJaxprEqn<'py> for UnknownEqn<'py> {
    fn eval_eqn(&'py self, interpreter: &mut Interpreter<'py>) -> Result<(), PyErr> {
        let _ = interpreter;
        todo!("Primitive {} not yet implemented.", self.primitive.name)
    }
}

pub mod binary;
pub mod control_flow;
pub mod higher_order;
pub mod select_n;
pub mod unary;
