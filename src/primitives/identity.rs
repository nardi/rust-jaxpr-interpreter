//! The primitives that return their operands unchanged.
//!
//! This module contains `stop_gradient`, `optimization_barrier` and the Equinox primitives
//! `nonbatchable`, `nondifferentiable_backward` and `nontraceable`. It also contains the key
//! primitives `random_wrap`, `random_unwrap` and `random_clone`. The interpreter does not
//! differentiate, batch or trace equations, so these primitives only copy their operands. A random
//! key is an array of `uint32` words, so the key primitives copy these words. The parameters of the
//! Equinox primitives, such as their error messages, have no effect and are ignored.

use pyo3::{PyResult, exceptions::PyValueError};

use crate::dtype::DynValue;

/// The JAX names of the identity primitives.
const IDENTITY_NAMES: [&str; 8] = [
    "stop_gradient",
    "optimization_barrier",
    "nonbatchable",
    "nondifferentiable_backward",
    "nontraceable",
    "random_wrap",
    "random_unwrap",
    "random_clone",
];

/// An identity primitive, which copies each input to an output of the same value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    /// The JAX name of the primitive, which is used in error messages.
    name: &'static str,
}

impl Identity {
    /// Map a primitive name to an identity primitive, or return `None` for a name of another kind.
    pub fn parse(name: &str) -> Option<Self> {
        IDENTITY_NAMES
            .iter()
            .find(|candidate| **candidate == name)
            .map(|&name| Identity { name })
    }

    /// Copy each input into an owned output, so that the number of outputs equals the number of
    /// inputs.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        match self.required_input_count() {
            Some(required_count) if required_count != inputs.len() => {
                Err(PyValueError::new_err(format!(
                    "The primitive `{}` expects {required_count} input, but the equation has {}.",
                    self.name,
                    inputs.len()
                )))
            }
            _ => Ok(inputs
                .iter()
                .map(|value| value.view().into_owned())
                .collect()),
        }
    }

    /// Return the number of inputs that the primitive requires, or `None` when any number is valid.
    fn required_input_count(self) -> Option<usize> {
        match self.name {
            "stop_gradient" => Some(1),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the primitives that return their operands unchanged.

    use super::Identity;
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::Python;
    use pyo3::exceptions::PyValueError;

    /// The `parse` function returns `None` for a name that is not an identity primitive.
    #[test]
    fn parse_returns_none_for_other_names() {
        assert!(Identity::parse("add").is_none());
    }

    /// The `evaluate` method copies each input and keeps the input count as the output count.
    #[test]
    fn evaluate_copies_each_input() {
        let identity = Identity::parse("optimization_barrier").unwrap();
        let inputs = [
            DynValue::F32(array![1.0f32, 2.0].into_dyn().into()),
            DynValue::Bool(array![true].into_dyn().into()),
        ];
        let outputs = identity.evaluate(&inputs).unwrap();
        assert_eq!(outputs.len(), 2);
        assert_value_eq!(outputs[0], F32, array![1.0f32, 2.0].into_dyn());
        assert_value_eq!(outputs[1], Bool, array![true].into_dyn());
    }

    /// The `evaluate` method raises `ValueError` when `stop_gradient` has two inputs.
    #[test]
    fn evaluate_rejects_stop_gradient_with_two_inputs() {
        Python::initialize();
        Python::attach(|py| {
            let identity = Identity::parse("stop_gradient").unwrap();
            let inputs = [
                DynValue::F32(array![1.0f32].into_dyn().into()),
                DynValue::F32(array![2.0f32].into_dyn().into()),
            ];
            let error = identity.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
