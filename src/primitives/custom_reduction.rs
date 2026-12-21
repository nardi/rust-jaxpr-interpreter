//! The `reduce` and `reduce_window` primitives, which combine elements with a nested Jaxpr.
//!
//! JAX emits these primitives for a reduction over several operands at once, and for a reduction
//! without a primitive of its own. The nested Jaxpr takes the accumulators of all operands,
//! followed by one element of each operand, and returns the new accumulators. The interpreter
//! evaluates the Jaxpr once for each element, so these primitives are slower than the specialized
//! reductions. Their results depend on the order of the combination only if the Jaxpr is not
//! associative, and XLA does not define this order.

use pyo3::{PyResult, prelude::*, types::PyDict};

use super::shape::Transpose;
use super::window::{WindowGeometry, WindowPlan};
use super::{create_input_count_error, create_invalid_parameter_error};
use crate::dtype::DynValue;
use crate::interpreter::evaluate_jaxpr;
use crate::jaxpr::ClosedJaxpr;
use crate::parse::{parse_closed_jaxpr, parse_constants, parse_jaxpr, parse_parameter};

/// Read the nested Jaxpr that combines the elements.
///
/// The Jaxpr of `reduce` is closed, and the Jaxpr of `reduce_window` is open with its constants
/// in a separate parameter.
fn parse_operation(parameters: &Bound<'_, PyDict>) -> PyResult<ClosedJaxpr> {
    let operation = parameters.as_any().get_item("jaxpr")?;
    if operation.hasattr("consts")? {
        return parse_closed_jaxpr(&operation);
    }
    let constants = parameters.as_any().get_item("consts")?;
    Ok(ClosedJaxpr {
        jaxpr: parse_jaxpr(&operation)?,
        constants: parse_constants(&constants)?,
    })
}

/// Evaluate the nested Jaxpr on accumulators and elements, and return the new accumulators.
fn combine(
    operation: &ClosedJaxpr,
    accumulators: &[DynValue<'static>],
    elements: &[DynValue<'static>],
) -> PyResult<Vec<DynValue<'static>>> {
    evaluate_jaxpr(
        operation,
        accumulators
            .iter()
            .chain(elements)
            .map(|value| Ok(value.view())),
    )
}

/// Split the inputs of an equation into the operands and the initial accumulators.
///
/// The initial accumulators must have no axes. The operands must have the same shape.
fn split_inputs<'v, 'a>(
    primitive: &str,
    inputs: &'v [DynValue<'a>],
) -> PyResult<(&'v [DynValue<'a>], &'v [DynValue<'a>])> {
    if inputs.is_empty() || !inputs.len().is_multiple_of(2) {
        return Err(create_input_count_error(inputs.len() + 1, inputs.len()));
    }
    let (operands, initial_values) = inputs.split_at(inputs.len() / 2);
    if initial_values.iter().any(|value| !value.shape().is_empty()) {
        return Err(create_invalid_parameter_error(
            primitive,
            "The initial values must have no axes.".to_string(),
        ));
    }
    if operands
        .iter()
        .any(|value| value.shape() != operands[0].shape())
    {
        return Err(create_invalid_parameter_error(
            primitive,
            "The operands must have the same shape.".to_string(),
        ));
    }
    Ok((operands, initial_values))
}

/// The `reduce` primitive with a nested Jaxpr.
#[derive(Debug)]
pub struct CustomReduction {
    /// The axes to reduce, which are removed from the results.
    pub dimensions: Box<[usize]>,
    /// The Jaxpr that combines the accumulators with one element of each operand.
    pub operation: ClosedJaxpr,
}

impl CustomReduction {
    /// Read the `dimensions` parameter and the nested Jaxpr.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let dimensions: Vec<usize> = parse_parameter(parameters, "dimensions")?;
        Ok(CustomReduction {
            dimensions: dimensions.into(),
            operation: parse_operation(parameters)?,
        })
    }

    /// Return the number of operands, which is the number of outputs.
    pub fn output_count(&self) -> usize {
        self.operation.jaxpr.outputs.len()
    }

    /// Reduce the operands over the axes and return the owned results.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let name = "reduce";
        let (operands, initial_values) = split_inputs(name, inputs)?;
        let shape = operands[0].shape();
        let rank = shape.len();
        let mut is_reduced = vec![false; rank];
        for &axis in &self.dimensions {
            if axis >= rank || is_reduced[axis] {
                return Err(create_invalid_parameter_error(
                    name,
                    format!(
                        "The axes {:?} are not unique axes of an operand with {rank} axes.",
                        self.dimensions
                    ),
                ));
            }
            is_reduced[axis] = true;
        }
        // XLA does not apply the nested Jaxpr when there is no axis to reduce.
        if self.dimensions.is_empty() {
            return Ok(operands
                .iter()
                .map(|operand| operand.view().into_owned())
                .collect());
        }
        // The kept axes come first, so that each lane of reduced elements is contiguous.
        let kept: Vec<usize> = (0..rank).filter(|&axis| !is_reduced[axis]).collect();
        let reduced: Vec<usize> = (0..rank).filter(|&axis| is_reduced[axis]).collect();
        let output_shape: Vec<usize> = kept.iter().map(|&axis| shape[axis]).collect();
        let lane_length: usize = reduced.iter().map(|&axis| shape[axis]).product();
        let permutation = Transpose {
            permutation: kept.iter().chain(&reduced).copied().collect(),
        };
        let elements = operands
            .iter()
            .map(|operand| Ok(permutation.evaluate(operand)?.split_into_scalars()))
            .collect::<PyResult<Vec<_>>>()?;
        let output_count: usize = output_shape.iter().product();
        let mut results: Vec<Vec<DynValue<'static>>> =
            (0..operands.len()).map(|_| Vec::new()).collect();
        for lane in 0..output_count {
            let mut accumulators = initial_values
                .iter()
                .map(|value| value.view().into_owned())
                .collect::<Vec<_>>();
            for position in lane * lane_length..(lane + 1) * lane_length {
                let next: Vec<_> = elements
                    .iter()
                    .map(|scalars| scalars[position].view().into_owned())
                    .collect();
                accumulators = combine(&self.operation, &accumulators, &next)?;
            }
            for (result, accumulator) in results.iter_mut().zip(accumulators) {
                result.push(accumulator);
            }
        }
        assemble_results(&output_shape, initial_values, results)
    }
}

/// Create the output values from the combined elements of each output.
fn assemble_results<'r>(
    shape: &[usize],
    initial_values: &[DynValue],
    results: Vec<Vec<DynValue<'static>>>,
) -> PyResult<Vec<DynValue<'r>>> {
    initial_values
        .iter()
        .zip(&results)
        .map(|(initial_value, scalars)| {
            DynValue::from_scalars(initial_value.dtype(), shape, scalars)
        })
        .collect()
}

/// The `reduce_window` primitive with a nested Jaxpr.
#[derive(Debug)]
pub struct CustomWindowReduction {
    /// The geometry of the window.
    pub geometry: WindowGeometry,
    /// The Jaxpr that combines the accumulators with one element of each operand.
    pub operation: ClosedJaxpr,
}

impl CustomWindowReduction {
    /// Read the window parameters and the nested Jaxpr.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(CustomWindowReduction {
            geometry: WindowGeometry::parse("reduce_window", parameters)?,
            operation: parse_operation(parameters)?,
        })
    }

    /// Return the number of operands, which is the number of outputs.
    pub fn output_count(&self) -> usize {
        self.operation.jaxpr.outputs.len()
    }

    /// Combine the elements in each window of the operands and return the owned results.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let name = "reduce_window";
        let (operands, initial_values) = split_inputs(name, inputs)?;
        let plan = WindowPlan::new(name, &self.geometry, operands[0].shape())?;
        let elements: Vec<Vec<DynValue<'static>>> =
            operands.iter().map(DynValue::split_into_scalars).collect();
        let mut results: Vec<Vec<DynValue<'static>>> =
            (0..operands.len()).map(|_| Vec::new()).collect();
        let mut failure: PyResult<()> = Ok(());
        plan.for_each_window(|_, offsets| {
            if failure.is_err() {
                return;
            }
            let outcome = offsets.iter().try_fold(
                initial_values
                    .iter()
                    .map(|value| value.view().into_owned())
                    .collect::<Vec<_>>(),
                |accumulators, &offset| {
                    let next: Vec<_> = elements
                        .iter()
                        .map(|scalars| scalars[offset].view().into_owned())
                        .collect();
                    combine(&self.operation, &accumulators, &next)
                },
            );
            match outcome {
                Ok(accumulators) => {
                    for (result, accumulator) in results.iter_mut().zip(accumulators) {
                        result.push(accumulator);
                    }
                }
                Err(error) => failure = Err(error),
            }
        });
        failure?;
        assemble_results(&plan.output_shape, initial_values, results)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `reduce` and `reduce_window` primitives.

    use super::{CustomReduction, CustomWindowReduction};
    use crate::dtype::DType;
    use crate::dtype::DynValue;
    use crate::jaxpr::ClosedJaxpr;
    use crate::jaxpr::{AbstractValue, InputVariable, Jaxpr};
    use crate::primitives::window::WindowGeometry;
    use crate::test_support::create_empty_open_jaxpr;
    use ndarray::{ArrayD, IxDyn};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::Python;
    use pyo3::types::{PyDict, PyDictMethods, PyTuple};

    /// Create a closed Jaxpr that expects one `float32` argument and returns nothing, so that it
    /// fails when it receives the two arguments of a combination.
    fn failing_operation() -> ClosedJaxpr {
        ClosedJaxpr {
            jaxpr: Jaxpr {
                constant_variables: Box::new([]),
                argument_variables: Box::new([InputVariable {
                    index: 0,
                    abstract_value: AbstractValue {
                        shape: Box::new([]),
                        dtype: DType::F32,
                    },
                }]),
                outputs: Box::new([]),
                equations: Box::new([]),
                variable_count: 1,
            },
            constants: Box::new([]),
        }
    }

    /// Create a `float32` value from its elements.
    fn float_value(shape: &[usize], elements: &[f32]) -> DynValue<'static> {
        DynValue::F32(
            ArrayD::from_shape_vec(IxDyn(shape), elements.to_vec())
                .unwrap()
                .into(),
        )
    }

    /// An open Jaxpr, which `reduce_window` has in JAX 0.10 and JAX 0.11, is parsed with the
    /// constants from the parameter `consts`.
    #[test]
    fn parse_reads_the_constants_of_an_open_jaxpr() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let jaxpr = create_empty_open_jaxpr(py);
            parameters.set_item("jaxpr", jaxpr).unwrap();
            parameters.set_item("dimensions", (0,)).unwrap();
            parameters.set_item("consts", PyTuple::empty(py)).unwrap();
            let reduction = CustomReduction::parse(&parameters).unwrap();
            assert!(reduction.operation.constants.is_empty());
            parameters.del_item("consts").unwrap();
            assert!(CustomReduction::parse(&parameters).is_err());
        });
    }

    /// The reductions raise a `ValueError` for inputs that do not fit.
    #[test]
    fn evaluate_rejects_invalid_inputs() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = CustomReduction {
                dimensions: Box::new([0]),
                operation: failing_operation(),
            };
            let operand = float_value(&[2], &[1.0, 2.0]);
            let initial_value = float_value(&[], &[0.0]);
            let other_operand = float_value(&[3], &[1.0, 2.0, 3.0]);
            let invalid_inputs: Vec<Vec<DynValue>> = vec![
                vec![],
                vec![operand.view(), initial_value.view(), initial_value.view()],
                vec![operand.view(), operand.view()],
                vec![
                    operand.view(),
                    other_operand.view(),
                    initial_value.view(),
                    initial_value.view(),
                ],
            ];
            for inputs in invalid_inputs {
                let error = reduction.evaluate(&inputs).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
            for dimensions in [vec![1], vec![0, 0]] {
                let reduction = CustomReduction {
                    dimensions: dimensions.into(),
                    operation: failing_operation(),
                };
                let inputs = [operand.view(), initial_value.view()];
                let error = reduction.evaluate(&inputs).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
        });
    }

    /// A nested Jaxpr that fails raises its error from the reductions.
    ///
    /// The window reduction has two windows, so that it skips the second window after the first
    /// one failed.
    #[test]
    fn evaluate_returns_error_of_nested_jaxpr() {
        let operand = float_value(&[2], &[1.0, 2.0]);
        let initial_value = float_value(&[], &[0.0]);
        let inputs = [operand.view(), initial_value.view()];
        let reduction = CustomReduction {
            dimensions: Box::new([0]),
            operation: failing_operation(),
        };
        assert!(reduction.evaluate(&inputs).is_err());
        let window_reduction = CustomWindowReduction {
            geometry: WindowGeometry::new("test", vec![1], vec![1], vec![(0, 0)], vec![1], vec![1])
                .unwrap(),
            operation: failing_operation(),
        };
        assert!(window_reduction.evaluate(&inputs).is_err());
    }

    /// The number of outputs of a reduction is the number of outputs of its nested Jaxpr.
    #[test]
    fn output_count_is_number_of_outputs_of_nested_jaxpr() {
        let reduction = CustomReduction {
            dimensions: Box::new([0]),
            operation: failing_operation(),
        };
        assert_eq!(reduction.output_count(), 0);
    }
}
