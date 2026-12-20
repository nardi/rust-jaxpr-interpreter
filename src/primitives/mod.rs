//! The primitives that the interpreter supports, with one submodule for each family.
//!
//! Each submodule contains the parameter parsing and the evaluation for its primitives. This module
//! contains the `Primitive` enum over all families and `parse_primitive`, which maps a JAX
//! primitive name to a variant. If a primitive is not in this mapping, the parser traces its `impl`
//! rule to another Jaxpr, or compiles the primitive with XLA. If both fail, the parser raises
//! `NotImplementedError` before any evaluation.

mod arg_reduction;
mod arithmetic;
mod binary;
mod callback;
mod clamp;
mod complex;
mod construction;
mod control_flow;
mod conversion;
mod convolution;
mod cumulative;
mod custom_reduction;
mod dot_general;
mod ffi_call;
mod fft;
mod higher_order;
mod identity;
mod indexing;
mod lu;
mod matrix;
mod orthogonal;
mod precision;
mod random;
mod random_gamma;
mod reduction;
mod selection;
mod shape;
mod slicing;
mod sorting;
mod special;
mod spectral;
mod triangular;
mod tridiagonal_solve;
mod unary;
mod window;
mod xla_call;

use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::dtype::DynValue;

pub use arg_reduction::ArgReduction;
pub use binary::BinaryOperation;
pub use callback::Callback;
pub use clamp::Clamp;
pub use construction::{Concatenate, Iota, Pad, Stack};
pub use control_flow::{Cond, Scan, While};
pub use conversion::{BitcastConvertType, ConvertElementType};
pub use convolution::Convolution;
pub use cumulative::Cumulative;
pub use custom_reduction::{CustomReduction, CustomWindowReduction};
pub use dot_general::DotGeneral;
pub use ffi_call::FfiCall;
pub use fft::Fft;
pub use higher_order::{Call, CustomLinearSolve, PlatformIndex};
pub use identity::Identity;
pub use indexing::{Gather, Scatter};
pub use lu::{Lu, LuPivotsToPermutation};
pub use orthogonal::{HouseholderProduct, Qr};
pub use precision::ReducePrecision;
pub use random::{Iota2x32Shape, Threefry2x32};
pub use random_gamma::RandomGamma;
pub use reduction::Reduction;
pub use selection::SelectN;
pub use shape::{BroadcastInDim, Reshape, Reverse, Squeeze, Tile, Transpose};
pub use slicing::{DynamicSlice, DynamicUpdateSlice, Split, StaticSlice};
pub use sorting::{Sort, TopK};
pub use special::RegularizedIncompleteBeta;
pub use spectral::{Eigh, Svd};
pub use triangular::{Cholesky, TriangularSolve};
pub use tridiagonal_solve::TridiagonalSolve;
pub use unary::UnaryOperation;
pub use window::{ReduceWindow, SelectAndGatherAdd, SelectAndScatterAdd};
pub use xla_call::XlaCall;

/// A primitive with its parameters.
#[derive(Debug)]
pub enum Primitive {
    Unary(UnaryOperation),
    Binary(BinaryOperation),
    ConvertElementType(ConvertElementType),
    BitcastConvertType(BitcastConvertType),
    Reduction(Reduction),
    ArgReduction(ArgReduction),
    Cumulative(Cumulative),
    DotGeneral(DotGeneral),
    Convolution(Convolution),
    ReduceWindow(ReduceWindow),
    CustomReduction(CustomReduction),
    CustomWindowReduction(CustomWindowReduction),
    SelectAndScatterAdd(SelectAndScatterAdd),
    SelectAndGatherAdd(SelectAndGatherAdd),
    Fft(Fft),
    Cholesky(Cholesky),
    Lu(Lu),
    Qr(Qr),
    HouseholderProduct(HouseholderProduct),
    Eigh(Eigh),
    Svd(Svd),
    TridiagonalSolve(TridiagonalSolve),
    LuPivotsToPermutation(LuPivotsToPermutation),
    TriangularSolve(TriangularSolve),
    Gather(Gather),
    Scatter(Scatter),
    Sort(Sort),
    TopK(TopK),
    ReducePrecision(ReducePrecision),
    BroadcastInDim(BroadcastInDim),
    Reshape(Reshape),
    Squeeze(Squeeze),
    Transpose(Transpose),
    Reverse(Reverse),
    Tile(Tile),
    StaticSlice(StaticSlice),
    Split(Split),
    DynamicSlice(DynamicSlice),
    DynamicUpdateSlice(DynamicUpdateSlice),
    Concatenate(Concatenate),
    Stack(Stack),
    Pad(Pad),
    Iota(Iota),
    SelectN(SelectN),
    Clamp(Clamp),
    RegularizedIncompleteBeta(RegularizedIncompleteBeta),
    Identity(Identity),
    While(While),
    Cond(Cond),
    Scan(Scan),
    Callback(Callback),
    FfiCall(FfiCall),
    XlaCall(XlaCall),
    Call(Call),
    CustomLinearSolve(CustomLinearSolve),
    PlatformIndex(PlatformIndex),
    Threefry2x32(Threefry2x32),
    Iota2x32Shape(Iota2x32Shape),
    RandomGamma(RandomGamma),
}

/// Map a JAX primitive name and its parameters to a `Primitive`.
pub fn parse_primitive(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Primitive> {
    if let Some(operation) = UnaryOperation::parse(name, parameters)? {
        return Ok(Primitive::Unary(operation));
    }
    if let Some(operation) = BinaryOperation::parse(name) {
        return Ok(Primitive::Binary(operation));
    }
    if let Some(reduction) = Reduction::parse(name, parameters)? {
        return Ok(Primitive::Reduction(reduction));
    }
    if let Some(reduction) = ArgReduction::parse(name, parameters)? {
        return Ok(Primitive::ArgReduction(reduction));
    }
    if let Some(cumulative) = Cumulative::parse(name, parameters)? {
        return Ok(Primitive::Cumulative(cumulative));
    }
    if let Some(reduction) = ReduceWindow::parse(name, parameters)? {
        return Ok(Primitive::ReduceWindow(reduction));
    }
    if let Some(fft) = Fft::parse(name, parameters)? {
        return Ok(Primitive::Fft(fft));
    }
    if let Some(identity) = Identity::parse(name) {
        return Ok(Primitive::Identity(identity));
    }
    if let Some(scatter) = Scatter::parse(name, parameters)? {
        return Ok(Primitive::Scatter(scatter));
    }
    match name {
        "gather" => Gather::parse(parameters).map(Primitive::Gather),
        "convert_element_type" => Ok(Primitive::ConvertElementType(ConvertElementType::parse(
            parameters,
        )?)),
        "bitcast_convert_type" => Ok(Primitive::BitcastConvertType(BitcastConvertType::parse(
            parameters,
        )?)),
        "broadcast_in_dim" => Ok(Primitive::BroadcastInDim(BroadcastInDim::parse(
            parameters,
        )?)),
        "qr" => Qr::parse(parameters).map(Primitive::Qr),
        "householder_product" => Ok(Primitive::HouseholderProduct(HouseholderProduct)),
        "eigh" => Eigh::parse(parameters).map(Primitive::Eigh),
        "svd" => Svd::parse(parameters).map(Primitive::Svd),
        "tridiagonal_solve" => Ok(Primitive::TridiagonalSolve(TridiagonalSolve)),
        "lu" => Ok(Primitive::Lu(Lu)),
        "lu_pivots_to_permutation" => {
            LuPivotsToPermutation::parse(parameters).map(Primitive::LuPivotsToPermutation)
        }
        "cholesky" => Ok(Primitive::Cholesky(Cholesky)),
        "triangular_solve" => TriangularSolve::parse(parameters).map(Primitive::TriangularSolve),
        "dot_general" => DotGeneral::parse(parameters).map(Primitive::DotGeneral),
        "reduce" => CustomReduction::parse(parameters).map(Primitive::CustomReduction),
        "reduce_window" => {
            CustomWindowReduction::parse(parameters).map(Primitive::CustomWindowReduction)
        }
        "conv_general_dilated" => Convolution::parse(parameters).map(Primitive::Convolution),
        "select_and_scatter_add" => {
            SelectAndScatterAdd::parse(parameters).map(Primitive::SelectAndScatterAdd)
        }
        "select_and_gather_add" => {
            SelectAndGatherAdd::parse(parameters).map(Primitive::SelectAndGatherAdd)
        }
        "sort" => Ok(Primitive::Sort(Sort::parse(parameters)?)),
        "top_k" => Ok(Primitive::TopK(TopK::parse(parameters)?)),
        "reduce_precision" => ReducePrecision::parse(parameters).map(Primitive::ReducePrecision),
        "reshape" => Ok(Primitive::Reshape(Reshape::parse(parameters)?)),
        "squeeze" => Ok(Primitive::Squeeze(Squeeze::parse(parameters)?)),
        "transpose" => Ok(Primitive::Transpose(Transpose::parse(parameters)?)),
        "rev" => Ok(Primitive::Reverse(Reverse::parse(parameters)?)),
        "tile" => Ok(Primitive::Tile(Tile::parse(parameters)?)),
        "slice" => Ok(Primitive::StaticSlice(StaticSlice::parse(parameters)?)),
        "split" => Ok(Primitive::Split(Split::parse(parameters)?)),
        "dynamic_slice" => Ok(Primitive::DynamicSlice(DynamicSlice::parse(parameters)?)),
        "dynamic_update_slice" => Ok(Primitive::DynamicUpdateSlice(DynamicUpdateSlice)),
        "concatenate" => Ok(Primitive::Concatenate(Concatenate::parse(parameters)?)),
        "stack" => Ok(Primitive::Stack(Stack::parse(parameters)?)),
        "pad" => Ok(Primitive::Pad(Pad::parse(parameters)?)),
        "iota" => Ok(Primitive::Iota(Iota::parse(parameters)?)),
        "threefry2x32" => Ok(Primitive::Threefry2x32(Threefry2x32)),
        "iota_2x32_shape" => Ok(Primitive::Iota2x32Shape(Iota2x32Shape::parse(parameters)?)),
        "random_gamma" => Ok(Primitive::RandomGamma(RandomGamma::parse(parameters)?)),
        "select_n" => Ok(Primitive::SelectN(SelectN)),
        "clamp" => Ok(Primitive::Clamp(Clamp)),
        "regularized_incomplete_beta" => Ok(Primitive::RegularizedIncompleteBeta(
            RegularizedIncompleteBeta,
        )),
        // JAX emits `add_any` when it accumulates gradients. The interpreter evaluates it as
        // `add`, so the error messages for it name `add`.
        "add_any" => Ok(Primitive::Binary(BinaryOperation::Add)),
        "while" => Ok(Primitive::While(While::parse(parameters)?)),
        "cond" => Ok(Primitive::Cond(Cond::parse(parameters)?)),
        "scan" => Ok(Primitive::Scan(Scan::parse(parameters)?)),
        "custom_linear_solve" => {
            CustomLinearSolve::parse(parameters).map(Primitive::CustomLinearSolve)
        }
        "platform_index" => PlatformIndex::parse(parameters).map(Primitive::PlatformIndex),
        "jit" | "closed_call" | "remat2" | "custom_jvp_call" | "custom_vjp_call" | "composite" => {
            Ok(Primitive::Call(Call::parse(name, parameters)?))
        }
        _ => Err(PyNotImplementedError::new_err(format!(
            "The primitive `{name}` is not supported by oxijax."
        ))),
    }
}

impl Primitive {
    /// Return the number of outputs for an equation with `input_count` inputs.
    pub fn output_count(&self, input_count: usize) -> usize {
        match self {
            Primitive::Unary(_)
            | Primitive::Binary(_)
            | Primitive::ConvertElementType(_)
            | Primitive::BitcastConvertType(_)
            | Primitive::Reduction(_)
            | Primitive::ArgReduction(_)
            | Primitive::Cumulative(_)
            | Primitive::DotGeneral(_)
            | Primitive::Convolution(_)
            | Primitive::ReduceWindow(_)
            | Primitive::SelectAndScatterAdd(_)
            | Primitive::SelectAndGatherAdd(_)
            | Primitive::Fft(_)
            | Primitive::Cholesky(_)
            | Primitive::TridiagonalSolve(_)
            | Primitive::HouseholderProduct(_)
            | Primitive::LuPivotsToPermutation(_)
            | Primitive::TriangularSolve(_)
            | Primitive::Gather(_)
            | Primitive::Scatter(_)
            | Primitive::ReducePrecision(_)
            | Primitive::BroadcastInDim(_)
            | Primitive::Reshape(_)
            | Primitive::Squeeze(_)
            | Primitive::Transpose(_)
            | Primitive::Reverse(_)
            | Primitive::Tile(_)
            | Primitive::StaticSlice(_)
            | Primitive::DynamicSlice(_)
            | Primitive::DynamicUpdateSlice(_)
            | Primitive::Concatenate(_)
            | Primitive::Stack(_)
            | Primitive::Pad(_)
            | Primitive::Iota(_)
            | Primitive::SelectN(_)
            | Primitive::Clamp(_)
            | Primitive::RegularizedIncompleteBeta(_) => 1,
            Primitive::Split(split) => split.output_count(),
            Primitive::Sort(_) => input_count,
            Primitive::CustomReduction(reduction) => reduction.output_count(),
            Primitive::CustomWindowReduction(reduction) => reduction.output_count(),
            Primitive::TopK(_) => 2,
            Primitive::Lu(_) => 3,
            Primitive::Qr(_) | Primitive::Eigh(_) => 2,
            Primitive::Svd(svd) => svd.output_count(),
            Primitive::Identity(_) => input_count,
            Primitive::While(while_loop) => while_loop.output_count(input_count),
            Primitive::Cond(cond) => cond.output_count(),
            Primitive::Scan(scan) => scan.output_count(),
            Primitive::Callback(callback) => callback.output_count(),
            Primitive::FfiCall(call) => call.output_count(),
            Primitive::XlaCall(call) => call.output_count(),
            Primitive::Call(call) => call.output_count(),
            Primitive::CustomLinearSolve(solve) => solve.output_count(),
            Primitive::PlatformIndex(_) => 1,
            Primitive::RandomGamma(_) => 1,
            Primitive::Threefry2x32(_) | Primitive::Iota2x32Shape(_) => 2,
        }
    }

    /// Evaluate the primitive on the input values and return the owned output values.
    ///
    /// The output lifetime is generic because the outputs own their data, and `DynValue` is
    /// invariant over its lifetime parameter.
    ///
    /// The primitives that compute with floating-point arithmetic (see
    /// `computes_half_in_single_precision`) evaluate half-precision operands in `float32`, and the
    /// outputs return to the half-precision dtype. XLA on CPU does the same. The other primitives
    /// move or compare elements, so they evaluate the half-precision values directly.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let half_dtype = inputs
            .iter()
            .map(DynValue::dtype)
            .find(|dtype| dtype.is_half());
        let Some(half_dtype) = half_dtype.filter(|_| self.computes_half_in_single_precision())
        else {
            return self.evaluate_directly(inputs);
        };
        let widened: Vec<DynValue> = inputs.iter().map(DynValue::widen_half).collect();
        let outputs = self.evaluate_directly(&widened)?;
        Ok(outputs
            .into_iter()
            .map(|output| output.narrow_to_half(half_dtype))
            .collect())
    }

    /// Return whether the primitive evaluates half-precision operands in `float32`.
    fn computes_half_in_single_precision(&self) -> bool {
        matches!(
            self,
            Primitive::Unary(_)
                | Primitive::Binary(_)
                | Primitive::Reduction(_)
                | Primitive::Cumulative(_)
                | Primitive::ReduceWindow(_)
                | Primitive::SelectAndScatterAdd(_)
                | Primitive::SelectAndGatherAdd(_)
                | Primitive::Clamp(_)
                | Primitive::RegularizedIncompleteBeta(_)
                | Primitive::ReducePrecision(_)
        )
    }

    /// Evaluate the primitive on values of the dtypes that its implementation supports.
    fn evaluate_directly<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        match self {
            Primitive::Unary(operation) => {
                Ok(vec![operation.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Binary(operation) => {
                let [left, right] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![operation.evaluate(left, right)?])
            }
            Primitive::ConvertElementType(conversion) => {
                Ok(vec![conversion.evaluate(read_single_input(inputs)?)])
            }
            Primitive::BitcastConvertType(bitcast) => {
                Ok(vec![bitcast.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Reduction(reduction) => {
                Ok(vec![reduction.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::ArgReduction(reduction) => {
                Ok(vec![reduction.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Cumulative(cumulative) => {
                Ok(vec![cumulative.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::DotGeneral(dot_general) => {
                let [left, right] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![dot_general.evaluate(left, right)?])
            }
            Primitive::Convolution(convolution) => {
                let [operand, kernel] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![convolution.evaluate(operand, kernel)?])
            }
            Primitive::ReduceWindow(reduction) => {
                Ok(vec![reduction.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::CustomReduction(reduction) => reduction.evaluate(inputs),
            Primitive::CustomWindowReduction(reduction) => reduction.evaluate(inputs),
            Primitive::SelectAndScatterAdd(scatter) => {
                let [source, operand] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![scatter.evaluate(source, operand)?])
            }
            Primitive::SelectAndGatherAdd(gather) => {
                let [tangents, operand] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![gather.evaluate(tangents, operand)?])
            }
            Primitive::Fft(fft) => Ok(vec![fft.evaluate(read_single_input(inputs)?)?]),
            Primitive::Qr(qr) => qr.evaluate(read_single_input(inputs)?),
            Primitive::Eigh(eigh) => eigh.evaluate(read_single_input(inputs)?),
            Primitive::Svd(svd) => svd.evaluate(read_single_input(inputs)?),
            Primitive::TridiagonalSolve(solve) => {
                let [lower, diagonal, upper, right_hand_side] = inputs else {
                    return Err(create_input_count_error(4, inputs.len()));
                };
                solve.evaluate(lower, diagonal, upper, right_hand_side)
            }
            Primitive::HouseholderProduct(product) => {
                let [reflections, factors] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![product.evaluate(reflections, factors)?])
            }
            Primitive::Lu(lu) => lu.evaluate(read_single_input(inputs)?),
            Primitive::LuPivotsToPermutation(conversion) => {
                Ok(vec![conversion.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Cholesky(cholesky) => {
                Ok(vec![cholesky.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::TriangularSolve(solve) => {
                let [matrix, right_hand_sides] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![solve.evaluate(matrix, right_hand_sides)?])
            }
            Primitive::Gather(gather) => {
                let [operand, indices] = inputs else {
                    return Err(create_input_count_error(2, inputs.len()));
                };
                Ok(vec![gather.evaluate(operand, indices)?])
            }
            Primitive::Scatter(scatter) => {
                let [operand, indices, updates] = inputs else {
                    return Err(create_input_count_error(3, inputs.len()));
                };
                Ok(vec![scatter.evaluate(operand, indices, updates)?])
            }
            Primitive::Sort(sort) => sort.evaluate(inputs),
            Primitive::TopK(top_k) => top_k.evaluate(read_single_input(inputs)?),
            Primitive::ReducePrecision(precision) => {
                Ok(vec![precision.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::BroadcastInDim(broadcast) => {
                Ok(vec![broadcast.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Reshape(reshape) => Ok(vec![reshape.evaluate(read_single_input(inputs)?)?]),
            Primitive::Squeeze(squeeze) => Ok(vec![squeeze.evaluate(read_single_input(inputs)?)?]),
            Primitive::Transpose(transpose) => {
                Ok(vec![transpose.evaluate(read_single_input(inputs)?)?])
            }
            Primitive::Reverse(reverse) => Ok(vec![reverse.evaluate(read_single_input(inputs)?)?]),
            Primitive::Tile(tile) => Ok(vec![tile.evaluate(read_single_input(inputs)?)?]),
            Primitive::StaticSlice(slice) => Ok(vec![slice.evaluate(read_single_input(inputs)?)?]),
            Primitive::Split(split) => split.evaluate(read_single_input(inputs)?),
            Primitive::DynamicSlice(slice) => Ok(vec![slice.evaluate(inputs)?]),
            Primitive::DynamicUpdateSlice(update) => Ok(vec![update.evaluate(inputs)?]),
            Primitive::Concatenate(concatenate) => Ok(vec![concatenate.evaluate(inputs)?]),
            Primitive::Stack(stack) => Ok(vec![stack.evaluate(inputs)?]),
            Primitive::Pad(pad) => Ok(vec![pad.evaluate(inputs)?]),
            Primitive::Iota(iota) => {
                if !inputs.is_empty() {
                    return Err(create_input_count_error(0, inputs.len()));
                }
                Ok(vec![iota.evaluate()?])
            }
            Primitive::SelectN(select) => Ok(vec![select.evaluate(inputs)?]),
            Primitive::Clamp(clamp) => {
                let [lower, value, upper] = inputs else {
                    return Err(create_input_count_error(3, inputs.len()));
                };
                Ok(vec![clamp.evaluate(lower, value, upper)?])
            }
            Primitive::RegularizedIncompleteBeta(beta) => {
                let [a, b, x] = inputs else {
                    return Err(create_input_count_error(3, inputs.len()));
                };
                Ok(vec![beta.evaluate(a, b, x)?])
            }
            Primitive::Identity(identity) => identity.evaluate(inputs),
            Primitive::While(while_loop) => while_loop.evaluate(inputs),
            Primitive::Cond(cond) => cond.evaluate(inputs),
            Primitive::Scan(scan) => scan.evaluate(inputs),
            Primitive::Callback(callback) => callback.evaluate(inputs),
            Primitive::FfiCall(call) => call.evaluate(inputs),
            Primitive::XlaCall(call) => call.evaluate(inputs),
            Primitive::Call(call) => call.evaluate(inputs),
            Primitive::CustomLinearSolve(solve) => solve.evaluate(inputs),
            Primitive::PlatformIndex(platform) => Ok(vec![platform.evaluate()]),
            Primitive::Threefry2x32(hash) => hash.evaluate(inputs),
            Primitive::Iota2x32Shape(counters) => counters.evaluate(inputs),
            Primitive::RandomGamma(gamma) => gamma.evaluate(inputs),
        }
    }
}

/// Copy a view into a new array with the standard (row-major) layout.
pub(super) fn copy_to_standard_layout<T>(view: ndarray::ArrayViewD<'_, T>) -> ndarray::ArrayD<T>
where
    T: Clone,
{
    // The conversion of an empty view with permuted or reversed axes fails an internal check in
    // debug builds of `ndarray`. An empty result is created directly.
    if view.is_empty() {
        return ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(view.shape()), Vec::new())
            .expect("An empty array has a valid layout.");
    }
    view.as_standard_layout().into_owned()
}

/// Create the `ValueError` for a parameter or an operand that is not valid for a primitive.
pub(super) fn create_invalid_parameter_error(primitive: &str, message: String) -> PyErr {
    PyValueError::new_err(format!(
        "The primitive `{primitive}` received invalid input. {message}"
    ))
}

/// Return the only input value of a primitive with one operand.
fn read_single_input<'v, 'a>(inputs: &'v [DynValue<'a>]) -> PyResult<&'v DynValue<'a>> {
    match inputs {
        [value] => Ok(value),
        _ => Err(create_input_count_error(1, inputs.len())),
    }
}

/// Create the error for an equation with the wrong number of inputs.
pub(super) fn create_input_count_error(expected_count: usize, actual_count: usize) -> PyErr {
    PyValueError::new_err(format!(
        "The primitive expects {expected_count} inputs, but the equation has {actual_count}."
    ))
}

#[cfg(test)]
mod tests {
    //! Tests for the parsing of primitives and the helpers that the primitives share.

    use super::{
        BinaryOperation, BitcastConvertType, Clamp, ConvertElementType, DotGeneral,
        HouseholderProduct, Iota, Primitive, Sort, Split, TopK, TriangularSolve, TridiagonalSolve,
        UnaryOperation, copy_to_standard_layout, create_input_count_error,
        create_invalid_parameter_error, parse_primitive,
    };
    use crate::dtype::DType;
    use crate::dtype::DynValue;
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::{PyDictMethods, Python};
    use pyo3::types::PyDict;

    /// A primitive with two operands raises a `ValueError` if the equation has another count.
    #[test]
    fn evaluate_checks_the_input_count_of_binary_linear_algebra() {
        let primitives = [
            Primitive::HouseholderProduct(HouseholderProduct),
            Primitive::TriangularSolve(TriangularSolve {
                left_side: true,
                lower: true,
                transpose_a: false,
                unit_diagonal: false,
            }),
            Primitive::DotGeneral(DotGeneral {
                left_contracting: Box::new([1]),
                right_contracting: Box::new([0]),
                left_batch: Box::new([]),
                right_batch: Box::new([]),
                preferred_element_type: None,
            }),
            Primitive::TridiagonalSolve(TridiagonalSolve),
        ];
        let value = DynValue::F64(array![[1.0f64]].into_dyn().into());
        for primitive in primitives {
            let error = primitive.evaluate(&[value.view()]).unwrap_err();
            Python::attach(|py| assert!(error.is_instance_of::<PyValueError>(py)));
        }
    }

    /// A convolution, a select-and-window primitive or `regularized_incomplete_beta` raises a
    /// `ValueError` if the equation has the wrong input count.
    #[test]
    fn evaluate_checks_the_input_count_of_convolution_and_selection() {
        Python::initialize();
        Python::attach(|py| {
            let value = DynValue::F32(array![[[1.0f32]]].into_dyn().into());
            let cases = [
                ("regularized_incomplete_beta", "{}"),
                (
                    "conv_general_dilated",
                    "{'dimension_numbers': ((0, 1, 2), (0, 1, 2), (0, 1, 2)),\
                     'window_strides': (1,), 'padding': ((0, 0),), 'lhs_dilation': (1,),\
                     'rhs_dilation': (1,), 'feature_group_count': 1, 'batch_group_count': 1,\
                     'preferred_element_type': None}",
                ),
                (
                    "select_and_scatter_add",
                    "{'select_prim': __import__('types').SimpleNamespace(name='ge'),\
                     'window_dimensions': (1, 1, 1), 'window_strides': (1, 1, 1),\
                     'padding': ((0, 0), (0, 0), (0, 0))}",
                ),
                (
                    "select_and_gather_add",
                    "{'select_prim': __import__('types').SimpleNamespace(name='ge'),\
                     'window_dimensions': (1, 1, 1), 'window_strides': (1, 1, 1),\
                     'padding': ((0, 0), (0, 0), (0, 0)), 'base_dilation': (1, 1, 1),\
                     'window_dilation': (1, 1, 1)}",
                ),
            ];
            for (name, source) in cases {
                let source = std::ffi::CString::new(source).unwrap();
                let parameters = py
                    .eval(source.as_c_str(), None, None)
                    .unwrap()
                    .cast_into::<PyDict>()
                    .unwrap();
                let primitive = parse_primitive(name, &parameters).unwrap();
                let error = primitive.evaluate(&[value.view()]).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
        });
    }

    /// The `parse_primitive` function reads the target dtype of `convert_element_type`.
    #[test]
    fn parse_primitive_reads_convert_element_type_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("new_dtype", "float32").unwrap();
            let primitive = parse_primitive("convert_element_type", &parameters).unwrap();
            assert!(matches!(
                primitive,
                Primitive::ConvertElementType(ConvertElementType {
                    new_dtype: DType::F32
                })
            ));
        });
    }

    /// The `parse_primitive` function reads the shape and broadcast dimensions of
    /// `broadcast_in_dim`.
    #[test]
    fn parse_primitive_reads_broadcast_in_dim_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("shape", vec![2usize, 3]).unwrap();
            parameters
                .set_item("broadcast_dimensions", vec![1usize])
                .unwrap();
            let primitive = parse_primitive("broadcast_in_dim", &parameters).unwrap();
            assert!(matches!(
                &primitive,
                Primitive::BroadcastInDim(broadcast)
                    if *broadcast.shape == [2usize, 3] && *broadcast.broadcast_dimensions == [1]
            ));
        });
    }

    /// The `parse_primitive` function raises a `KeyError` when `convert_element_type` lacks its
    /// dtype.
    #[test]
    fn parse_primitive_rejects_missing_convert_element_type_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let error = parse_primitive("convert_element_type", &parameters).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyKeyError>(py));
        });
    }

    /// The `parse_primitive` function raises a `KeyError` when `bitcast_convert_type` lacks its
    /// dtype.
    #[test]
    fn parse_primitive_rejects_missing_bitcast_convert_type_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let error = parse_primitive("bitcast_convert_type", &parameters).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyKeyError>(py));
        });
    }

    /// The `parse_primitive` function raises a `KeyError` when `broadcast_in_dim` lacks its shape.
    #[test]
    fn parse_primitive_rejects_missing_broadcast_in_dim_shape() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let error = parse_primitive("broadcast_in_dim", &parameters).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyKeyError>(py));
        });
    }

    /// The `evaluate` method of a unary primitive negates the elements of its operand.
    #[test]
    fn primitive_evaluate_negates_unary_operand() {
        let primitive = Primitive::Unary(UnaryOperation::Neg);
        let inputs = [DynValue::F32(array![1.0, -2.0].into_dyn().into())];
        let outputs = primitive.evaluate(&inputs).unwrap();
        assert_value_eq!(outputs[0], F32, array![-1.0f32, 2.0].into_dyn());
    }

    /// The `evaluate` method of a unary primitive raises a `ValueError` for two inputs.
    #[test]
    fn primitive_evaluate_rejects_unary_with_two_inputs() {
        Python::initialize();
        Python::attach(|py| {
            let primitive = Primitive::Unary(UnaryOperation::Neg);
            let inputs = [
                DynValue::F32(array![1.0].into_dyn().into()),
                DynValue::F32(array![2.0].into_dyn().into()),
            ];
            let error = primitive.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `evaluate` method of a binary primitive raises a `ValueError` for one input.
    #[test]
    fn primitive_evaluate_rejects_binary_with_one_input() {
        Python::initialize();
        Python::attach(|py| {
            let primitive = Primitive::Binary(BinaryOperation::Add);
            let inputs = [DynValue::F32(array![1.0].into_dyn().into())];
            let error = primitive.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `parse_primitive` function maps `add_any` to the `add` operation.
    #[test]
    fn parse_primitive_maps_add_any_to_add() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let primitive = parse_primitive("add_any", &parameters).unwrap();
            assert!(matches!(primitive, Primitive::Binary(BinaryOperation::Add)));
        });
    }

    /// The `parse_primitive` function maps `bitcast_convert_type` and reads its target dtype.
    #[test]
    fn parse_primitive_reads_bitcast_convert_type_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("new_dtype", "uint32").unwrap();
            let primitive = parse_primitive("bitcast_convert_type", &parameters).unwrap();
            assert!(matches!(
                primitive,
                Primitive::BitcastConvertType(BitcastConvertType {
                    new_dtype: DType::U32
                })
            ));
        });
    }

    /// The `parse_primitive` function maps each identity primitive to the `Identity` variant.
    #[test]
    fn parse_primitive_maps_identity_primitives() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            for name in [
                "stop_gradient",
                "optimization_barrier",
                "nonbatchable",
                "nondifferentiable_backward",
                "nontraceable",
            ] {
                let primitive = parse_primitive(name, &parameters).unwrap();
                assert!(matches!(primitive, Primitive::Identity(_)));
            }
        });
    }

    /// The `output_count` method of an identity primitive equals the number of inputs.
    #[test]
    fn output_count_of_identity_equals_input_count() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            let primitive = parse_primitive("optimization_barrier", &parameters).unwrap();
            assert_eq!(primitive.output_count(3), 3);
        });
    }

    /// The `evaluate` method of `clamp` raises `ValueError` for two inputs.
    #[test]
    fn primitive_evaluate_rejects_clamp_with_two_inputs() {
        Python::initialize();
        Python::attach(|py| {
            let primitive = Primitive::Clamp(Clamp);
            let inputs = [
                DynValue::F32(array![1.0].into_dyn().into()),
                DynValue::F32(array![2.0].into_dyn().into()),
            ];
            let error = primitive.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `evaluate` method of `iota` raises `ValueError` when the equation has an input.
    #[test]
    fn primitive_evaluate_rejects_iota_with_input() {
        Python::initialize();
        Python::attach(|py| {
            let primitive = Primitive::Iota(Iota {
                dtype: DType::I32,
                shape: Box::new([2]),
                dimension: 0,
            });
            let inputs = [DynValue::F32(array![1.0].into_dyn().into())];
            let error = primitive.evaluate(&inputs).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }

    /// The `output_count` method of `split` equals the number of parts.
    #[test]
    fn output_count_of_split_equals_part_count() {
        let primitive = Primitive::Split(Split {
            sizes: Box::new([1, 2, 3]),
            axis: 0,
        });
        assert_eq!(primitive.output_count(1), 3);
    }

    /// The `evaluate` method creates the outputs of `split` and `iota`.
    #[test]
    fn primitive_evaluate_dispatches_split_and_iota() {
        let split = Primitive::Split(Split {
            sizes: Box::new([1, 2]),
            axis: 0,
        });
        let input = DynValue::I32(array![1, 2, 3].into_dyn().into());
        let parts = split.evaluate(&[input]).unwrap();
        assert_value_eq!(parts[1], I32, array![2, 3].into_dyn());
        let iota = Primitive::Iota(Iota {
            dtype: DType::I32,
            shape: Box::new([3]),
            dimension: 0,
        });
        let values = iota.evaluate(&[]).unwrap();
        assert_value_eq!(values[0], I32, array![0, 1, 2].into_dyn());
    }

    /// The `sort` primitive has one output for each input and `top_k` has two outputs.
    #[test]
    fn output_count_of_sorting_primitives() {
        let sort = Primitive::Sort(Sort {
            dimension: 0,
            num_keys: 1,
        });
        let top_k = Primitive::TopK(TopK { k: 1, axis: 0 });
        assert_eq!((sort.output_count(3), top_k.output_count(1)), (3, 2));
    }

    /// The `evaluate` method dispatches `top_k` and rejects two inputs for it.
    #[test]
    fn primitive_evaluate_dispatches_top_k() {
        let primitive = Primitive::TopK(TopK { k: 1, axis: 0 });
        let input = DynValue::I32(array![1, 3, 2].into_dyn().into());
        let outputs = primitive.evaluate(std::slice::from_ref(&input)).unwrap();
        assert_value_eq!(outputs[0], I32, array![3].into_dyn());
        assert!(primitive.evaluate(&[input.view(), input.view()]).is_err());
    }

    /// The `create_invalid_parameter_error` function creates a `ValueError` that names the
    /// primitive.
    #[test]
    fn invalid_parameter_names_the_primitive() {
        Python::initialize();
        Python::attach(|py| {
            let error =
                create_invalid_parameter_error("slice", "The bounds do not fit.".to_string());
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(
                error.to_string(),
                "ValueError: The primitive `slice` received invalid input. The bounds do not fit."
            );
        });
    }

    /// The `create_input_count_error` function creates a `ValueError` that contains both counts.
    #[test]
    fn input_count_error_contains_both_counts() {
        Python::initialize();
        Python::attach(|py| {
            let error = create_input_count_error(2, 3);
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("expects 2 inputs"));
            assert!(error.to_string().contains("equation has 3"));
        });
    }

    /// The `copy_to_standard_layout` function copies a transposed view to the row-major layout.
    #[test]
    fn copy_to_standard_layout_copies_a_transposed_view() {
        let array = array![[1, 2, 3], [4, 5, 6]].into_dyn();
        let copy = copy_to_standard_layout(array.t());
        assert!(copy.is_standard_layout());
        assert_eq!(copy.iter().copied().collect::<Vec<_>>(), [1, 4, 2, 5, 3, 6]);
    }

    /// The `copy_to_standard_layout` function copies a reversed view of an empty array.
    #[test]
    fn copy_to_standard_layout_copies_an_empty_view() {
        let array = ndarray::ArrayD::<f32>::zeros(ndarray::IxDyn(&[0, 3]));
        let copy = copy_to_standard_layout(array.t());
        assert_eq!(copy.shape(), [3, 0]);
    }
}
