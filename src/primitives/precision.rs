//! The `reduce_precision` primitive, which rounds floating point values to fewer exponent and
//! mantissa bits and keeps the dtype.

use pyo3::{PyResult, prelude::*, types::PyDict};

use super::create_invalid_parameter_error;
use crate::dtype::{DynValue, dispatch_elementwise_unary};
use crate::parse::parse_parameter;

/// The `reduce_precision` primitive.
///
/// The result has the dtype of the operand. The mantissa rounds to nearest with ties to even. A
/// value with a magnitude above the largest value of the reduced format becomes an infinity. The
/// reduced format has no subnormal values. A value with a magnitude below its smallest normal value
/// becomes a zero with the same sign. A NaN is returned unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReducePrecision {
    /// The number of exponent bits in the reduced format, which is at least 1.
    pub exponent_bits: u32,
    /// The number of mantissa bits in the reduced format.
    pub mantissa_bits: u32,
}

impl ReducePrecision {
    /// Read the `exponent_bits` and `mantissa_bits` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let exponent_bits: u32 = parse_parameter(parameters, "exponent_bits")?;
        if exponent_bits == 0 {
            return Err(create_invalid_parameter_error(
                "reduce_precision",
                "The number of exponent bits must be at least 1.".to_string(),
            ));
        }
        Ok(ReducePrecision {
            exponent_bits,
            mantissa_bits: parse_parameter(parameters, "mantissa_bits")?,
        })
    }

    /// Round each element of `value` to the reduced format.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let (exponent_bits, mantissa_bits) = (self.exponent_bits, self.mantissa_bits);
        dispatch_elementwise_unary!("reduce_precision", value, {
            [F32] => |element| reduce_precision_f32(element, exponent_bits, mantissa_bits),
            [F64] => |element| reduce_precision_f64(element, exponent_bits, mantissa_bits),
        })
    }
}

/// Define a function that rounds a floating point type to a format with fewer bits. The function
/// operates on the bit pattern of the value, with the same steps as XLA.
macro_rules! define_reduce_precision {
    ($name:ident, $float:ty, $bits:ty, $exponent_total:expr, $mantissa_total:expr) => {
        /// Round a value to a format with the given numbers of exponent and mantissa bits.
        fn $name(value: $float, exponent_bits: u32, mantissa_bits: u32) -> $float {
            if value.is_nan() {
                return value;
            }
            let mut bits = value.to_bits();
            if mantissa_bits < $mantissa_total {
                let shift = $mantissa_total - mantissa_bits;
                let last_bit_mask: $bits = 1 << shift;
                // The bias rounds to nearest. It is one below half of the last kept bit. The last
                // kept bit is added, so that a tie rounds to an even mantissa.
                let base_bias = (last_bit_mask >> 1) - 1;
                let last_bit = (bits & last_bit_mask) >> shift;
                bits = bits.wrapping_add(last_bit + base_bias) & !(last_bit_mask - 1);
            }
            if exponent_bits < $exponent_total {
                let sign_mask: $bits = 1 << ($exponent_total + $mantissa_total);
                let exponent_mask: $bits = ((1 << $exponent_total) - 1) << $mantissa_total;
                let bias: $bits = (1 << ($exponent_total - 1)) - 1;
                let reduced_bias: $bits = (1 << (exponent_bits - 1)) - 1;
                let exponent = bits & exponent_mask;
                let signed_zero = bits & sign_mask;
                if exponent > ((bias + reduced_bias) << $mantissa_total) {
                    bits = signed_zero | exponent_mask;
                } else if exponent <= ((bias - reduced_bias) << $mantissa_total) {
                    bits = signed_zero;
                }
            }
            <$float>::from_bits(bits)
        }
    };
}

define_reduce_precision!(reduce_precision_f32, f32, u32, 8, 23);
define_reduce_precision!(reduce_precision_f64, f64, u64, 11, 52);

#[cfg(test)]
mod tests {
    //! Tests for the `reduce_precision` primitive.

    use super::{DynValue, PyDict, PyDictMethods, Python, ReducePrecision};
    use ndarray::array;

    /// The `parse` method reads the bit counts and rejects zero exponent bits.
    #[test]
    fn parse_reads_bit_counts() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("exponent_bits", 5u32).unwrap();
            parameters.set_item("mantissa_bits", 10u32).unwrap();
            assert_eq!(
                ReducePrecision::parse(&parameters).unwrap(),
                ReducePrecision {
                    exponent_bits: 5,
                    mantissa_bits: 10
                }
            );
            parameters.set_item("exponent_bits", 0u32).unwrap();
            let error = ReducePrecision::parse(&parameters).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    /// The `evaluate` method rounds a `float32` to half precision, overflows to infinity and
    /// flushes a subnormal value of the reduced format to zero.
    #[test]
    fn evaluate_rounds_to_half_precision() {
        let reduction = ReducePrecision {
            exponent_bits: 5,
            mantissa_bits: 10,
        };
        let value = DynValue::F32(
            array![1.0f32 + 2.0f32.powi(-11), 70000.0, 1e-6, -0.0]
                .into_dyn()
                .into(),
        );
        let result = reduction.evaluate(&value).unwrap();
        assert!(matches!(
            &result,
            DynValue::F32(array) if array.iter().map(|x| x.to_bits()).eq([
                1.0f32.to_bits(),
                f32::INFINITY.to_bits(),
                0.0f32.to_bits(),
                (-0.0f32).to_bits()
            ])
        ));
    }

    /// The `evaluate` method keeps a `float64` NaN and raises a `TypeError` for an integer.
    #[test]
    fn evaluate_keeps_nan_and_rejects_integers() {
        Python::initialize();
        Python::attach(|py| {
            let reduction = ReducePrecision {
                exponent_bits: 5,
                mantissa_bits: 10,
            };
            let value = DynValue::F64(array![f64::NAN, 1.0].into_dyn().into());
            let result = reduction.evaluate(&value).unwrap();
            assert!(
                matches!(&result, DynValue::F64(array) if array[0].is_nan() && array[1] == 1.0)
            );
            let integers = DynValue::I32(array![1].into_dyn().into());
            let error = reduction.evaluate(&integers).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }
}
