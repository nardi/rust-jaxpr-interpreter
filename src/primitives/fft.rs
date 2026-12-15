//! The `fft` primitive, which computes the discrete Fourier transform over the trailing axes.
//!
//! The transform uses the `rustfft` crate. The `fft_lengths` parameter has one length for each
//! trailing axis that the transform covers. `FFT` and `IFFT` map a complex array to a complex array
//! of the same shape. `RFFT` maps a real array to the nonnegative frequencies, so its last axis has
//! `n / 2 + 1` elements. `IRFFT` is the inverse of `RFFT`, and its `fft_lengths` parameter contains
//! the length of the real result. The inverse transforms divide by the number of elements.

use ndarray::{ArrayD, Axis, CowArray, IxDyn};
use num_complex::Complex;
use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};
use rustfft::{FftNum, FftPlanner};

use super::invalid_parameter;
use crate::dtype::{DynValue, unsupported_dtype_error};
use crate::parse::parse_parameter;

/// The direction and the domain of a Fourier transform, as the JAX enum `FftType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FftKind {
    /// The transform of a complex array to a complex array.
    Forward,
    /// The inverse transform of a complex array to a complex array.
    Inverse,
    /// The transform of a real array to the nonnegative frequencies.
    RealForward,
    /// The inverse transform of the nonnegative frequencies to a real array.
    RealInverse,
}

/// The `fft` primitive with its parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fft {
    /// The kind of the transform.
    pub kind: FftKind,
    /// The lengths of the trailing axes that the transform covers.
    pub lengths: Box<[usize]>,
}

impl Fft {
    /// Read the `fft_type` and `fft_lengths` parameters, or return `None` when the name is not
    /// `fft`.
    pub fn parse(name: &str, parameters: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        if name != "fft" {
            return Ok(None);
        }
        let code: i64 = parse_parameter(parameters, "fft_type")?;
        let kind = parse_fft_kind(code)?;
        let lengths: Vec<usize> = parse_parameter(parameters, "fft_lengths")?;
        Ok(Some(Fft {
            kind,
            lengths: lengths.into_boxed_slice(),
        }))
    }

    /// Transform the value over the trailing axes.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<DynValue<'r>> {
        let rank = value.shape().len();
        if self.lengths.is_empty() || self.lengths.len() > rank {
            return Err(invalid_parameter(
                "fft",
                format!(
                    "The lengths {:?} do not fit the shape {:?}.",
                    self.lengths,
                    value.shape()
                ),
            ));
        }
        match (self.kind, value) {
            (FftKind::Forward | FftKind::Inverse, DynValue::C64(array)) => {
                Ok(DynValue::C64(self.transform_complex(array)?.into()))
            }
            (FftKind::Forward | FftKind::Inverse, DynValue::C128(array)) => {
                Ok(DynValue::C128(self.transform_complex(array)?.into()))
            }
            (FftKind::RealForward, DynValue::F32(array)) => {
                Ok(DynValue::C64(self.transform_real_forward(array)?.into()))
            }
            (FftKind::RealForward, DynValue::F64(array)) => {
                Ok(DynValue::C128(self.transform_real_forward(array)?.into()))
            }
            (FftKind::RealInverse, DynValue::C64(array)) => {
                Ok(DynValue::F32(self.transform_real_inverse(array)?.into()))
            }
            (FftKind::RealInverse, DynValue::C128(array)) => {
                Ok(DynValue::F64(self.transform_real_inverse(array)?.into()))
            }
            _ => Err(unsupported_dtype_error("fft", value)),
        }
    }

    /// Check that the trailing axes of the shape have the lengths of the parameter, and return
    /// the number of the first axis that the transform covers.
    fn first_axis(&self, shape: &[usize], expected_last: usize) -> PyResult<usize> {
        let first = shape.len() - self.lengths.len();
        let last = shape.len() - 1;
        for (offset, &length) in self.lengths.iter().enumerate() {
            let expected = if first + offset == last {
                expected_last
            } else {
                length
            };
            if shape[first + offset] != expected {
                return Err(invalid_parameter(
                    "fft",
                    format!(
                        "The lengths {:?} do not match the shape {shape:?}.",
                        self.lengths
                    ),
                ));
            }
        }
        Ok(first)
    }

    /// Compute the transform of a complex array of the same shape.
    fn transform_complex<T: FftNum>(
        &self,
        array: &CowArray<Complex<T>, IxDyn>,
    ) -> PyResult<ArrayD<Complex<T>>> {
        let first = self.first_axis(array.shape(), *self.lengths.last().expect("Not empty."))?;
        let mut result = array.to_owned();
        let inverse = self.kind == FftKind::Inverse;
        for axis in first..result.ndim() {
            transform_axis(&mut result, axis, inverse);
        }
        Ok(result)
    }

    /// Compute the nonnegative frequencies of a real array.
    fn transform_real_forward<T: FftNum>(
        &self,
        array: &CowArray<T, IxDyn>,
    ) -> PyResult<ArrayD<Complex<T>>> {
        let first = self.first_axis(array.shape(), *self.lengths.last().expect("Not empty."))?;
        let mut result = array.mapv(|element| Complex::new(element, T::zero()));
        for axis in (first..result.ndim()).rev() {
            transform_axis(&mut result, axis, false);
        }
        // The frequencies above the half of the last axis repeat the others as conjugates.
        let last = result.ndim() - 1;
        let kept = result.shape()[last] / 2 + 1;
        Ok(result
            .slice_axis(Axis(last), (0..kept).into())
            .to_owned()
            .into_dyn())
    }

    /// Compute the real array that has the given nonnegative frequencies.
    fn transform_real_inverse<T: FftNum>(
        &self,
        array: &CowArray<Complex<T>, IxDyn>,
    ) -> PyResult<ArrayD<T>> {
        let length = *self.lengths.last().expect("Not empty.");
        let first = self.first_axis(array.shape(), length / 2 + 1)?;
        let last = array.ndim() - 1;
        let mut half = array.to_owned();
        for axis in first..last {
            transform_axis(&mut half, axis, true);
        }
        // Rebuild the frequencies above the half of the last axis from the conjugates.
        let mut shape = half.shape().to_vec();
        shape[last] = length;
        let mut full = ArrayD::from_elem(IxDyn(&shape), Complex::new(T::zero(), T::zero()));
        for (mut target, source) in full
            .lanes_mut(Axis(last))
            .into_iter()
            .zip(half.lanes(Axis(last)))
        {
            for (index, element) in target.iter_mut().enumerate() {
                *element = if index <= length / 2 {
                    source[index]
                } else {
                    source[length - index].conj()
                };
            }
        }
        transform_axis(&mut full, last, true);
        Ok(full.mapv(|element| element.re))
    }
}

/// Transform each lane along an axis in place. An inverse transform divides by the lane length.
fn transform_axis<T: FftNum>(array: &mut ArrayD<Complex<T>>, axis: usize, inverse: bool) {
    let length = array.shape()[axis];
    if length == 0 {
        return;
    }
    let mut planner = FftPlanner::<T>::new();
    let plan = if inverse {
        planner.plan_fft_inverse(length)
    } else {
        planner.plan_fft_forward(length)
    };
    let mut buffer = vec![Complex::new(T::zero(), T::zero()); length];
    let mut scratch = vec![Complex::new(T::zero(), T::zero()); plan.get_inplace_scratch_len()];
    let scale = T::from_usize(length).expect("The length fits the float type.");
    for mut lane in array.lanes_mut(Axis(axis)) {
        for (target, source) in buffer.iter_mut().zip(lane.iter()) {
            *target = *source;
        }
        plan.process_with_scratch(&mut buffer, &mut scratch);
        for (target, source) in lane.iter_mut().zip(buffer.iter()) {
            *target = if inverse { source / scale } else { *source };
        }
    }
}

/// Map the integer value of the JAX enum `FftType` to a kind.
fn parse_fft_kind(code: i64) -> PyResult<FftKind> {
    match code {
        0 => Ok(FftKind::Forward),
        1 => Ok(FftKind::Inverse),
        2 => Ok(FftKind::RealForward),
        3 => Ok(FftKind::RealInverse),
        _ => Err(PyValueError::new_err(format!(
            "The Fourier transform type {code} is not supported."
        ))),
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `fft` primitive.

    use super::*;
    use pyo3::exceptions::PyTypeError;

    /// Builds a complex array whose elements are the integers from 1.
    fn counting_array(shape: &[usize]) -> DynValue<'static> {
        let count: usize = shape.iter().product();
        let elements: Vec<Complex<f32>> =
            (1..=count).map(|n| Complex::new(n as f32, 0.0)).collect();
        DynValue::C64(
            ArrayD::from_shape_vec(IxDyn(shape), elements)
                .unwrap()
                .into(),
        )
    }

    /// The `fft` primitive raises a `ValueError` when the lengths do not fit the operand.
    #[test]
    fn evaluate_rejects_lengths_that_do_not_fit() {
        Python::initialize();
        Python::attach(|py| {
            let value = counting_array(&[2, 3]);
            for lengths in [vec![], vec![2, 3, 4], vec![4]] {
                let fft = Fft {
                    kind: FftKind::Forward,
                    lengths: lengths.into_boxed_slice(),
                };
                let error = fft.evaluate(&value).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
            }
        });
    }

    /// The `fft` primitive raises a `TypeError` for a dtype that the kind does not accept.
    #[test]
    fn evaluate_rejects_wrong_dtype() {
        Python::initialize();
        Python::attach(|py| {
            let fft = Fft {
                kind: FftKind::RealForward,
                lengths: Box::new([3]),
            };
            let error = fft.evaluate(&counting_array(&[3])).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    /// A transform over an axis of length zero returns an empty array.
    #[test]
    fn transform_of_empty_axis_returns_empty_array() {
        let fft = Fft {
            kind: FftKind::Forward,
            lengths: Box::new([0]),
        };
        let result = fft.evaluate(&counting_array(&[2, 0])).unwrap();
        assert_eq!(result.shape(), &[2, 0]);
    }

    /// The type codes of `jax.lax.FftType` map to kinds, and an unknown code raises a `ValueError`.
    #[test]
    fn parse_fft_kind_maps_codes() {
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(parse_fft_kind(0).unwrap(), FftKind::Forward);
            assert_eq!(parse_fft_kind(1).unwrap(), FftKind::Inverse);
            assert_eq!(parse_fft_kind(2).unwrap(), FftKind::RealForward);
            assert_eq!(parse_fft_kind(3).unwrap(), FftKind::RealInverse);
            let error = parse_fft_kind(4).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        });
    }
}
