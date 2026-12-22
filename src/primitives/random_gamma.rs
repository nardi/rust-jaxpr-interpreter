//! The `random_gamma` primitive, which draws gamma distributed samples.
//!
//! JAX evaluates the primitive with the rejection sampler of Marsaglia and Tsang, which draws a
//! variable number of random values for each sample. A native loop for each sample is faster than
//! the equivalent `while` loops in a Jaxpr. The sampler uses the same Threefry-2x32 keys, key
//! splitting and conversion of random bits as JAX. The samples match the JAX samples up to the
//! rounding of the transcendental functions.

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::{AsPrimitive, Float};
use pyo3::{PyResult, exceptions::PyValueError, prelude::*, types::PyDict};

use super::create_input_count_error;
use super::unary::{evaluate_erf_inv, refine_erf_inv};
use crate::dtype::{DynValue, create_unsupported_dtype_error};
use crate::parse::parse_parameter;
use crate::simd::hash_pair;

/// The two words of a Threefry key.
type Key = [u32; 2];

/// The way in which a key is split and bits are drawn, which is the setting
/// `jax_threefry_partitionable` of JAX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyScheme {
    /// Each key or counter is hashed on its own, so the result does not depend on the count.
    Partitionable,
    /// The counters of all keys are hashed together, so the keys depend on the count.
    Sequential,
}

impl KeyScheme {
    /// Split a key into `count` keys.
    fn split(self, key: Key, count: usize) -> Vec<Key> {
        match self {
            KeyScheme::Partitionable => (0..count)
                .map(|index| {
                    let (first, second) = hash_pair(key[0], key[1], 0, index as u32);
                    [first, second]
                })
                .collect(),
            KeyScheme::Sequential => {
                // The counters `0..2 * count` are split into two halves, and the halves are hashed
                // as pairs. The two output halves are joined into one list of words.
                let hashes: Vec<(u32, u32)> = (0..count)
                    .map(|index| hash_pair(key[0], key[1], index as u32, (count + index) as u32))
                    .collect();
                let words: Vec<u32> = hashes
                    .iter()
                    .map(|hash| hash.0)
                    .chain(hashes.iter().map(|hash| hash.1))
                    .collect();
                words
                    .chunks_exact(2)
                    .map(|pair| [pair[0], pair[1]])
                    .collect()
            }
        }
    }

    /// Split a key into a fixed number of keys.
    fn split_array<const COUNT: usize>(self, key: Key) -> [Key; COUNT] {
        self.split(key, COUNT)
            .try_into()
            .expect("The split contains the requested number of keys.")
    }

    /// Draw 32 random bits from a key.
    fn draw_bits_32(self, key: Key) -> u32 {
        let (first, second) = hash_pair(key[0], key[1], 0, 0);
        match self {
            KeyScheme::Partitionable => first ^ second,
            KeyScheme::Sequential => first,
        }
    }

    /// Draw 64 random bits from a key.
    fn draw_bits_64(self, key: Key) -> u64 {
        let counter = match self {
            KeyScheme::Partitionable => 0,
            KeyScheme::Sequential => 1,
        };
        let (first, second) = hash_pair(key[0], key[1], 0, counter);
        (u64::from(first) << 32) | u64::from(second)
    }
}

/// A floating point type for which the sampler draws uniform and normal numbers.
trait SamplingFloat: Float + AsPrimitive<f64> + 'static {
    /// Convert a double precision constant.
    fn convert_constant(value: f64) -> Self;

    /// Draw a number from the half-open interval from 0 to 1 with the bits of a key.
    fn draw_unit_uniform(scheme: KeyScheme, key: Key) -> Self;

    /// Compute the inverse error function.
    fn evaluate_inverse_error_function(self) -> Self;

    /// Draw a number from the half-open interval from `minimum` to `maximum`.
    fn draw_uniform(scheme: KeyScheme, key: Key, minimum: Self, maximum: Self) -> Self {
        let scaled = Self::draw_unit_uniform(scheme, key) * (maximum - minimum) + minimum;
        // The rounding of the scaling can leave the interval, so the result is clamped.
        if minimum > scaled { minimum } else { scaled }
    }

    /// Draw a number from the standard normal distribution.
    fn draw_normal(scheme: KeyScheme, key: Key) -> Self {
        // The lower bound is the largest number that is smaller than -1 in magnitude, so the
        // inverse error function is finite.
        let lower = -(Self::one() - Self::epsilon() / Self::convert_constant(2.0));
        let uniform = Self::draw_uniform(scheme, key, lower, Self::one());
        Self::convert_constant(std::f64::consts::SQRT_2) * uniform.evaluate_inverse_error_function()
    }
}

impl SamplingFloat for f32 {
    fn convert_constant(value: f64) -> Self {
        value as f32
    }

    fn draw_unit_uniform(scheme: KeyScheme, key: Key) -> Self {
        // The 23 upper bits become the mantissa of a number in [1, 2).
        let mantissa = scheme.draw_bits_32(key) >> 9;
        f32::from_bits(mantissa | 1.0_f32.to_bits()) - 1.0
    }

    fn evaluate_inverse_error_function(self) -> Self {
        evaluate_erf_inv(self)
    }
}

impl SamplingFloat for f64 {
    fn convert_constant(value: f64) -> Self {
        value
    }

    fn draw_unit_uniform(scheme: KeyScheme, key: Key) -> Self {
        // The 52 upper bits become the mantissa of a number in [1, 2).
        let mantissa = scheme.draw_bits_64(key) >> 12;
        f64::from_bits(mantissa | 1.0_f64.to_bits()) - 1.0
    }

    fn evaluate_inverse_error_function(self) -> Self {
        refine_erf_inv(self, evaluate_erf_inv(self))
    }
}

/// Draw one sample of the gamma distribution with shape `alpha` from a key.
///
/// The sampler is the method of Marsaglia and Tsang. A shape below 1 is raised by 1, and the
/// sample is multiplied by `u^(1 / alpha)` for a uniform number `u`. If `log_space` is set, the
/// function returns the logarithm of the sample, which does not underflow for a small shape.
fn sample_gamma<T: SamplingFloat>(scheme: KeyScheme, key: Key, alpha: T, log_space: bool) -> T {
    let (zero, one) = (T::zero(), T::one());
    let third = T::convert_constant(1.0 / 3.0);
    let squeeze = T::convert_constant(0.0331);
    let boosted = alpha < one;
    let shape = if boosted { alpha + one } else { alpha };
    let offset = shape - third;
    let scale = third / offset.sqrt();

    // The loop state starts at values for which the acceptance test fails.
    let [mut loop_key, boost_key] = scheme.split_array(key);
    let (mut squared, mut cubed, mut uniform) = (zero, one, T::convert_constant(2.0));
    // A sample is rejected if both the squeeze test and the logarithmic test fail.
    while uniform >= one - squeeze * squared * squared
        && uniform.ln() >= squared / T::convert_constant(2.0) + offset * (one - cubed + cubed.ln())
    {
        let [next_key, normal_key, uniform_key] = scheme.split_array(loop_key);
        loop_key = next_key;
        // A normal number is drawn until the cube root of the sample is positive.
        let mut normal_loop_key = normal_key;
        let (mut normal, mut cube_root) = (zero, -one);
        while cube_root <= zero {
            let [next_normal_key, draw_key] = scheme.split_array(normal_loop_key);
            normal_loop_key = next_normal_key;
            normal = T::draw_normal(scheme, draw_key);
            cube_root = one + normal * scale;
        }
        squared = normal * normal;
        cubed = cube_root * cube_root * cube_root;
        uniform = T::draw_uniform(scheme, uniform_key, zero, one);
    }

    if log_space {
        // The logarithm of a uniform number is the negative of an exponential number.
        let log_sample = (-T::draw_uniform(scheme, boost_key, zero, one)).ln_1p();
        let log_boost = if !boosted || log_sample == zero {
            zero
        } else {
            log_sample * (one / alpha)
        };
        offset.ln() + cubed.ln() + log_boost
    } else {
        let sample = one - T::draw_uniform(scheme, boost_key, zero, one);
        let boost = if boosted {
            sample.powf(one / alpha)
        } else {
            one
        };
        offset * cubed * boost
    }
}

/// The `random_gamma` primitive.
///
/// The operands are an array of keys and an array of shapes. The shape array starts with the
/// shape of the key array. Each key draws the samples for the elements in the trailing axes of the
/// shapes. The primitive returns an array of samples with the shape of the shape array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RandomGamma {
    /// Whether the primitive returns the logarithm of the samples.
    log_space: bool,
    /// The scheme that splits keys and draws bits.
    scheme: KeyScheme,
}

impl RandomGamma {
    /// Read the `log_space` parameter and the setting `jax_threefry_partitionable` of JAX.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let log_space: bool = parse_parameter(parameters, "log_space")?;
        let partitionable: bool = parameters
            .py()
            .import("jax")?
            .getattr("config")?
            .getattr("jax_threefry_partitionable")?
            .extract()?;
        Ok(RandomGamma {
            log_space,
            scheme: if partitionable {
                KeyScheme::Partitionable
            } else {
                KeyScheme::Sequential
            },
        })
    }

    /// Draw one sample for each element of the shape array.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let [keys, shapes] = inputs else {
            return Err(create_input_count_error(2, inputs.len()));
        };
        let DynValue::U32(keys) = keys else {
            return Err(create_unsupported_dtype_error("random_gamma", keys));
        };
        let samples = match shapes {
            DynValue::F32(shapes) => DynValue::F32(self.sample_array(keys, shapes)?.into()),
            DynValue::F64(shapes) => DynValue::F64(self.sample_array(keys, shapes)?.into()),
            other => return Err(create_unsupported_dtype_error("random_gamma", other)),
        };
        Ok(vec![samples])
    }

    /// Draw the samples for the shapes of one floating point type.
    fn sample_array<T: SamplingFloat>(
        &self,
        key_words: &CowArray<'_, u32, IxDyn>,
        shapes: &CowArray<'_, T, IxDyn>,
    ) -> PyResult<ArrayD<T>> {
        // The last axis of the key words contains the two words of each key.
        let key_shape = &key_words.shape()[..key_words.ndim().saturating_sub(1)];
        if key_words.shape().last() != Some(&2) || !shapes.shape().starts_with(key_shape) {
            return Err(PyValueError::new_err(format!(
                "The shape {:?} of the keys is not a prefix of the shape {:?} of the shapes in \
                 random_gamma.",
                key_shape,
                shapes.shape()
            )));
        }
        let words: Vec<u32> = key_words.iter().copied().collect();
        let key_count = words.len() / 2;
        let per_key = shapes.len().checked_div(key_count).unwrap_or(0);
        let mut samples = Vec::with_capacity(shapes.len());
        let mut elements = shapes.iter();
        for pair in words.chunks_exact(2) {
            // Each key is split into one key for each of its elements.
            for element_key in self.scheme.split([pair[0], pair[1]], per_key) {
                let alpha = *elements
                    .next()
                    .expect("The key count matches the elements.");
                samples.push(sample_gamma(
                    self.scheme,
                    element_key,
                    alpha,
                    self.log_space,
                ));
            }
        }
        Ok(ArrayD::from_shape_vec(IxDyn(shapes.shape()), samples)
            .expect("The sample count matches the shape."))
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `random_gamma` primitive.

    use ndarray::{ArrayD, IxDyn, array};

    use super::{KeyScheme, RandomGamma};
    use crate::dtype::DynValue;
    use pyo3::prelude::Python;

    /// Create a `random_gamma` primitive with the given settings.
    fn primitive(log_space: bool, scheme: KeyScheme) -> RandomGamma {
        RandomGamma { log_space, scheme }
    }

    /// Create a `uint32` value of key words with the given shape.
    fn key_words(shape: &[usize], words: Vec<u32>) -> DynValue<'static> {
        DynValue::U32(ArrayD::from_shape_vec(IxDyn(shape), words).unwrap().into())
    }

    /// Return the elements of a `float64` value.
    fn unwrap_samples(values: Vec<DynValue>) -> Vec<f64> {
        // The statement is on one line so that the unreachable branch is not a separate line.
        #[rustfmt::skip]
        let DynValue::F64(array) = &values[0] else { panic!("The value is not a `float64` array.") };
        array.iter().copied().collect()
    }

    /// A split of one key into one key returns a different key, in both schemes.
    #[test]
    fn split_creates_distinct_keys() {
        for scheme in [KeyScheme::Partitionable, KeyScheme::Sequential] {
            let keys = scheme.split([1, 2], 3);
            assert_eq!(keys.len(), 3);
            assert_ne!(keys[0], keys[1]);
            assert_ne!(keys[0], [1, 2]);
        }
    }

    /// The samples have the mean of the distribution, which is the shape.
    #[test]
    fn samples_have_the_mean_of_the_distribution() {
        for scheme in [KeyScheme::Partitionable, KeyScheme::Sequential] {
            for shape in [0.5, 3.0] {
                let count = 4000;
                let words: Vec<u32> = (0..count as u32).flat_map(|index| [index, 7]).collect();
                let keys = key_words(&[count, 2], words);
                let shapes = DynValue::F64(ArrayD::from_elem(IxDyn(&[count]), shape).into());
                let samples =
                    unwrap_samples(primitive(false, scheme).evaluate(&[keys, shapes]).unwrap());
                let mean = samples.iter().sum::<f64>() / count as f64;
                assert!(
                    (mean - shape).abs() < 0.15 * shape.max(1.0),
                    "{mean} for {shape}"
                );
                assert!(samples.iter().all(|sample| *sample >= 0.0));
            }
        }
    }

    /// The logarithmic samples are the logarithms of the samples for a shape of at least 1.
    #[test]
    fn log_space_samples_are_logarithms() {
        let keys = || key_words(&[2], vec![3, 4]);
        let shapes = || DynValue::F64(array![2.5_f64].into_dyn().into());
        let scheme = KeyScheme::Partitionable;
        let plain = unwrap_samples(
            primitive(false, scheme)
                .evaluate(&[keys(), shapes()])
                .unwrap(),
        );
        let logarithmic = unwrap_samples(
            primitive(true, scheme)
                .evaluate(&[keys(), shapes()])
                .unwrap(),
        );
        assert!((plain[0].ln() - logarithmic[0]).abs() < 1e-12);
    }

    /// The sample for a NaN or negative shape is NaN, and the sampler terminates.
    #[test]
    fn invalid_shapes_give_nan() {
        let keys = key_words(&[2], vec![3, 4]);
        let shapes = DynValue::F64(array![f64::NAN, -1.0].into_dyn().into());
        let samples = unwrap_samples(
            primitive(false, KeyScheme::Partitionable)
                .evaluate(&[keys, shapes])
                .unwrap(),
        );
        assert!(samples.iter().all(|sample| sample.is_nan()));
    }

    /// The result for an array without keys is an array without elements.
    #[test]
    fn empty_arrays_give_empty_samples() {
        let keys = key_words(&[0, 2], vec![]);
        let shapes = DynValue::F32(ArrayD::from_elem(IxDyn(&[0, 3]), 1.0_f32).into());
        let samples = primitive(false, KeyScheme::Partitionable)
            .evaluate(&[keys, shapes])
            .unwrap();
        assert_eq!(samples[0].shape(), &[0, 3]);
    }

    /// An error is raised for the wrong number of inputs, wrong dtypes and incompatible shapes.
    #[test]
    fn rejects_invalid_operands() {
        Python::initialize();
        let gamma = primitive(false, KeyScheme::Partitionable);
        let keys = || key_words(&[2], vec![3, 4]);
        let shapes = || DynValue::F32(array![1.0_f32].into_dyn().into());
        assert!(gamma.evaluate(&[keys()]).is_err());
        assert!(gamma.evaluate(&[shapes(), shapes()]).is_err());
        let integer_shapes = DynValue::I32(array![1_i32].into_dyn().into());
        assert!(gamma.evaluate(&[keys(), integer_shapes]).is_err());
        let wrong_word_count = key_words(&[3], vec![1, 2, 3]);
        assert!(gamma.evaluate(&[wrong_word_count, shapes()]).is_err());
        let two_keys = key_words(&[2, 2], vec![1, 2, 3, 4]);
        assert!(gamma.evaluate(&[two_keys, shapes()]).is_err());
    }
}
