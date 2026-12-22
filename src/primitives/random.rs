//! The primitives that JAX uses to implement its random number generators.
//!
//! This module contains `threefry2x32`, the Threefry-2x32 hash with 20 rounds, and
//! `iota_2x32_shape`, which creates the counters that the hash receives. JAX lowers the primitives
//! `random_bits`, `random_split`, `random_fold_in` and `random_seed` to equations that use only
//! these two primitives and the structural primitives (see `oxijax/_keys.py`). A native
//! implementation of the hash is exact, so the results are bit-identical to the results of JAX.

use std::borrow::Cow;

use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::create_input_count_error;
use crate::dtype::{DynValue, broadcast_shapes, create_unsupported_dtype_error};
use crate::parse::parse_parameter;
use crate::simd::hash_pairs;

/// The `threefry2x32` primitive, which hashes two counter words with a two word key.
///
/// The primitive has four `uint32` operands `(key_first, key_second, first, second)` that are
/// broadcast to a common shape. It returns the two hashed words in two `uint32` arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Threefry2x32;

impl Threefry2x32 {
    /// Hash the counter words and return the two arrays of hashed words.
    pub fn evaluate<'r>(self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        let [key_first, key_second, first, second] = inputs else {
            return Err(create_input_count_error(4, inputs.len()));
        };
        let key_first = read_unsigned_words(key_first)?;
        let key_second = read_unsigned_words(key_second)?;
        let first = read_unsigned_words(first)?;
        let second = read_unsigned_words(second)?;
        let mut shape = broadcast_shapes("threefry2x32", key_first.shape(), key_second.shape())?;
        shape = broadcast_shapes("threefry2x32", &shape, first.shape())?;
        shape = broadcast_shapes("threefry2x32", &shape, second.shape())?;
        // A key with one element applies to all counters, so it needs no broadcast.
        let key_first = expand_words(key_first, &shape, true);
        let key_second = expand_words(key_second, &shape, true);
        let first = expand_words(first, &shape, false);
        let second = expand_words(second, &shape, false);
        let (hashed_first, hashed_second) = hash_pairs(&key_first, &key_second, &first, &second);
        Ok(vec![
            convert_words_to_value(&shape, hashed_first),
            convert_words_to_value(&shape, hashed_second),
        ])
    }
}

/// Return the elements of an array in row-major order, broadcast to `shape`.
///
/// If `keep_single` is `true` and the array has one element, the result has one element.
fn expand_words<'a>(
    words: &'a CowArray<'_, u32, IxDyn>,
    shape: &[usize],
    keep_single: bool,
) -> Cow<'a, [u32]> {
    if keep_single && words.len() == 1 {
        return Cow::Owned(vec![words.iter().copied().next().unwrap_or_default()]);
    }
    if words.shape() == shape
        && let Some(slice) = words.as_slice()
    {
        return Cow::Borrowed(slice);
    }
    // The broadcast succeeds because `shape` is compatible with every operand.
    let broadcast = words
        .broadcast(IxDyn(shape))
        .expect("The shape is broadcastable.");
    Cow::Owned(broadcast.iter().copied().collect())
}

/// Create a `uint32` value from the elements in row-major order.
fn convert_words_to_value<'r>(shape: &[usize], words: Vec<u32>) -> DynValue<'r> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), words)
        .expect("The shape matches the number of words.");
    DynValue::U32(array.into())
}

/// Return the elements of a `uint32` value, or raise `TypeError` for another dtype.
fn read_unsigned_words<'v, 'a>(value: &'v DynValue<'a>) -> PyResult<&'v CowArray<'a, u32, IxDyn>> {
    match value {
        DynValue::U32(words) => Ok(words),
        other => Err(create_unsupported_dtype_error("threefry2x32", other)),
    }
}

/// The `iota_2x32_shape` primitive, which creates the counters for an array of random numbers.
///
/// The primitive has no operands. Each element of the shape has a 64-bit counter, which is the
/// row-major index of the element. The primitive returns the upper 32 bits of the counters in the
/// first array and the lower 32 bits in the second array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Iota2x32Shape {
    /// The shape of the two result arrays.
    pub shape: Box<[usize]>,
}

impl Iota2x32Shape {
    /// Read the `shape` parameter.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        let shape: Vec<usize> = parse_parameter(parameters, "shape")?;
        Ok(Iota2x32Shape {
            shape: shape.into_boxed_slice(),
        })
    }

    /// Create the arrays of the upper and lower counter words.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        if !inputs.is_empty() {
            return Err(create_input_count_error(0, inputs.len()));
        }
        // The counter of an element is its row-major index, which is its position in the vector
        // of all elements.
        let element_count = self.shape.iter().product::<usize>() as u64;
        let upper = (0..element_count)
            .map(|counter| (counter >> 32) as u32)
            .collect();
        let lower = (0..element_count).map(|counter| counter as u32).collect();
        Ok(vec![
            convert_words_to_value(&self.shape, upper),
            convert_words_to_value(&self.shape, lower),
        ])
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the random number primitives.

    use super::{Iota2x32Shape, Threefry2x32};
    use crate::dtype::DynValue;
    use ndarray::{arr0, array};
    use pyo3::prelude::Python;

    /// Create a `uint32` array value from a vector.
    fn words(values: &[u32]) -> DynValue<'static> {
        DynValue::U32(ndarray::Array1::from(values.to_vec()).into_dyn().into())
    }

    /// Return the elements of a `uint32` value.
    #[rustfmt::skip]
    fn unwrap_words(value: &DynValue) -> Vec<u32> {
        let DynValue::U32(array) = value else { panic!("The value is not a `uint32` array.") };
        array.iter().copied().collect()
    }

    /// The operands are broadcast to a common shape.
    #[test]
    fn threefry_broadcasts_operands() {
        let scalar = || DynValue::U32(arr0(0_u32).into_dyn().into());
        let results = Threefry2x32
            .evaluate(&[scalar(), scalar(), words(&[0, 0]), words(&[0, 0])])
            .unwrap();
        let expected = (0x6b20_0159_u32, 0x99ba_4efe_u32);
        assert_eq!(unwrap_words(&results[0]), vec![expected.0; 2]);
        assert_eq!(unwrap_words(&results[1]), vec![expected.1; 2]);
    }

    /// An error is raised for the wrong number of inputs, a wrong dtype or incompatible shapes.
    #[test]
    fn threefry_rejects_invalid_operands() {
        Python::initialize();
        let float = DynValue::F32(array![0.0_f32].into_dyn().into());
        let inputs = [words(&[0]), words(&[0]), words(&[0]), float];
        assert!(Threefry2x32.evaluate(&inputs).is_err());
        assert!(Threefry2x32.evaluate(&inputs[..3]).is_err());
        let mismatched = [words(&[0]), words(&[0]), words(&[0, 0, 0]), words(&[0, 0])];
        assert!(Threefry2x32.evaluate(&mismatched).is_err());
    }

    /// The counters of a matrix are its row-major indices, split in an upper and a lower word.
    #[test]
    fn iota_2x32_shape_creates_row_major_counters() {
        let primitive = Iota2x32Shape {
            shape: vec![2, 3].into_boxed_slice(),
        };
        let results = primitive.evaluate(&[]).unwrap();
        assert_eq!(unwrap_words(&results[0]), vec![0; 6]);
        assert_eq!(unwrap_words(&results[1]), vec![0, 1, 2, 3, 4, 5]);
        assert!(primitive.evaluate(&[words(&[0])]).is_err());
    }
}
