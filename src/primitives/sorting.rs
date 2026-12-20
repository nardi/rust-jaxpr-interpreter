//! The `sort` and `top_k` primitives.
//!
//! Both primitives work along one axis and process each lane of that axis independently. The
//! module contains the comparison of elements, because `sort` and `top_k` order floating point
//! values differently and the order must match JAX.

use std::cmp::Ordering;

use ndarray::{ArrayD, CowArray, IxDyn};
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::{copy_to_standard_layout, create_invalid_parameter_error};
use crate::dtype::{DynValue, create_unsupported_dtype_error, dispatch_all};
use crate::parse::parse_parameter;

/// An element type that `sort` and `top_k` can order.
trait Sortable: Copy {
    /// Compare two elements as `sort` does. A NaN is larger than every other value and equal to
    /// every other NaN, and `-0.0` is equal to `0.0`.
    fn sort_compare(self, other: Self) -> Ordering;

    /// Compare two elements as `top_k` does, which is the IEEE 754 total order for floating point
    /// values. There `-0.0` is smaller than `0.0`. A NaN with a set sign bit is smaller than
    /// negative infinity, and a NaN with a clear sign bit is larger than infinity.
    fn compare_total_order(self, other: Self) -> Ordering;

    /// Sort a lane in place in the order of `sort_compare`. The sort is stable. The scratch
    /// buffer holds temporary elements, and a call can reuse the buffer of the previous call.
    fn sort_lane(lane: &mut [Self], _scratch: &mut Vec<Self>) {
        lane.sort_by(|left, right| left.sort_compare(*right));
    }
}

/// The length from which `sort_lane` uses a radix sort instead of a comparison sort.
const RADIX_SORT_THRESHOLD: usize = 512;

/// An element type with an unsigned integer key that has the order of `sort_compare`. Elements
/// that `sort_compare` considers equal have the same key.
trait RadixKey: Sortable {
    /// The number of bytes in the key.
    const KEY_BYTES: usize;

    /// Return the key of the element.
    fn compute_radix_key(self) -> u64;
}

/// Sort a lane in place with a stable least significant digit radix sort, with one pass for each
/// byte of the key. A pass is skipped if all elements have the same byte.
fn sort_lane_by_radix<T: RadixKey>(lane: &mut [T], scratch: &mut Vec<T>) {
    let length = lane.len();
    let mut histograms = vec![[0usize; 256]; T::KEY_BYTES];
    for &element in lane.iter() {
        let key = element.compute_radix_key();
        for (byte, histogram) in histograms.iter_mut().enumerate() {
            histogram[((key >> (8 * byte)) & 0xff) as usize] += 1;
        }
    }
    scratch.clear();
    scratch.extend_from_slice(lane);
    let mut sorted_in_lane = true;
    for (byte, histogram) in histograms.iter().enumerate() {
        if histogram.contains(&length) {
            continue;
        }
        // Each digit has a range of target positions that follows the ranges of the smaller digits.
        let mut offsets = [0usize; 256];
        let mut running_total = 0;
        for (offset, &count) in offsets.iter_mut().zip(histogram) {
            *offset = running_total;
            running_total += count;
        }
        let (source, target): (&[T], &mut [T]) = if sorted_in_lane {
            (&*lane, scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), &mut *lane)
        };
        for &element in source {
            let digit = ((element.compute_radix_key() >> (8 * byte)) & 0xff) as usize;
            target[offsets[digit]] = element;
            offsets[digit] += 1;
        }
        sorted_in_lane = !sorted_in_lane;
    }
    if !sorted_in_lane {
        lane.copy_from_slice(scratch);
    }
}

/// Sort a lane with the radix sort if the lane is long and with the comparison sort otherwise.
fn sort_lane_with_key<T: RadixKey>(lane: &mut [T], scratch: &mut Vec<T>) {
    if lane.len() >= RADIX_SORT_THRESHOLD {
        sort_lane_by_radix(lane, scratch);
    } else {
        lane.sort_by(|left, right| left.sort_compare(*right));
    }
}

impl Sortable for bool {
    fn sort_compare(self, other: Self) -> Ordering {
        self.cmp(&other)
    }

    fn compare_total_order(self, other: Self) -> Ordering {
        self.cmp(&other)
    }
}

/// Implement `Sortable` and `RadixKey` for an integer type. The key of a signed type is the
/// bit pattern with the sign bit flipped, which orders the negative values before the others.
macro_rules! implement_integer_sortable {
    ($($element:ty => $unsigned:ty),+) => {
        $(
            impl Sortable for $element {
                fn sort_compare(self, other: Self) -> Ordering {
                    self.cmp(&other)
                }

                fn compare_total_order(self, other: Self) -> Ordering {
                    self.cmp(&other)
                }

                fn sort_lane(lane: &mut [Self], scratch: &mut Vec<Self>) {
                    sort_lane_with_key(lane, scratch);
                }
            }

            impl RadixKey for $element {
                const KEY_BYTES: usize = std::mem::size_of::<$element>();

                fn compute_radix_key(self) -> u64 {
                    ((self as $unsigned) ^ (<$element>::MIN as $unsigned)) as u64
                }
            }
        )+
    };
}

implement_integer_sortable!(
    i8 => u8, i16 => u16, i32 => u32, i64 => u64, u8 => u8, u16 => u16, u32 => u32, u64 => u64
);

/// Implement `Sortable` and `RadixKey` for a floating point type. The key of a NaN is the
/// largest key, and the key of `-0.0` is the key of `0.0`. For other values the key is the bit
/// pattern with the sign bit flipped, or all bits flipped for a negative value.
macro_rules! implement_float_sortable {
    ($($element:ty => $unsigned:ty),+) => {
        $(
            impl Sortable for $element {
                fn sort_compare(self, other: Self) -> Ordering {
                    // The comparison returns `None` only if one of the elements is a NaN. Then
                    // the element that is not a NaN is smaller, and two NaNs are equal.
                    self.partial_cmp(&other)
                        .unwrap_or_else(|| self.is_nan().cmp(&other.is_nan()))
                }

                fn compare_total_order(self, other: Self) -> Ordering {
                    self.total_cmp(&other)
                }

                fn sort_lane(lane: &mut [Self], scratch: &mut Vec<Self>) {
                    sort_lane_with_key(lane, scratch);
                }
            }

            impl RadixKey for $element {
                const KEY_BYTES: usize = std::mem::size_of::<$element>();

                fn compute_radix_key(self) -> u64 {
                    let sign_bit: $unsigned = 1 << (<$unsigned>::BITS - 1);
                    if self.is_nan() {
                        return <$unsigned>::MAX as u64;
                    }
                    // The addition of zero changes `-0.0` to `0.0` and leaves other values
                    // unchanged.
                    let bits = (self + 0.0).to_bits();
                    let key = if bits & sign_bit == 0 { bits ^ sign_bit } else { !bits };
                    key as u64
                }
            }
        )+
    };
}

implement_float_sortable!(f32 => u32, f64 => u64);

/// Implement `Sortable` and `RadixKey` for a half-precision floating point type, with the same
/// keys as `implement_float_sortable`.
macro_rules! implement_half_sortable {
    ($($element:ty),+) => {
        $(
            impl Sortable for $element {
                fn sort_compare(self, other: Self) -> Ordering {
                    self.to_f32().sort_compare(other.to_f32())
                }

                fn compare_total_order(self, other: Self) -> Ordering {
                    self.total_cmp(&other)
                }

                fn sort_lane(lane: &mut [Self], scratch: &mut Vec<Self>) {
                    sort_lane_with_key(lane, scratch);
                }
            }

            impl RadixKey for $element {
                const KEY_BYTES: usize = 2;

                fn compute_radix_key(self) -> u64 {
                    if self.is_nan() {
                        return u64::from(u16::MAX);
                    }
                    // The bits of `-0.0` become the bits of `0.0`.
                    let bits = if self.to_f32() == 0.0 { 0 } else { self.to_bits() };
                    let key = if bits & 0x8000 == 0 { bits ^ 0x8000 } else { !bits };
                    u64::from(key)
                }
            }
        )+
    };
}

implement_half_sortable!(half::f16, half::bf16);

/// Implement `Sortable` for a complex type, which is ordered by the real part first and by the
/// imaginary part second, as XLA orders complex numbers.
macro_rules! implement_complex_sortable {
    ($($element:ty),+) => {
        $(
            impl Sortable for num_complex::Complex<$element> {
                fn sort_compare(self, other: Self) -> Ordering {
                    self.re
                        .sort_compare(other.re)
                        .then_with(|| self.im.sort_compare(other.im))
                }

                fn compare_total_order(self, other: Self) -> Ordering {
                    self.re
                        .compare_total_order(other.re)
                        .then_with(|| self.im.compare_total_order(other.im))
                }
            }
        )+
    };
}

implement_complex_sortable!(f32, f64);

/// The `sort` primitive, which sorts operands along one axis.
///
/// The operands are sorted together. The first `num_keys` operands are the keys, which are
/// compared in order, and the other operands move with the keys. The sort is stable for every
/// value of the `is_stable` parameter of JAX, so the order of elements with equal keys does not
/// change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sort {
    /// The axis along which the operands are sorted.
    pub dimension: usize,
    /// The number of leading operands that determine the order.
    pub num_keys: usize,
}

impl Sort {
    /// Read the `dimension` and `num_keys` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Sort {
            dimension: parse_parameter(parameters, "dimension")?,
            num_keys: parse_parameter(parameters, "num_keys")?,
        })
    }

    /// Sort the operands and return the sorted operands in the same order.
    pub fn evaluate<'r>(&self, inputs: &[DynValue]) -> PyResult<Vec<DynValue<'r>>> {
        self.validate(inputs)?;
        if inputs[0].shape().contains(&0) {
            return Ok(inputs
                .iter()
                .map(|input| input.view().into_owned())
                .collect());
        }
        let dimension = self.dimension;
        if let [input] = inputs {
            let sorted: PyResult<DynValue<'r>> =
                dispatch_all!(input, |array| sort_single_operand(array, dimension));
            return Ok(vec![sorted?]);
        }
        sort_operands(inputs, dimension, self.num_keys)
    }

    /// Check that the operands have the same shape and that the parameters fit that shape.
    fn validate(&self, inputs: &[DynValue]) -> PyResult<()> {
        let Some(first) = inputs.first() else {
            return Err(create_invalid_parameter_error(
                "sort",
                "The primitive needs at least one operand.".to_string(),
            ));
        };
        if inputs.iter().any(|input| input.shape() != first.shape()) {
            return Err(create_invalid_parameter_error(
                "sort",
                "All operands must have the same shape.".to_string(),
            ));
        }
        if self.dimension >= first.shape().len() {
            return Err(create_invalid_parameter_error(
                "sort",
                format!(
                    "The axis {} does not exist in the shape {:?}.",
                    self.dimension,
                    first.shape()
                ),
            ));
        }
        if self.num_keys == 0 || self.num_keys > inputs.len() {
            return Err(create_invalid_parameter_error(
                "sort",
                format!(
                    "The number of keys is {}, but there are {} operands.",
                    self.num_keys,
                    inputs.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Copy an array to the standard layout with `axis` exchanged with the last axis, so that each
/// lane along `axis` is a contiguous slice.
fn move_axis_last<T: Clone>(array: &CowArray<T, IxDyn>, axis: usize) -> ArrayD<T> {
    let last = array.ndim() - 1;
    let mut view = array.view();
    view.swap_axes(axis, last);
    copy_to_standard_layout(view)
}

/// Undo `move_axis_last` for an array in the standard layout.
fn restore_axis<T: Clone>(array: ArrayD<T>, axis: usize) -> ArrayD<T> {
    let last = array.ndim() - 1;
    if axis == last {
        return array;
    }
    let mut view = array.view();
    view.swap_axes(axis, last);
    copy_to_standard_layout(view)
}

/// Sort each lane of a single array along an axis.
fn sort_single_operand<T: Sortable>(
    array: &CowArray<T, IxDyn>,
    axis: usize,
) -> PyResult<ArrayD<T>> {
    let mut moved = move_axis_last(array, axis);
    let length = *moved.shape().last().expect("The array has an axis.");
    // The scratch buffer is shared by all lanes.
    let mut scratch = Vec::with_capacity(length);
    moved
        .as_slice_mut()
        .expect("The array has the standard layout.")
        .chunks_mut(length)
        .for_each(|lane| T::sort_lane(lane, &mut scratch));
    Ok(restore_axis(moved, axis))
}

/// Sort several operands together along an axis.
fn sort_operands<'r>(
    inputs: &[DynValue],
    axis: usize,
    num_keys: usize,
) -> PyResult<Vec<DynValue<'r>>> {
    let moved: Vec<DynValue<'r>> = inputs
        .iter()
        .map(|input| {
            let moved: PyResult<DynValue<'r>> =
                dispatch_all!(input, |array| Ok::<_, PyErr>(move_axis_last(array, axis)));
            moved
        })
        .collect::<PyResult<_>>()?;
    let length = *moved[0].shape().last().expect("The operand has an axis.");
    let total: usize = moved[0].shape().iter().product();

    // The permutation contains, for each position in a lane, the position in the same lane of the
    // element that moves there. The lanes are sorted by each key, from the last key to the first
    // key. The sort is stable, so the first key is the most significant.
    let mut permutation: Vec<usize> = (0..total).map(|index| index % length).collect();
    for key in moved[..num_keys].iter().rev() {
        refine_permutation(key, length, &mut permutation);
    }

    moved
        .iter()
        .map(|operand| {
            let sorted: PyResult<DynValue<'r>> = dispatch_all!(operand, |array| Ok::<_, PyErr>(
                restore_axis(gather_lanes(array, length, &permutation), axis)
            ));
            sorted
        })
        .collect()
}

/// Reorder each lane of a permutation by a stable sort on the elements of a key operand.
fn refine_permutation(key: &DynValue, length: usize, permutation: &mut [usize]) {
    macro_rules! refine_variants {
        ($($variant:ident),+) => {
            match key {
                $(DynValue::$variant(array) => {
                    let elements = array.as_slice().expect("The key has the standard layout.");
                    for (lane, order) in elements
                        .chunks(length)
                        .zip(permutation.chunks_mut(length))
                    {
                        order.sort_by(|&left, &right| lane[left].sort_compare(lane[right]));
                    }
                })+
            }
        };
    }
    refine_variants!(
        Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64, C64, C128
    );
}

/// Create an array with the elements of each lane in the order of a permutation.
fn gather_lanes<T: Copy>(
    array: &CowArray<T, IxDyn>,
    length: usize,
    permutation: &[usize],
) -> ArrayD<T> {
    let elements = array
        .as_slice()
        .expect("The array has the standard layout.");
    let gathered: Vec<T> = permutation
        .iter()
        .enumerate()
        .map(|(index, &position)| elements[index - index % length + position])
        .collect();
    ArrayD::from_shape_vec(IxDyn(array.shape()), gathered)
        .expect("The gathered elements have the shape of the array.")
}

/// The `top_k` primitive, which returns the largest elements along an axis.
///
/// The primitive returns the values in descending order and their positions as `int32`. Elements
/// that compare equal are ordered by position. The order of floating point values is the IEEE 754
/// total order, so a NaN with a clear sign bit is the largest value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopK {
    /// The number of elements to select along the axis.
    pub k: usize,
    /// The axis along which the elements are selected.
    pub axis: usize,
}

impl TopK {
    /// Read the `k` and `axis` parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(TopK {
            k: parse_parameter(parameters, "k")?,
            axis: parse_parameter(parameters, "axis")?,
        })
    }

    /// Return the largest elements and their positions.
    pub fn evaluate<'r>(&self, value: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        let shape = value.shape();
        if self.axis >= shape.len() || self.k > shape[self.axis] {
            return Err(create_invalid_parameter_error(
                "top_k",
                format!(
                    "Selecting {} elements along the axis {} is not possible in the shape {:?}.",
                    self.k, self.axis, shape
                ),
            ));
        }
        let (k, axis) = (self.k, self.axis);
        macro_rules! select_variants {
            ($($variant:ident),+) => {
                match value {
                    $(DynValue::$variant(array) => {
                        let (values, positions) = select_largest(array, axis, k);
                        Ok((DynValue::$variant(values.into()), positions))
                    })+
                    other => Err(create_unsupported_dtype_error("top_k", other)),
                }
            };
        }
        let (values, positions) =
            select_variants!(I8, I16, I32, I64, U8, U16, U32, U64, F16, BF16, F32, F64)?;
        Ok(vec![values, DynValue::I32(positions.into())])
    }
}

/// Select the `k` largest elements of each lane along an axis, with their positions.
fn select_largest<T: Sortable>(
    array: &CowArray<T, IxDyn>,
    axis: usize,
    k: usize,
) -> (ArrayD<T>, ArrayD<i32>) {
    let moved = move_axis_last(array, axis);
    let length = *moved.shape().last().expect("The array has an axis.");
    let mut output_shape = moved.shape().to_vec();
    *output_shape.last_mut().expect("The array has an axis.") = k;

    let mut values = Vec::new();
    let mut positions = Vec::new();
    if k > 0 {
        let elements = moved
            .as_slice()
            .expect("The array has the standard layout.");
        for lane in elements.chunks(length) {
            // The position breaks ties, so the order is strict and an unstable sort is exact.
            let precedes = |left: &usize, right: &usize| {
                lane[*right]
                    .compare_total_order(lane[*left])
                    .then(left.cmp(right))
            };
            let mut order: Vec<usize> = (0..length).collect();
            if k < length {
                order.select_nth_unstable_by(k, precedes);
            }
            order[..k].sort_unstable_by(precedes);
            values.extend(order[..k].iter().map(|&position| lane[position]));
            positions.extend(order[..k].iter().map(|&position| position as i32));
        }
    }
    let values = ArrayD::from_shape_vec(IxDyn(&output_shape), values)
        .expect("The selected elements have the output shape.");
    let positions = ArrayD::from_shape_vec(IxDyn(&output_shape), positions)
        .expect("The positions have the output shape.");
    (restore_axis(values, axis), restore_axis(positions, axis))
}

#[cfg(test)]
mod tests {
    //! Tests for the `sort` and `top_k` primitives.

    use super::{
        DynValue, Ordering, PyDict, PyDictMethods, PyResult, Python, RadixKey, Sort, Sortable, TopK,
    };
    use crate::dtype::assert_value_eq;
    use ndarray::array;
    use pyo3::exceptions::PyValueError;

    /// Create a `ValueError` check for a result.
    fn assert_value_error<T: std::fmt::Debug>(result: PyResult<T>) {
        Python::attach(|py| {
            assert!(result.unwrap_err().is_instance_of::<PyValueError>(py));
        });
    }

    /// The radix sort returns the same order as the comparison sort for long lanes, including
    /// special floating point values and a lane with equal elements.
    #[test]
    fn radix_sort_matches_comparison_sort() {
        let mut state = 12345u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut floats: Vec<f32> = (0..3000)
            .map(|_| (next() % 2001) as f32 / 10.0 - 100.0)
            .collect();
        floats.extend([
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
        ]);
        let mut expected = floats.clone();
        expected.sort_by(|left, right| left.sort_compare(*right));
        f32::sort_lane(&mut floats, &mut Vec::new());
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&floats), bits(&expected));

        let mut integers: Vec<i16> = (0..2000).map(|_| next() as i16).collect();
        let mut expected = integers.clone();
        expected.sort();
        i16::sort_lane(&mut integers, &mut Vec::new());
        assert_eq!(integers, expected);

        let mut doubles: Vec<f64> = (0..1000).map(|index| -(index as f64)).collect();
        doubles.push(f64::NAN);
        let mut expected = doubles.clone();
        expected.sort_by(|left, right| left.sort_compare(*right));
        f64::sort_lane(&mut doubles, &mut Vec::new());
        assert_eq!(doubles[..1000], expected[..1000]);
        assert!(doubles[1000].is_nan());

        // One digit differs in each element, so the sort runs one pass and ends in the scratch
        // buffer.
        let mut bytes: Vec<u8> = (0..600).map(|_| next() as u8).collect();
        let mut expected = bytes.clone();
        expected.sort();
        u8::sort_lane(&mut bytes, &mut Vec::new());
        assert_eq!(bytes, expected);

        assert_eq!(true.compare_total_order(false), Ordering::Greater);

        let mut equal = vec![7u8; 600];
        u8::sort_lane(&mut equal, &mut Vec::new());
        assert_eq!(equal, vec![7u8; 600]);
    }

    /// The `sort_compare` function places NaN last, equates NaNs and equates signed zeros.
    #[test]
    fn sort_compare_orders_special_floats() {
        assert_eq!(f32::NAN.sort_compare(1.0), Ordering::Greater);
        assert_eq!(1.0f32.sort_compare(f32::NAN), Ordering::Less);
        assert_eq!(f32::NAN.sort_compare(-f32::NAN), Ordering::Equal);
        assert_eq!((-0.0f64).sort_compare(0.0), Ordering::Equal);
        assert_eq!(f64::NEG_INFINITY.sort_compare(f64::MIN), Ordering::Less);
    }

    /// The `compare_total_order` function orders negative zero before zero.
    #[test]
    fn total_compare_orders_signed_zeros() {
        assert_eq!((-0.0f32).compare_total_order(0.0), Ordering::Less);
        assert_eq!(3u8.compare_total_order(2), Ordering::Greater);
    }

    /// The `parse` methods read the parameters of `sort` and `top_k`.
    #[test]
    fn parse_reads_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("dimension", 1usize).unwrap();
            parameters.set_item("num_keys", 2usize).unwrap();
            parameters.set_item("k", 3usize).unwrap();
            parameters.set_item("axis", 0usize).unwrap();
            assert_eq!(
                Sort::parse(&parameters).unwrap(),
                Sort {
                    dimension: 1,
                    num_keys: 2
                }
            );
            assert_eq!(TopK::parse(&parameters).unwrap(), TopK { k: 3, axis: 0 });
        });
    }

    /// The `sort` primitive raises a `ValueError` when it has no operand.
    #[test]
    fn sort_rejects_missing_operands() {
        Python::initialize();
        let sort = Sort {
            dimension: 0,
            num_keys: 1,
        };
        assert_value_error(sort.evaluate(&[]));
    }

    /// The `sort` primitive raises a `ValueError` when the operand shapes differ.
    #[test]
    fn sort_rejects_different_shapes() {
        Python::initialize();
        let sort = Sort {
            dimension: 0,
            num_keys: 1,
        };
        let inputs = [
            DynValue::I32(array![1, 2].into_dyn().into()),
            DynValue::I32(array![1, 2, 3].into_dyn().into()),
        ];
        assert_value_error(sort.evaluate(&inputs));
    }

    /// The `sort` primitive raises a `ValueError` for an axis that the operands do not have.
    #[test]
    fn sort_rejects_missing_axis() {
        Python::initialize();
        let sort = Sort {
            dimension: 1,
            num_keys: 1,
        };
        assert_value_error(sort.evaluate(&[DynValue::I32(array![1, 2].into_dyn().into())]));
    }

    /// The `sort` primitive raises a `ValueError` when `num_keys` is zero or above the operands.
    #[test]
    fn sort_rejects_invalid_key_count() {
        Python::initialize();
        let input = [DynValue::I32(array![1, 2].into_dyn().into())];
        for num_keys in [0, 2] {
            let sort = Sort {
                dimension: 0,
                num_keys,
            };
            assert_value_error(sort.evaluate(&input));
        }
    }

    /// The `sort` primitive of one operand sorts each lane along the first axis.
    #[test]
    fn sort_orders_single_operand_along_first_axis() {
        let sort = Sort {
            dimension: 0,
            num_keys: 1,
        };
        let input = [DynValue::F32(
            array![[3.0f32, f32::NAN], [1.0, 2.0], [2.0, -1.0]]
                .into_dyn()
                .into(),
        )];
        let outputs = sort.evaluate(&input).unwrap();
        assert!(matches!(
            &outputs[0],
            DynValue::F32(array) if array.iter().take(4).copied().eq([1.0, -1.0, 2.0, 2.0])
        ));
    }

    /// The `sort` primitive of several operands orders them by the first key and then by the
    /// second key.
    #[test]
    fn sort_orders_several_operands_by_keys() {
        let sort = Sort {
            dimension: 0,
            num_keys: 2,
        };
        let inputs = [
            DynValue::U8(array![1u8, 0, 1, 0].into_dyn().into()),
            DynValue::I64(array![3i64, 2, 1, 2].into_dyn().into()),
            DynValue::Bool(array![true, false, true, true].into_dyn().into()),
        ];
        let outputs = sort.evaluate(&inputs).unwrap();
        assert_value_eq!(outputs[0], U8, array![0u8, 0, 1, 1].into_dyn());
        assert_value_eq!(outputs[1], I64, array![2i64, 2, 1, 3].into_dyn());
        assert_value_eq!(outputs[2], Bool, array![false, true, true, true].into_dyn());
    }

    /// The `top_k` primitive raises a `ValueError` when `k` is above the axis size or the axis is
    /// missing.
    #[test]
    fn top_k_rejects_invalid_parameters() {
        Python::initialize();
        let input = DynValue::I32(array![1, 2].into_dyn().into());
        for (k, axis) in [(3, 0), (1, 1)] {
            assert_value_error(TopK { k, axis }.evaluate(&input));
        }
    }

    /// The `top_k` primitive raises a `TypeError` for a boolean operand.
    #[test]
    fn top_k_rejects_boolean_operand() {
        Python::initialize();
        Python::attach(|py| {
            let input = DynValue::Bool(array![true, false].into_dyn().into());
            let error = TopK { k: 1, axis: 0 }.evaluate(&input).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    /// The `top_k` primitive returns the largest values with their positions, ordering equal
    /// values by position.
    #[test]
    fn top_k_returns_largest_values_and_positions() {
        let input = DynValue::I32(array![[1, 5, 5, 2]].into_dyn().into());
        let outputs = TopK { k: 3, axis: 1 }.evaluate(&input).unwrap();
        assert_value_eq!(outputs[0], I32, array![[5, 5, 2]].into_dyn());
        assert_value_eq!(outputs[1], I32, array![[1, 2, 3]].into_dyn());
    }

    /// The radix keys of half-precision values order NaN last and are equal for both zeros.
    #[test]
    fn half_radix_keys_order_values() {
        for key_of in [
            |value: f32| half::f16::from_f32(value).compute_radix_key(),
            |value: f32| half::bf16::from_f32(value).compute_radix_key(),
        ] {
            assert_eq!(key_of(-0.0), key_of(0.0));
            assert!(key_of(-1.0) < key_of(-0.0));
            assert!(key_of(1.0) < key_of(2.0));
            assert!(key_of(f32::INFINITY) < key_of(f32::NAN));
            assert_eq!(key_of(f32::NAN), u64::from(u16::MAX));
        }
    }

    /// Complex values compare by the real part first and by the imaginary part second.
    #[test]
    fn complex_values_compare_lexicographically() {
        use num_complex::Complex;
        let low = Complex::new(1.0f32, 5.0);
        let high = Complex::new(1.0f32, 6.0);
        assert_eq!(low.sort_compare(high), Ordering::Less);
        assert_eq!(high.compare_total_order(low), Ordering::Greater);
        assert_eq!(
            low.compare_total_order(Complex::new(2.0, 0.0)),
            Ordering::Less
        );
        assert_eq!(low.compare_total_order(low), Ordering::Equal);
    }
}
