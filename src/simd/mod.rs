//! Contains the elementwise loops that run with the widest vector instructions of the CPU.
//!
//! The loops are plain Rust code. The `pulp` crate selects the instruction set when a loop starts,
//! for example AVX2 or AVX-512. It compiles the loop body for each instruction set, so the compiler
//! can vectorize the body. A loop body vectorizes only if it has no branches that skip work and no
//! call to a library function. The kernels in `math` follow this rule.
//!
//! The loops are in this module because the choice of the instruction set must be made outside the
//! loop body. A call from inside a loop would end the vectorization.

pub mod math;
pub mod threefry;

pub use math::VectorizableFloat;
pub use threefry::{hash_pair, hash_pairs};

use std::mem::MaybeUninit;

use ndarray::{ArrayD, CowArray, IxDyn};
use num_traits::Float;
use pulp::{Arch, Simd, WithSimd};

/// Number of elements that `map_elements_with_fallback` processes before it checks for elements
/// that need the fallback. A chunk of 4 byte elements fits in the L1 cache of the CPU.
const FALLBACK_CHUNK_SIZE: usize = 2048;

/// Number of independent accumulators in a vectorized reduction. The count is a multiple of the
/// number of elements in one vector register for each instruction set. It is large enough that the
/// CPU can execute several vector operations at the same time.
const ACCUMULATOR_COUNT: usize = 32;

/// Number of elements that `sum_blocks` adds into one block sum.
pub const SUM_BLOCK_SIZE: usize = 1024;

/// Append the items of `items` to `output`, without writing the new memory twice.
///
/// The loop does not call `Vec::extend`. The compiler does not inline `Vec::extend` into a loop
/// that `pulp` compiled for a vector instruction set. It would then not use the vector instructions
/// of the CPU.
#[inline(always)]
fn append_items<Output>(output: &mut Vec<Output>, items: impl ExactSizeIterator<Item = Output>) {
    output.reserve(items.len());
    let mut written = 0;
    for (slot, item) in output.spare_capacity_mut().iter_mut().zip(items) {
        MaybeUninit::write(slot, item);
        written += 1;
    }
    // SAFETY: The loop initialized the first `written` elements of the spare capacity. `reserve`
    // made the spare capacity at least as long as the number of items.
    unsafe { output.set_len(output.len() + written) };
}

/// Loop that applies a function to each element of a slice.
struct MapSlice<'a, Input, Function> {
    input: &'a [Input],
    function: Function,
}

impl<Input: Copy, Output, Function: Fn(Input) -> Output> WithSimd
    for MapSlice<'_, Input, Function>
{
    type Output = Vec<Output>;

    // The inlining puts the loop into the function that `pulp` compiles for the instruction set.
    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<Output> {
        let mut output = Vec::with_capacity(self.input.len());
        append_items(
            &mut output,
            self.input.iter().map(|&input| (self.function)(input)),
        );
        output
    }
}

/// Loop that applies a function to each pair of elements of two slices of the same length.
struct ZipSlices<'a, Left, Right, Function> {
    left: &'a [Left],
    right: &'a [Right],
    function: Function,
}

impl<Left: Copy, Right: Copy, Output, Function: Fn(Left, Right) -> Output> WithSimd
    for ZipSlices<'_, Left, Right, Function>
{
    type Output = Vec<Output>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<Output> {
        let pairs = self.left.iter().zip(self.right);
        let mut output = Vec::with_capacity(self.left.len());
        append_items(
            &mut output,
            pairs.map(|(&left, &right)| (self.function)(left, right)),
        );
        output
    }
}

/// A loop that applies a vectorizable function to a slice, and then applies a scalar fallback to
/// the elements for which `needs_fallback` returns `true`.
struct MapSliceWithFallback<'a, Element, Function, Predicate, Fallback> {
    input: &'a [Element],
    function: Function,
    needs_fallback: Predicate,
    fallback: Fallback,
}

impl<
    Element: Copy,
    Function: Fn(Element) -> Element,
    Predicate: Fn(Element) -> bool,
    Fallback: Fn(Element) -> Element,
> WithSimd for MapSliceWithFallback<'_, Element, Function, Predicate, Fallback>
{
    type Output = Vec<Element>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<Element> {
        let mut output = Vec::with_capacity(self.input.len());
        for input_chunk in self.input.chunks(FALLBACK_CHUNK_SIZE) {
            let chunk_start = output.len();
            append_items(
                &mut output,
                input_chunk.iter().map(|&input| (self.function)(input)),
            );
            // The non-short-circuit `|=` keeps this loop free of branches, so it vectorizes. The
            // scalar loop below runs only for the chunks that contain an element for the fallback.
            let mut any_element_needs_fallback = false;
            for &input in input_chunk {
                any_element_needs_fallback |= (self.needs_fallback)(input);
            }
            if any_element_needs_fallback {
                let output_chunk = &mut output[chunk_start..];
                for (output, &input) in output_chunk.iter_mut().zip(input_chunk) {
                    if (self.needs_fallback)(input) {
                        *output = (self.fallback)(input);
                    }
                }
            }
        }
        output
    }
}

/// Create an array with the shape `shape` that owns `data`.
fn create_array<Output>(shape: &[usize], data: Vec<Output>) -> ArrayD<Output> {
    ArrayD::from_shape_vec(IxDyn(shape), data).expect("The data has one element for each index.")
}

/// Apply `function` to each element of `array`.
///
/// An array in the standard layout is mapped by a loop that is vectorized for the CPU. Other
/// arrays, for example a transposed view, are mapped by an ordinary iterator.
pub fn map_elements<Input, Output>(
    array: &CowArray<Input, IxDyn>,
    function: impl Fn(Input) -> Output,
) -> ArrayD<Output>
where
    Input: Copy,
{
    let Some(input) = array.as_slice() else {
        return array.mapv(function);
    };
    let output = Arch::new().dispatch(MapSlice { input, function });
    create_array(array.shape(), output)
}

/// Apply `function` to each element of `array`, and then apply `fallback` to the elements for
/// which `needs_fallback` returns `true`.
///
/// Some functions are vectorizable for most inputs but need a slow scalar function for a few
/// inputs. An example is `sin`, which needs it for a large argument. The result of `function` for
/// these elements is not used, so it can be any value.
pub fn map_elements_with_fallback<Element>(
    array: &CowArray<Element, IxDyn>,
    function: impl Fn(Element) -> Element,
    needs_fallback: impl Fn(Element) -> bool,
    fallback: impl Fn(Element) -> Element,
) -> ArrayD<Element>
where
    Element: Copy,
{
    let Some(input) = array.as_slice() else {
        return array.mapv(|element| {
            if needs_fallback(element) {
                fallback(element)
            } else {
                function(element)
            }
        });
    };
    let output = Arch::new().dispatch(MapSliceWithFallback {
        input,
        function,
        needs_fallback,
        fallback,
    });
    create_array(array.shape(), output)
}

/// Apply `function` to each pair of elements of two arrays. The arrays have the same shape, or one
/// array has a single element and at most as many dimensions as the other. Return `None` for other
/// operands, which need a broadcast.
pub fn zip_elements<Left, Right, Output>(
    left: &CowArray<Left, IxDyn>,
    right: &CowArray<Right, IxDyn>,
    function: &impl Fn(Left, Right) -> Output,
) -> Option<ArrayD<Output>>
where
    Left: Copy,
    Right: Copy,
{
    let left_slice = left.as_slice()?;
    let right_slice = right.as_slice()?;
    if left.shape() == right.shape() {
        let output = Arch::new().dispatch(ZipSlices {
            left: left_slice,
            right: right_slice,
            function,
        });
        return Some(create_array(left.shape(), output));
    }
    // A right operand with one element and no more dimensions than the left operand broadcasts to
    // the shape of the left operand. The same holds with the operands exchanged.
    if right_slice.len() == 1 && right.ndim() <= left.ndim() {
        let scalar = right_slice[0];
        let output = Arch::new().dispatch(MapSlice {
            input: left_slice,
            function: |element| function(element, scalar),
        });
        return Some(create_array(left.shape(), output));
    }
    if left_slice.len() == 1 && left.ndim() <= right.ndim() {
        let scalar = left_slice[0];
        let output = Arch::new().dispatch(MapSlice {
            input: right_slice,
            function: |element| function(scalar, element),
        });
        return Some(create_array(right.shape(), output));
    }
    None
}

/// Loop that combines the elements of a slice with independent accumulators.
struct FoldSlice<'a, Element, Function> {
    values: &'a [Element],
    identity: Element,
    combine: Function,
}

impl<Element: Copy, Function: Fn(Element, Element) -> Element> WithSimd
    for FoldSlice<'_, Element, Function>
{
    type Output = Element;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Element {
        let mut accumulators = [self.identity; ACCUMULATOR_COUNT];
        let chunks = self.values.chunks_exact(ACCUMULATOR_COUNT);
        let remainder = chunks.remainder();
        for chunk in chunks {
            for (accumulator, &value) in accumulators.iter_mut().zip(chunk) {
                *accumulator = (self.combine)(*accumulator, value);
            }
        }
        let mut total = accumulators.into_iter().fold(self.identity, &self.combine);
        for &value in remainder {
            total = (self.combine)(total, value);
        }
        total
    }
}

/// Combine the elements of a slice with a function that is associative and commutative, and that
/// has `identity` as its neutral element. The order of the combinations is not the order of the
/// slice.
pub fn fold_elements<Element: Copy>(
    values: &[Element],
    identity: Element,
    combine: impl Fn(Element, Element) -> Element,
) -> Element {
    Arch::new().dispatch(FoldSlice {
        values,
        identity,
        combine,
    })
}

/// Loop that adds each block of `SUM_BLOCK_SIZE` elements of a slice into a block sum.
struct SumBlocks<'a, Element> {
    values: &'a [Element],
}

impl<Element: Float> WithSimd for SumBlocks<'_, Element> {
    type Output = Vec<Element>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<Element> {
        let mut sums = Vec::with_capacity(self.values.len().div_ceil(SUM_BLOCK_SIZE));
        for block in self.values.chunks(SUM_BLOCK_SIZE) {
            let mut accumulators = [Element::zero(); ACCUMULATOR_COUNT];
            let chunks = block.chunks_exact(ACCUMULATOR_COUNT);
            let remainder = chunks.remainder();
            for chunk in chunks {
                for (accumulator, &value) in accumulators.iter_mut().zip(chunk) {
                    *accumulator = *accumulator + value;
                }
            }
            let mut total = Element::zero();
            for accumulator in accumulators {
                total = total + accumulator;
            }
            for &value in remainder {
                total = total + value;
            }
            sums.push(total);
        }
        sums
    }
}

/// Add the elements of a slice in blocks of `SUM_BLOCK_SIZE` elements and return the sum of each
/// block.
pub fn sum_blocks<Element: Float>(values: &[Element]) -> Vec<Element> {
    Arch::new().dispatch(SumBlocks { values })
}

#[cfg(test)]
mod tests {
    //! The tests run each loop on a standard-layout array and compare the result with an
    //! ordinary iterator. A transposed array and an array of a different shape cover the paths
    //! where a loop does not apply.

    use super::{
        SUM_BLOCK_SIZE, fold_elements, map_elements, map_elements_with_fallback, sum_blocks,
        zip_elements,
    };
    use ndarray::CowArray;
    use ndarray::array;

    /// The `map_elements` function applies the function to each element of an array.
    #[test]
    fn map_elements_applies_the_function_to_each_element() {
        let input = CowArray::from(array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn());
        let output = map_elements(&input, |element| element * 2.0);
        assert_eq!(output, array![[2.0f32, 4.0], [6.0, 8.0]].into_dyn());
    }

    /// The `map_elements` function maps a transposed array in the order of its indices.
    #[test]
    fn map_elements_maps_a_transposed_array() {
        let transposed = array![[1, 2], [3, 4]].into_dyn().reversed_axes();
        let input = CowArray::from(transposed);
        let output = map_elements(&input, |element| element + 1);
        assert_eq!(output, array![[2, 4], [3, 5]].into_dyn());
    }

    /// The `map_elements_with_fallback` function uses the fallback for the marked elements only.
    #[test]
    fn map_elements_with_fallback_uses_the_fallback_for_marked_elements() {
        let input = CowArray::from(array![1.0f64, -2.0, 3.0].into_dyn());
        let output = map_elements_with_fallback(
            &input,
            |element| element * 10.0,
            |element| element < 0.0,
            |_| 0.0,
        );
        assert_eq!(output, array![10.0f64, 0.0, 30.0].into_dyn());
    }

    /// The `map_elements_with_fallback` function also supports a transposed array.
    #[test]
    fn map_elements_with_fallback_maps_a_transposed_array() {
        let transposed = array![[1.0f32, -2.0], [3.0, 4.0]]
            .into_dyn()
            .reversed_axes();
        let input = CowArray::from(transposed);
        let output = map_elements_with_fallback(
            &input,
            |element| element * 10.0,
            |element| element < 0.0,
            |_| 0.0,
        );
        assert_eq!(output, array![[10.0f32, 30.0], [0.0, 40.0]].into_dyn());
    }

    /// The `zip_elements` function combines arrays of equal shape and a scalar with an array.
    #[test]
    fn zip_elements_combines_equal_shapes_and_scalars() {
        let array = CowArray::from(array![1, 2, 3].into_dyn());
        let scalar = CowArray::from(array![10].into_dyn());
        let sum = zip_elements(&array, &array, &|left, right| left + right).unwrap();
        assert_eq!(sum, array![2, 4, 6].into_dyn());
        let shifted = zip_elements(&array, &scalar, &|left, right| left + right).unwrap();
        assert_eq!(shifted, array![11, 12, 13].into_dyn());
        let reversed = zip_elements(&scalar, &array, &|left, right| left - right).unwrap();
        assert_eq!(reversed, array![9, 8, 7].into_dyn());
    }

    /// The `zip_elements` function returns `None` for operands that need a broadcast.
    #[test]
    fn zip_elements_returns_none_for_operands_that_need_a_broadcast() {
        let matrix = CowArray::from(array![[1, 2], [3, 4]].into_dyn());
        let row = CowArray::from(array![1, 2].into_dyn());
        assert!(zip_elements(&matrix, &row, &|left, right| left + right).is_none());
    }

    /// The `fold_elements` function combines all elements with the neutral element.
    #[test]
    fn fold_elements_combines_all_elements() {
        let values: Vec<i32> = (1..=100).collect();
        assert_eq!(fold_elements(&values, 0, |left, right| left + right), 5050);
        assert_eq!(fold_elements(&values, i32::MIN, i32::max), 100);
        assert_eq!(fold_elements::<i32>(&[], 0, |left, right| left + right), 0);
    }

    /// The `sum_blocks` function returns one sum for each block of `SUM_BLOCK_SIZE` elements.
    #[test]
    fn sum_blocks_returns_one_sum_for_each_block() {
        let values = vec![1.0f32; SUM_BLOCK_SIZE + 3];
        let sums = sum_blocks(&values);
        assert_eq!(sums, [SUM_BLOCK_SIZE as f32, 3.0]);
    }
}
