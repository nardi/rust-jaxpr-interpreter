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

use ndarray::{ArrayD, CowArray, IxDyn};
use pulp::{Arch, Simd, WithSimd};

/// Number of elements that `map_elements_with_fallback` processes before it checks for elements
/// that need the fallback. A chunk of 4 byte elements fits in the L1 cache of the CPU.
const FALLBACK_CHUNK_SIZE: usize = 2048;

/// Loop that applies a function to each element of a slice.
struct MapSlice<'a, Input, Output, Function> {
    input: &'a [Input],
    output: &'a mut [Output],
    function: Function,
}

impl<Input: Copy, Output, Function: Fn(Input) -> Output> WithSimd
    for MapSlice<'_, Input, Output, Function>
{
    type Output = ();

    // The inlining puts the loop into the function that `pulp` compiles for the instruction set.
    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        for (output, &input) in self.output.iter_mut().zip(self.input) {
            *output = (self.function)(input);
        }
    }
}

/// Loop that applies a function to each pair of elements of two slices of the same length.
struct ZipSlices<'a, Left, Right, Output, Function> {
    left: &'a [Left],
    right: &'a [Right],
    output: &'a mut [Output],
    function: Function,
}

impl<Left: Copy, Right: Copy, Output, Function: Fn(Left, Right) -> Output> WithSimd
    for ZipSlices<'_, Left, Right, Output, Function>
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let pairs = self.left.iter().zip(self.right);
        for (output, (&left, &right)) in self.output.iter_mut().zip(pairs) {
            *output = (self.function)(left, right);
        }
    }
}

/// A loop that applies a vectorizable function to a slice, and then applies a scalar fallback to
/// the elements for which `needs_fallback` returns `true`.
struct MapSliceWithFallback<'a, Element, Function, Predicate, Fallback> {
    input: &'a [Element],
    output: &'a mut [Element],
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
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let chunks = self
            .input
            .chunks(FALLBACK_CHUNK_SIZE)
            .zip(self.output.chunks_mut(FALLBACK_CHUNK_SIZE));
        for (input_chunk, output_chunk) in chunks {
            for (output, &input) in output_chunk.iter_mut().zip(input_chunk) {
                *output = (self.function)(input);
            }
            // The non-short-circuit `|=` keeps this loop free of branches, so it vectorizes. The
            // scalar loop below runs only for the chunks that contain an element for the fallback.
            let mut any_element_needs_fallback = false;
            for &input in input_chunk {
                any_element_needs_fallback |= (self.needs_fallback)(input);
            }
            if any_element_needs_fallback {
                for (output, &input) in output_chunk.iter_mut().zip(input_chunk) {
                    if (self.needs_fallback)(input) {
                        *output = (self.fallback)(input);
                    }
                }
            }
        }
    }
}

/// Create a zero-initialized output vector. The allocator returns zeroed pages for large
/// zero-initialized vectors of numbers, so this does not write the memory twice.
fn create_output<Output: Default + Clone>(length: usize) -> Vec<Output> {
    vec![Output::default(); length]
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
    Output: Default + Clone,
{
    let Some(input) = array.as_slice() else {
        return array.mapv(function);
    };
    let mut output = create_output::<Output>(input.len());
    Arch::new().dispatch(MapSlice {
        input,
        output: &mut output,
        function,
    });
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
    Element: Copy + Default,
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
    let mut output = create_output::<Element>(input.len());
    Arch::new().dispatch(MapSliceWithFallback {
        input,
        output: &mut output,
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
    Output: Default + Clone,
{
    let left_slice = left.as_slice()?;
    let right_slice = right.as_slice()?;
    if left.shape() == right.shape() {
        let mut output = create_output::<Output>(left_slice.len());
        Arch::new().dispatch(ZipSlices {
            left: left_slice,
            right: right_slice,
            output: &mut output,
            function,
        });
        return Some(create_array(left.shape(), output));
    }
    // A right operand with one element and no more dimensions than the left operand broadcasts to
    // the shape of the left operand. The same holds with the operands exchanged.
    if right_slice.len() == 1 && right.ndim() <= left.ndim() {
        let scalar = right_slice[0];
        let mut output = create_output::<Output>(left_slice.len());
        Arch::new().dispatch(MapSlice {
            input: left_slice,
            output: &mut output,
            function: |element| function(element, scalar),
        });
        return Some(create_array(left.shape(), output));
    }
    if left_slice.len() == 1 && left.ndim() <= right.ndim() {
        let scalar = left_slice[0];
        let mut output = create_output::<Output>(right_slice.len());
        Arch::new().dispatch(MapSlice {
            input: right_slice,
            output: &mut output,
            function: |element| function(scalar, element),
        });
        return Some(create_array(right.shape(), output));
    }
    None
}
