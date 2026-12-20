//! Contains the Threefry-2x32 hash and the loops that apply it to arrays of words.
//!
//! The hash has no branches and no memory access, so the compiler vectorizes the loops when
//! `pulp` compiles them for a vector instruction set.

use pulp::{Arch, Simd, WithSimd};

/// The number of bits that Threefry-2x32 rotates in each round. The first four rounds of a
/// group use the first row and the rounds of the next group use the second row.
const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];

/// The constant that Threefry-2x32 combines with the two key words to create the third key word.
const KEY_PARITY: u32 = 0x1BD1_1BDA;

/// Return the three words that the hash adds to its state, for a key of two words.
#[inline(always)]
fn expand_key(key_first: u32, key_second: u32) -> [u32; 3] {
    [key_first, key_second, key_first ^ key_second ^ KEY_PARITY]
}

/// Hash the counter words `(first, second)` with a key schedule.
///
/// The hash has 20 rounds, which are five groups of four rounds. After each group, the schedule
/// adds two of its three words to the state.
#[inline(always)]
fn hash_words(schedule: [u32; 3], first: u32, second: u32) -> (u32, u32) {
    let mut x = [
        first.wrapping_add(schedule[0]),
        second.wrapping_add(schedule[1]),
    ];
    for group in 0..5_usize {
        for rotation in ROTATIONS[group % 2] {
            x[0] = x[0].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(rotation) ^ x[0];
        }
        x[0] = x[0].wrapping_add(schedule[(group + 1) % 3]);
        x[1] = x[1]
            .wrapping_add(schedule[(group + 2) % 3])
            .wrapping_add(group as u32 + 1);
    }
    (x[0], x[1])
}

/// Hash one pair of counter words with a key of two words.
pub fn hash_pair(key_first: u32, key_second: u32, first: u32, second: u32) -> (u32, u32) {
    hash_words(expand_key(key_first, key_second), first, second)
}

/// Loop that hashes each pair of counter words.
///
/// A key slice with one element is the key of every pair. Any other key slice has one key for each
/// pair.
struct HashPairs<'a> {
    key_first: &'a [u32],
    key_second: &'a [u32],
    first: &'a [u32],
    second: &'a [u32],
}

impl WithSimd for HashPairs<'_> {
    type Output = (Vec<u32>, Vec<u32>);

    // The inlining puts the loop into the function that `pulp` compiles for the instruction set.
    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> (Vec<u32>, Vec<u32>) {
        let count = self.first.len();
        let mut hashed_first = vec![0_u32; count];
        let mut hashed_second = vec![0_u32; count];
        let outputs = hashed_first.iter_mut().zip(hashed_second.iter_mut());
        let counters = self.first.iter().zip(self.second);
        if self.key_first.len() == 1 {
            let schedule = expand_key(self.key_first[0], self.key_second[0]);
            for ((out_first, out_second), (&first, &second)) in outputs.zip(counters) {
                (*out_first, *out_second) = hash_words(schedule, first, second);
            }
        } else {
            let keys = self.key_first.iter().zip(self.key_second);
            for (((out_first, out_second), (&first, &second)), (&key_first, &key_second)) in
                outputs.zip(counters).zip(keys)
            {
                (*out_first, *out_second) =
                    hash_words(expand_key(key_first, key_second), first, second);
            }
        }
        (hashed_first, hashed_second)
    }
}

/// Hash each pair `(first[i], second[i])` with the key `(key_first[i], key_second[i])`.
///
/// The slices `first` and `second` must have the same length. Each key slice must have the same
/// length or one element, which is the key of all pairs. The function returns the two words of
/// each hash in two vectors.
pub fn hash_pairs(
    key_first: &[u32],
    key_second: &[u32],
    first: &[u32],
    second: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    Arch::new().dispatch(HashPairs {
        key_first,
        key_second,
        first,
        second,
    })
}

#[cfg(test)]
mod tests {
    //! Tests for the Threefry-2x32 hash.

    use super::{hash_pair, hash_pairs};

    /// The hash matches the known answers of the Threefry-2x32 reference implementation.
    #[test]
    fn hash_pair_matches_reference_vectors() {
        assert_eq!(hash_pair(0, 0, 0, 0), (0x6b20_0159, 0x99ba_4efe));
        assert_eq!(
            hash_pair(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            (0x1cb9_96fc, 0xbb00_2be7)
        );
        assert_eq!(
            hash_pair(0x13198a2e, 0x03707344, 0x243f6a88, 0x85a308d3),
            (0xc492_3a9c, 0x483d_f7a0)
        );
    }

    /// A key with one element applies to all pairs, and the loop returns the same words as the
    /// scalar function for each pair.
    #[test]
    fn hash_pairs_matches_scalar_hash() {
        let first: Vec<u32> = (0..37).collect();
        let second: Vec<u32> = (0..37).map(|index| index * 7 + 1).collect();
        let (scalar_key_first, scalar_key_second) = hash_pairs(&[3], &[5], &first, &second);
        let keys_first: Vec<u32> = vec![3; 37];
        let keys_second: Vec<u32> = (0..37).map(|index| index % 3).collect();
        let (vector_key_first, vector_key_second) =
            hash_pairs(&keys_first, &keys_second, &first, &second);
        for index in 0..37 {
            let expected = hash_pair(3, 5, first[index], second[index]);
            assert_eq!(
                (scalar_key_first[index], scalar_key_second[index]),
                expected
            );
            let expected = hash_pair(3, keys_second[index], first[index], second[index]);
            assert_eq!(
                (vector_key_first[index], vector_key_second[index]),
                expected
            );
        }
    }
}
