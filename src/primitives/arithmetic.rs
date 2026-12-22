//! Elementwise arithmetic with the results that XLA computes.
//!
//! Rust integer arithmetic panics on overflow in debug builds and on division by zero in all
//! builds. XLA defines a result for each of these cases. This module contains `XlaArithmetic`, a
//! trait whose methods return the XLA result for each element type.

use super::complex::divide_complex;

/// Arithmetic on one element type with the results that XLA computes.
///
/// For floating point types each method is the ordinary IEEE 754 operation. For integer types
/// addition, subtraction, multiplication and negation wrap around on overflow. Integer division by
/// zero returns an element with all bits set. This element is -1 for a signed type and the largest
/// value for an unsigned type. Integer remainder by zero returns the dividend. The signed division
/// of the smallest value by -1 returns the smallest value, and the remainder is 0.
pub trait XlaArithmetic: Copy {
    /// Add two elements.
    fn xla_add(self, other: Self) -> Self;
    /// Subtract `other` from `self`.
    fn xla_sub(self, other: Self) -> Self;
    /// Multiply two elements.
    fn xla_mul(self, other: Self) -> Self;
    /// Divide `self` by `other`. Integer division rounds toward zero.
    fn xla_div(self, other: Self) -> Self;
    /// Compute the remainder of `self` divided by `other`, with the sign of `self`.
    fn xla_rem(self, other: Self) -> Self;
    /// Negate an element.
    fn xla_neg(self) -> Self;
}

/// Implement `XlaArithmetic` for integer types with the wrapping operations of the standard
/// library.
macro_rules! implement_integer_arithmetic {
    ($($element:ty),+) => {
        $(impl XlaArithmetic for $element {
            fn xla_add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }

            fn xla_sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }

            fn xla_mul(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }

            fn xla_div(self, other: Self) -> Self {
                if other == 0 { !0 } else { self.wrapping_div(other) }
            }

            fn xla_rem(self, other: Self) -> Self {
                if other == 0 { self } else { self.wrapping_rem(other) }
            }

            fn xla_neg(self) -> Self {
                self.wrapping_neg()
            }
        })+
    };
}

implement_integer_arithmetic!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Implement `XlaArithmetic` for floating point types with the ordinary operators.
macro_rules! implement_float_arithmetic {
    ($($element:ty),+) => {
        $(impl XlaArithmetic for $element {
            fn xla_add(self, other: Self) -> Self {
                self + other
            }

            fn xla_sub(self, other: Self) -> Self {
                self - other
            }

            fn xla_mul(self, other: Self) -> Self {
                self * other
            }

            fn xla_div(self, other: Self) -> Self {
                self / other
            }

            // The Rust `%` operator on floats truncates the quotient, as the C function `fmod`
            // does. This is also the definition of the JAX `rem` primitive.
            fn xla_rem(self, other: Self) -> Self {
                self % other
            }

            fn xla_neg(self) -> Self {
                -self
            }
        })+
    };
}

implement_float_arithmetic!(f32, f64);

/// Implement `XlaArithmetic` for complex types. The remainder is not defined for complex numbers,
/// so `xla_rem` returns NaN in both parts. No primitive calls it for a complex dtype.
macro_rules! implement_complex_arithmetic {
    ($($element:ty),+) => {
        $(impl XlaArithmetic for num_complex::Complex<$element> {
            fn xla_add(self, other: Self) -> Self {
                self + other
            }

            fn xla_sub(self, other: Self) -> Self {
                self - other
            }

            fn xla_mul(self, other: Self) -> Self {
                self * other
            }

            fn xla_div(self, other: Self) -> Self {
                divide_complex(self, other)
            }

            fn xla_rem(self, _other: Self) -> Self {
                num_complex::Complex::new(<$element>::NAN, <$element>::NAN)
            }

            fn xla_neg(self) -> Self {
                -self
            }
        })+
    };
}

implement_complex_arithmetic!(f32, f64);

/// Shifts on one integer element type, with the results that XLA computes.
///
/// A shift count is valid when it is at least zero and below the bit width. For an invalid count, a
/// left shift and a logical right shift return zero. An arithmetic right shift returns the sign
/// fill. The bits of the sign fill are all equal to the highest bit of the element. The highest bit
/// acts as the sign bit for unsigned types too.
pub trait XlaShift: Copy {
    /// Shift the element left by `count` bits, filling with zero bits.
    fn xla_shift_left(self, count: Self) -> Self;
    /// Shift the element right by `count` bits, filling with copies of the highest bit.
    fn xla_shift_right_arithmetic(self, count: Self) -> Self;
    /// Shift the element right by `count` bits, filling with zero bits.
    fn xla_shift_right_logical(self, count: Self) -> Self;
}

/// Return the shift count as `u32` when the count is at least zero and below `bits`.
fn convert_shift_count<T: TryInto<u32>>(count: T, bits: u32) -> Option<u32> {
    count.try_into().ok().filter(|amount| *amount < bits)
}

/// Implement `XlaShift` for integer types. Each entry lists the element type, the signed type with
/// the same width and the unsigned type with the same width.
macro_rules! implement_integer_shift {
    ($($element:ty, $signed:ty, $unsigned:ty);+ $(;)?) => {
        $(impl XlaShift for $element {
            fn xla_shift_left(self, count: Self) -> Self {
                match convert_shift_count(count, <$element>::BITS) {
                    Some(amount) => self << amount,
                    None => 0,
                }
            }

            fn xla_shift_right_arithmetic(self, count: Self) -> Self {
                // An invalid count shifts by one less than the width, which fills with the sign.
                let amount = convert_shift_count(count, <$element>::BITS)
                    .unwrap_or(<$element>::BITS - 1);
                ((self as $signed) >> amount) as Self
            }

            fn xla_shift_right_logical(self, count: Self) -> Self {
                match convert_shift_count(count, <$element>::BITS) {
                    Some(amount) => ((self as $unsigned) >> amount) as Self,
                    None => 0,
                }
            }
        })+
    };
}

implement_integer_shift!(
    i8, i8, u8;
    i16, i16, u16;
    i32, i32, u32;
    i64, i64, u64;
    u8, i8, u8;
    u16, i16, u16;
    u32, i32, u32;
    u64, i64, u64;
);

/// Floating point types with the `nextafter` operation.
pub trait XlaNextAfter: Copy {
    /// Return the next representable value after `self` in the direction of `toward`.
    ///
    /// The result is NaN when either element is NaN. When both elements are equal, the result is
    /// `toward`, so the sign of a zero follows `toward`.
    fn xla_next_after(self, toward: Self) -> Self;
}

/// Implement `XlaNextAfter` for floating point types with the `next_up` and `next_down` methods of
/// the standard library.
macro_rules! implement_float_next_after {
    ($($element:ty),+) => {
        $(impl XlaNextAfter for $element {
            fn xla_next_after(self, toward: Self) -> Self {
                if self.is_nan() || toward.is_nan() {
                    <$element>::NAN
                } else if self == toward {
                    toward
                } else if self < toward {
                    self.next_up()
                } else {
                    self.next_down()
                }
            }
        })+
    };
}

implement_float_next_after!(f32, f64);

#[cfg(test)]
mod tests {
    //! Tests for the elementwise arithmetic functions.

    use super::{XlaArithmetic, XlaNextAfter, XlaShift};

    /// The traits `XlaArithmetic`, `XlaShift` and `XlaNextAfter` are usable as bounds of generic
    /// code, and one trait applies to all dtypes that it names.
    #[test]
    fn traits_are_usable_as_generic_bounds() {
        fn add_and_negate<T: XlaArithmetic>(left: T, right: T) -> T {
            left.xla_add(right).xla_neg()
        }
        fn shift_left_then_right<T: XlaShift>(value: T, count: T) -> T {
            value.xla_shift_left(count).xla_shift_right_logical(count)
        }
        fn step_toward<T: XlaNextAfter>(value: T, toward: T) -> T {
            value.xla_next_after(toward)
        }
        assert_eq!(add_and_negate(1i32, 2), -3);
        assert_eq!(add_and_negate(1.5f64, 2.0), -3.5);
        assert_eq!(shift_left_then_right(3u8, 2), 3);
        assert_eq!(step_toward(0.0f32, 1.0), f32::from_bits(1));
    }

    /// Signed shifts return zero for a count at or above the width, and the sign fill for an
    /// arithmetic right shift.
    #[test]
    fn signed_shifts_return_xla_results_for_invalid_counts() {
        assert_eq!(1i8.xla_shift_left(3), 8);
        assert_eq!(1i8.xla_shift_left(8), 0);
        assert_eq!(1i8.xla_shift_left(-1), 0);
        assert_eq!((-128i8).xla_shift_right_logical(7), 1);
        assert_eq!((-128i8).xla_shift_right_logical(8), 0);
        assert_eq!((-128i8).xla_shift_right_arithmetic(8), -1);
        assert_eq!(127i8.xla_shift_right_arithmetic(i8::MIN), 0);
        assert_eq!((-2i32).xla_shift_right_arithmetic(1), -1);
    }

    /// Unsigned shifts fill an arithmetic right shift with the highest bit, and return zero for
    /// an invalid count.
    #[test]
    fn unsigned_shifts_return_xla_results_for_invalid_counts() {
        assert_eq!(128u8.xla_shift_right_arithmetic(1), 192);
        assert_eq!(255u8.xla_shift_right_arithmetic(9), 255);
        assert_eq!(1u8.xla_shift_right_arithmetic(9), 0);
        assert_eq!(u64::MAX.xla_shift_left(u64::MAX), 0);
        assert_eq!(u64::MAX.xla_shift_right_logical(63), 1);
        assert_eq!(u32::MAX.xla_shift_right_logical(32), 0);
    }

    /// The next value of a float follows the direction of `toward`, and the result is NaN when
    /// either operand is NaN.
    #[test]
    fn next_after_moves_one_representable_step() {
        assert_eq!(1.0f32.xla_next_after(2.0), 1.0 + f32::EPSILON);
        assert_eq!(1.0f64.xla_next_after(0.0), 1.0 - f64::EPSILON / 2.0);
        assert_eq!(0.0f64.xla_next_after(-1.0), -f64::from_bits(1));
        assert_eq!((-0.0f32).xla_next_after(1.0), f32::from_bits(1));
        assert_eq!(f32::INFINITY.xla_next_after(f32::INFINITY), f32::INFINITY);
        assert_eq!(0.0f64.xla_next_after(-0.0).to_bits(), (-0.0f64).to_bits());
        assert!(f32::NAN.xla_next_after(1.0).is_nan());
        assert!(1.0f64.xla_next_after(f64::NAN).is_nan());
    }

    /// Signed integer operations wrap around and return the XLA results for division by zero.
    #[test]
    fn signed_integer_arithmetic_matches_xla() {
        assert_eq!(i8::MAX.xla_add(1), i8::MIN);
        assert_eq!(i8::MIN.xla_sub(1), i8::MAX);
        assert_eq!(64i8.xla_mul(2), i8::MIN);
        assert_eq!(7i8.xla_div(0), -1);
        assert_eq!(i8::MIN.xla_div(-1), i8::MIN);
        assert_eq!((-7i8).xla_rem(0), -7);
        assert_eq!(i8::MIN.xla_rem(-1), 0);
        assert_eq!(i8::MIN.xla_neg(), i8::MIN);
    }

    /// Unsigned integer division by zero returns the largest value.
    #[test]
    fn unsigned_integer_arithmetic_matches_xla() {
        assert_eq!(7u8.xla_div(0), u8::MAX);
        assert_eq!(7u8.xla_rem(0), 7);
        assert_eq!(1u8.xla_neg(), u8::MAX);
        assert_eq!(0u8.xla_sub(1), u8::MAX);
    }

    /// Floating point operations are the ordinary IEEE 754 operations.
    #[test]
    fn float_arithmetic_uses_ieee_operations() {
        assert_eq!(1.5f32.xla_add(2.0), 3.5);
        assert_eq!(1.5f32.xla_sub(2.0), -0.5);
        assert_eq!(1.5f32.xla_mul(2.0), 3.0);
        assert_eq!(1.0f64.xla_div(0.0), f64::INFINITY);
        assert_eq!((-7.5f64).xla_rem(2.0), -1.5);
        assert_eq!(2.0f64.xla_neg(), -2.0);
    }

    /// The complex arithmetic follows the field operations, and the remainder is NaN.
    #[test]
    fn complex_arithmetic_returns_field_results() {
        use num_complex::Complex;
        let left = Complex::new(1.0f64, 2.0);
        let right = Complex::new(3.0f64, -1.0);
        assert_eq!(left.xla_neg(), Complex::new(-1.0, -2.0));
        assert_eq!(left.xla_mul(right), Complex::new(5.0, 5.0));
        assert!(left.xla_rem(right).re.is_nan());
        let single = Complex::new(1.0f32, 2.0);
        assert!(single.xla_rem(single).im.is_nan());
        assert_eq!(single.xla_neg(), Complex::new(-1.0, -2.0));
    }
}
