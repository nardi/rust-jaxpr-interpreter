//! Elementwise arithmetic with the results that XLA computes.
//!
//! Rust integer arithmetic panics on overflow in debug builds and on division by zero in all
//! builds. XLA defines a result for each of these cases. This module contains `XlaArithmetic`, a
//! trait whose methods return the XLA result for each element type.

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
