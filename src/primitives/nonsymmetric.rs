//! The primitives `schur` and `eig`, which decompose matrices that are not symmetric.
//!
//! The Schur decomposition uses the Hessenberg reduction of the module `condensed` and the
//! double-shift QR algorithm, and returns a real quasi-triangular matrix. The eigendecomposition
//! uses `faer`, which does not expose the Schur form, so the two primitives do not share the
//! iteration. Both primitives support only real operands.

use faer::MatRef;
use ndarray::{ArrayD, CowArray, IxDyn};
use num_complex::Complex;
use num_traits::NumCast;
use pyo3::{PyResult, prelude::*, types::PyDict};

use super::condensed::{
    array_from_values, form_hessenberg_basis, narrow_into_block, reduce_to_hessenberg,
    require_square, vector_shape, widen_block,
};
use super::matrix::{MatrixStack, Real, dispatch_real, use_sequential_decompositions};
use super::spectral::require_none;
use crate::dtype::{DynValue, unsupported_dtype_error};
use crate::parse::parse_parameter;

/// Return the magnitude of `value` with the sign of `sign_source`, as the Fortran function
/// `sign` does.
fn copy_sign(value: f64, sign_source: f64) -> f64 {
    if sign_source >= 0.0 {
        value.abs()
    } else {
        -value.abs()
    }
}

/// The result of the standardization of a two by two block.
struct StandardBlock {
    /// The elements of the block in row-major order.
    elements: [f64; 4],
    /// The cosine of the rotation that creates the block.
    cosine: f64,
    /// The sine of the rotation that creates the block.
    sine: f64,
}

/// Compute the Schur factorization of a real two by two matrix in the form of the LAPACK
/// function `dlanv2`.
///
/// A matrix with real eigenvalues becomes upper triangular. A matrix with complex eigenvalues
/// becomes a block with equal diagonal elements and off-diagonal elements of opposite signs.
fn standardize_block(a: f64, b: f64, c: f64, d: f64) -> StandardBlock {
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let (mut cosine, mut sine) = (1.0, 0.0);
    if c == 0.0 {
        // The block is upper triangular already.
    } else if b == 0.0 {
        // A row and column exchange makes the block upper triangular.
        (cosine, sine) = (0.0, 1.0);
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = 0.0;
    } else if a - d == 0.0 && copy_sign(1.0, b) != copy_sign(1.0, c) {
        // The block has complex eigenvalues and is in the standard form.
    } else {
        let difference = a - d;
        let half_difference = 0.5 * difference;
        let largest = b.abs().max(c.abs());
        let smallest = b.abs().min(c.abs()) * copy_sign(1.0, b) * copy_sign(1.0, c);
        let scale = half_difference.abs().max(largest);
        let discriminant = half_difference / scale * half_difference + largest / scale * smallest;
        if discriminant >= 4.0 * f64::EPSILON {
            // The eigenvalues are real, and the block becomes upper triangular.
            let root =
                half_difference + copy_sign(scale.sqrt() * discriminant.sqrt(), half_difference);
            a = d + root;
            d -= largest / root * smallest;
            let norm = c.hypot(root);
            cosine = root / norm;
            sine = c / norm;
            b -= c;
            c = 0.0;
        } else {
            // The eigenvalues are complex or nearly equal. A rotation equalizes the diagonal.
            let sum = b + c;
            let norm = sum.hypot(difference);
            cosine = (0.5 * (1.0 + sum.abs() / norm)).sqrt();
            sine = -(half_difference / (norm * cosine)) * copy_sign(1.0, sum);
            let (aa, bb) = (a * cosine + b * sine, -a * sine + b * cosine);
            let (cc, dd) = (c * cosine + d * sine, -c * sine + d * cosine);
            a = aa * cosine + cc * sine;
            b = bb * cosine + dd * sine;
            c = -aa * sine + cc * cosine;
            d = -bb * sine + dd * cosine;
            let average = 0.5 * (a + d);
            a = average;
            d = average;
            if c != 0.0 {
                if b != 0.0 {
                    if copy_sign(1.0, b) == copy_sign(1.0, c) {
                        // The eigenvalues are real, and the block becomes upper triangular.
                        let root_b = b.abs().sqrt();
                        let root_c = c.abs().sqrt();
                        let offset = copy_sign(root_b * root_c, c);
                        let inverse = 1.0 / (b + c).abs().sqrt();
                        a = average + offset;
                        d = average - offset;
                        b -= c;
                        c = 0.0;
                        let (cosine_extra, sine_extra) = (root_b * inverse, root_c * inverse);
                        let rotated_cosine = cosine * cosine_extra - sine * sine_extra;
                        sine = cosine * sine_extra + sine * cosine_extra;
                        cosine = rotated_cosine;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    (cosine, sine) = (-sine, cosine);
                }
            }
        }
    }
    StandardBlock {
        elements: [a, b, c, d],
        cosine,
        sine,
    }
}

/// Rotate two vectors of a matrix in place, as the BLAS function `drot` does.
///
/// The vectors are `count` elements that start at the positions `first` and `second` and have
/// the distance `stride` between consecutive elements.
fn rotate_vectors(
    matrix: &mut [f64],
    first: usize,
    second: usize,
    stride: usize,
    count: usize,
    rotation: (f64, f64),
) {
    let (cosine, sine) = rotation;
    for offset in 0..count {
        let (left, right) = (first + offset * stride, second + offset * stride);
        let (x, y) = (matrix[left], matrix[right]);
        matrix[left] = cosine * x + sine * y;
        matrix[right] = cosine * y - sine * x;
    }
}

/// Convert the block of two rows and columns that starts at `position` to the standard form and
/// apply the rotation to the rest of the matrix `matrix` and to the basis `basis`.
fn standardize_diagonal_block(matrix: &mut [f64], basis: &mut [f64], size: usize, position: usize) {
    let at = |row: usize, column: usize| row * size + column;
    let block = standardize_block(
        matrix[at(position, position)],
        matrix[at(position, position + 1)],
        matrix[at(position + 1, position)],
        matrix[at(position + 1, position + 1)],
    );
    let [a, b, c, d] = block.elements;
    matrix[at(position, position)] = a;
    matrix[at(position, position + 1)] = b;
    matrix[at(position + 1, position)] = c;
    matrix[at(position + 1, position + 1)] = d;
    let rotation = (block.cosine, block.sine);
    // The rows of the block change the columns to the right of the block.
    rotate_vectors(
        matrix,
        at(position, position + 2),
        at(position + 1, position + 2),
        1,
        size - position - 2,
        rotation,
    );
    // The columns of the block change the rows above the block, and all rows of the basis.
    rotate_vectors(
        matrix,
        at(0, position),
        at(0, position + 1),
        size,
        position,
        rotation,
    );
    rotate_vectors(basis, position, position + 1, size, size, rotation);
}

/// Compute the real Schur form of an upper Hessenberg matrix with the double-shift QR algorithm.
///
/// The function replaces `matrix` with the quasi-triangular Schur form and multiplies `basis` by
/// the orthogonal factor from the right. It returns false if the iteration for one eigenvalue
/// needs more than `maximum_iterations` steps.
fn compute_schur_form(
    matrix: &mut [f64],
    basis: &mut [f64],
    size: usize,
    maximum_iterations: usize,
) -> bool {
    let count = size as isize;
    let at = |row: isize, column: isize| (row * count + column) as usize;
    let epsilon = f64::EPSILON;
    let mut norm = 0.0;
    for row in 0..count {
        for column in (row - 1).max(0)..count {
            norm += matrix[at(row, column)].abs();
        }
    }
    let mut end = count - 1;
    let mut shift_sum = 0.0;
    let mut iteration = 0;
    while end >= 0 {
        // Find the start of the active block, which is the last small subdiagonal element.
        let mut start = end;
        while start > 0 {
            let mut scale = matrix[at(start - 1, start - 1)].abs() + matrix[at(start, start)].abs();
            if scale == 0.0 {
                scale = norm;
            }
            // The comparison includes equality so that a zero matrix converges immediately.
            if matrix[at(start, start - 1)].abs() <= epsilon * scale {
                break;
            }
            start -= 1;
        }
        if start == end {
            // One eigenvalue has converged.
            matrix[at(end, end)] += shift_sum;
            if end > 0 {
                matrix[at(end, end - 1)] = 0.0;
            }
            end -= 1;
            iteration = 0;
        } else if start == end - 1 {
            // A block of two eigenvalues has converged.
            matrix[at(end, end)] += shift_sum;
            matrix[at(end - 1, end - 1)] += shift_sum;
            if end > 1 {
                matrix[at(end - 1, end - 2)] = 0.0;
            }
            standardize_diagonal_block(matrix, basis, size, (end - 1) as usize);
            end -= 2;
            iteration = 0;
        } else {
            if iteration >= maximum_iterations {
                return false;
            }
            let mut x = matrix[at(end, end)];
            let mut y = 0.0;
            let mut w = 0.0;
            if start < end {
                y = matrix[at(end - 1, end - 1)];
                w = matrix[at(end, end - 1)] * matrix[at(end - 1, end)];
            }
            if iteration == 10 {
                // The first exceptional shift.
                shift_sum += x;
                for index in 0..=end {
                    matrix[at(index, index)] -= x;
                }
                let scale = matrix[at(end, end - 1)].abs() + matrix[at(end - 1, end - 2)].abs();
                x = 0.75 * scale;
                y = x;
                w = -0.4375 * scale * scale;
            }
            iteration += 1;
            // Find two consecutive small subdiagonal elements to start the double step.
            let mut first = end - 2;
            let (mut p, mut q, mut r);
            loop {
                let diagonal = matrix[at(first, first)];
                r = x - diagonal;
                let s = y - diagonal;
                p = (r * s - w) / matrix[at(first + 1, first)] + matrix[at(first, first + 1)];
                q = matrix[at(first + 1, first + 1)] - diagonal - r - s;
                r = matrix[at(first + 2, first + 1)];
                let scale = p.abs() + q.abs() + r.abs();
                p /= scale;
                q /= scale;
                r /= scale;
                if first == start {
                    break;
                }
                let left = matrix[at(first, first - 1)].abs() * (q.abs() + r.abs());
                let right = epsilon
                    * (p.abs()
                        * (matrix[at(first - 1, first - 1)].abs()
                            + diagonal.abs()
                            + matrix[at(first + 1, first + 1)].abs()));
                if left < right {
                    break;
                }
                first -= 1;
            }
            for row in first + 2..=end {
                matrix[at(row, row - 2)] = 0.0;
                if row > first + 2 {
                    matrix[at(row, row - 3)] = 0.0;
                }
            }
            // The double QR step runs over the rows and columns from `first` to `end`.
            for step in first..end {
                let not_last = step != end - 1;
                if step != first {
                    p = matrix[at(step, step - 1)];
                    q = matrix[at(step + 1, step - 1)];
                    r = if not_last {
                        matrix[at(step + 2, step - 1)]
                    } else {
                        0.0
                    };
                    x = p.abs() + q.abs() + r.abs();
                    // A reflection vector of zero means that the sweep has deflated early. The
                    // block that remains is handled by the next iteration of the outer loop.
                    if x == 0.0 {
                        break;
                    }
                    p /= x;
                    q /= x;
                    r /= x;
                }
                let mut s = (p * p + q * q + r * r).sqrt();
                if p < 0.0 {
                    s = -s;
                }
                if step != first {
                    matrix[at(step, step - 1)] = -s * x;
                } else if start != first {
                    matrix[at(step, step - 1)] = -matrix[at(step, step - 1)];
                }
                p += s;
                x = p / s;
                y = q / s;
                let z = r / s;
                q /= p;
                r /= p;
                for column in step..count {
                    let mut sum = matrix[at(step, column)] + q * matrix[at(step + 1, column)];
                    if not_last {
                        sum += r * matrix[at(step + 2, column)];
                        matrix[at(step + 2, column)] -= sum * z;
                    }
                    matrix[at(step, column)] -= sum * x;
                    matrix[at(step + 1, column)] -= sum * y;
                }
                for row in 0..=end.min(step + 3) {
                    let mut sum = x * matrix[at(row, step)] + y * matrix[at(row, step + 1)];
                    if not_last {
                        sum += z * matrix[at(row, step + 2)];
                        matrix[at(row, step + 2)] -= sum * r;
                    }
                    matrix[at(row, step)] -= sum;
                    matrix[at(row, step + 1)] -= sum * q;
                }
                for row in 0..count {
                    let mut sum = x * basis[at(row, step)] + y * basis[at(row, step + 1)];
                    if not_last {
                        sum += z * basis[at(row, step + 2)];
                        basis[at(row, step + 2)] -= sum * r;
                    }
                    basis[at(row, step)] -= sum;
                    basis[at(row, step + 1)] -= sum * q;
                }
            }
        }
    }
    // The double steps leave reflection vectors below the first subdiagonal, which are zero in
    // the Schur form.
    for row in 0..size {
        for column in 0..row.saturating_sub(1) {
            matrix[row * size + column] = 0.0;
        }
    }
    true
}

/// The number of QR steps after which the Schur algorithm stops the search for one eigenvalue.
const MAXIMUM_ITERATIONS: usize = 100;

/// Return whether all elements of a block are finite.
fn is_finite_block(block: &[f64]) -> bool {
    block.iter().all(|value| value.is_finite())
}

/// Compute the left eigenvectors from the matrix of the right eigenvectors.
///
/// The left eigenvectors are the conjugates of the rows of the inverse. The function returns
/// `None` if the matrix of the right eigenvectors is singular.
fn compute_left_eigenvectors(vectors: &[Complex<f64>], size: usize) -> Option<Vec<Complex<f64>>> {
    let inverse = invert_complex_matrix(vectors, size)?;
    let mut transposed = vec![Complex::new(0.0, 0.0); size * size];
    for row in 0..size {
        for column in 0..size {
            transposed[column * size + row] = inverse[row * size + column].conj();
        }
    }
    normalize_eigenvectors(&mut transposed, size);
    Some(transposed)
}

/// The `schur` primitive, which computes the real Schur decomposition `A = Z T Z^T`.
///
/// The matrix `T` is upper quasi-triangular. Each pair of complex conjugate eigenvalues gives a
/// two by two block on the diagonal that has equal diagonal elements. The outputs are `T` and, if
/// `compute_schur_vectors` is true, the orthogonal matrix `Z`. The signs of the columns of `Z`
/// can differ from the results of other libraries. If the algorithm does not converge or the
/// matrix contains a non-finite element, all outputs for that matrix are NaN. The primitive does
/// not support the sorting of eigenvalues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Schur {
    /// If true, the primitive returns the orthogonal matrix in addition to `T`.
    pub compute_schur_vectors: bool,
}

impl Schur {
    /// Read the `compute_schur_vectors` parameter and check the unsupported parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        require_none("schur", parameters, "select_callable")?;
        let sort_eigenvalues: bool = parse_parameter(parameters, "sort_eig_vals")?;
        if sort_eigenvalues {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "The primitive `schur` does not support the parameter `sort_eig_vals` in oxijax.",
            ));
        }
        Ok(Schur {
            compute_schur_vectors: parse_parameter(parameters, "compute_schur_vectors")?,
        })
    }

    /// Return the number of outputs of the primitive.
    pub fn output_count(&self) -> usize {
        if self.compute_schur_vectors { 2 } else { 1 }
    }

    /// Decompose each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        dispatch_real!("schur", operand, |array| self.decompose_stack(array))
    }

    /// Decompose each matrix of an array and return `T` and optionally `Z`.
    fn decompose_stack<T: Real>(&self, array: &CowArray<T, IxDyn>) -> PyResult<Vec<ArrayD<T>>> {
        let mut forms = MatrixStack::from_array("schur", array)?;
        let size = require_square("schur", &forms)?;
        let mut bases = MatrixStack::zeros(&forms.batch_shape, size, size);
        for index in 0..forms.matrix_count() {
            let range = index * size * size..(index + 1) * size * size;
            let form_block = &mut forms.values[range.clone()];
            let basis_block = &mut bases.values[range];
            let mut matrix = widen_block(form_block);
            let mut factors = vec![];
            let finite = is_finite_block(&matrix);
            if finite {
                factors = reduce_to_hessenberg(&mut matrix, size);
            }
            let mut basis = form_hessenberg_basis(&matrix, &factors, size);
            // The reflection vectors below the first subdiagonal are not part of the matrix.
            for row in 0..size {
                for column in 0..row.saturating_sub(1) {
                    matrix[row * size + column] = 0.0;
                }
            }
            let converged =
                finite && compute_schur_form(&mut matrix, &mut basis, size, MAXIMUM_ITERATIONS);
            if !converged {
                matrix.fill(f64::NAN);
                basis.fill(f64::NAN);
            }
            narrow_into_block(&matrix, form_block);
            narrow_into_block(&basis, basis_block);
        }
        let mut outputs = vec![forms.into_array()];
        if self.compute_schur_vectors {
            outputs.push(bases.into_array());
        }
        Ok(outputs)
    }
}

/// Scale each column of a complex matrix to the norm 1 and rotate it so that its element with
/// the largest magnitude is real, as the LAPACK function `dgeev` does.
fn normalize_eigenvectors(vectors: &mut [Complex<f64>], size: usize) {
    for column in 0..size {
        let norm = (0..size)
            .map(|row| vectors[row * size + column].norm_sqr())
            .sum::<f64>()
            .sqrt();
        let largest = (0..size).map(|row| vectors[row * size + column]).fold(
            Complex::new(0.0, 0.0),
            |best, value| {
                if value.norm_sqr() > best.norm_sqr() {
                    value
                } else {
                    best
                }
            },
        );
        // The factor has the magnitude 1 over the norm and removes the phase of the largest element.
        let factor = largest.conj() / (largest.norm() * norm);
        for row in 0..size {
            vectors[row * size + column] *= factor;
        }
    }
}

/// Invert a complex matrix with Gauss-Jordan elimination and partial pivoting, or return `None`
/// if the matrix is singular.
fn invert_complex_matrix(matrix: &[Complex<f64>], size: usize) -> Option<Vec<Complex<f64>>> {
    let mut work = matrix.to_vec();
    let mut inverse = vec![Complex::new(0.0, 0.0); size * size];
    for diagonal in 0..size {
        inverse[diagonal * size + diagonal] = Complex::new(1.0, 0.0);
    }
    for column in 0..size {
        let pivot_row = (column..size).max_by(|&left, &right| {
            work[left * size + column]
                .norm()
                .total_cmp(&work[right * size + column].norm())
        })?;
        let pivot = work[pivot_row * size + column];
        if pivot.norm() == 0.0 {
            return None;
        }
        for offset in 0..size {
            work.swap(column * size + offset, pivot_row * size + offset);
            inverse.swap(column * size + offset, pivot_row * size + offset);
        }
        for offset in 0..size {
            work[column * size + offset] /= pivot;
            inverse[column * size + offset] /= pivot;
        }
        for row in 0..size {
            if row == column {
                continue;
            }
            let factor = work[row * size + column];
            for offset in 0..size {
                let (work_value, inverse_value) = (
                    work[column * size + offset],
                    inverse[column * size + offset],
                );
                work[row * size + offset] -= factor * work_value;
                inverse[row * size + offset] -= factor * inverse_value;
            }
        }
    }
    Some(inverse)
}

/// The eigenvalues and eigenvectors of one matrix in double precision.
struct EigenSystem {
    /// The eigenvalues.
    values: Vec<Complex<f64>>,
    /// The left eigenvectors in the columns of a row-major matrix, if requested.
    left: Option<Vec<Complex<f64>>>,
    /// The right eigenvectors in the columns of a row-major matrix, if requested.
    right: Option<Vec<Complex<f64>>>,
}

/// The `eig` primitive, which computes the eigendecomposition of general matrices.
///
/// The outputs are the eigenvalues, the left eigenvectors if `compute_left_eigenvectors` is true
/// and the right eigenvectors if `compute_right_eigenvectors` is true. The outputs have a complex
/// dtype. Each eigenvector has the norm 1, and its element with the largest magnitude is real.
/// The order of the eigenvalues and the signs of the eigenvectors can differ from the results of
/// other libraries. The left eigenvectors are the conjugate rows of the inverse of the right
/// eigenvectors, so they are not accurate for a matrix that is not diagonalizable. If the
/// algorithm does not converge or the matrix contains a non-finite element, all outputs for that
/// matrix are NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eig {
    /// If true, the primitive returns the left eigenvectors.
    pub compute_left_eigenvectors: bool,
    /// If true, the primitive returns the right eigenvectors.
    pub compute_right_eigenvectors: bool,
}

impl Eig {
    /// Read the parameters and check the unsupported parameters.
    pub fn parse(parameters: &Bound<'_, PyDict>) -> PyResult<Self> {
        require_none("eig", parameters, "implementation")?;
        Ok(Eig {
            compute_left_eigenvectors: parse_parameter(parameters, "compute_left_eigenvectors")?,
            compute_right_eigenvectors: parse_parameter(parameters, "compute_right_eigenvectors")?,
        })
    }

    /// Return the number of outputs of the primitive.
    pub fn output_count(&self) -> usize {
        1 + self.compute_left_eigenvectors as usize + self.compute_right_eigenvectors as usize
    }

    /// Decompose each matrix in the last two dimensions of the operand.
    pub fn evaluate<'r>(&self, operand: &DynValue) -> PyResult<Vec<DynValue<'r>>> {
        match operand {
            DynValue::F32(array) => self.decompose_stack(array).map(|arrays| {
                arrays
                    .into_iter()
                    .map(|a| DynValue::C64(a.into()))
                    .collect()
            }),
            DynValue::F64(array) => self.decompose_stack(array).map(|arrays| {
                arrays
                    .into_iter()
                    .map(|a| DynValue::C128(a.into()))
                    .collect()
            }),
            other => Err(unsupported_dtype_error("eig", other)),
        }
    }

    /// Decompose each matrix of an array and return the requested outputs.
    fn decompose_stack<T: Real>(
        &self,
        array: &CowArray<T, IxDyn>,
    ) -> PyResult<Vec<ArrayD<Complex<T>>>> {
        let stack = MatrixStack::from_array("eig", array)?;
        let size = require_square("eig", &stack)?;
        use_sequential_decompositions();
        let zero = Complex::new(T::zero(), T::zero());
        let count = stack.matrix_count();
        let mut values = vec![zero; count * size];
        let mut left = vec![zero; count * size * size];
        let mut right = vec![zero; count * size * size];
        for index in 0..count {
            let system = self.decompose_matrix(stack.matrix(index), size);
            let value_range = index * size..(index + 1) * size;
            let vector_range = index * size * size..(index + 1) * size * size;
            store_complex(&system.values, &mut values[value_range]);
            if let Some(vectors) = &system.left {
                store_complex(vectors, &mut left[vector_range.clone()]);
            }
            if let Some(vectors) = &system.right {
                store_complex(vectors, &mut right[vector_range]);
            }
        }
        let mut matrix_shape = stack.batch_shape.clone();
        matrix_shape.extend([size, size]);
        let mut outputs = vec![array_from_values(
            &vector_shape(&stack.batch_shape, size),
            values,
        )];
        if self.compute_left_eigenvectors {
            outputs.push(array_from_values(&matrix_shape, left));
        }
        if self.compute_right_eigenvectors {
            outputs.push(array_from_values(&matrix_shape, right));
        }
        Ok(outputs)
    }

    /// Decompose one matrix and return NaN for all outputs if the decomposition fails.
    fn decompose_matrix<T: Real>(&self, matrix: MatRef<'_, T>, size: usize) -> EigenSystem {
        let nan = Complex::new(f64::NAN, f64::NAN);
        let failure = EigenSystem {
            values: vec![nan; size],
            left: self
                .compute_left_eigenvectors
                .then(|| vec![nan; size * size]),
            right: self
                .compute_right_eigenvectors
                .then(|| vec![nan; size * size]),
        };
        let finite = (0..size).all(|row| (0..size).all(|column| matrix[(row, column)].is_finite()));
        if size == 0 || !finite {
            return if size == 0 {
                EigenSystem {
                    values: vec![],
                    left: self.compute_left_eigenvectors.then(Vec::new),
                    right: self.compute_right_eigenvectors.then(Vec::new),
                }
            } else {
                failure
            };
        }
        // The statement stays on one line so that the failure branch is not a separate line.
        #[rustfmt::skip]
        let Ok(decomposition) = matrix.eigen() else { return failure };
        let values: Vec<Complex<f64>> = (0..size)
            .map(|position| {
                let value = decomposition.S().column_vector()[position];
                Complex::new(to_double(value.re), to_double(value.im))
            })
            .collect();
        let mut vectors = Vec::with_capacity(size * size);
        for row in 0..size {
            for column in 0..size {
                let element = decomposition.U()[(row, column)];
                vectors.push(Complex::new(to_double(element.re), to_double(element.im)));
            }
        }
        let right = self.compute_right_eigenvectors.then(|| {
            let mut normalized = vectors.clone();
            normalize_eigenvectors(&mut normalized, size);
            normalized
        });
        let left = if self.compute_left_eigenvectors {
            // The statement stays on one line so that the failure branch is not a separate line.
            #[rustfmt::skip]
            let Some(left) = compute_left_eigenvectors(&vectors, size) else { return failure };
            Some(left)
        } else {
            None
        };
        EigenSystem {
            values,
            left,
            right,
        }
    }
}

/// Convert a real number to double precision.
fn to_double<T: Real>(value: T) -> f64 {
    value
        .to_f64()
        .expect("A `float32` or `float64` value converts.")
}

/// Convert double precision complex numbers to the element type and store them in a block.
fn store_complex<T: Real>(values: &[Complex<f64>], block: &mut [Complex<T>]) {
    for (destination, value) in block.iter_mut().zip(values) {
        *destination = Complex::new(
            <T as NumCast>::from(value.re).expect("A `float64` value converts."),
            <T as NumCast>::from(value.im).expect("A `float64` value converts."),
        );
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the `schur` and `eig` primitives.

    use super::*;
    use ndarray::array;
    use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};

    /// Check that a result is an error of the given exception type.
    fn assert_error<T: std::fmt::Debug, E: pyo3::type_object::PyTypeInfo>(result: PyResult<T>) {
        Python::initialize();
        Python::attach(|py| assert!(result.unwrap_err().is_instance_of::<E>(py)));
    }

    /// The standardization of a block is a rotation that gives a block in the standard form.
    #[test]
    fn standardize_block_rotates_every_kind_of_block() {
        let blocks = [
            // Upper triangular.
            [-4.0, -4.0, 0.0, -4.0],
            // Lower triangular.
            [-4.0, 0.0, -4.0, -4.0],
            // Standard form with complex eigenvalues.
            [-4.0, -4.0, 0.5, -3.5],
            [-4.0, -4.0, 0.5, -4.0],
            // Distinct real eigenvalues.
            [1.0, 2.0, 3.0, 4.0],
            // Complex eigenvalues with different diagonal elements.
            [1.0, -2.0, 3.0, 2.0],
            // Repeated real eigenvalues, with different rotated off-diagonal elements.
            [1.0, 1.0, 1e-20, 1.0],
            [-4.0, -3.5, 3.5, 3.0],
            [-4.0, -4.0, 1.0, 0.0],
            [-4.0, -2.0, 2.0, 0.0],
        ];
        for [a, b, c, d] in blocks {
            let result = standardize_block(a, b, c, d);
            let [aa, bb, cc, dd] = result.elements;
            let (cosine, sine) = (result.cosine, result.sine);
            // The block `R S R^T` with the rotation `R` must equal the original block.
            let rotated = [
                [cosine * aa - sine * cc, cosine * bb - sine * dd],
                [sine * aa + cosine * cc, sine * bb + cosine * dd],
            ];
            let restored = [
                rotated[0][0] * cosine - rotated[0][1] * sine,
                rotated[0][0] * sine + rotated[0][1] * cosine,
                rotated[1][0] * cosine - rotated[1][1] * sine,
                rotated[1][0] * sine + rotated[1][1] * cosine,
            ];
            for (restored, original) in restored.iter().zip([a, b, c, d]) {
                assert!((restored - original).abs() < 1e-9, "{a} {b} {c} {d}");
            }
            let triangular = cc == 0.0;
            let standard = aa == dd && bb * cc < 0.0;
            assert!(triangular || standard, "{a} {b} {c} {d}");
        }
    }

    /// The primitive rejects operands that are not square matrices of a real dtype.
    #[test]
    fn decompositions_check_operands() {
        let wide = DynValue::F64(array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].into_dyn().into());
        let integers = DynValue::I32(array![[1i32]].into_dyn().into());
        let complex = DynValue::C64(array![[Complex::new(1.0f32, 0.0)]].into_dyn().into());
        let schur = Schur {
            compute_schur_vectors: true,
        };
        let eig = Eig {
            compute_left_eigenvectors: true,
            compute_right_eigenvectors: true,
        };
        assert_error::<_, PyValueError>(schur.evaluate(&wide));
        assert_error::<_, PyValueError>(eig.evaluate(&wide));
        assert_error::<_, PyTypeError>(schur.evaluate(&integers));
        assert_error::<_, PyTypeError>(eig.evaluate(&integers));
        assert_error::<_, PyTypeError>(eig.evaluate(&complex));
    }

    /// The primitives reject the parameters that they do not support.
    #[test]
    fn parse_rejects_unsupported_parameters() {
        Python::initialize();
        Python::attach(|py| {
            let parameters = PyDict::new(py);
            parameters.set_item("compute_schur_vectors", false).unwrap();
            parameters.set_item("sort_eig_vals", true).unwrap();
            parameters.set_item("select_callable", py.None()).unwrap();
            let error = Schur::parse(&parameters).unwrap_err();
            assert!(error.is_instance_of::<PyNotImplementedError>(py));
            parameters.set_item("sort_eig_vals", false).unwrap();
            let schur = Schur::parse(&parameters).unwrap();
            assert_eq!(schur.output_count(), 1);
            parameters
                .set_item("compute_left_eigenvectors", true)
                .unwrap();
            parameters
                .set_item("compute_right_eigenvectors", false)
                .unwrap();
            parameters.set_item("implementation", py.None()).unwrap();
            let eig = Eig::parse(&parameters).unwrap();
            assert_eq!(eig.output_count(), 2);
            parameters.set_item("implementation", 1).unwrap();
            assert!(Eig::parse(&parameters).is_err());
        });
    }

    /// A matrix with a non-finite element gives NaN for every output.
    #[test]
    fn decompositions_return_nan_for_non_finite_matrices() {
        let matrix = DynValue::F64(array![[1.0, f64::NAN], [0.0, 1.0]].into_dyn().into());
        let schur = Schur {
            compute_schur_vectors: true,
        };
        for output in schur.evaluate(&matrix).unwrap() {
            // The statement stays on one line so that the unreachable branch is not a separate
            // line.
            #[rustfmt::skip]
            let DynValue::F64(array) = output else { unreachable!() };
            assert!(array.iter().all(|value| value.is_nan()));
        }
        let eig = Eig {
            compute_left_eigenvectors: true,
            compute_right_eigenvectors: true,
        };
        assert_eq!(eig.evaluate(&matrix).unwrap().len(), 3);
    }

    /// The iteration stops without a result if it needs more steps than the maximum.
    #[test]
    fn schur_form_reports_missing_convergence() {
        let mut matrix = vec![0.0, 1.0, 1.0, 0.0];
        let mut basis = vec![1.0, 0.0, 0.0, 1.0];
        assert!(compute_schur_form(&mut matrix, &mut basis, 2, 100));
        let mut matrix = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 7.0, 8.0];
        let mut basis = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(!compute_schur_form(&mut matrix, &mut basis, 3, 0));
    }

    /// A singular matrix has no inverse.
    #[test]
    fn singular_matrix_is_not_invertible() {
        let one = Complex::new(1.0, 0.0);
        assert!(invert_complex_matrix(&[one, one, one, one], 2).is_none());
        assert!(compute_left_eigenvectors(&[one, one, one, one], 2).is_none());
        let inverse = invert_complex_matrix(&[one, Complex::new(0.0, 0.0), one, one], 2).unwrap();
        assert_eq!(inverse[3], one);
    }
}
