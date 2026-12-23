//! Vector reductions and structured statevector operations for FP32 and FP64.

use crate::KernelError;

fn wire_bit(wire: usize) -> Result<usize, KernelError> {
    let shift = u32::try_from(wire).map_err(|_| KernelError::InvalidTargets)?;
    1usize.checked_shl(shift).ok_or(KernelError::InvalidTargets)
}

fn state_mask(len: usize) -> Result<usize, KernelError> {
    if len.is_power_of_two() {
        Ok(len - 1)
    } else {
        Err(KernelError::InvalidStateLength)
    }
}

fn controlled_bases(
    len: usize,
    target: usize,
    controls: usize,
    values: usize,
) -> Result<(usize, impl Iterator<Item = usize>), KernelError> {
    let state = state_mask(len)?;
    let bit = wire_bit(target)?;
    if bit & state == 0 {
        return Err(KernelError::InvalidTargets);
    }
    if controls & !state != 0 || controls & bit != 0 || values & !controls != 0 {
        return Err(KernelError::InvalidControls);
    }
    Ok((
        bit,
        subsets(state & !(controls | bit)).map(move |base| base | values),
    ))
}

// Ascending subsets of a bit mask. Each subtraction carries across its fixed bits.
fn subsets(mask: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(0usize), move |&value| {
        (value != mask).then(|| value.wrapping_sub(mask) & mask)
    })
}

macro_rules! operations {
    ($module:ident, $complex:ty, $real:ty, $label:literal) => {
        #[doc = $label]
        pub mod $module {
            use super::{KernelError, controlled_bases, state_mask, subsets, wire_bit};
            type C = $complex;

            /// Compute the conjugating complex inner product of two vectors.
            pub fn dotc(x: &[C], y: &[C]) -> Result<C, KernelError> {
                if x.len() != y.len() {
                    return Err(KernelError::VectorLengthMismatch);
                }
                Ok(x.iter().zip(y).map(|(x, y)| x.conj() * y).sum())
            }

            /// Sum the squared magnitudes of the vector entries.
            pub fn abs2_sum(x: &[C]) -> $real {
                x.iter().map(C::norm_sqr).sum()
            }

            /// Compute the Euclidean norm with a scaled sum of squares.
            pub fn nrm2(x: &[C]) -> $real {
                let (mut scale, mut squares): ($real, $real) = (0.0, 1.0);
                for magnitude in x.iter().flat_map(|z| [z.re.abs(), z.im.abs()]) {
                    if !magnitude.is_finite() {
                        return magnitude;
                    }
                    if magnitude == 0.0 {
                        continue;
                    }
                    if magnitude > scale {
                        let ratio = scale / magnitude;
                        squares = 1.0 + squares * ratio * ratio;
                        scale = magnitude;
                    } else {
                        let ratio = magnitude / scale;
                        squares += ratio * ratio;
                    }
                }
                scale * squares.sqrt()
            }

            /// Multiply every vector entry by `alpha` in place.
            pub fn scal(alpha: C, x: &mut [C]) {
                for entry in x {
                    *entry *= alpha;
                }
            }

            /// Update `y` in place with `alpha * x + y`.
            pub fn axpy(alpha: C, x: &[C], y: &mut [C]) -> Result<(), KernelError> {
                if x.len() != y.len() {
                    return Err(KernelError::VectorLengthMismatch);
                }
                for (&x, y) in x.iter().zip(y) {
                    *y += alpha * x;
                }
                Ok(())
            }

            /// Apply a diagonal matrix. The first target is the low bit of `diagonal`.
            pub fn apply_diagonal(
                data: &mut [C],
                targets: &[usize],
                diagonal: &[C],
            ) -> Result<(), KernelError> {
                let state = state_mask(data.len())?;
                if targets.len() > state.count_ones() as usize
                    || diagonal.len() != 1 << targets.len()
                {
                    return Err(KernelError::InvalidTargets);
                }
                let mut target_mask = 0;
                for &target in targets {
                    let bit = wire_bit(target)?;
                    if bit & state == 0 || bit & target_mask != 0 {
                        return Err(KernelError::InvalidTargets);
                    }
                    target_mask |= bit;
                }
                if diagonal
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(KernelError::NonFiniteMatrix);
                }
                for (index, &factor) in diagonal.iter().enumerate() {
                    if factor == C::new(1.0, 0.0) {
                        continue;
                    }
                    let mut offset = 0;
                    for (local_bit, &target) in targets.iter().enumerate() {
                        offset |= ((index >> local_bit) & 1) << target;
                    }
                    for base in subsets(state & !target_mask) {
                        data[base | offset] *= factor;
                    }
                }
                Ok(())
            }

            /// Apply a row-major 2×2 matrix on `target` when `index & controls == values`.
            pub fn apply_controlled_1q(
                data: &mut [C],
                target: usize,
                controls: usize,
                values: usize,
                matrix: &[[C; 2]; 2],
            ) -> Result<(), KernelError> {
                let (bit, bases) = controlled_bases(data.len(), target, controls, values)?;
                if matrix
                    .iter()
                    .flatten()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(KernelError::NonFiniteMatrix);
                }
                let [[m00, m01], [m10, m11]] = *matrix;
                for low in bases {
                    let high = low | bit;
                    let (a, b) = (data[low], data[high]);
                    data[low] = m00 * a + m01 * b;
                    data[high] = m10 * a + m11 * b;
                }
                Ok(())
            }

            /// Apply a controlled X by swapping the active amplitude pairs.
            pub fn apply_controlled_x(
                data: &mut [C],
                target: usize,
                controls: usize,
                values: usize,
            ) -> Result<(), KernelError> {
                let (bit, bases) = controlled_bases(data.len(), target, controls, values)?;
                for low in bases {
                    data.swap(low, low | bit);
                }
                Ok(())
            }

            /// Exchange two wires in place by visiting the unequal-bit pairs.
            pub fn swap_wires(data: &mut [C], a: usize, b: usize) -> Result<(), KernelError> {
                let state = state_mask(data.len())?;
                let (a, b) = (wire_bit(a)?, wire_bit(b)?);
                if a == b || (a | b) & !state != 0 {
                    return Err(KernelError::InvalidTargets);
                }
                for base in subsets(state & !(a | b)) {
                    data.swap(base | a, base | b);
                }
                Ok(())
            }

            fn odd_parity(index: usize, z_mask: usize) -> bool {
                (index & z_mask).count_ones() % 2 != 0
            }

            fn pauli_transform(value: C, index: usize, z_mask: usize, phase: u32) -> C {
                let sign = 2 * u32::from(odd_parity(index, z_mask));
                match (phase + sign) % 4 {
                    0 => value,
                    1 => C::new(-value.im, value.re),
                    2 => -value,
                    _ => C::new(value.im, -value.re),
                }
            }

            /// Apply a Pauli product, where a bit in both masks denotes Y.
            pub fn apply_pauli(
                data: &mut [C],
                x_mask: usize,
                z_mask: usize,
            ) -> Result<(), KernelError> {
                let state = state_mask(data.len())?;
                if (x_mask | z_mask) & !state != 0 {
                    return Err(KernelError::InvalidTargets);
                }
                if x_mask == 0 {
                    if z_mask == 0 {
                        return Ok(());
                    }
                    let pivot = 1 << z_mask.trailing_zeros();
                    for base in subsets(state & !pivot) {
                        let index = if odd_parity(base, z_mask) {
                            base
                        } else {
                            base | pivot
                        };
                        data[index] = -data[index];
                    }
                } else {
                    let pivot = 1 << x_mask.trailing_zeros();
                    let phase = (x_mask & z_mask).count_ones();
                    for a in subsets(state & !pivot) {
                        let b = a ^ x_mask;
                        let (va, vb) = (data[a], data[b]);
                        data[a] = pauli_transform(vb, b, z_mask, phase);
                        data[b] = pauli_transform(va, a, z_mask, phase);
                    }
                }
                Ok(())
            }

            /// Compute the real expectation of the Pauli product without modifying the state.
            pub fn expectation_pauli(
                data: &[C],
                x_mask: usize,
                z_mask: usize,
            ) -> Result<$real, KernelError> {
                let state = state_mask(data.len())?;
                if (x_mask | z_mask) & !state != 0 {
                    return Err(KernelError::InvalidTargets);
                }
                if x_mask == 0 {
                    Ok(data
                        .iter()
                        .enumerate()
                        .map(|(index, z)| {
                            let magnitude = z.norm_sqr();
                            if odd_parity(index, z_mask) {
                                -magnitude
                            } else {
                                magnitude
                            }
                        })
                        .sum())
                } else {
                    let pivot = 1 << x_mask.trailing_zeros();
                    let phase = (x_mask & z_mask).count_ones();
                    Ok(2.0
                        * subsets(state & !pivot)
                            .map(|a| {
                                (data[a ^ x_mask].conj()
                                    * pauli_transform(data[a], a, z_mask, phase))
                                .re
                            })
                            .sum::<$real>())
                }
            }
        }
    };
}

operations!(
    f32,
    num_complex::Complex32,
    std::primitive::f32,
    "FP32 operations."
);
operations!(
    f64,
    num_complex::Complex64,
    std::primitive::f64,
    "FP64 operations."
);

#[cfg(test)]
mod tests {
    use super::{KernelError, f32, f64};
    use num_complex::{Complex32, Complex64 as C};

    #[test]
    fn vector_lengths_and_scaled_norm() {
        let largest = std::primitive::f32::MAX;
        assert_eq!(f32::nrm2(&[Complex32::new(largest, 0.0)]), largest);
        let one = C::new(1.0, 0.0);
        let i = C::new(0.0, 1.0);
        let mut y = [i, one];
        assert_eq!(
            f64::axpy(one, &[one], &mut y),
            Err(KernelError::VectorLengthMismatch)
        );
        assert_eq!(y, [i, one]);
        assert_eq!(f64::dotc(&[i, one], &y), Ok(C::new(2.0, 0.0)));
        f64::scal(i, &mut y);
        f64::axpy(one, &[one, -i], &mut y).unwrap();
        assert_eq!(f64::abs2_sum(&y), 0.0);
    }

    #[test]
    fn controlled_permutation_and_pauli_match_basis_action() {
        let zero = C::new(0.0, 0.0);
        let mut state = [zero; 8];
        state[0b010] = C::new(1.0, 0.0);
        assert_eq!(
            f64::apply_controlled_x(&mut state, 0, 0b001, 0),
            Err(KernelError::InvalidControls)
        );
        f64::apply_controlled_x(&mut state, 0, 0b110, 0b010).unwrap();
        f64::swap_wires(&mut state, 0, 2).unwrap();
        f64::apply_pauli(&mut state, 0b001, 0b101).unwrap();
        assert_eq!(state[..7], [zero; 7]);
        assert_eq!(state[7], C::new(0.0, -1.0));

        let root_half = std::f64::consts::FRAC_1_SQRT_2;
        let y_plus = [C::new(root_half, 0.0), C::new(0.0, root_half)];
        assert!((f64::expectation_pauli(&y_plus, 1, 1).unwrap() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn ordered_diagonal_and_controlled_matrix() {
        let zero = C::new(0.0, 0.0);
        let one = C::new(1.0, 0.0);
        let i = C::new(0.0, 1.0);
        let mut state = [zero; 8];
        state[1] = one;
        f64::apply_controlled_1q(&mut state, 1, 0b101, 0b001, &[[zero, -i], [i, zero]]).unwrap();
        f64::apply_diagonal(&mut state, &[2, 0], &[one, one, i, one]).unwrap();
        assert_eq!(state[3], -one);
        assert!(
            state
                .iter()
                .enumerate()
                .all(|(index, &v)| index == 3 || v == zero)
        );
    }
}
