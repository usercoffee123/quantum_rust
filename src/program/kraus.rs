use super::measurement::{Rng, Sum, valid_norm};
use crate::{Amplitude, Complex64 as Complex, SimError, TypedStateVector, error};

pub(super) type Operator = Vec<Vec<[f64; 2]>>;

pub(super) fn validate(
    targets: &[usize],
    operators: &[Operator],
    qubits: usize,
) -> Result<(), SimError> {
    if !(1..=2).contains(&targets.len())
        || targets.iter().any(|&target| target >= qubits)
        || (targets.len() == 2 && targets[0] == targets[1])
    {
        return Err(error(
            "Kraus requires one or two distinct targets inside the register",
        ));
    }
    let dim = 1 << targets.len();
    if operators.is_empty()
        || operators.iter().any(|matrix| {
            matrix.len() != dim
                || matrix.iter().any(|row| {
                    row.len() != dim || row.iter().flatten().any(|value| !value.is_finite())
                })
        })
    {
        return Err(error(
            "Kraus operators must be finite square matrices matching the targets",
        ));
    }
    for left in 0..dim {
        for right in 0..dim {
            let inner: Complex = operators
                .iter()
                .flatten()
                .map(|row| complex(row[left]).conj() * complex(row[right]))
                .sum();
            let deviation = (inner - f64::from(left == right)).norm();
            if !deviation.is_finite() || deviation > super::NORM_TOLERANCE {
                return Err(error("Kraus operators must be trace preserving"));
            }
        }
    }
    Ok(())
}

pub(super) fn apply<A: Amplitude>(
    state: &mut TypedStateVector<A>,
    targets: &[usize],
    operators: &[Operator],
    rng: &mut Rng,
) -> Result<(), SimError> {
    let outcomes = Outcomes::new(state, targets, operators)?;
    outcomes.apply(state, operators, outcomes.draw(rng));
    Ok(())
}

pub(super) struct Outcomes {
    offsets: [usize; 4],
    dim: usize,
    probabilities: Vec<Sum>,
    norm: f64,
}

impl Outcomes {
    pub fn new<A: Amplitude>(
        state: &TypedStateVector<A>,
        targets: &[usize],
        operators: &[Operator],
    ) -> Result<Self, SimError> {
        let dim = 1 << targets.len();
        let mut offsets = [0; 4];
        for (index, offset) in offsets.iter_mut().enumerate().take(dim) {
            for (bit, &target) in targets.iter().enumerate() {
                *offset |= ((index >> bit) & 1) << target;
            }
        }
        let mask = offsets[dim - 1];
        let mut probabilities = vec![Sum::default(); operators.len()];
        let mut values = [Complex::default(); 4];
        for base in (0..state.data.len()).filter(|index| index & mask == 0) {
            load(&state.data, base, &offsets[..dim], &mut values);
            for (operator, probability) in operators.iter().zip(&mut probabilities) {
                for row in operator {
                    probability.add(dot(row, &values).norm_sqr());
                }
            }
        }
        let norm = valid_norm(probabilities.iter().map(|p| p.get()).sum())?;
        Ok(Self {
            offsets,
            dim,
            probabilities,
            norm,
        })
    }

    pub fn draw(&self, rng: &mut Rng) -> usize {
        let threshold = rng.uniform() * self.norm;
        let mut cumulative = 0.;
        let mut selected = 0;
        for (index, probability) in self.probabilities.iter().map(|p| p.get()).enumerate() {
            if probability > 0. {
                selected = index;
                cumulative += probability;
                if threshold < cumulative {
                    break;
                }
            }
        }
        selected
    }

    pub fn apply<A: Amplitude>(
        &self,
        state: &mut TypedStateVector<A>,
        operators: &[Operator],
        selected: usize,
    ) {
        let offsets = &self.offsets[..self.dim];
        let mask = offsets[self.dim - 1];
        let scale = self.probabilities[selected].get().sqrt().recip();
        let mut values = [Complex::default(); 4];
        for base in (0..state.data.len()).filter(|index| index & mask == 0) {
            load(&state.data, base, offsets, &mut values);
            for (row, offset) in operators[selected].iter().zip(offsets) {
                state.data[base | offset] = A::store(A::coefficient(dot(row, &values) * scale));
            }
        }
    }
}

fn load<A: Amplitude>(data: &[A], base: usize, offsets: &[usize], values: &mut [Complex; 4]) {
    for (value, offset) in values.iter_mut().zip(offsets) {
        *value = data[base | offset].as_complex64();
    }
}

fn complex([re, im]: [f64; 2]) -> Complex {
    Complex::new(re, im)
}

fn dot(row: &[[f64; 2]], values: &[Complex; 4]) -> Complex {
    row.iter()
        .copied()
        .zip(values)
        .map(|(a, b)| complex(a) * b)
        .sum()
}
