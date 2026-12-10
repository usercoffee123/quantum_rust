use super::measurement::Sum;
use crate::{Amplitude, Complex64, SimError, TypedStateVector, error};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultRequest {
    pub label: String,
    pub query: Query,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Query {
    Statevector,
    Amplitudes { indices: Vec<usize> },
    Probabilities { qubits: Vec<usize> },
    Expectation { terms: Vec<PauliTerm> },
    NormSquared,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliTerm {
    pub pauli: String,
    #[serde(default = "one")]
    pub weight: f64,
}

/// A weighted Pauli observable evaluated before trailing measurements on each trajectory.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EstimateRequest {
    pub label: String,
    pub terms: Vec<PauliTerm>,
}

/// The sample mean and standard error across trajectories, not measurement outcomes.
#[derive(Debug, Serialize)]
pub struct Estimate {
    pub mean: f64,
    /// `None` for fewer than two shots.
    pub standard_error: Option<f64>,
    pub samples: usize,
}

pub(super) struct Observable(Vec<PauliMask>);

#[derive(Default)]
pub(super) struct Moments {
    samples: usize,
    mean: f64,
    m2: f64,
}

impl Moments {
    pub fn push(&mut self, value: f64) -> Result<(), SimError> {
        self.samples += 1;
        // Handle the first value separately so even a very large finite constant is valid.
        if self.samples == 1 {
            self.mean = value;
        } else {
            let delta = value - self.mean;
            self.mean += delta / self.samples as f64;
            self.m2 += delta * (value - self.mean);
        }
        if self.mean.is_finite() && self.m2.is_finite() {
            Ok(())
        } else {
            Err(error("Pauli estimate statistics overflow"))
        }
    }

    pub fn finish(self, samples: usize) -> Estimate {
        // Ideal programs evaluate once because all their trajectories would be identical.
        let standard_error =
            (samples > 1).then(|| (self.m2.max(0.) / (samples - 1) as f64 / samples as f64).sqrt());
        Estimate {
            mean: self.mean,
            standard_error,
            samples,
        }
    }
}

fn one() -> f64 {
    1.
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum ResultValue {
    Amplitudes(Vec<[f64; 2]>),
    Probabilities(Vec<f64>),
    Scalar(f64),
}

pub(super) struct Budget(usize);

impl Budget {
    pub fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    pub fn take(&mut self, bytes: usize) -> Result<(), SimError> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(|| error("requested results exceed result_limit_bytes"))?;
        Ok(())
    }
}

impl Query {
    pub(super) fn validate(&self, n: usize) -> Result<(), SimError> {
        match self {
            Self::Amplitudes { indices } if indices.iter().any(|&i| i >= 1 << n) => {
                Err(error("amplitude index outside state"))
            }
            Self::Probabilities { qubits } => {
                let mut seen = 0usize;
                for &q in qubits {
                    if q >= n || seen & (1 << q) != 0 {
                        return Err(error(
                            "probability qubits must be distinct and within the register",
                        ));
                    }
                    seen |= 1 << q;
                }
                Ok(())
            }
            Self::Expectation { terms } => Observable::validate(terms, n),
            _ => Ok(()),
        }
    }

    pub(super) fn evaluate<A: Amplitude>(
        &self,
        state: &TypedStateVector<A>,
        budget: &mut Budget,
    ) -> Result<ResultValue, SimError> {
        let pair = |a: A| {
            let c = a.as_complex64();
            [c.re, c.im]
        };
        // Charge conservative per-element estimates before allocating output.
        let value = match self {
            Self::Statevector => {
                budget.take(state.data.len().saturating_mul(96))?;
                ResultValue::Amplitudes(state.data.iter().copied().map(pair).collect())
            }
            Self::Amplitudes { indices } => {
                budget.take(indices.len().saturating_mul(96))?;
                ResultValue::Amplitudes(indices.iter().map(|&i| pair(state.data[i])).collect())
            }
            Self::Probabilities { qubits } => {
                let size = 1usize << qubits.len();
                budget.take(size.saturating_mul(32))?;
                let mut probabilities = vec![0.; size];
                for (i, a) in state.data.iter().enumerate() {
                    let j = qubits
                        .iter()
                        .enumerate()
                        .fold(0usize, |index, (pos, &q)| index | (((i >> q) & 1) << pos));
                    probabilities[j] += a.as_complex64().norm_sqr();
                }
                ResultValue::Probabilities(probabilities)
            }
            Self::Expectation { terms } => {
                budget.take(32)?;
                ResultValue::Scalar(Observable::new(terms).evaluate(state, 1.)?)
            }
            Self::NormSquared => {
                budget.take(32)?;
                ResultValue::Scalar(state.norm_sqr())
            }
        };
        Ok(value)
    }
}

impl Observable {
    pub fn validate(terms: &[PauliTerm], n: usize) -> Result<(), SimError> {
        if terms.iter().any(|t| {
            !t.weight.is_finite()
                || t.pauli.len() != n
                || !t
                    .pauli
                    .bytes()
                    .all(|c| matches!(c, b'I' | b'X' | b'Y' | b'Z'))
        }) {
            return Err(error(
                "Pauli terms require finite weights and one I, X, Y, or Z per qubit",
            ));
        }
        Ok(())
    }

    pub fn new(terms: &[PauliTerm]) -> Self {
        Self(terms.iter().map(PauliMask::new).collect())
    }

    pub fn evaluate<A: Amplitude>(
        &self,
        state: &TypedStateVector<A>,
        norm: f64,
    ) -> Result<f64, SimError> {
        let mut total = Sum::default();
        for term in &self.0 {
            total.add(term.weight * (term.expectation(state) / norm));
        }
        if total.get().is_finite() {
            Ok(total.get())
        } else {
            Err(error("Pauli expectation overflows"))
        }
    }
}

struct PauliMask {
    flip: usize,
    sign: usize,
    phase: Complex64,
    weight: f64,
}

impl PauliMask {
    fn new(term: &PauliTerm) -> Self {
        let mut flip = 0;
        let mut sign = 0;
        let mut num_y = 0;
        // The rightmost character is qubit zero, as in Qiskit Pauli labels.
        for (i, c) in term.pauli.bytes().rev().enumerate() {
            if matches!(c, b'X' | b'Y') {
                flip |= 1 << i;
            }
            if matches!(c, b'Y' | b'Z') {
                sign |= 1 << i;
            }
            num_y += usize::from(c == b'Y');
        }
        let phase = [
            Complex64::new(1., 0.),
            Complex64::new(0., 1.),
            Complex64::new(-1., 0.),
            Complex64::new(0., -1.),
        ][num_y & 3];
        Self {
            flip,
            sign,
            phase,
            weight: term.weight,
        }
    }

    fn expectation<A: Amplitude>(&self, state: &TypedStateVector<A>) -> f64 {
        let mut total = Sum::default();
        for (i, &a) in state.data.iter().enumerate() {
            let b = state.data[i ^ self.flip].as_complex64();
            let v = (b.conj() * self.phase * a.as_complex64()).re;
            total.add(if (i & self.sign).count_ones() & 1 == 0 {
                v
            } else {
                -v
            });
        }
        total.get()
    }
}
