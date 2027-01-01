use super::measurement::Sum;
use crate::{Amplitude, Complex64, SimError, TypedStateVector, error};
use base64::{Engine, encoded_len, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
};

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
    PackedStatevector,
    BinaryStatevector,
    StatevectorFile {
        path: PathBuf,
    },
    DensityMatrix {
        #[serde(default)]
        qubits: Option<Vec<usize>>,
    },
    Amplitudes {
        indices: Vec<usize>,
    },
    AmplitudesSquared {
        indices: Vec<usize>,
    },
    Probabilities {
        qubits: Vec<usize>,
    },
    Expectation {
        terms: Vec<PauliTerm>,
    },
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
    DensityMatrix(Vec<Vec<[f64; 2]>>),
    Amplitudes(Vec<[f64; 2]>),
    PackedStatevector {
        encoding: &'static str,
        data: String,
    },
    BinaryStatevector {
        encoding: &'static str,
        byte_length: usize,
        #[serde(skip)]
        bytes: Vec<u8>,
    },
    StatevectorFile {
        path: PathBuf,
        format: &'static str,
        byte_length: usize,
    },
    Samples(Vec<ResultValue>),
    Conditional(std::collections::BTreeMap<String, ResultValue>),
    Probabilities(Vec<f64>),
    Scalar(f64),
}

impl ResultValue {
    pub(super) fn update_mean(&mut self, sample: Self, count: usize) -> Result<(), SimError> {
        let update = |mean: &mut f64, value| *mean += (value - *mean) / count as f64;
        match (self, sample) {
            (Self::Scalar(mean), Self::Scalar(value)) => update(mean, value),
            (Self::Probabilities(mean), Self::Probabilities(values)) => {
                for (mean, value) in mean.iter_mut().zip(values) {
                    update(mean, value);
                }
            }
            (Self::DensityMatrix(mean), Self::DensityMatrix(values)) => {
                for (mean, values) in mean.iter_mut().flatten().zip(values.into_iter().flatten()) {
                    update(&mut mean[0], values[0]);
                    update(&mut mean[1], values[1]);
                }
            }
            _ => return Err(error("snapshot query does not support averaging")),
        }
        Ok(())
    }
}

pub(super) struct Budget(usize);

impl Budget {
    pub fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    pub fn remaining(&self) -> usize {
        self.0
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
    pub(super) fn supports_average(&self) -> bool {
        matches!(
            self,
            Self::DensityMatrix { .. }
                | Self::Probabilities { .. }
                | Self::AmplitudesSquared { .. }
                | Self::Expectation { .. }
                | Self::NormSquared
        )
    }

    pub(super) fn is_density_matrix(&self) -> bool {
        matches!(self, Self::DensityMatrix { .. })
    }

    pub(super) fn validate(&self, n: usize) -> Result<(), SimError> {
        match self {
            Self::Amplitudes { indices } | Self::AmplitudesSquared { indices }
                if indices.iter().any(|&i| i >= 1 << n) =>
            {
                Err(error("amplitude index outside state"))
            }
            Self::Probabilities { qubits }
            | Self::DensityMatrix {
                qubits: Some(qubits),
            } => {
                let mut seen = 0usize;
                for &q in qubits {
                    if q >= n || seen & (1 << q) != 0 {
                        return Err(error(
                            "query qubits must be distinct and within the register",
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
            Self::DensityMatrix { qubits } => pure_density(state, qubits.as_deref(), budget)?,
            Self::Statevector => {
                budget.take(state.data.len().saturating_mul(96))?;
                ResultValue::Amplitudes(state.data.iter().copied().map(pair).collect())
            }
            Self::PackedStatevector => packed_statevector(state, budget)?,
            Self::BinaryStatevector => {
                let byte_length = state
                    .data
                    .len()
                    .checked_mul(2 * size_of::<f64>())
                    .ok_or_else(|| error("binary statevector size overflows address space"))?;
                budget.take(byte_length)?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(byte_length)
                    .map_err(|err| error(format!("cannot allocate binary statevector: {err}")))?;
                for &amplitude in &state.data {
                    let z = amplitude.as_complex64();
                    bytes.extend_from_slice(&z.re.to_le_bytes());
                    bytes.extend_from_slice(&z.im.to_le_bytes());
                }
                ResultValue::BinaryStatevector {
                    encoding: "complex_f64_le",
                    byte_length,
                    bytes,
                }
            }
            Self::StatevectorFile { path } => {
                let byte_length = state
                    .data
                    .len()
                    .checked_mul(16)
                    .ok_or_else(|| error("statevector file size overflows address space"))?;
                budget.take(byte_length)?;
                let file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)
                    .map_err(|err| {
                        error(format!(
                            "cannot create statevector file {}: {err}",
                            path.display()
                        ))
                    })?;
                let written = (|| -> std::io::Result<()> {
                    let mut file = BufWriter::new(file);
                    for &amplitude in &state.data {
                        let z = amplitude.as_complex64();
                        file.write_all(&z.re.to_le_bytes())?;
                        file.write_all(&z.im.to_le_bytes())?;
                    }
                    file.flush()
                })();
                if let Err(err) = written {
                    let _ = std::fs::remove_file(path);
                    return Err(error(format!(
                        "cannot write statevector file {}: {err}",
                        path.display()
                    )));
                }
                ResultValue::StatevectorFile {
                    path: path.clone(),
                    format: "complex-f64-le",
                    byte_length,
                }
            }
            Self::Amplitudes { indices } => {
                budget.take(indices.len().saturating_mul(96))?;
                ResultValue::Amplitudes(indices.iter().map(|&i| pair(state.data[i])).collect())
            }
            Self::AmplitudesSquared { indices } => {
                budget.take(indices.len().saturating_mul(32))?;
                ResultValue::Probabilities(
                    indices
                        .iter()
                        .map(|&i| state.data[i].as_complex64().norm_sqr())
                        .collect(),
                )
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

fn scatter(index: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &q)| bits | (index >> i & 1) << q)
}

fn pure_density<A: Amplitude>(
    state: &TypedStateVector<A>,
    qubits: Option<&[usize]>,
    budget: &mut Budget,
) -> Result<ResultValue, SimError> {
    let size = qubits.map_or(state.data.len(), |qubits| 1 << qubits.len());
    budget.take(
        size.saturating_mul(size)
            .saturating_mul(96)
            .saturating_add(size.saturating_mul(24)),
    )?;
    let index = |position| qubits.map_or(position, |qubits| scatter(position, qubits));
    let trace_mask = (state.data.len() - 1) ^ index(size - 1);
    let mut result = Vec::with_capacity(size);
    for row in 0..size {
        let row = index(row);
        let mut output = Vec::with_capacity(size);
        for column in 0..size {
            let column = index(column);
            let mut value = Complex64::ZERO;
            let mut outside = trace_mask;
            loop {
                value += state.data[row | outside].as_complex64()
                    * state.data[column | outside].as_complex64().conj();
                if outside == 0 {
                    break;
                }
                // Trace over all assignments of the omitted physical qubits.
                outside = (outside - 1) & trace_mask;
            }
            output.push([value.re, value.im]);
        }
        result.push(output);
    }
    Ok(ResultValue::DensityMatrix(result))
}

fn packed_statevector<A: Amplitude>(
    state: &TypedStateVector<A>,
    budget: &mut Budget,
) -> Result<ResultValue, SimError> {
    const AMPLITUDE_BYTES: usize = 2 * size_of::<f64>();
    const CHUNK_AMPLITUDES: usize = 192; // A multiple of three avoids intermediate base64 padding.
    let capacity = state
        .data
        .len()
        .checked_mul(AMPLITUDE_BYTES)
        .and_then(|bytes| encoded_len(bytes, true))
        .ok_or_else(|| error("packed statevector size overflows address space"))?;
    budget.take(capacity)?;

    let mut data = String::new();
    data.try_reserve_exact(capacity)
        .map_err(|err| error(format!("cannot allocate packed statevector: {err}")))?;
    let mut bytes = [0; CHUNK_AMPLITUDES * AMPLITUDE_BYTES];
    for chunk in state.data.chunks(CHUNK_AMPLITUDES) {
        let (slots, _) = bytes.as_chunks_mut::<AMPLITUDE_BYTES>();
        for (&amplitude, packed) in chunk.iter().zip(slots) {
            let z = amplitude.as_complex64();
            let (real, imaginary) = packed.split_at_mut(size_of::<f64>());
            real.copy_from_slice(&z.re.to_le_bytes());
            imaginary.copy_from_slice(&z.im.to_le_bytes());
        }
        STANDARD.encode_string(&bytes[..chunk.len() * AMPLITUDE_BYTES], &mut data);
    }
    Ok(ResultValue::PackedStatevector {
        encoding: "complex_f64_le_base64",
        data,
    })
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
        let mut terms = self.0.as_slice();
        while let Some((first, rest)) = terms.split_first() {
            if first.flip != 0 {
                if let Some((second, tail)) = rest.split_first()
                    && second.flip == first.flip
                {
                    let pair = [first, second];
                    for (term, value) in pair.into_iter().zip(paired_expectations(pair, state)) {
                        total.add(term.weight * (value / norm));
                    }
                    terms = tail;
                } else {
                    total.add(first.weight * (first.expectation(state) / norm));
                    terms = rest;
                }
                continue;
            }
            let end = rest
                .iter()
                .position(|term| term.flip != 0)
                .map_or(terms.len(), |i| i + 1);
            let (mut diagonal, remaining) = terms.split_at(end);
            // Reuse one amplitude probability for a small group of diagonal terms.
            // Each term retains its own compensated sum in the original basis order,
            // and terms are weighted and combined in the original input order.
            while let Some((group, tail)) = diagonal.split_first_chunk::<8>() {
                diagonal_expectations(group, state, norm, &mut total);
                diagonal = tail;
            }
            for term in diagonal {
                let mut sum = Sum::default();
                for (i, &a) in state.data.iter().enumerate() {
                    sum.add(signed_probability(
                        i,
                        term.sign,
                        a.as_complex64().norm_sqr(),
                    ));
                }
                total.add(term.weight * (sum.get() / norm));
            }
            terms = remaining;
        }
        if total.get().is_finite() {
            Ok(total.get())
        } else {
            Err(error("Pauli expectation overflows"))
        }
    }
}

#[inline]
fn signed_probability(index: usize, sign: usize, probability: f64) -> f64 {
    let parity = (index & sign).count_ones() as u64 & 1;
    f64::from_bits(probability.to_bits() ^ (parity << 63))
}

fn diagonal_expectations<A: Amplitude, const N: usize>(
    terms: &[PauliMask; N],
    state: &TypedStateVector<A>,
    norm: f64,
    total: &mut Sum,
) {
    let mut sums = [Sum::default(); N];
    let signs = terms.each_ref().map(|term| term.sign);
    for (i, &a) in state.data.iter().enumerate() {
        let probability = a.as_complex64().norm_sqr();
        for (sum, sign) in sums.iter_mut().zip(signs) {
            sum.add(signed_probability(i, sign, probability));
        }
    }
    for (term, sum) in terms.iter().zip(sums) {
        total.add(term.weight * (sum.get() / norm));
    }
}

fn paired_expectations<A: Amplitude>(
    terms: [&PauliMask; 2],
    state: &TypedStateVector<A>,
) -> [f64; 2] {
    let [first, second] = terms;
    let [mut left, mut right] = [Sum::default(); 2];
    for (index, &value) in state.data.iter().enumerate() {
        let a = value.as_complex64();
        let b = state.data[index ^ first.flip].as_complex64().conj();
        left.add(signed_probability(
            index,
            first.sign,
            (b * first.phase * a).re,
        ));
        right.add(signed_probability(
            index,
            second.sign,
            (b * second.phase * a).re,
        ));
    }
    [left.get(), right.get()]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Complex16, Complex32};

    fn scalar_reference<A: Amplitude>(
        observable: &Observable,
        state: &TypedStateVector<A>,
        norm: f64,
    ) -> f64 {
        let mut total = Sum::default();
        for term in &observable.0 {
            total.add(term.weight * (term.expectation(state) / norm));
        }
        total.get()
    }

    fn diagonal_reductions_match_reference<A: Amplitude>() {
        let n = 6;
        let mut state = TypedStateVector::<A>::with_memory_limit(n, 4096).unwrap();
        for (i, value) in state.data.iter_mut().enumerate() {
            let phase = 0.71 * i as f64;
            let radius = ((i * 17) % 41) as f64 / 127.0;
            *value = A::store(A::coefficient(Complex64::from_polar(radius, phase)));
        }
        let mut terms: Vec<_> = (0..19)
            .map(|j| {
                let mask = j * 23 % (1 << n);
                PauliTerm {
                    pauli: (0..n)
                        .rev()
                        .map(|q| if mask & (1 << q) != 0 { 'Z' } else { 'I' })
                        .collect(),
                    weight: if j % 3 == 1 { -0.25 } else { 0.125 } / (j + 1) as f64,
                }
            })
            .collect();
        for mixed in [false, true] {
            if mixed {
                // Two batched diagonal runs separated by a Y/X-containing term.
                terms[9].pauli = "ZIYXIZ".into();
            }
            let observable = Observable::new(&terms);
            for norm in [1.0, state.norm_sqr()] {
                let actual = observable.evaluate(&state, norm).unwrap();
                let expected = scalar_reference(&observable, &state, norm);
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn grouped_diagonal_terms_preserve_compensation_in_all_precisions() {
        diagonal_reductions_match_reference::<Complex64>();
        diagonal_reductions_match_reference::<Complex32>();
        diagonal_reductions_match_reference::<Complex16>();
    }

    #[test]
    fn grouped_diagonal_terms_preserve_weight_order_and_overflow() {
        let state = TypedStateVector::<Complex64>::with_memory_limit(1, 64).unwrap();
        let mut terms = vec![
            PauliTerm {
                pauli: "Z".into(),
                weight: 0.0
            };
            8
        ];
        terms[0].weight = f64::MAX;
        terms[3].weight = -f64::MAX;
        terms[6].weight = 0.625;
        assert_eq!(
            Observable::new(&terms).evaluate(&state, 1.0).unwrap(),
            0.625
        );

        terms[3].weight = f64::MAX;
        assert!(Observable::new(&terms).evaluate(&state, 1.0).is_err());
    }
}
