use super::results::Budget;
use crate::{Amplitude, Complex64, SimError, TypedStateVector, error};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};
use std::collections::{BTreeMap, btree_map::Entry};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadoutError {
    pub qubit: usize,
    pub p_1_given_0: f64,
    pub p_0_given_1: f64,
}

pub(super) type Measurement = (usize, usize);

pub(super) struct Rng(u64);

impl Rng {
    // SplitMix64, with a separate stream starting point for each shot.
    pub fn for_shot(seed: u64, shot: usize) -> Self {
        let mut init = Self(seed.wrapping_add((shot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        Self(init.next())
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    pub fn add(&mut self, x: f64) -> f64 {
        let y = x - self.correction;
        let next = self.value + y;
        self.correction = (next - self.value) - y;
        self.value = next;
        next
    }

    pub fn get(self) -> f64 {
        self.value
    }
}

pub(super) fn valid_norm(norm: f64) -> Result<f64, SimError> {
    if norm.is_finite() && norm > 0. {
        Ok(norm)
    } else {
        Err(error("cannot sample a zero or nonfinite state"))
    }
}

pub(super) fn split<A: Amplitude>(state: &TypedStateVector<A>, qubit: usize) -> [f64; 2] {
    let mut sums = [Sum::default(); 2];
    for (i, &a) in state.data.iter().enumerate() {
        sums[(i >> qubit) & 1].add(a.as_complex64().norm_sqr());
    }
    sums.map(Sum::get)
}

pub(super) fn measure<A: Amplitude>(
    state: &mut TypedStateVector<A>,
    qubit: usize,
    rng: &mut Rng,
) -> Result<bool, SimError> {
    let [p0, p1] = split(state, qubit);
    let norm = valid_norm(p0 + p1)?;
    let outcome = p1 > 0. && rng.uniform() * norm >= p0;
    let p = if outcome { p1 } else { p0 };
    let scale = A::coefficient(Complex64::new(1. / p.sqrt(), 0.));
    for (i, a) in state.data.iter_mut().enumerate() {
        *a = if ((i >> qubit) & 1 != 0) == outcome {
            A::store(A::real_scale(scale, a.load()))
        } else {
            A::zero()
        };
    }
    Ok(outcome)
}

pub(super) fn report_bit(
    readout: &[Option<ReadoutError>],
    qubit: usize,
    bit: bool,
    rng: &mut Rng,
) -> bool {
    if let Some(err) = &readout[qubit] {
        let p = if bit {
            err.p_0_given_1
        } else {
            err.p_1_given_0
        };
        bit ^ (rng.uniform() < p)
    } else {
        bit
    }
}

pub(super) fn write_bit(word: &mut u64, index: usize, value: bool) {
    let mask = 1 << index;
    *word = (*word & !mask) | (u64::from(value) << index);
}

pub(super) fn measure_into<A: Amplitude>(
    state: &mut TypedStateVector<A>,
    (qubit, bit): Measurement,
    readout: &[Option<ReadoutError>],
    word: &mut u64,
    rng: &mut Rng,
) -> Result<(), SimError> {
    let measured = measure(state, qubit, rng)?;
    write_bit(word, bit, report_bit(readout, qubit, measured, rng));
    Ok(())
}

pub(super) fn sample_trajectory<A: Amplitude>(
    state: &TypedStateVector<A>,
    norm: f64,
    instructions: &[Measurement],
    readout: &[Option<ReadoutError>],
    word: &mut u64,
    rng: &mut Rng,
) {
    // One diagonal sample preserves all qubit correlations without writing the state.
    // Use the actual norm to allow for precision drift in the trajectory.
    let threshold = rng.uniform() * norm;
    let mut sum = Sum::default();
    let mut index = 0;
    for (i, &amplitude) in state.data.iter().enumerate() {
        let p = amplitude.as_complex64().norm_sqr();
        let total = sum.add(p);
        if p > 0. {
            index = i;
            if threshold < total {
                break;
            }
        }
    }
    for &(q, c) in instructions {
        let value = report_bit(readout, q, index >> q & 1 != 0, rng);
        write_bit(word, c, value);
    }
}

/// One final classical word per shot, in shot order.
///
/// Serialization emits fixed-width binary strings with bit zero on the right.
#[derive(Debug)]
pub struct ShotMemory {
    width: usize,
    words: Vec<u64>,
}

impl ShotMemory {
    pub fn bit_width(&self) -> usize {
        self.width
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

impl Serialize for ShotMemory {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct BitString {
            word: u64,
            width: usize,
        }

        impl Serialize for BitString {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let Self { word, width } = *self;
                serializer.collect_str(&format_args!("{word:0width$b}"))
            }
        }

        let mut seq = serializer.serialize_seq(Some(self.words.len()))?;
        for &word in &self.words {
            seq.serialize_element(&BitString {
                word,
                width: self.width,
            })?;
        }
        seq.end()
    }
}

pub(super) struct ShotResults {
    width: usize,
    values: BTreeMap<u64, u64>,
    memory: Option<ShotMemory>,
}

impl ShotResults {
    pub fn new(
        width: usize,
        memory_shots: Option<usize>,
        budget: &mut Budget,
    ) -> Result<Self, SimError> {
        let memory = if let Some(shots) = memory_shots {
            // Account for packed words and their compact JSON representation.
            let bytes = shots
                .checked_mul(size_of::<u64>() + width + 3)
                .ok_or_else(|| error("shot memory exceeds result_limit_bytes"))?;
            budget.take(bytes)?;
            let mut words = Vec::new();
            words
                .try_reserve_exact(shots)
                .map_err(|_| error("cannot allocate shot memory"))?;
            words.resize(shots, 0);
            Some(ShotMemory { width, words })
        } else {
            None
        };
        Ok(Self {
            width,
            values: BTreeMap::new(),
            memory,
        })
    }

    pub fn record(&mut self, shot: usize, word: u64, budget: &mut Budget) -> Result<(), SimError> {
        match self.values.entry(word) {
            Entry::Occupied(mut value) => *value.get_mut() += 1,
            Entry::Vacant(entry) => {
                budget.take(self.width + 128)?;
                entry.insert(1);
            }
        }
        if let Some(memory) = &mut self.memory {
            memory.words[shot] = word;
        }
        Ok(())
    }

    pub fn finish(self) -> (BTreeMap<String, u64>, Option<ShotMemory>) {
        let width = self.width;
        let counts = self
            .values
            .into_iter()
            .map(|(bits, count)| (format!("{bits:0width$b}"), count))
            .collect();
        (counts, self.memory)
    }
}

pub(super) struct TerminalSampling<'a> {
    pub instructions: &'a [Measurement],
    pub readout: &'a [Option<ReadoutError>],
    pub shots: usize,
    pub seed: u64,
    pub workspace_bytes: usize,
}

impl TerminalSampling<'_> {
    fn measured_qubits(&self) -> usize {
        self.instructions
            .iter()
            .fold(0, |mask, &(q, _)| mask | (1 << q))
    }

    fn uses_cdf(&self, qubits: usize) -> bool {
        qubits <= 16 && (size_of::<f64>() << qubits) <= self.workspace_bytes
    }

    pub(super) fn fits_workspace(&self) -> bool {
        self.uses_cdf(self.measured_qubits().count_ones() as usize)
            || self.shots <= self.workspace_bytes / size_of::<(f64, usize)>()
    }

    pub fn sample<A: Amplitude>(
        &self,
        state: &TypedStateVector<A>,
        results: &mut ShotResults,
        budget: &mut Budget,
        draw_flips: impl Fn(&mut Rng) -> usize,
    ) -> Result<(), SimError> {
        let mut measured = self.measured_qubits();
        let width = measured.count_ones() as usize;
        if self.uses_cdf(width) {
            let mut qubits = Vec::with_capacity(width);
            while measured != 0 {
                qubits.push(measured.trailing_zeros() as usize);
                measured &= measured - 1;
            }
            let mut cdf = vec![0.; 1 << width];
            if cdf.len() == state.data.len() {
                // In full-register measurement, each CDF bin is already in basis order.
                for (bin, &amplitude) in cdf.iter_mut().zip(&state.data) {
                    *bin = amplitude.as_complex64().norm_sqr();
                }
            } else {
                for (i, &amplitude) in state.data.iter().enumerate() {
                    let compact = qubits
                        .iter()
                        .enumerate()
                        .fold(0usize, |key, (pos, &q)| key | ((i >> q) & 1) << pos);
                    cdf[compact] += amplitude.as_complex64().norm_sqr();
                }
            }
            let mut total = Sum::default();
            let mut previous: f64 = 0.;
            for bin in &mut cdf {
                previous = previous.max(total.add(*bin));
                *bin = previous;
            }
            let norm = valid_norm(previous)?;
            let last = cdf.partition_point(|&p| p < norm);
            let mappings: Vec<_> = self
                .instructions
                .iter()
                .map(|&(q, c)| (q, qubits.binary_search(&q).unwrap(), c))
                .collect();
            for shot in 0..self.shots {
                let mut rng = Rng::for_shot(self.seed, shot);
                let flips = draw_flips(&mut rng);
                let threshold = rng.uniform() * norm;
                let sample = cdf.partition_point(|&p| p <= threshold).min(last);
                let mut word = 0;
                for &(q, pos, c) in &mappings {
                    let bit = ((sample >> pos) ^ (flips >> q)) & 1 != 0;
                    let value = report_bit(self.readout, q, bit, &mut rng);
                    write_bit(&mut word, c, value);
                }
                results.record(shot, word, budget)?;
            }
            return Ok(());
        }

        // Two sequential passes over the state, never another state-sized table.
        let norm = valid_norm(state.norm_sqr())?;
        if self.shots > self.workspace_bytes / size_of::<(f64, usize)>() {
            return Err(error(
                "terminal sampling thresholds exceed workspace_limit_bytes",
            ));
        }
        let mut draws: Vec<_> = (0..self.shots)
            .map(|shot| {
                let mut rng = Rng::for_shot(self.seed, shot);
                draw_flips(&mut rng);
                (rng.uniform() * norm, shot)
            })
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut draws = draws.into_iter().peekable();
        let record = |index: usize, shot| {
            let mut rng = Rng::for_shot(self.seed, shot);
            // Replay the noise and threshold draws instead of saving RNG state per shot.
            let index = index ^ draw_flips(&mut rng);
            rng.uniform();
            let mut word = 0;
            for &(q, c) in self.instructions {
                let value = report_bit(self.readout, q, index >> q & 1 != 0, &mut rng);
                write_bit(&mut word, c, value);
            }
            word
        };
        let mut sum = Sum::default();
        let mut last = 0;
        for (i, &a) in state.data.iter().enumerate() {
            let p = a.as_complex64().norm_sqr();
            if p > 0. {
                last = i;
            }
            let total = sum.add(p);
            while let Some((_, shot)) = draws.next_if(|&(threshold, _)| threshold < total) {
                results.record(shot, record(i, shot), budget)?;
            }
            if draws.peek().is_none() {
                return Ok(());
            }
        }
        // A positive final bin absorbs any rounding at the upper endpoint.
        for (_, shot) in draws {
            results.record(shot, record(last, shot), budget)?;
        }
        Ok(())
    }
}
