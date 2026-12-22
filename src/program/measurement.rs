use super::classical::{ClassicalWord, format_word};
use super::results::Budget;
use crate::{Amplitude, Complex64, CpuExecutor, SimError, TypedStateVector, error, execution};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};
use std::collections::{BTreeMap, btree_map::Entry};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadoutError {
    pub qubit: usize,
    pub p_1_given_0: f64,
    pub p_0_given_1: f64,
}

/// A joint two-qubit assignment matrix indexed by true and reported words.
/// The first qubit occupies the low bit of each word.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrelatedReadout {
    pub qubits: [usize; 2],
    pub probabilities: [[f64; 4]; 4],
}

pub(super) struct ReadoutGroup {
    bits: [usize; 2],
    cdf: [[f64; 4]; 4],
}

impl ReadoutGroup {
    pub fn compile(
        groups: &[CorrelatedReadout],
        terminal: &[Measurement],
        independent: &[Option<ReadoutError>],
        dynamic: bool,
    ) -> Result<Vec<Self>, SimError> {
        if !groups.is_empty() && dynamic {
            return Err(error(
                "correlated readout requires terminal-only measurement",
            ));
        }
        let mut used = std::collections::BTreeSet::new();
        groups
            .iter()
            .map(|group| {
                let mut bits = [0; 2];
                for (position, &qubit) in group.qubits.iter().enumerate() {
                    let mut matches = terminal.iter().filter(|&&(q, _)| q == qubit);
                    let &(_, bit) = matches
                        .next()
                        .ok_or_else(|| error("correlated readout targets must be measured"))?;
                    if matches.next().is_some()
                        || independent[qubit].is_some()
                        || !used.insert(qubit)
                        || terminal.iter().filter(|&&(_, c)| c == bit).count() != 1
                    {
                        return Err(error(
                            "correlated readout requires exclusive qubits and classical bits",
                        ));
                    }
                    bits[position] = bit;
                }
                let mut cdf = group.probabilities;
                for row in &mut cdf {
                    let mut cumulative = 0.;
                    for probability in row.iter_mut() {
                        if !super::noise::probability(*probability) {
                            return Err(error(
                                "correlated readout probabilities must be in [0, 1]",
                            ));
                        }
                        cumulative += *probability;
                        *probability = cumulative;
                    }
                    if (cumulative - 1.).abs() > 1e-12 {
                        return Err(error("correlated readout rows must sum to one"));
                    }
                }
                Ok(Self { bits, cdf })
            })
            .collect()
    }

    pub fn apply(groups: &[Self], word: &mut ClassicalWord, rng: &mut Rng) {
        for group in groups {
            let [lo, hi] = group.bits;
            let true_word = usize::from(word.get(lo)) | (usize::from(word.get(hi)) << 1);
            let row = &group.cdf[true_word];
            let threshold = rng.uniform() * row[3];
            let index = row
                .partition_point(|&value| value <= threshold)
                .min(row.partition_point(|&value| value < row[3]));
            word.write(lo, index & 1 != 0);
            word.write(hi, index & 2 != 0);
        }
    }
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
    let stride = 1 << qubit;
    let [mut zero, mut one] = [Sum::default(); 2];
    for block in state.data.chunks_exact(2 * stride) {
        let (lo, hi) = block.split_at(stride);
        for (&a, &b) in lo.iter().zip(hi) {
            zero.add(a.as_complex64().norm_sqr());
            one.add(b.as_complex64().norm_sqr());
        }
    }
    [zero.get(), one.get()]
}

pub(super) fn collapse<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    qubit: usize,
    rng: &mut Rng,
    reset: bool,
) -> Result<bool, SimError> {
    let probabilities = split(state, qubit);
    let norm = valid_norm(probabilities[0] + probabilities[1])?;
    let outcome = draw_outcome(probabilities, norm, rng);
    apply_outcome(executor, state, qubit, reset, outcome, probabilities);
    Ok(outcome)
}

pub(super) fn draw_outcome([p0, p1]: [f64; 2], norm: f64, rng: &mut Rng) -> bool {
    p1 > 0. && rng.uniform() * norm >= p0
}

pub(super) fn apply_outcome<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    qubit: usize,
    reset: bool,
    outcome: bool,
    [p0, p1]: [f64; 2],
) {
    let p = if outcome { p1 } else { p0 };
    let scale = A::coefficient(Complex64::new(1. / p.sqrt(), 0.));
    executor.execute(state, |state, parallel| {
        if outcome {
            execution::pairs(&mut state.data, qubit, parallel, |_, a, b| {
                let value = A::store(A::real_scale(scale, b.load()));
                (*a, *b) = if reset {
                    (value, A::zero())
                } else {
                    (A::zero(), value)
                };
            });
        } else {
            execution::pairs(&mut state.data, qubit, parallel, |_, a, b| {
                *a = A::store(A::real_scale(scale, a.load()));
                *b = A::zero();
            });
        }
    });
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

pub(super) fn measure_into<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    (qubit, bit): Measurement,
    readout: &[Option<ReadoutError>],
    word: &mut ClassicalWord,
    rng: &mut Rng,
) -> Result<(), SimError> {
    let measured = collapse(executor, state, qubit, rng, false)?;
    word.write(bit, report_bit(readout, qubit, measured, rng));
    Ok(())
}

pub(super) fn sample_trajectory<A: Amplitude>(
    state: &TypedStateVector<A>,
    norm: f64,
    instructions: &[Measurement],
    readout: &[Option<ReadoutError>],
    word: &mut ClassicalWord,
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
    report_basis(instructions, readout, word, rng, index);
}

pub(super) fn report_basis(
    instructions: &[Measurement],
    readout: &[Option<ReadoutError>],
    word: &mut ClassicalWord,
    rng: &mut Rng,
    index: usize,
) {
    for &(q, c) in instructions {
        let value = report_bit(readout, q, index >> q & 1 != 0, rng);
        word.write(c, value);
    }
}

/// One final classical word per shot, in shot order.
///
/// Serialization emits fixed-width binary strings with bit zero on the right.
#[derive(Debug)]
pub struct ShotMemory {
    width: usize,
    words: Vec<u64>,
    upper: Vec<u64>,
}

impl ShotMemory {
    pub fn bit_width(&self) -> usize {
        self.width
    }

    /// The low 64 bits of each shot. For wider registers, see [Self::upper_words].
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The upper chunks for one shot, in ascending bit order from bit 64.
    pub fn upper_words(&self, shot: usize) -> Option<&[u64]> {
        if shot >= self.words.len() {
            return None;
        }
        let stride = ClassicalWord::upper_chunks(self.width);
        Some(&self.upper[shot * stride..(shot + 1) * stride])
    }
}

impl Serialize for ShotMemory {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct BitString<'a> {
            word: u64,
            width: usize,
            upper: &'a [u64],
        }

        impl Serialize for BitString<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let Self { word, width, upper } = *self;
                if upper.is_empty() {
                    serializer.collect_str(&format_args!("{word:0width$b}"))
                } else {
                    serializer.serialize_str(&format_word(width, word, upper))
                }
            }
        }

        let mut seq = serializer.serialize_seq(Some(self.words.len()))?;
        for (shot, &word) in self.words.iter().enumerate() {
            seq.serialize_element(&BitString {
                word,
                width: self.width,
                upper: self.upper_words(shot).unwrap(),
            })?;
        }
        seq.end()
    }
}

pub(super) struct ShotResults {
    width: usize,
    values: BTreeMap<u64, u64>,
    wide_values: BTreeMap<ClassicalWord, u64>,
    memory: Option<ShotMemory>,
}

impl ShotResults {
    pub fn new(
        width: usize,
        memory_shots: Option<usize>,
        budget: &mut Budget,
    ) -> Result<Self, SimError> {
        if width > 64 && width > budget.remaining() {
            return Err(error("classical register exceeds result_limit_bytes"));
        }
        let memory = if let Some(shots) = memory_shots {
            // Account for packed words and their compact JSON representation.
            let bytes = size_of::<u64>()
                .checked_add(ClassicalWord::upper_bytes(width))
                .and_then(|bytes| bytes.checked_add(width))
                .and_then(|bytes| bytes.checked_add(3))
                .and_then(|bytes| shots.checked_mul(bytes))
                .ok_or_else(|| error("shot memory exceeds result_limit_bytes"))?;
            budget.take(bytes)?;
            let upper_len = shots * ClassicalWord::upper_chunks(width);
            let mut words = Vec::new();
            let mut upper = Vec::new();
            words
                .try_reserve_exact(shots)
                .map_err(|_| error("cannot allocate shot memory"))?;
            upper
                .try_reserve_exact(upper_len)
                .map_err(|_| error("cannot allocate shot memory"))?;
            words.resize(shots, 0);
            upper.resize(upper_len, 0);
            Some(ShotMemory {
                width,
                words,
                upper,
            })
        } else {
            None
        };
        Ok(Self {
            width,
            values: BTreeMap::new(),
            wide_values: BTreeMap::new(),
            memory,
        })
    }

    pub fn record(
        &mut self,
        shot: usize,
        word: &ClassicalWord,
        budget: &mut Budget,
    ) -> Result<(), SimError> {
        if self.width <= 64 {
            match self.values.entry(word.low) {
                Entry::Occupied(mut entry) => *entry.get_mut() += 1,
                Entry::Vacant(entry) => {
                    budget.take(self.width + 128)?;
                    entry.insert(1);
                }
            }
        } else if let Some(count) = self.wide_values.get_mut(word) {
            *count += 1;
        } else {
            budget.take(
                self.width
                    .saturating_add(128)
                    .saturating_add(word.high.len() * size_of::<u64>()),
            )?;
            self.wide_values.insert(word.clone(), 1);
        }
        if let Some(memory) = &mut self.memory {
            memory.words[shot] = word.low;
            let stride = ClassicalWord::upper_chunks(self.width);
            let start = shot * stride;
            let upper = &mut memory.upper[start..start + stride];
            upper[..word.high.len()].copy_from_slice(&word.high);
        }
        Ok(())
    }

    pub fn finish(self) -> (BTreeMap<String, u64>, Option<ShotMemory>) {
        self.finish_with_count_format(false)
    }

    pub fn finish_with_count_format(
        self,
        hex_counts: bool,
    ) -> (BTreeMap<String, u64>, Option<ShotMemory>) {
        let width = self.width;
        let counts = if width <= 64 && hex_counts {
            self.values
                .into_iter()
                .map(|(bits, count)| (format!("{bits:#x}"), count))
                .collect()
        } else if width <= 64 {
            self.values
                .into_iter()
                .map(|(bits, count)| (format_word(width, bits, &[]), count))
                .collect()
        } else {
            self.wide_values
                .into_iter()
                .map(|(bits, count)| (format_word(width, bits.low, &bits.high), count))
                .collect()
        };
        (counts, self.memory)
    }
}

pub(super) struct TerminalSampling<'a> {
    pub instructions: &'a [Measurement],
    pub readout: &'a [Option<ReadoutError>],
    pub readout_groups: &'a [ReadoutGroup],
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
            let full_register = 1 << width == state.data.len();
            let mut qubits = Vec::with_capacity(width);
            while measured != 0 {
                qubits.push(measured.trailing_zeros() as usize);
                measured &= measured - 1;
            }
            let mut total = Sum::default();
            let mut previous: f64 = 0.;
            let cdf: Vec<f64> = if full_register {
                // Each amplitude contributes one CDF bin in basis order.
                state
                    .data
                    .iter()
                    .map(|&amplitude| {
                        previous = previous.max(total.add(amplitude.as_complex64().norm_sqr()));
                        previous
                    })
                    .collect()
            } else {
                let mut cdf = vec![0.; 1 << width];
                for (i, &amplitude) in state.data.iter().enumerate() {
                    let compact = qubits
                        .iter()
                        .enumerate()
                        .fold(0usize, |key, (pos, &q)| key | ((i >> q) & 1) << pos);
                    cdf[compact] += amplitude.as_complex64().norm_sqr();
                }
                for bin in &mut cdf {
                    previous = previous.max(total.add(*bin));
                    *bin = previous;
                }
                cdf
            };
            let norm = valid_norm(previous)?;
            let last = cdf.partition_point(|&p| p < norm);
            let direct = full_register
                && self.readout_groups.is_empty()
                && self
                    .instructions
                    .iter()
                    .all(|&(q, c)| q == c && self.readout[q].is_none());
            let mappings = (!direct).then(|| {
                self.instructions
                    .iter()
                    .map(|&(q, c)| (q, qubits.binary_search(&q).unwrap(), c))
                    .collect::<Vec<_>>()
            });
            for shot in 0..self.shots {
                let mut rng = Rng::for_shot(self.seed, shot);
                let flips = draw_flips(&mut rng);
                let threshold = rng.uniform() * norm;
                let sample = cdf.partition_point(|&p| p <= threshold).min(last);
                let mut word = ClassicalWord::default();
                if let Some(mappings) = &mappings {
                    for &(q, pos, c) in mappings {
                        let bit = ((sample >> pos) ^ (flips >> q)) & 1 != 0;
                        let value = report_bit(self.readout, q, bit, &mut rng);
                        word.write(c, value);
                    }
                    ReadoutGroup::apply(self.readout_groups, &mut word, &mut rng);
                } else {
                    word.low = ((sample ^ flips) & (cdf.len() - 1)) as u64;
                }
                results.record(shot, &word, budget)?;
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
            let mut word = ClassicalWord::default();
            for &(q, c) in self.instructions {
                let value = report_bit(self.readout, q, index >> q & 1 != 0, &mut rng);
                word.write(c, value);
            }
            ReadoutGroup::apply(self.readout_groups, &mut word, &mut rng);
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
                results.record(shot, &record(i, shot), budget)?;
            }
            if draws.peek().is_none() {
                return Ok(());
            }
        }
        // A positive final bin absorbs any rounding at the upper endpoint.
        for (_, shot) in draws {
            results.record(shot, &record(last, shot), budget)?;
        }
        Ok(())
    }
}
