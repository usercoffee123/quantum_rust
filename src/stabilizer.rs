//! Packed tableau for Clifford circuits with computational-basis measurement.
//!
//! A caller can use a measurement result for classical feedback or reset a
//! qubit while retaining the rest of the tableau. Reuse the allocation between
//! shots with [`StabilizerState::reset`].
//!
//! ```
//! use qiskit_rust::{Gate, stabilizer::StabilizerState};
//!
//! let mut state = StabilizerState::new(2)?;
//! state.apply(&Gate::H { target: 0 })?;
//! state.apply(&Gate::Cx { control: 0, target: 1 })?;
//! // Choose the one branch for this example. A sampler supplies a fair bit.
//! assert!(state.measure_z(0, || true)?);
//! assert!(state.measure_z(1, || unreachable!())?);
//! # Ok::<(), qiskit_rust::SimError>(())
//! ```

use crate::{Gate, SimError, error};

pub(crate) fn validate_gate(gate: &Gate) -> Result<(), SimError> {
    match gate {
        Gate::H { .. }
        | Gate::X { .. }
        | Gate::Y { .. }
        | Gate::Z { .. }
        | Gate::S { .. }
        | Gate::Cx { .. }
        | Gate::Cz { .. } => Ok(()),
        _ => Err(error("gate is outside the supported stabilizer basis")),
    }
}

/// A pure stabilizer state with one destabilizer and stabilizer row per qubit.
///
/// Gates support H, X, Y, Z, S, CX, and CZ. Measurements and resets take a
/// caller-supplied random bit, which is requested only for a random outcome.
pub struct StabilizerState {
    qubits: usize,
    words: usize,
    row_words: usize,
    data: Vec<u64>,
}

enum RowUpdate {
    Multiply { destination: usize, source: usize },
    Copy { destination: usize, source: usize },
    Clear(usize),
    Random(usize),
}

pub(crate) struct TerminalBit {
    sign: bool,
    mask: u64,
    fresh: u64,
}

impl TerminalBit {
    pub(crate) fn sample(&self, draws: &mut u64, random_bit: impl FnOnce() -> bool) -> bool {
        if self.fresh != 0 && random_bit() {
            *draws |= self.fresh;
        }
        self.sign ^ ((self.mask & *draws).count_ones() & 1 != 0)
    }
}

impl StabilizerState {
    pub fn new(qubits: usize) -> Result<Self, SimError> {
        Self::with_memory_limit(qubits, 256 << 20)
    }

    fn tableau_words(qubits: usize) -> Result<usize, SimError> {
        let row_words = 2 * qubits.div_ceil(u64::BITS as usize) + 1;
        // The last row is scratch space for deterministic measurements.
        let rows = qubits
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| error("tableau row count overflows address space"))?;
        rows.checked_mul(row_words)
            .ok_or_else(|| error("tableau size overflows address space"))
    }

    pub(crate) fn fits_memory(qubits: usize, limit: usize) -> bool {
        Self::tableau_words(qubits).is_ok_and(|len| len <= limit / size_of::<u64>())
    }

    pub fn with_memory_limit(qubits: usize, limit: usize) -> Result<Self, SimError> {
        let words = qubits.div_ceil(u64::BITS as usize);
        let row_words = 2 * words + 1;
        let len = Self::tableau_words(qubits)?;
        if len > limit / size_of::<u64>() {
            return Err(error("tableau exceeds memory limit"));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|e| error(format!("tableau allocation failed: {e}")))?;
        data.resize(len, 0);
        let mut state = Self {
            qubits,
            words,
            row_words,
            data,
        };
        state.reset();
        Ok(state)
    }

    pub fn num_qubits(&self) -> usize {
        self.qubits
    }

    pub fn state_bytes(&self) -> usize {
        self.data.len() * size_of::<u64>()
    }

    /// Restore the entire register to zero in its existing buffer.
    pub fn reset(&mut self) {
        self.data.fill(0);
        for qubit in 0..self.qubits {
            let (word, bit) = location(qubit);
            self.row_mut(qubit)[word] = bit;
            let z = self.words + word;
            self.row_mut(self.qubits + qubit)[z] = bit;
        }
    }

    /// Apply a supported Clifford gate. Invalid gates leave the tableau untouched.
    pub fn apply(&mut self, gate: &Gate) -> Result<(), SimError> {
        let target = self.wire(gate.target())?;
        match *gate {
            Gate::H { .. } => self.h(target),
            Gate::S { .. } => self.s(target),
            Gate::X { .. } => self.pauli(target, false, true),
            Gate::Y { .. } => self.pauli(target, true, true),
            Gate::Z { .. } => self.pauli(target, true, false),
            Gate::Cx { control, .. } | Gate::Cz { control, .. } => {
                let control = self.wire(control)?;
                if control == target {
                    return Err(error("invalid control qubit"));
                }
                if matches!(gate, Gate::Cz { .. }) {
                    self.h(target);
                    self.cx(control, target);
                    self.h(target);
                } else {
                    self.cx(control, target);
                }
            }
            _ => return Err(error("gate is outside the supported stabilizer basis")),
        }
        Ok(())
    }

    /// Compute the expectation of a Pauli word in Qiskit bit order.
    pub fn expectation_pauli(&mut self, label: &str) -> Result<f64, SimError> {
        if label.len() != self.qubits {
            return Err(error("Pauli word width differs from the register"));
        }
        let mut pauli = vec![0; self.row_words];
        let mut phase = 0;
        for (wire, factor) in label.bytes().rev().enumerate() {
            let (x, z) = match factor {
                b'I' => (false, false),
                b'X' => (true, false),
                b'Y' => (true, true),
                b'Z' => (false, true),
                _ => return Err(error("invalid Pauli factor")),
            };
            let (index, bit) = location(wire);
            if x {
                pauli[index] |= bit;
            }
            if z {
                pauli[self.words + index] |= bit;
            }
            phase += u64::from(x && z);
        }
        let words = self.words;
        let anti_commutes = |row: &[u64]| {
            let mut parity = 0;
            for i in 0..words {
                parity ^= (row[i] & pauli[words + i]) ^ (row[words + i] & pauli[i]);
            }
            parity.count_ones() & 1 != 0
        };
        let scratch = 2 * self.qubits;
        if (self.qubits..scratch).any(|row| anti_commutes(self.row(row))) {
            return Ok(0.);
        }

        // The symplectic dual (the destabilizer rows) identifies the
        // stabilizer-generator product representing the commuting Pauli.
        self.row_mut(scratch).fill(0);
        for row in 0..self.qubits {
            if anti_commutes(self.row(row)) {
                self.multiply_row(scratch, row + self.qubits);
            }
        }
        debug_assert_eq!(self.row(scratch)[..2 * words], pauli[..2 * words]);
        Ok(if self.row(scratch)[2 * words] == phase & 3 {
            1.
        } else {
            -1.
        })
    }

    /// Measure a qubit in the computational basis and collapse the tableau.
    pub fn measure_z(
        &mut self,
        qubit: usize,
        random_bit: impl FnOnce() -> bool,
    ) -> Result<bool, SimError> {
        self.measure_z_traced(qubit, random_bit, |_| {})
    }

    fn measure_z_traced(
        &mut self,
        qubit: usize,
        random_bit: impl FnOnce() -> bool,
        mut update: impl FnMut(RowUpdate),
    ) -> Result<bool, SimError> {
        let (x, bit) = self.wire(qubit)?;
        let rows = 2 * self.qubits;
        if let Some(pivot) = (self.qubits..rows).find(|&row| self.row(row)[x] & bit != 0) {
            let outcome = random_bit();
            let partner = pivot - self.qubits;
            for row in 0..rows {
                if row != pivot && row != partner && self.row(row)[x] & bit != 0 {
                    self.multiply_row(row, pivot);
                    update(RowUpdate::Multiply {
                        destination: row,
                        source: pivot,
                    });
                }
            }
            let width = self.row_words;
            self.data
                .copy_within(pivot * width..(pivot + 1) * width, partner * width);
            update(RowUpdate::Copy {
                destination: partner,
                source: pivot,
            });
            let words = self.words;
            let row = self.row_mut(pivot);
            row.fill(0);
            row[words + x] = bit;
            row[2 * words] = 2 * u64::from(outcome);
            update(RowUpdate::Random(pivot));
            Ok(outcome)
        } else {
            // The matching destabilizers select the stabilizers whose product is Z.
            self.row_mut(rows).fill(0);
            update(RowUpdate::Clear(rows));
            for row in 0..self.qubits {
                if self.row(row)[x] & bit != 0 {
                    self.multiply_row(rows, row + self.qubits);
                    update(RowUpdate::Multiply {
                        destination: rows,
                        source: row + self.qubits,
                    });
                }
            }
            Ok(self.row(rows)[2 * self.words] == 2)
        }
    }

    // Clifford terminal measurements have outcome-independent tableau operators.
    // Only their signs depend on previous random measurements, by XOR.
    pub(crate) fn terminal_plan(
        &mut self,
        qubits: impl ExactSizeIterator<Item = usize>,
        workspace: usize,
    ) -> Result<Option<Vec<TerminalBit>>, SimError> {
        let rows = 2 * self.qubits + 1;
        if rows
            .saturating_mul(size_of::<u64>())
            .saturating_add(qubits.len().saturating_mul(size_of::<TerminalBit>()))
            > workspace
        {
            return Ok(None);
        }
        let mut expressions = vec![0; rows];
        let mut instructions = Vec::with_capacity(qubits.len());
        let mut used = 0;
        for qubit in qubits {
            let mut fresh = None;
            let sign = self.measure_z_traced(
                qubit,
                || false,
                |update| match update {
                    RowUpdate::Multiply {
                        destination,
                        source,
                    } => {
                        expressions[destination] ^= expressions[source];
                    }
                    RowUpdate::Copy {
                        destination,
                        source,
                    } => {
                        expressions[destination] = expressions[source];
                    }
                    RowUpdate::Clear(row) => expressions[row] = 0,
                    RowUpdate::Random(row) => {
                        fresh = 1u64.checked_shl(used);
                        expressions[row] = fresh.unwrap_or_default();
                        used += 1;
                    }
                },
            )?;
            if used > u64::BITS {
                return Ok(None);
            }
            let mask = fresh.unwrap_or(expressions[rows - 1]);
            instructions.push(TerminalBit {
                sign,
                mask,
                fresh: fresh.unwrap_or_default(),
            });
        }
        Ok(Some(instructions))
    }

    /// Reset a qubit to zero, collapsing any entanglement with other qubits.
    pub fn reset_qubit(
        &mut self,
        qubit: usize,
        random_bit: impl FnOnce() -> bool,
    ) -> Result<(), SimError> {
        if self.measure_z(qubit, random_bit)? {
            self.pauli(location(qubit), false, true);
        }
        Ok(())
    }

    fn wire(&self, qubit: usize) -> Result<(usize, u64), SimError> {
        if qubit >= self.qubits {
            return Err(error("qubit outside register"));
        }
        Ok(location(qubit))
    }

    fn row(&self, row: usize) -> &[u64] {
        &self.data[row * self.row_words..(row + 1) * self.row_words]
    }

    fn row_mut(&mut self, row: usize) -> &mut [u64] {
        &mut self.data[row * self.row_words..(row + 1) * self.row_words]
    }

    fn h(&mut self, (word, bit): (usize, u64)) {
        let z = self.words + word;
        for row in self
            .data
            .chunks_exact_mut(self.row_words)
            .take(2 * self.qubits)
        {
            let switch = (row[word] ^ row[z]) & bit;
            row[2 * self.words] ^= 2 * u64::from(row[word] & row[z] & bit != 0);
            row[word] ^= switch;
            row[z] ^= switch;
        }
    }

    fn s(&mut self, (word, bit): (usize, u64)) {
        let z = self.words + word;
        for row in self
            .data
            .chunks_exact_mut(self.row_words)
            .take(2 * self.qubits)
        {
            let x = row[word] & bit;
            row[z] ^= x;
            row[2 * self.words] = (row[2 * self.words] + u64::from(x != 0)) & 3;
        }
    }

    fn pauli(&mut self, (word, bit): (usize, u64), test_x: bool, test_z: bool) {
        let z = self.words + word;
        for row in self
            .data
            .chunks_exact_mut(self.row_words)
            .take(2 * self.qubits)
        {
            let odd = (test_x && row[word] & bit != 0) ^ (test_z && row[z] & bit != 0);
            row[2 * self.words] ^= 2 * u64::from(odd);
        }
    }

    fn cx(&mut self, (cw, cb): (usize, u64), (tw, tb): (usize, u64)) {
        // Conjugation maps X control to X control-target and Z target to
        // Z control-target. Each factor stays in its X or Z group.
        for row in self
            .data
            .chunks_exact_mut(self.row_words)
            .take(2 * self.qubits)
        {
            if row[cw] & cb != 0 {
                row[tw] ^= tb;
            }
            if row[self.words + tw] & tb != 0 {
                row[self.words + cw] ^= cb;
            }
        }
    }

    fn multiply_row(&mut self, destination: usize, source: usize) {
        let width = self.row_words;
        let low = destination.min(source);
        let high = destination.max(source);
        let (before, after) = self.data.split_at_mut(high * width);
        let (left, right) = (
            &mut before[low * width..(low + 1) * width],
            &mut after[..width],
        );
        let (dst, src) = if destination < source {
            (left, right)
        } else {
            (right, left)
        };
        let (dx, tail) = dst.split_at_mut(self.words);
        let (dz, phase) = tail.split_at_mut(self.words);
        // Rows represent i^phase X^x Z^z. Moving source X past destination Z
        // contributes one minus sign per overlapping factor.
        let mut overlap = 0;
        for ((x, z), (&src_x, &src_z)) in dx.iter_mut().zip(dz).zip(
            src[..self.words]
                .iter()
                .zip(&src[self.words..2 * self.words]),
        ) {
            overlap ^= *z & src_x;
            *x ^= src_x;
            *z ^= src_z;
        }
        phase[0] = (phase[0] + src[2 * self.words] + 2 * u64::from(overlap.count_ones() & 1)) & 3;
    }
}

fn location(qubit: usize) -> (usize, u64) {
    (
        qubit / u64::BITS as usize,
        1 << (qubit % u64::BITS as usize),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StateVector;

    #[test]
    fn clifford_trajectories_match_dense_collapse() {
        let mut seed = 42u64;
        let mut draw = |bound| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as usize) % bound
        };
        for _ in 0..32 {
            let mut stabilizer = StabilizerState::new(5).unwrap();
            let mut dense = StateVector::new(5).unwrap();
            for _ in 0..128 {
                let target = draw(5);
                let control = (target + 1 + draw(4)) % 5;
                let gate = match draw(10) {
                    0 => Gate::H { target },
                    1 => Gate::X { target },
                    2 => Gate::Y { target },
                    3 => Gate::Z { target },
                    4 => Gate::S { target },
                    5 => Gate::Cx { control, target },
                    6 => Gate::Cz { control, target },
                    op => {
                        let p1: f64 = dense
                            .amplitudes()
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| i & (1 << target) != 0)
                            .map(|(_, a)| a.norm_sqr())
                            .sum();
                        let bit = draw(2) != 0;
                        let outcome = if p1 < 1e-12 {
                            false
                        } else if p1 > 1. - 1e-12 {
                            true
                        } else {
                            assert!((p1 - 0.5).abs() < 1e-12);
                            bit
                        };
                        let mut drew_bit = false;
                        let random_bit = || {
                            drew_bit = true;
                            bit
                        };
                        if op == 9 {
                            stabilizer.reset_qubit(target, random_bit).unwrap();
                        } else {
                            assert_eq!(stabilizer.measure_z(target, random_bit).unwrap(), outcome);
                        }
                        assert_eq!(drew_bit, (p1 - 0.5).abs() < 1e-12);
                        let norm = if outcome { p1 } else { 1. - p1 }.sqrt();
                        for (i, amplitude) in dense.data.iter_mut().enumerate() {
                            if (i & (1 << target) != 0) == outcome {
                                *amplitude /= norm;
                            } else {
                                *amplitude = Default::default();
                            }
                        }
                        if op == 9 && outcome {
                            dense.apply(&Gate::X { target }).unwrap();
                        }
                        continue;
                    }
                };
                stabilizer.apply(&gate).unwrap();
                dense.apply(&gate).unwrap();
            }
            for qubit in 0..5 {
                let outcome = stabilizer.measure_z(qubit, || false).unwrap();
                for (index, value) in dense.data.iter_mut().enumerate() {
                    if (index & (1 << qubit) != 0) != outcome {
                        *value = Default::default();
                    }
                }
                assert!(dense.norm_sqr() > 1e-12);
            }
        }
    }
}
