use crate::{Amplitude, Complex64 as C, Gate, Precision, execution};
use rayon::prelude::*;

// Bound the precomputed table regardless of register width. Physical low wires
// make each application chunk contiguous, with no gather or state-sized scratch.
const TABLE_BITS: usize = 12;
const MAX_CROSS_WIRES: u32 = 4;

pub(crate) struct PhaseBatch {
    program: Program,
    source: Vec<Gate>,
}

enum Program {
    OneWire { wire: usize, phases: [C; 2] },
    Table { low: Box<[C]>, high: Vec<HighWire> },
}

struct HighWire {
    bit: usize,
    phases: [C; 2],
    cz: usize,
}

pub(crate) fn is_diagonal(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Z { .. } | Gate::S { .. } | Gate::T { .. } | Gate::Rz { .. } | Gate::Cz { .. }
    )
}

impl PhaseBatch {
    pub(crate) fn new(source: Vec<Gate>, n: usize) -> Self {
        let one = C::new(1., 0.);
        let mut phases = vec![[one; 2]; n];
        let mut cz = vec![0usize; n];
        let mut wires = 0usize;
        for gate in &source {
            let target = gate.target();
            wires |= 1 << target;
            if let Gate::Cz { control, .. } = *gate {
                wires |= 1 << control;
                // Store each pair once, including when the two operands are reversed.
                cz[control.max(target)] ^= 1 << control.min(target);
            } else {
                let matrix = gate.matrix();
                for bit in 0..2 {
                    phases[target][bit] *= matrix[bit][bit];
                }
            }
        }
        let program = if wires.is_power_of_two() {
            let wire = wires.trailing_zeros() as usize;
            Program::OneWire {
                wire,
                phases: phases[wire],
            }
        } else {
            let low_bits = (wires.ilog2() as usize + 1).min(TABLE_BITS);
            let tile = 1 << low_bits;
            let mut low = vec![one; tile];
            let mut high = Vec::new();
            while wires != 0 {
                let wire = wires.trailing_zeros() as usize;
                let bit = 1 << wire;
                wires &= wires - 1;
                let phases = phases[wire];
                let cz = cz[wire];
                if wire < low_bits {
                    for (i, phase) in low.iter_mut().enumerate() {
                        if i & bit == 0 {
                            *phase *= phases[0];
                        } else {
                            *phase *= phases[1];
                            if (i & cz).count_ones() & 1 != 0 {
                                *phase = -*phase;
                            }
                        }
                    }
                } else if phases != [one; 2] || cz != 0 {
                    high.push(HighWire { bit, phases, cz });
                }
            }
            Program::Table {
                low: low.into_boxed_slice(),
                high,
            }
        };
        Self { program, source }
    }

    #[cfg(feature = "layout-experiment")]
    pub(crate) fn layout_plan(&self) -> serde_json::Value {
        use serde_json::json;
        let pair = |z: C| [z.re, z.im];
        match &self.program {
            Program::OneWire { wire, phases } => {
                let [low, high] = phases.map(pair);
                json!({"kind": "phase", "target": wire, "low": low, "high": high})
            }
            Program::Table { low, high } => {
                let low: Vec<_> = low.iter().copied().map(pair).collect();
                let high: Vec<_> = high
                    .iter()
                    .map(|w| json!({"bit": w.bit, "phases": w.phases.map(pair), "cz": w.cz}))
                    .collect();
                json!({"kind": "phase_batch", "low": low, "high": high})
            }
        }
    }

    pub(crate) fn apply<A: Amplitude>(&self, data: &mut [A], parallel: bool) {
        if A::PRECISION == Precision::F16 {
            // Preserve per-gate storage rounding.
            for gate in &self.source {
                execution::apply(data, gate, parallel);
            }
            return;
        }
        match &self.program {
            Program::OneWire { wire, phases } => {
                execution::diagonal_pair(data, *wire, phases.map(A::coefficient), parallel);
            }
            Program::Table { low, high } => {
                let tile = low.len();
                let low: Vec<_> = low.iter().copied().map(A::coefficient).collect();
                let apply_tile = |base: usize, chunk: &mut [A]| {
                    let mut high_phase = C::new(1., 0.);
                    let mut cross_cz = 0;
                    for wire in high {
                        let set = base & wire.bit != 0;
                        high_phase *= wire.phases[usize::from(set)];
                        if set {
                            if (base & wire.cz).count_ones() & 1 != 0 {
                                high_phase = -high_phase;
                            }
                            cross_cz ^= wire.cz & (tile - 1);
                        }
                    }
                    if high_phase == C::new(1., 0.) && cross_cz == 0 {
                        for (a, &phase) in chunk.iter_mut().zip(&low) {
                            *a = A::store(phase * a.load());
                        }
                    } else {
                        let high_phase = A::coefficient(high_phase);
                        if cross_cz == 0 {
                            for (a, &phase) in chunk.iter_mut().zip(&low) {
                                *a = A::store((high_phase * phase) * a.load());
                            }
                        } else {
                            for (i, (a, &phase)) in chunk.iter_mut().zip(&low).enumerate() {
                                let value = A::store((high_phase * phase) * a.load());
                                *a = if (i & cross_cz).count_ones() & 1 != 0 {
                                    value.negated()
                                } else {
                                    value
                                };
                            }
                        }
                    }
                };
                if parallel {
                    data.par_chunks_mut(tile)
                        .enumerate()
                        .with_min_len((4096 / tile).max(1))
                        .for_each(|(index, chunk)| apply_tile(index * tile, chunk));
                } else {
                    for (index, chunk) in data.chunks_mut(tile).enumerate() {
                        apply_tile(index * tile, chunk);
                    }
                }
            }
        }
    }
}

struct PhaseTerm {
    mask: usize,
    phases: [C; 2],
    parity: bool,
}

impl PhaseTerm {
    fn at(&self, index: usize) -> C {
        let bits = index & self.mask;
        let on = if self.parity {
            bits.count_ones() & 1 == 1
        } else {
            bits == self.mask
        };
        self.phases[usize::from(on)]
    }
}

/// A diagonal block containing Z-string rotations produced by CNOT conjugation.
pub(crate) struct ParityPhaseBatch {
    source: Vec<Gate>,
    tile: usize,
    cross_wires: Vec<usize>,
    tables: Vec<C>,
    high: Vec<PhaseTerm>,
}

fn parity_rotation(gates: &[Gate]) -> Option<(usize, &Gate)> {
    let [
        Gate::Cx { control, target },
        rotation @ Gate::Rz { target: wire, .. },
        Gate::Cx {
            control: end_control,
            target: end_target,
        },
        ..,
    ] = gates
    else {
        return None;
    };
    if target != wire || control != end_control || target != end_target {
        return None;
    }
    Some(((1 << control) | (1 << target), rotation))
}

impl ParityPhaseBatch {
    /// Find the longest diagonal prefix that fits one parity lookup table.
    pub(crate) fn bounded_prefix(gates: &[Gate]) -> (usize, bool) {
        let low_mask = (1 << TABLE_BITS) - 1;
        let mut cross_wires = 0;
        let mut len = 0;
        let mut has_parity = false;
        while let Some(gate) = gates.get(len) {
            let (mask, span) = if let Some((mask, _)) = parity_rotation(&gates[len..]) {
                (mask, 3)
            } else if let Gate::Cz { control, target } = *gate {
                ((1 << control) | (1 << target), 1)
            } else if is_diagonal(gate) {
                (0, 1)
            } else {
                break;
            };
            if mask & low_mask != 0 {
                cross_wires |= mask & !low_mask;
                if cross_wires.count_ones() > MAX_CROSS_WIRES {
                    break;
                }
            }
            // Split between complete terms to keep CX–Rz–CX rotations intact.
            len += span;
            has_parity |= span == 3;
        }
        (len, has_parity)
    }

    pub(crate) fn new(source: &[Gate], n: usize) -> Option<Self> {
        let mut terms = Vec::new();
        let mut remaining = source;
        while let Some(gate) = remaining.first() {
            let term = if let Some((mask, rotation)) = parity_rotation(remaining) {
                remaining = &remaining[3..];
                let matrix = rotation.matrix();
                PhaseTerm {
                    mask,
                    phases: [matrix[0][0], matrix[1][1]],
                    parity: true,
                }
            } else {
                remaining = &remaining[1..];
                let mask = 1 << gate.target();
                if let Gate::Cz { control, .. } = gate {
                    PhaseTerm {
                        mask: mask | (1 << control),
                        phases: [C::ONE, -C::ONE],
                        parity: false,
                    }
                } else {
                    let matrix = gate.matrix();
                    PhaseTerm {
                        mask,
                        phases: [matrix[0][0], matrix[1][1]],
                        parity: false,
                    }
                }
            };
            terms.push(term);
        }
        let tile = 1 << n.min(TABLE_BITS);
        let low_mask = tile - 1;
        let (high, local): (Vec<_>, Vec<_>) = terms
            .into_iter()
            .partition(|term| term.mask & low_mask == 0);
        let cross_mask = local
            .iter()
            .fold(0, |mask, term| mask | (term.mask & !low_mask));
        if cross_mask.count_ones() > MAX_CROSS_WIRES {
            return None;
        }
        let cross_wires: Vec<_> = (TABLE_BITS..n)
            .filter(|wire| cross_mask & (1 << wire) != 0)
            .collect();
        let mut terms_by_bit: [Vec<PhaseTerm>; TABLE_BITS] = Default::default();
        for term in local {
            let bit = (term.mask & low_mask).ilog2() as usize;
            terms_by_bit[bit].push(term);
        }
        let mut tables = vec![C::ONE; tile << cross_wires.len()];
        for (pattern, table) in tables.chunks_exact_mut(tile).enumerate() {
            let base = cross_wires
                .iter()
                .enumerate()
                .fold(0, |base, (bit, &wire)| {
                    base | (((pattern >> bit) & 1) << wire)
                });
            // Phases from lower wires repeat in both halves. Extend the prefix
            // once per wire and apply only terms that depend on that new bit.
            for (bit, terms) in terms_by_bit.iter().take(n.min(TABLE_BITS)).enumerate() {
                let stride = 1 << bit;
                let (low, high) = table[..2 * stride].split_at_mut(stride);
                high.copy_from_slice(low);
                for term in terms {
                    for (index, (lo, hi)) in low.iter_mut().zip(high.iter_mut()).enumerate() {
                        *lo *= term.at(base | index);
                        *hi *= term.at(base | stride | index);
                    }
                }
            }
        }
        Some(Self {
            source: source.to_vec(),
            tile,
            cross_wires,
            tables,
            high,
        })
    }

    #[cfg(feature = "layout-experiment")]
    pub(crate) fn layout_plan(&self) -> serde_json::Value {
        let pairs = |z: C| [z.re, z.im];
        serde_json::json!({
            "kind": "parity_phase_batch",
            "tile": self.tile,
            "cross_wires": self.cross_wires,
            "tables": self.tables.iter().copied().map(pairs).collect::<Vec<_>>(),
            "high": self.high.iter().map(|term| serde_json::json!({
                "mask": term.mask, "phases": term.phases.map(pairs), "parity": term.parity,
            })).collect::<Vec<_>>(),
        })
    }

    pub(crate) fn apply<A: Amplitude>(&self, data: &mut [A], parallel: bool) {
        if A::PRECISION == Precision::F16 {
            for gate in &self.source {
                execution::apply(data, gate, parallel);
            }
            return;
        }
        let tables: Vec<_> = self.tables.iter().copied().map(A::coefficient).collect();
        let apply_tile = |index: usize, chunk: &mut [A]| {
            let base = index * self.tile;
            let pattern = self
                .cross_wires
                .iter()
                .enumerate()
                .fold(0, |pattern, (bit, &wire)| {
                    pattern | (((base >> wire) & 1) << bit)
                });
            let table = &tables[pattern * self.tile..][..self.tile];
            if self.high.is_empty() {
                for (amplitude, &phase) in chunk.iter_mut().zip(table) {
                    *amplitude = A::store(phase * amplitude.load());
                }
            } else {
                let phase = self
                    .high
                    .iter()
                    .fold(C::ONE, |phase, term| phase * term.at(base));
                let phase = A::coefficient(phase);
                for (amplitude, &local) in chunk.iter_mut().zip(table) {
                    *amplitude = A::store((phase * local) * amplitude.load());
                }
            }
        };
        if parallel {
            data.par_chunks_mut(self.tile)
                .enumerate()
                .for_each(|(index, chunk)| apply_tile(index, chunk));
        } else {
            for (index, chunk) in data.chunks_mut(self.tile).enumerate() {
                apply_tile(index, chunk);
            }
        }
    }
}
