use crate::{Amplitude, Complex64 as C, Gate, Precision, execution};
use rayon::prelude::*;

// Bound the precomputed table regardless of register width. Physical low wires
// make each application chunk contiguous, with no gather or state-sized scratch.
const TABLE_BITS: usize = 12;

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
