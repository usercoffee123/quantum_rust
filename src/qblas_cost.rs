//! Estimate when replacing a short run with one dense update can pay off.

use crate::{Gate, Precision};

const MIN_REGISTER_BITS: usize = 14;
const TILE_BITS: usize = 12;
const MAX_NATIVE_GROUP: usize = 32;
const MAX_SOURCE_GATES: usize = 64;

/// A half-open, contiguous source range and its matrix wire order.
pub(crate) struct Window {
    pub start: usize,
    pub end: usize,
    pub wires: Vec<usize>,
}

#[derive(Clone, Copy)]
struct GateWork {
    wires: usize,
    mixing: bool,
    diagonal: bool,
    work: Work,
}

#[derive(Clone, Copy, Default)]
struct Work {
    // Both quantities are per amplitude. A pass reads and writes the state.
    flops: f64,
    passes: f64,
}

impl Work {
    fn add(&mut self, other: Self) {
        self.flops += other.flops;
        self.passes += other.passes;
    }
}

impl GateWork {
    fn new(gate: &Gate) -> Self {
        let wires = gate.pair().map_or_else(
            || 1 << gate.target(),
            |[left, right]| (1 << left) | (1 << right),
        );
        let (flops, passes, mixing) = match gate {
            Gate::H { .. } => (4., 1., true),
            Gate::Rx { .. } | Gate::Ry { .. } => (6., 1., true),
            Gate::U { .. } => (14., 1., true),
            Gate::U2 { .. } => (30., 1., true),
            Gate::Rz { .. } => (6., 1., false),
            Gate::S { .. } | Gate::T { .. } => (3., 0.5, false),
            Gate::Cx { .. } | Gate::Z { .. } => (0., 0.5, false),
            Gate::Cz { .. } => (0., 0.25, false),
            Gate::X { .. } | Gate::Y { .. } => (0., 1., false),
        };
        Self {
            wires,
            mixing,
            diagonal: crate::diagonal::is_diagonal(gate),
            work: Work { flops, passes },
        }
    }
}

/// A conservative estimate of the work left after the existing one- and two-wire
/// compiler combines local updates. Low estimates keep the native execution plan.
#[derive(Default)]
struct NativeGroup {
    work: Work,
    wires: usize,
    gates: usize,
    mixing: bool,
    diagonal: bool,
}

impl NativeGroup {
    fn push(&mut self, gate: GateWork) {
        self.diagonal = (self.gates == 0 || self.diagonal) && gate.diagonal;
        self.work.add(gate.work);
        self.wires |= gate.wires;
        self.gates += 1;
        self.mixing |= gate.mixing;
    }

    fn estimate(&self, sample_bytes: f64) -> f64 {
        let width = self.wires.count_ones();
        let composed = if self.diagonal {
            Some(6.)
        } else if self.mixing && self.gates >= if width == 1 { 2 } else { 4 } {
            Some((8 * (1 << width) - 2) as f64)
        } else {
            None
        };
        let work = composed.map_or(self.work, |flops| Work {
            flops: self.work.flops.min(flops),
            passes: self.work.passes.min(1.),
        });
        // Source wires fit the native tile, so subsequent passes get a cache
        // discount. These normalized rates are estimates, not wall times.
        let traffic = 2. * sample_bytes * work.passes / 8.;
        (traffic / 4.).max(work.flops / 2.)
    }
}

fn native_costs(work: &[GateWork], sample_bytes: f64) -> Vec<f64> {
    // Price each source position against the same native partition. Pricing
    // each candidate in isolation can shift a native group at its boundary and
    // invent a saving that disappears when the surrounding gates are included.
    let mut prefix = Vec::with_capacity(work.len() + 1);
    prefix.push(0.);
    let mut total = 0.;
    let mut start = 0;
    while start < work.len() {
        let mut group = NativeGroup::default();
        for &gate in work[start..].iter().take(MAX_NATIVE_GROUP) {
            if (group.wires | gate.wires).count_ones() > 2 {
                break;
            }
            group.push(gate);
        }
        let per_gate = group.estimate(sample_bytes) / group.gates as f64;
        prefix.extend((0..group.gates).map(|_| {
            total += per_gate;
            total
        }));
        start += group.gates;
    }
    prefix
}

#[derive(Default)]
struct Candidate {
    wires: usize,
    mixing_wires: usize,
    mixing_gates: usize,
    neighbors: [usize; TILE_BITS],
}

impl Candidate {
    fn push(&mut self, gate: GateWork) -> bool {
        let wires = self.wires | gate.wires;
        if wires >= 1 << TILE_BITS || wires.count_ones() > 4 {
            return false;
        }
        self.wires = wires;
        if gate.mixing {
            self.mixing_wires |= gate.wires;
            self.mixing_gates += 1;
        }
        if gate.wires.count_ones() == 2 {
            let low = gate.wires.trailing_zeros() as usize;
            let high = gate.wires.ilog2() as usize;
            self.neighbors[low] |= 1 << high;
            self.neighbors[high] |= 1 << low;
        }
        true
    }

    fn connected(&self) -> bool {
        let mut reached = 0;
        let mut frontier = self.wires & self.wires.wrapping_neg();
        while frontier != 0 {
            let wire = frontier.trailing_zeros() as usize;
            let bit = 1 << wire;
            reached |= bit;
            frontier = (frontier | self.neighbors[wire]) & !reached;
        }
        reached == self.wires
    }

    fn savings(
        &self,
        source_len: usize,
        state_len: f64,
        sample_bytes: f64,
        rate: f64,
        baseline: f64,
    ) -> f64 {
        let width = self.wires.count_ones();
        if width < 3
            || source_len < 4 * (1 << (width - 1))
            || self.mixing_wires != self.wires
            || self.mixing_gates < 2 * width as usize
            || !self.connected()
        {
            return 0.;
        }

        let dim = (1 << width) as f64;
        let holes = self.wires.ilog2() + 1 - self.wires.trailing_zeros() - width;
        let gather = 1. + f64::from(holes) / 4.;
        // A complex multiply-accumulate takes eight real operations. The
        // throughput estimate discounts SIMD work conservatively across ISAs.
        let traffic = 2. * sample_bytes * gather / 4.;
        let arithmetic = (8. * dim - 2.) * gather / rate;
        let setup = 8. * source_len as f64 * dim * dim / state_len;
        let fused = traffic.max(arithmetic) + setup;
        // Require a margin because reachability and mixing are only proxies
        // for matrix density and the two hardware rates vary across machines.
        (baseline * 0.8 - fused).max(0.)
    }
}

#[derive(Clone, Copy, Default)]
struct Choice {
    score: f64,
    end: usize,
    wires: usize,
}

/// Maximize estimated savings over nonoverlapping source windows. Skipping a
/// gate leaves it in the existing optimizer, together with adjacent skipped gates.
pub(crate) fn windows(
    gates: &[Gate],
    n: usize,
    precision: Precision,
    vectorized: bool,
) -> Vec<Window> {
    if n < MIN_REGISTER_BITS || gates.len() < 16 {
        return Vec::new();
    }
    let (sample_bytes, simd_rate) = match precision {
        Precision::F32 => (8., 4.),
        Precision::F64 => (16., 3.),
        Precision::F16 => return Vec::new(),
    };
    let rate = if vectorized { simd_rate } else { 1. };
    let work: Vec<_> = gates.iter().map(GateWork::new).collect();
    let native = native_costs(&work, sample_bytes);
    let mut best = vec![Choice::default(); gates.len() + 1];
    let state_len = (1usize << n) as f64;
    for start in (0..gates.len()).rev() {
        let mut choice = Choice {
            score: best[start + 1].score,
            end: start + 1,
            wires: 0,
        };
        let mut candidate = Candidate::default();
        for (offset, &gate) in work[start..].iter().take(MAX_SOURCE_GATES).enumerate() {
            if !candidate.push(gate) {
                break;
            }
            let source_len = offset + 1;
            let end = start + source_len;
            let savings = candidate.savings(
                source_len,
                state_len,
                sample_bytes,
                rate,
                native[end] - native[start],
            );
            let score = savings + best[end].score;
            if savings > 0. && score > choice.score {
                choice = Choice {
                    score,
                    end,
                    wires: candidate.wires,
                };
            }
        }
        best[start] = choice;
    }
    let mut windows = Vec::new();
    let mut start = 0;
    while start < gates.len() {
        let choice = best[start];
        if choice.wires != 0 {
            windows.push(Window {
                start,
                end: choice.end,
                wires: (0..TILE_BITS)
                    .filter(|&wire| choice.wires & (1 << wire) != 0)
                    .collect(),
            });
        }
        start = choice.end;
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mixing() -> Vec<Gate> {
        let mut gates = Vec::new();
        for _ in 0..3 {
            for target in 0..4 {
                gates.extend([
                    Gate::Ry {
                        target,
                        theta: 0.37,
                    },
                    Gate::Rz {
                        target,
                        theta: 0.43,
                    },
                    Gate::Rx {
                        target,
                        theta: 0.17,
                    },
                ]);
            }
            for control in 0..4 {
                gates.push(Gate::Cx {
                    control,
                    target: (control + 1) % 4,
                });
            }
        }
        gates
    }

    #[test]
    fn vectorized_cost_selects_dense_local_chain() {
        let gates = mixing();
        let result = windows(&gates, 22, Precision::F32, true);
        assert_eq!(result.len(), 1);
        assert_eq!((result[0].start, result[0].end), (0, gates.len()));
        assert_eq!(result[0].wires, [0, 1, 2, 3]);
        assert!(windows(&gates, 22, Precision::F16, true).is_empty());
        assert!(windows(&gates, 6, Precision::F32, true).is_empty());
    }

    #[test]
    fn leaves_cheap_or_disconnected_operations_to_native_optimizer() {
        let diagonal: Vec<_> = (0..80)
            .map(|i| Gate::Rz {
                target: i % 4,
                theta: 0.3,
            })
            .collect();
        let disconnected: Vec<_> = mixing()
            .into_iter()
            .filter(|gate| !matches!(gate, Gate::Cx { control: 1 | 3, .. }))
            .collect();
        let weak: Vec<_> = (0..80)
            .map(|i| Gate::Cx {
                control: i % 4,
                target: (i + 1) % 4,
            })
            .collect();
        for source in [&diagonal, &disconnected, &weak] {
            assert!(windows(source, 22, Precision::F32, true).is_empty());
        }
    }

    #[test]
    fn never_moves_a_fused_window_across_an_intervening_gate() {
        let dense = mixing();
        let high = Gate::H { target: TILE_BITS };
        let mut gates = dense.clone();
        gates.push(high);
        gates.extend(dense.iter().cloned());
        let result = windows(&gates, 22, Precision::F32, true);
        assert_eq!(result.len(), 2);
        assert_eq!((result[0].start, result[0].end), (0, dense.len()));
        assert_eq!(
            (result[1].start, result[1].end),
            (dense.len() + 1, gates.len())
        );
    }
}
