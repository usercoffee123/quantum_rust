use crate::diagonal::{ParityPhaseBatch, PhaseBatch, is_diagonal};
use crate::{Amplitude, CompilationStats, Complex64 as C, Gate, Precision, execution};
use rayon::prelude::*;

// A contiguous 64 KiB tile with FP64 leaves room for other L1 data.
const TILE_AMPLITUDES: usize = 4096;
const MIN_TILED_AMPLITUDES: usize = 1 << 17;
const MIN_ROTATION_RUN: usize = 8;
const MIN_PHASE_BATCH: usize = 8;

type Matrix = [[C; 4]; 4];
pub(crate) enum Operation {
    Gate(Gate),
    RzRun {
        folded: Gate,
        source: Vec<Gate>,
    },
    PhaseBatch(PhaseBatch),
    ParityPhaseBatch(ParityPhaseBatch),
    LinearPair {
        wires: [usize; 2],
        order: [usize; 3],
    },
    Tiled(Vec<Operation>),
    Fused {
        wires: Vec<usize>,
        matrix: Box<Matrix>,
        source: Vec<Gate>,
        structured: Option<Structured>,
    },
}
// Real Ry mixing on each wire, the tensor product of Rz phases, then an optional CX.
pub(crate) struct Structured {
    rotations: [[C; 2]; 2],
    phases: [C; 4],
    // CX exchanges lane 3 with the lane where only its control is set. Zero means no CX.
    exchange: usize,
}
impl Operation {
    #[cfg(feature = "rust-blas")]
    pub(crate) fn mixing_work(&self) -> usize {
        match self {
            Self::Gate(gate) => usize::from(is_mixing(gate)),
            Self::Fused {
                wires, structured, ..
            } => {
                if structured.is_some() {
                    1
                } else {
                    wires.len()
                }
            }
            Self::Tiled(ops) => ops.iter().map(Self::mixing_work).sum(),
            _ => 0,
        }
    }

    #[cfg(feature = "layout-experiment")]
    pub(crate) fn layout_plan(&self) -> serde_json::Value {
        use serde_json::json;
        let pairs = |v: C| [v.re, v.im];
        match self {
            Self::Gate(Gate::U2 {
                targets: [a, b],
                matrix,
            }) => {
                let matrix = reorder_pair_matrix(matrix, a > b);
                json!({"kind":"dense", "wires":[a.min(b), a.max(b)], "coefficients":matrix.map(|r| r.map(pairs))})
            }
            Self::Gate(gate) | Self::RzRun { folded: gate, .. } => {
                json!({"kind":"gate", "gate":gate})
            }
            Self::PhaseBatch(batch) => batch.layout_plan(),
            Self::ParityPhaseBatch(batch) => batch.layout_plan(),
            Self::LinearPair { wires, order } => {
                json!({"kind":"linear_pair", "wires":wires, "order":order})
            }
            Self::Tiled(ops) => json!({"kind":"tiled", "tile":TILE_AMPLITUDES,
                "operations":ops.iter().map(Self::layout_plan).collect::<Vec<_>>()}),
            Self::Fused {
                wires,
                matrix,
                structured,
                ..
            } => {
                if let Some(s) = structured {
                    json!({"kind":"structured", "wires":wires, "rotations":s.rotations.map(|r| r.map(|v| v.re)),
                        "phases":s.phases.map(pairs), "exchange":s.exchange})
                } else {
                    json!({"kind":"dense", "wires":wires, "coefficients":matrix.map(|r| r.map(pairs))})
                }
            }
        }
    }

    fn tile_local(&self) -> bool {
        let fits = |wire| 1usize << wire < TILE_AMPLITUDES;
        match self {
            Self::Gate(gate) | Self::RzRun { folded: gate, .. } => {
                gate.wires().into_iter().all(fits)
            }
            Self::Fused { wires, .. } => wires.iter().copied().all(fits),
            Self::LinearPair { wires, .. } => fits(wires[1]),
            Self::Tiled(_) | Self::PhaseBatch(_) | Self::ParityPhaseBatch(_) => false,
        }
    }

    pub(crate) fn apply<A: Amplitude>(&self, data: &mut [A], parallel: bool) {
        match self {
            Self::Gate(g) => execution::apply(data, g, parallel),
            Self::PhaseBatch(batch) => batch.apply(data, parallel),
            Self::ParityPhaseBatch(batch) => batch.apply(data, parallel),
            Self::LinearPair {
                wires: [low, high],
                order,
            } => match order {
                [2, 1, 3] => quads::<_, _, false>(data, *low, *high, parallel, |_, b, c, _| {
                    std::mem::swap(b, c)
                }),
                [2, 3, 1] => quads::<_, _, false>(data, *low, *high, parallel, |_, b, c, d| {
                    (*b, *c, *d) = (*c, *d, *b);
                }),
                [3, 1, 2] => quads::<_, _, false>(data, *low, *high, parallel, |_, b, c, d| {
                    (*b, *c, *d) = (*d, *b, *c);
                }),
                _ => unreachable!("identity and single CX use the cheaper plans"),
            },
            Self::RzRun { folded, source } => {
                // Preserve FP16's per-gate storage rounding.
                if A::PRECISION == Precision::F16 {
                    for gate in source {
                        execution::apply(data, gate, parallel);
                    }
                } else {
                    execution::apply(data, folded, parallel);
                }
            }
            Self::Tiled(ops) => {
                let apply_tile = |tile: &mut [A]| {
                    for op in ops {
                        op.apply(tile, false);
                    }
                };
                if data.len() < MIN_TILED_AMPLITUDES {
                    for op in ops {
                        op.apply(data, parallel);
                    }
                } else if parallel {
                    data.par_chunks_mut(TILE_AMPLITUDES).for_each(apply_tile);
                } else {
                    data.chunks_mut(TILE_AMPLITUDES).for_each(apply_tile);
                }
            }
            Self::Fused {
                wires,
                matrix,
                source,
                structured,
            } => {
                if matrix.iter().flatten().any(|&v| !A::coefficient_finite(v)) {
                    for g in source {
                        execution::apply(data, g, parallel);
                    }
                    return;
                }
                if wires.len() == 1 {
                    let m = matrix.map(|r| r.map(A::coefficient));
                    execution::pairs(data, wires[0], parallel, |_, a, b| {
                        let x = a.load();
                        let y = b.load();
                        *a = A::store(m[0][0] * x + m[0][1] * y);
                        *b = A::store(m[1][0] * x + m[1][1] * y);
                    });
                } else if let Some(s) = structured {
                    match s.exchange {
                        1 => apply_structured::<A, 1>(data, wires, s, parallel),
                        2 => apply_structured::<A, 2>(data, wires, s, parallel),
                        _ => apply_structured::<A, 0>(data, wires, s, parallel),
                    }
                } else {
                    apply_dense_pair(data, [wires[0], wires[1]], matrix, parallel);
                }
            }
        }
    }
}

pub(crate) fn reorder_pair_matrix(matrix: &Matrix, swap: bool) -> Matrix {
    if swap {
        let order = [0, 2, 1, 3];
        order.map(|r| order.map(|c| matrix[r][c]))
    } else {
        *matrix
    }
}

pub(crate) fn apply_dense_pair<A: Amplitude>(
    data: &mut [A],
    [a, b]: [usize; 2],
    matrix: &Matrix,
    parallel: bool,
) {
    let m = reorder_pair_matrix(matrix, a > b).map(|r| r.map(A::coefficient));
    quads::<_, _, true>(data, a.min(b), a.max(b), parallel, |a, b, c, d| {
        let x = [a.load(), b.load(), c.load(), d.load()];
        let y = m.map(|r| ((r[0] * x[0] + r[1] * x[1]) + r[2] * x[2]) + r[3] * x[3]);
        *a = A::store(y[0]);
        *b = A::store(y[1]);
        *c = A::store(y[2]);
        *d = A::store(y[3]);
    });
}

fn apply_structured<A: Amplitude, const EXCHANGE: usize>(
    data: &mut [A],
    wires: &[usize],
    s: &Structured,
    parallel: bool,
) {
    let [[c0, s0], [c1, s1]] = s.rotations.map(|r| r.map(A::coefficient));
    let ns0 = A::coefficient(-s.rotations[0][1]);
    let ns1 = A::coefficient(-s.rotations[1][1]);
    let phases = s.phases.map(A::coefficient);
    quads::<_, _, false>(data, wires[0], wires[1], parallel, |a, b, c, d| {
        let (x, y, z, w) = (a.load(), b.load(), c.load(), d.load());
        let u = A::real_mix(c0, x, ns0, y);
        let v = A::real_mix(s0, x, c0, y);
        let p = A::real_mix(c0, z, ns0, w);
        let q = A::real_mix(s0, z, c0, w);
        let (b, c, d) = match EXCHANGE {
            1 => (d, c, b),
            2 => (b, d, c),
            _ => (b, c, d),
        };
        *a = A::store(phases[0] * A::real_mix(c1, u, ns1, p));
        *b = A::store(phases[1] * A::real_mix(c1, v, ns1, q));
        *c = A::store(phases[2] * A::real_mix(s1, u, c1, p));
        *d = A::store(phases[3] * A::real_mix(s1, v, c1, q));
    });
}

fn quads<A: Amplitude, F: Fn(&mut A, &mut A, &mut A, &mut A) + Sync + Send, const DENSE: bool>(
    data: &mut [A],
    low: usize,
    high: usize,
    parallel: bool,
    f: F,
) {
    let lo = 1 << low;
    let hi = 1 << high;
    let compact_dense = DENSE
        && A::PRECISION == Precision::F32
        && parallel
        && (16_384..=65_536).contains(&data.len());
    let grain = if compact_dense {
        // Leave a few work units per worker for uneven completion on mixed-speed cores.
        let workers = rayon::current_num_threads().min(16).next_power_of_two();
        (data.len() / (2 * workers)).clamp(4096, 8192)
    } else {
        8192
    };
    let half_grain = grain / 2;
    // A striped unit visits two slices. A unit that splits all four lanes visits four.
    let (stripe_threshold, lane_grain) = if compact_dense {
        (half_grain, grain / 4)
    } else {
        (grain, half_grain)
    };
    let parallel = parallel && data.len() > grain;
    let block = |chunk: &mut [A]| {
        let (lower, upper) = chunk.split_at_mut(hi);
        let stripe = |(l, h): (&mut [A], &mut [A])| {
            let (a, b) = l.split_at_mut(lo);
            let (c, d) = h.split_at_mut(lo);
            if parallel && lo > lane_grain {
                a.par_chunks_mut(lane_grain)
                    .zip(b.par_chunks_mut(lane_grain))
                    .zip(c.par_chunks_mut(lane_grain))
                    .zip(d.par_chunks_mut(lane_grain))
                    .for_each(|(((a, b), c), d)| {
                        for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
                            f(a, b, c, d);
                        }
                    });
            } else {
                for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
                    f(a, b, c, d);
                }
            }
        };
        if parallel && hi > stripe_threshold && hi > 2 * lo {
            lower
                .par_chunks_mut(2 * lo)
                .zip(upper.par_chunks_mut(2 * lo))
                .with_min_len((half_grain / (2 * lo)).max(1))
                .for_each(stripe);
        } else {
            lower
                .chunks_mut(2 * lo)
                .zip(upper.chunks_mut(2 * lo))
                .for_each(stripe);
        }
    };
    if parallel && hi <= half_grain {
        data.par_chunks_mut(grain).for_each(|chunk| {
            chunk.chunks_mut(2 * hi).for_each(&block);
        });
    } else if parallel && data.len() > 2 * hi {
        data.par_chunks_mut(2 * hi).for_each(block);
    } else {
        data.chunks_mut(2 * hi).for_each(block);
    }
}
fn is_rotation(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::H { .. } | Gate::Rx { .. } | Gate::Ry { .. } | Gate::Rz { .. }
    )
}

fn collect_rotation_run(
    gates: &[Gate],
    n: usize,
    ops: &mut Vec<Operation>,
    stats: &mut CompilationStats,
) {
    let mut by_wire = vec![Vec::new(); n];
    for gate in gates {
        by_wire[gate.target()].push(gate.clone());
    }
    flush_rotations(by_wire, ops, stats);
}

fn flush_rotations(
    by_wire: Vec<Vec<Gate>>,
    ops: &mut Vec<Operation>,
    stats: &mut CompilationStats,
) {
    let active: Vec<_> = by_wire
        .into_iter()
        .enumerate()
        .filter(|(_, gates)| !gates.is_empty())
        .collect();
    for group in active.chunks(2) {
        let wires: Vec<_> = group.iter().map(|(wire, _)| *wire).collect();
        // Different wires commute. Keep the original order within each wire.
        let source: Vec<_> = group
            .iter()
            .flat_map(|(_, gates)| gates.iter().cloned())
            .collect();
        if source.len() == 1 || source.iter().all(|gate| matches!(gate, Gate::Rz { .. })) {
            ops.extend(source.into_iter().map(Operation::Gate));
            continue;
        }
        push_fused(source, wires, ops, stats);
    }
}

fn push_fused(
    source: Vec<Gate>,
    wires: Vec<usize>,
    ops: &mut Vec<Operation>,
    stats: &mut CompilationStats,
) {
    let matrix = compose(&source, &wires);
    if matrix.iter().flatten().all(|&z| crate::circuit::finite(z)) {
        let structured = recognize(&source, &wires);
        stats.fused_blocks += 1;
        stats.fused_source_gates += source.len();
        stats.structured_fused_blocks += usize::from(structured.is_some());
        ops.push(Operation::Fused {
            wires,
            matrix: Box::new(matrix),
            source,
            structured,
        });
    } else {
        ops.extend(source.into_iter().map(Operation::Gate));
    }
}

fn is_controlled(gate: &Gate) -> bool {
    matches!(gate, Gate::Cx { .. } | Gate::Cz { .. })
}

fn collect_across_controls(
    gates: &[Gate],
    n: usize,
    ops: &mut Vec<Operation>,
    stats: &mut CompilationStats,
) {
    let mut pending = vec![Vec::new(); n];
    for gate in gates {
        let (control, target) = match *gate {
            Gate::Cx { control, target } | Gate::Cz { control, target } => (control, target),
            _ => {
                pending[gate.target()].push(gate.clone());
                continue;
            }
        };
        // Flush both dependencies before the controlled gate. Pending rotations
        // on every other wire commute with it and can stay queued.
        let wires = vec![control.min(target), control.max(target)];
        let mut source = std::mem::take(&mut pending[wires[0]]);
        source.append(&mut pending[wires[1]]);
        source.push(gate.clone());
        if source.len() >= 4 && source[..source.len() - 1].iter().any(is_mixing) {
            push_fused(source, wires, ops, stats);
        } else {
            ops.extend(source.into_iter().map(Operation::Gate));
        }
    }
    flush_rotations(pending, ops, stats);
}

pub(crate) fn is_mixing(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::H { .. } | Gate::Rx { .. } | Gate::Ry { .. } | Gate::U { .. } | Gate::U2 { .. }
    )
}

fn collect_unplanned(
    gates: &[Gate],
    n: usize,
    stats: &mut CompilationStats,
    ops: &mut Vec<Operation>,
) {
    let mut rotation_runs = Vec::new();
    if n >= MIN_TILED_AMPLITUDES.ilog2() as usize {
        let mut offset = 0;
        for run in gates.chunk_by(|left, right| is_rotation(left) == is_rotation(right)) {
            if run.len() >= MIN_ROTATION_RUN && is_rotation(&run[0]) {
                let wires = run
                    .iter()
                    .fold(0usize, |mask, gate| mask | (1 << gate.target()));
                // Dense two-wire kernels need enough gate reuse to pay for their
                // arithmetic. A layer of independent H gates has no such reuse.
                if run.len() >= 2 * wires.count_ones() as usize
                    && run.iter().any(|gate| !matches!(gate, Gate::Rz { .. }))
                {
                    rotation_runs.push(offset..offset + run.len());
                }
            }
            offset += run.len();
        }
    }
    let mut rotation_runs = rotation_runs.into_iter().peekable();
    let mut start = 0;
    while start < gates.len() {
        if let Some(run) = rotation_runs.next_if(|run| run.start == start) {
            let mut end = run.end;
            while let Some(next) =
                rotation_runs.next_if(|next| gates[end..next.start].iter().all(is_controlled))
            {
                end = next.end;
            }
            if end == run.end {
                collect_rotation_run(&gates[run], n, ops, stats);
            } else {
                end += gates[end..]
                    .iter()
                    .take_while(|gate| is_controlled(gate))
                    .count();
                collect_across_controls(&gates[start..end], n, ops, stats);
            }
            start = end;
            continue;
        }
        let mut wires = gates[start].wires();
        let mut end = start + 1;
        while end < gates.len()
            && end - start < 32
            && rotation_runs.peek().is_none_or(|run| run.start != end)
        {
            let next = gates[end].wires();
            let mut union = wires.clone();
            for q in next {
                if !union.contains(&q) {
                    union.push(q);
                }
            }
            if union.len() > 2 {
                break;
            }
            wires = union;
            end += 1;
        }
        wires.sort_unstable();
        let source = &gates[start..end];
        if source.iter().any(is_mixing) && source.len() >= if wires.len() == 1 { 2 } else { 4 } {
            push_fused(source.to_vec(), wires, ops, stats);
        } else {
            ops.extend(source.iter().cloned().map(Operation::Gate));
        }
        start = end;
    }
}

fn wide_dependency_plan(gates: &[Gate], n: usize, stats: &mut CompilationStats) -> Vec<Operation> {
    let eligible = |gate: &Gate| is_rotation(gate) || is_controlled(gate);
    let mut committed = 0;
    let mut end = 0;
    let mut ops = Vec::new();
    for region in gates.chunk_by(|a, b| eligible(a) == eligible(b)) {
        let start = end;
        end += region.len();
        if region.len() < (8 * n).max(128) || !eligible(&region[0]) {
            continue;
        }
        let controls = region.iter().filter(|gate| is_controlled(gate)).count();
        if controls == 0 || controls * 8 > region.len() {
            continue;
        }

        let mut baseline = Vec::new();
        collect_unplanned(region, n, &mut CompilationStats::default(), &mut baseline);
        let mut candidate = Vec::new();
        let mut fused = CompilationStats::default();
        collect_across_controls(region, n, &mut candidate, &mut fused);
        // Dense four-lane updates cost more than a sparse pass. Discount tile-local
        // operations and require a sizeable estimated win before widening the region.
        let cost = |plan: &[Operation]| -> usize {
            plan.iter()
                .map(|op| {
                    let weight = match op {
                        Operation::Fused {
                            wires,
                            structured: None,
                            ..
                        } if wires.len() == 2 => 8,
                        Operation::Gate(gate) if is_controlled(gate) || is_diagonal(gate) => 2,
                        _ => 4,
                    };
                    if op.tile_local() { weight / 2 } else { weight }
                })
                .sum()
        };
        if cost(&candidate) * 4 > cost(&baseline) * 3 {
            continue;
        }
        collect_unplanned(&gates[committed..start], n, stats, &mut ops);
        committed = end;
        stats.fused_blocks += fused.fused_blocks;
        stats.fused_source_gates += fused.fused_source_gates;
        stats.structured_fused_blocks += fused.structured_fused_blocks;
        stats.wide_dependency_regions += 1;
        ops.extend(candidate);
    }
    collect_unplanned(&gates[committed..], n, stats, &mut ops);
    ops
}

fn collect_cx_pairs(raw: Vec<Operation>, n: usize, stats: &mut CompilationStats) -> Vec<Operation> {
    let cx_only = |op: &Operation| matches!(op, Operation::Gate(Gate::Cx { .. }));
    let mut raw = raw.into_iter().peekable();
    let mut ops = Vec::new();
    while let Some(op) = raw.next() {
        let Operation::Gate(Gate::Cx { control, target }) = op else {
            ops.push(op);
            continue;
        };
        if !raw.peek().is_some_and(cx_only) {
            ops.push(Operation::Gate(Gate::Cx { control, target }));
            continue;
        }
        let mut run = vec![(control, target)];
        while let Some(Operation::Gate(Gate::Cx { control, target })) = raw.next_if(cx_only) {
            run.push((control, target));
        }
        let mut partners = vec![0usize; n];
        for &(c, t) in &run {
            partners[c] |= 1 << t;
            partners[t] |= 1 << c;
        }
        // A pair can move to its first occurrence only when neither of its
        // wires interacts with any other wire in this run.
        let independent = |c: usize, t: usize| partners[c] == 1 << t && partners[t] == 1 << c;
        let mut orders = vec![[1, 2, 3]; n];
        for &(c, t) in &run {
            if independent(c, t) {
                // Zero remains fixed. CX exchanges lane 3 and its control-only lane.
                orders[c.min(t)].swap(usize::from(c > t), 2);
            }
        }
        let mut emitted = 0usize;
        for (control, target) in run {
            if !independent(control, target) {
                ops.push(Operation::Gate(Gate::Cx { control, target }));
                continue;
            }
            let low = control.min(target);
            let high = control.max(target);
            let bit = 1 << low;
            if emitted & bit != 0 {
                continue;
            }
            emitted |= bit;
            match orders[low] {
                [1, 2, 3] => {}
                [3, 2, 1] => ops.push(Operation::Gate(Gate::Cx {
                    control: low,
                    target: high,
                })),
                [1, 3, 2] => ops.push(Operation::Gate(Gate::Cx {
                    control: high,
                    target: low,
                })),
                order => {
                    stats.linear_pair_blocks += 1;
                    ops.push(Operation::LinearPair {
                        wires: [low, high],
                        order,
                    });
                }
            }
        }
    }
    ops
}

fn collect_parity(
    gates: &[Gate],
    n: usize,
    stats: &mut CompilationStats,
    raw: &mut Vec<Operation>,
) {
    let mut start = 0;
    let mut end = 0;
    while end < gates.len() {
        let first = end;
        let (len, has_parity) = ParityPhaseBatch::bounded_prefix(&gates[first..]);
        end += len.max(1);
        if has_parity && let Some(batch) = ParityPhaseBatch::new(&gates[first..end], n) {
            raw.extend(wide_dependency_plan(&gates[start..first], n, stats));
            raw.push(Operation::ParityPhaseBatch(batch));
            stats.phase_batches += 1;
            stats.batched_phase_gates += end - first;
            start = end;
        }
    }
    raw.extend(wide_dependency_plan(&gates[start..], n, stats));
}

fn collect_matrix_pairs(
    gates: &[Gate],
    n: usize,
    stats: &mut CompilationStats,
    raw: &mut Vec<Operation>,
) {
    let mut latest: Vec<Option<usize>> = vec![None; n];
    let mut groups: Vec<Vec<Gate>> = Vec::new();
    for gate in gates {
        let [a, b] = gate.pair().unwrap();
        // A pair can reuse its previous group if every intervening gate is disjoint.
        if let Some(index) = latest[a].filter(|&index| latest[b] == Some(index)) {
            groups[index].push(gate.clone());
        } else {
            latest[a] = Some(groups.len());
            latest[b] = latest[a];
            groups.push(vec![gate.clone()]);
        }
    }
    for mut group in groups {
        if group.len() == 1 {
            raw.push(Operation::Gate(group.pop().unwrap()));
        } else {
            let mut wires = group[0].wires();
            wires.sort_unstable();
            push_fused(group, wires, raw, stats);
        }
    }
}

pub(crate) fn collect(gates: &[Gate], n: usize, stats: &mut CompilationStats) -> Vec<Operation> {
    let native_matrix = |gate: &Gate| matches!(gate, Gate::U2 { .. });
    let mut raw = Vec::new();
    for region in gates.chunk_by(|a, b| native_matrix(a) == native_matrix(b)) {
        if native_matrix(&region[0]) {
            collect_matrix_pairs(region, n, stats, &mut raw);
        } else {
            collect_parity(region, n, stats, &mut raw);
        }
    }
    let raw = collect_cx_pairs(raw, n, stats);
    // Fold only standalone operations, so dense fusion sees the original circuit.
    let mut raw = raw.into_iter().peekable();
    let mut batched = Vec::new();
    while let Some(op) = raw.next() {
        let Operation::Gate(gate) = op else {
            batched.push(op);
            continue;
        };
        if !is_diagonal(&gate) {
            batched.push(Operation::Gate(gate));
            continue;
        }
        let target = gate.target();
        let mut source = vec![gate];
        while let Some(Operation::Gate(gate)) =
            raw.next_if(|op| matches!(op, Operation::Gate(g) if is_diagonal(g)))
        {
            source.push(gate);
        }
        let single_rz_run = source
            .iter()
            .all(|g| matches!(g, Gate::Rz { target: wire, .. } if *wire == target));
        if source.len() >= MIN_PHASE_BATCH && !single_rz_run {
            stats.phase_batches += 1;
            stats.batched_phase_gates += source.len();
            batched.push(Operation::PhaseBatch(PhaseBatch::new(source, n)));
        } else {
            batched.extend(source.into_iter().map(Operation::Gate));
        }
    }
    let mut batched = batched.into_iter().peekable();
    let mut ops = Vec::new();
    while let Some(op) = batched.next() {
        let Operation::Gate(Gate::Rz { target, mut theta }) = op else {
            ops.push(op);
            continue;
        };
        // Bound angle accumulation and keep the global sign at multiples of 2π.
        let limit = std::f64::consts::TAU;
        let mut source = vec![Gate::Rz { target, theta }];
        if theta.abs() <= limit {
            while source.len() < 64 {
                let Some(Operation::Gate(Gate::Rz {
                    target: wire,
                    theta: angle,
                })) = batched.peek()
                else {
                    break;
                };
                if *wire != target || angle.abs() > limit {
                    break;
                }
                theta += angle;
                let Some(Operation::Gate(gate)) = batched.next() else {
                    unreachable!()
                };
                source.push(gate);
            }
        }
        if source.len() >= 2 {
            stats.rz_folded_runs += 1;
            stats.rz_folded_source_gates += source.len();
            ops.push(Operation::RzRun {
                folded: Gate::Rz { target, theta },
                source,
            });
        } else {
            ops.push(Operation::Gate(source.pop().unwrap()));
        }
    }
    if n < MIN_TILED_AMPLITUDES.ilog2() as usize {
        return ops;
    }
    // Three passes amortize per-tile dispatch. Bound the group so long runs
    // still expose scheduling boundaries and preserve cheap gate kernels.
    let mut planned = Vec::new();
    let mut remaining = ops.into_iter().peekable();
    while let Some(op) = remaining.next() {
        if !op.tile_local() {
            planned.push(op);
            continue;
        }
        let mut group = vec![op];
        while group.len() < 32 && remaining.peek().is_some_and(Operation::tile_local) {
            group.extend(remaining.next());
        }
        if group.len() >= 3 {
            stats.tiled_blocks += 1;
            stats.tiled_operations += group.len();
            planned.push(Operation::Tiled(group));
        } else {
            planned.extend(group);
        }
    }
    planned
}
pub(crate) fn compose<const D: usize>(gates: &[Gate], wires: &[usize]) -> [[C; D]; D] {
    let z = C::new(0., 0.);
    let mut m = [[z; D]; D];
    let dim = 1 << wires.len();
    for (i, row) in m.iter_mut().enumerate().take(dim) {
        row[i] = C::new(1., 0.);
    }
    for g in gates {
        if let Gate::U2 { targets, matrix } = g {
            let [a, b] =
                targets.map(|target| 1 << wires.iter().position(|&q| q == target).unwrap());
            for row in (0..dim).filter(|row| row & (a | b) == 0) {
                let rows = [row, row | a, row | b, row | a | b];
                let input = rows.map(|index| m[index]);
                for (index, coeff) in rows.into_iter().zip(matrix.iter()) {
                    for col in 0..dim {
                        m[index][col] = ((coeff[0] * input[0][col] + coeff[1] * input[1][col])
                            + coeff[2] * input[2][col])
                            + coeff[3] * input[3][col];
                    }
                }
            }
            continue;
        }
        let target = wires.iter().position(|&q| q == g.target()).unwrap();
        let mask = 1 << target;
        let u = g.matrix();
        for row in 0..dim {
            if row & mask != 0 {
                continue;
            }
            if let Gate::Cx { control, .. } | Gate::Cz { control, .. } = *g {
                let c = wires.iter().position(|&q| q == control).unwrap();
                if row & (1 << c) == 0 {
                    continue;
                }
            }
            let a = m[row];
            let b = m[row | mask];
            for col in 0..dim {
                m[row][col] = u[0][0] * a[col] + u[0][1] * b[col];
                m[row | mask][col] = u[1][0] * a[col] + u[1][1] * b[col];
            }
        }
    }
    m
}
fn recognize(gates: &[Gate], wires: &[usize]) -> Option<Structured> {
    if wires.len() != 2 {
        return None;
    }
    let (gates, exchange) = match gates {
        [rotations @ .., Gate::Cx { control, .. }] if rotations.len() == 4 => {
            let control = wires.iter().position(|wire| wire == control)?;
            (rotations, 1 << control)
        }
        [_, _, _, _] => (gates, 0),
        _ => return None,
    };
    let mut angles = [[0.; 2]; 2];
    let mut seen = [0; 2];
    for g in gates {
        let q = wires.iter().position(|&q| q == g.target())?;
        match *g {
            Gate::Ry { theta, .. } if seen[q] == 0 => {
                angles[q][0] = theta;
                seen[q] = 1;
            }
            Gate::Rz { theta, .. } if seen[q] == 1 => {
                angles[q][1] = theta;
                seen[q] = 2;
            }
            _ => return None,
        }
    }
    if seen != [2, 2] {
        return None;
    }
    let rotations = angles.map(|[ry, _]| {
        let (s, c) = (ry / 2.).sin_cos();
        [C::new(c, 0.), C::new(s, 0.)]
    });
    let single = angles.map(|[_, rz]| [C::from_polar(1., -rz / 2.), C::from_polar(1., rz / 2.)]);
    let phases = std::array::from_fn(|i| single[0][i & 1] * single[1][i >> 1]);
    Some(Structured {
        rotations,
        phases,
        exchange,
    })
}
