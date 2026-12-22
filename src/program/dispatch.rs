use super::trajectory::TrajectoryParallelism;
use super::{InitialState, Instruction, MAX_CONDITIONAL_DEPTH, Program, Query, SimulationMethod};
use crate::stabilizer::{StabilizerState, validate_gate};
use crate::{Gate, Precision, mps::MpsState};

pub(super) fn select(program: &Program) -> SimulationMethod {
    if program.method != SimulationMethod::Automatic {
        return program.method;
    }

    if program.outcome_queries().any(Query::is_density_matrix) {
        let needs_ensemble = program
            .instructions
            .iter()
            .rev()
            .skip_while(|instruction| matches!(instruction, Instruction::Measure { .. }))
            .any(|instruction| {
                !matches!(
                    instruction,
                    Instruction::Gate { .. }
                        | Instruction::Save { .. }
                        | Instruction::SaveEstimate { .. }
                )
            });
        return if needs_ensemble && !program.outcome_queries().any(Query::requires_pure_state) {
            SimulationMethod::DensityMatrix
        } else {
            SimulationMethod::Statevector
        };
    }

    let mut measured = false;
    let use_stabilizer = program.shots.is_some_and(|shots| shots > 0)
        && program.results.is_empty()
        && program.estimates.is_empty()
        && !matches!(program.initial_state, InitialState::Amplitudes { .. })
        && !program.shot_branching
        && !program.terminal_pauli_sampling
        && matches!(program.trajectory_parallelism, TrajectoryParallelism::Auto)
        && StabilizerState::fits_memory(program.num_qubits, program.memory_limit_bytes)
        && supports_stabilizer(&program.instructions, 0, &mut measured)
        && measured;

    if use_stabilizer {
        SimulationMethod::Stabilizer
    } else if mps_is_cheaper(program).unwrap_or(false) {
        SimulationMethod::MatrixProductState
    } else {
        SimulationMethod::Statevector
    }
}

// Check method capabilities across both branches. The selected backend still
// validates every gate, wire, classical bit, and channel in its normal plan.
fn supports_stabilizer(body: &[Instruction], depth: usize, measured: &mut bool) -> bool {
    body.iter().all(|instruction| match instruction {
        Instruction::Gate { gate } => validate_gate(gate).is_ok(),
        Instruction::Measure { .. } => {
            *measured = true;
            true
        }
        Instruction::Reset { .. } => true,
        Instruction::Initialize { state, .. } => !matches!(state, InitialState::Amplitudes { .. }),
        Instruction::If {
            then_gates,
            else_gates,
            ..
        } => {
            depth < MAX_CONDITIONAL_DEPTH
                && then_gates
                    .iter()
                    .chain(else_gates)
                    .all(|gate| validate_gate(gate).is_ok())
        }
        Instruction::IfElse {
            then_instructions,
            else_instructions,
            ..
        }
        | Instruction::IfExpr {
            then_instructions,
            else_instructions,
            ..
        } => {
            depth < MAX_CONDITIONAL_DEPTH
                && supports_stabilizer(then_instructions, depth + 1, measured)
                && supports_stabilizer(else_instructions, depth + 1, measured)
        }
        Instruction::While { instructions, .. } => {
            depth < MAX_CONDITIONAL_DEPTH && supports_stabilizer(instructions, depth + 1, measured)
        }
        Instruction::Channel { channel } => channel.has_terminal_bit_flips(),
        Instruction::Save { .. } | Instruction::SaveEstimate { .. } => false,
    })
}

// Estimate the tensor ranks for ideal terminal circuits along the same route the
// MPS engine uses. A controlled gate can double a bond rank. SWAP and dense
// pairs can quadruple it, bounded in each case by the adjacent tensor dimensions.
fn mps_is_cheaper(program: &Program) -> Option<bool> {
    let shots = program.shots.filter(|&shots| shots != 0)?;
    let n = program.num_qubits;
    let route_workspace = n
        .checked_mul(3 * size_of::<usize>() + size_of::<bool>())?
        .checked_add(size_of::<usize>())?;
    if program.precision != Precision::F64
        || n == 0
        || (n < 20 && 16usize << n <= program.memory_limit_bytes)
        || route_workspace > program.workspace_limit_bytes
        || !program.results.is_empty()
        || !program.estimates.is_empty()
        || matches!(program.initial_state, InitialState::Amplitudes { .. })
        || program.shot_branching
        || program.terminal_pauli_sampling
        || !matches!(program.trajectory_parallelism, TrajectoryParallelism::Auto)
    {
        return None;
    }

    let mut measured = false;
    let mut touched = vec![false; n];
    let mut mark = |wire: usize| -> Option<()> {
        *touched.get_mut(wire)? = true;
        Some(())
    };
    let mut gates = 0usize;
    let cap = program
        .matrix_product_state_max_bond_dimension
        .unwrap_or(usize::MAX);
    let mut route = MpsRoute {
        order: (0..n).collect(),
        positions: (0..n).collect(),
        ranks: vec![1; n + 1],
        peak: 1,
        pair_operations: 0,
    };
    for instruction in &program.instructions {
        match instruction {
            Instruction::Gate { gate } if !measured => {
                gates += 1;
                if let Some([a, b]) = gate.pair() {
                    mark(a)?;
                    mark(b)?;
                    if a == b {
                        return None;
                    }
                    let factor = if matches!(gate, Gate::U2 { .. }) {
                        4
                    } else {
                        2
                    };
                    route.apply(a, b, factor, cap)?;
                } else {
                    mark(gate.target())?;
                }
            }
            Instruction::Measure { qubit, .. } => {
                mark(*qubit)?;
                measured = true;
            }
            _ => return None,
        }
    }
    if !measured {
        return None;
    }
    for readout in &program.readout_errors {
        mark(readout.qubit)?;
    }
    for group in &program.correlated_readout {
        for &qubit in &group.qubits {
            mark(qubit)?;
        }
    }
    let dense_width = touched.into_iter().filter(|&wire| wire).count();
    let dense_amplitudes = 1usize
        .checked_shl(dense_width.try_into().ok()?)
        .unwrap_or(usize::MAX);
    let entries = route.ranks.windows(2).try_fold(0usize, |entries, ranks| {
        entries.checked_add(2 * ranks[0] * ranks[1])
    })?;
    let peak = route.peak;
    if !MpsState::fits_estimated_limits(
        n,
        entries,
        peak,
        program.memory_limit_bytes,
        program.workspace_limit_bytes,
    ) {
        return None;
    }
    if dense_amplitudes.saturating_mul(16) > program.memory_limit_bytes {
        return Some(true);
    }

    // Estimate two-site SVD and per-shot tensor contractions versus a dense
    // circuit sweep. Discount the dense estimate for fusion and worker use.
    let mps_work = (route.pair_operations as f64) * (2 * peak).pow(3) as f64 * 16.
        + (n as f64) * (peak * peak) as f64 * (shots as f64) * 8.;
    let dense_work = (dense_amplitudes as f64) * (gates.div_ceil(4).max(1) as f64)
        / (program.threads.max(1) as f64);
    Some(dense_width >= 20 && mps_work < dense_work)
}

struct MpsRoute {
    order: Vec<usize>,
    positions: Vec<usize>,
    ranks: Vec<usize>,
    peak: usize,
    pair_operations: usize,
}

impl MpsRoute {
    fn apply(&mut self, a: usize, b: usize, factor: usize, cap: usize) -> Option<()> {
        let a = self.positions[a];
        let b = self.positions[b];
        let low = a.min(b);
        let high = a.max(b);
        for left in (low + 1..high).rev() {
            self.update_rank(left, 4, cap)?;
            self.order.swap(left, left + 1);
            self.positions[self.order[left]] = left;
            self.positions[self.order[left + 1]] = left + 1;
        }
        self.update_rank(low, factor, cap)
    }

    fn update_rank(&mut self, left: usize, factor: usize, cap: usize) -> Option<()> {
        let rank = (self.ranks[left + 1] * factor)
            .min(2 * self.ranks[left])
            .min(2 * self.ranks[left + 2])
            .min(cap);
        if rank == 0 || rank > 16 {
            return None;
        }
        self.ranks[left + 1] = rank;
        self.peak = self.peak.max(rank);
        self.pair_operations = self.pair_operations.checked_add(1)?;
        Some(())
    }
}
