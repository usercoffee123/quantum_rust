use super::trajectory::TrajectoryParallelism;
use super::{InitialState, Instruction, MAX_CONDITIONAL_DEPTH, Program, Query, SimulationMethod};
use crate::stabilizer::{StabilizerState, validate_gate};
use crate::{Gate, Precision, mps::MpsState};

pub(super) fn select(program: &Program) -> SimulationMethod {
    if program.method != SimulationMethod::Automatic {
        return program.method;
    }

    let density_requested = program
        .results
        .iter()
        .any(|result| matches!(result.query, Query::DensityMatrix { .. }))
        || program.instructions.iter().any(|instruction| {
            matches!(
                instruction,
                Instruction::Save {
                    query: Query::DensityMatrix { .. },
                    ..
                }
            )
        });
    if density_requested {
        return SimulationMethod::DensityMatrix;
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

// Only terminal circuits with nearest-neighbor gates have a tractable static
// bond bound. A CNOT or CZ can at most double the Schmidt rank on its cut.
fn mps_is_cheaper(program: &Program) -> Option<bool> {
    let shots = program.shots.filter(|&shots| shots != 0)?;
    let n = program.num_qubits;
    if program.precision != Precision::F64
        || n < 20
        || n.checked_mul(size_of::<usize>())? > program.workspace_limit_bytes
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
    let mut touched = 0usize;
    let mark = |mask: &mut usize, wire: usize| -> Option<()> {
        if wire >= n {
            return None;
        }
        if n < usize::BITS as usize {
            *mask |= 1 << wire;
        }
        Some(())
    };
    let mut gates = 0usize;
    let mut pair_gates = 0usize;
    let mut crossings = vec![0usize; n - 1];
    for instruction in &program.instructions {
        match instruction {
            Instruction::Gate { gate } if !measured => {
                gates += 1;
                mark(&mut touched, gate.target())?;
                if let Gate::Cx { control, target } | Gate::Cz { control, target } = *gate {
                    mark(&mut touched, control)?;
                    if control.abs_diff(target) != 1 {
                        return None;
                    }
                    crossings[control.min(target)] += 1;
                    pair_gates += 1;
                }
            }
            Instruction::Measure { qubit, .. } => {
                mark(&mut touched, *qubit)?;
                measured = true;
            }
            _ => return None,
        }
    }
    if !measured {
        return None;
    }
    for readout in &program.readout_errors {
        mark(&mut touched, readout.qubit)?;
    }
    for group in &program.correlated_readout {
        for &qubit in &group.qubits {
            mark(&mut touched, qubit)?;
        }
    }
    let dense_width = if n < usize::BITS as usize {
        touched.count_ones() as usize
    } else {
        n
    };
    let dense_amplitudes = 1usize
        .checked_shl(dense_width.try_into().ok()?)
        .unwrap_or(usize::MAX);
    let mut peak = 1;
    let mut incoming = 1;
    let mut entries = 0usize;
    let cap = program
        .matrix_product_state_max_bond_dimension
        .unwrap_or(usize::MAX);
    for (cut, count) in crossings.into_iter().chain([0]).enumerate() {
        let bits = count.min(cut + 1).min(n - 1 - cut);
        let rank = 1usize
            .checked_shl(bits.try_into().ok()?)
            .unwrap_or(usize::MAX)
            .min(cap);
        if rank == 0 || rank > 16 {
            return None;
        }
        peak = peak.max(rank);
        entries = entries.checked_add(2 * incoming * rank)?;
        incoming = rank;
    }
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
    let mps_work = (pair_gates as f64) * (2 * peak).pow(3) as f64 * 16.
        + (n as f64) * (peak * peak) as f64 * (shots as f64) * 8.;
    let dense_work = (dense_amplitudes as f64) * (gates.div_ceil(4).max(1) as f64)
        / (program.threads.max(1) as f64);
    Some(dense_width >= 20 && mps_work < dense_work)
}
