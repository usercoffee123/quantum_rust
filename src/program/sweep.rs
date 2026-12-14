use super::{Instruction, Plan, Program, ProgramOutput, SimulationMethod, Step, dispatch};
use crate::{CompileOptions, CompiledCircuit, CpuPools, Gate, SimError, error};
use serde::Deserialize;
use std::time::Instant;

/// A numeric binding for the ordered rotation targets of a prepared program.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterBinding {
    pub angles: Vec<f64>,
    pub phase: f64,
    pub seed: u64,
}

struct BoundBlock {
    step: usize,
    gates: Vec<Gate>,
    rotations: Vec<(usize, usize)>,
}

impl BoundBlock {
    fn bind(
        &mut self,
        plan: &mut Plan<'_>,
        width: usize,
        options: CompileOptions,
        angles: &[f64],
    ) -> Result<(), SimError> {
        let mut changed = false;
        for &(gate, slot) in &self.rotations {
            let theta = match &mut self.gates[gate] {
                Gate::Rx { theta, .. } | Gate::Ry { theta, .. } | Gate::Rz { theta, .. } => theta,
                _ => unreachable!("rotation positions were validated during preparation"),
            };
            changed |= theta.to_bits() != angles[slot].to_bits();
            *theta = angles[slot];
        }
        if changed {
            // A new angle can change which rewrites are numerically admissible.
            // Keep the original fusion policy and refresh only affected blocks.
            plan.body[self.step] =
                Step::Gates(CompiledCircuit::with_options(width, &self.gates, options)?);
        }
        Ok(())
    }
}

impl Program {
    /// Prepare an ideal dense plan once and stream one outcome per parameter row.
    ///
    /// Positions are zero-based instruction indices of top-level rotations, in
    /// ascending order. Measurements, if present, must be terminal.
    pub fn run_parameter_sweep<E>(
        &self,
        positions: &[usize],
        bindings: impl IntoIterator<Item = Result<ParameterBinding, SimError>>,
        pools: &mut CpuPools,
        mut emit: impl FnMut(Result<ProgramOutput, SimError>) -> Result<(), E>,
    ) -> Result<(), E> {
        let started = Instant::now();
        let compact = self
            .compact_terminal()
            .or_else(|| self.compact_samples_under_pressure());
        let program = compact.as_ref().unwrap_or(self);
        let plan = prepare(program, positions);
        let options = CompileOptions {
            optimize_cx: self.optimize,
            fusion: self.fusion,
        };
        let mut preparation_seconds = started.elapsed().as_secs_f64();
        let (mut plan, mut blocks) = match plan {
            Ok(plan) => plan,
            Err(err) => {
                for _ in bindings {
                    emit(Err(err.clone()))?;
                }
                return Ok(());
            }
        };

        for binding in bindings {
            let result = binding.and_then(|binding| {
                let started = Instant::now();
                if !binding.phase.is_finite()
                    || binding.angles.len() != positions.len()
                    || !binding.angles.iter().all(|v| v.is_finite())
                {
                    return Err(error("invalid parameter sweep angles or global phase"));
                }
                for block in &mut blocks {
                    block.bind(&mut plan, program.num_qubits, options, &binding.angles)?;
                }
                let compilation_seconds =
                    std::mem::take(&mut preparation_seconds) + started.elapsed().as_secs_f64();
                let mut output = program.run_plan(
                    &plan,
                    binding.phase,
                    binding.seed,
                    compilation_seconds,
                    pools,
                )?;
                output.num_qubits = self.num_qubits;
                if self.method == SimulationMethod::Automatic {
                    output.selected_method = Some(SimulationMethod::Statevector);
                }
                Ok(output)
            });
            emit(result)?;
        }
        Ok(())
    }
}

fn prepare<'a>(
    program: &'a Program,
    positions: &[usize],
) -> Result<(Plan<'a>, Vec<BoundBlock>), SimError> {
    if dispatch::select(program) != SimulationMethod::Statevector {
        return Err(error("parameter sweeps require the statevector method"));
    }
    if positions.windows(2).any(|pair| pair[0] >= pair[1])
        || positions.iter().any(|&index| {
            !matches!(
                program.instructions.get(index),
                Some(Instruction::Gate {
                    gate: Gate::Rx { .. } | Gate::Ry { .. } | Gate::Rz { .. }
                })
            )
        })
    {
        return Err(error(
            "parameter sweep positions must be ordered rotation instructions",
        ));
    }
    let plan = program.plan(SimulationMethod::Statevector)?;
    if plan.dynamic {
        return Err(error("prepared parameter sweeps require an ideal circuit"));
    }

    let mut gate_positions =
        program
            .instructions
            .iter()
            .enumerate()
            .filter_map(|(index, instruction)| {
                matches!(instruction, Instruction::Gate { .. }).then_some(index)
            });
    let mut slots = positions.iter().copied().enumerate().peekable();
    let mut blocks = Vec::new();
    for (step, op) in plan.body.iter().enumerate() {
        let Step::Gates(circuit) = op else { continue };
        let rotations: Vec<_> = gate_positions
            .by_ref()
            .take(circuit.source.len())
            .enumerate()
            .filter_map(|(gate, index)| {
                slots
                    .next_if(|&(_, position)| position == index)
                    .map(|(slot, _)| (gate, slot))
            })
            .collect();
        if !rotations.is_empty() {
            blocks.push(BoundBlock {
                step,
                gates: circuit.source.clone(),
                rotations,
            });
        }
    }
    debug_assert!(slots.next().is_none());
    Ok((plan, blocks))
}
