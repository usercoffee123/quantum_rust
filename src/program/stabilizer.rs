use super::measurement::{Measurement, Rng, ShotResults, report_bit, write_bit};
use super::{Budget, InitialState, Program, ProgramOutput, ReadoutError, ReadoutGroup, Step};
use crate::{Gate, SimError, error, stabilizer::StabilizerState};
use std::time::Instant;

impl Program {
    pub(super) fn run_stabilizer(&self, started: Instant) -> Result<ProgramOutput, SimError> {
        if !self.results.is_empty() || !self.estimates.is_empty() {
            return Err(error("stabilizer supports classical sampling results only"));
        }
        let basis = match self.initial_state {
            InitialState::Zero => 0,
            InitialState::Basis { index } => index,
            InitialState::Amplitudes { .. } => {
                return Err(error("stabilizer requires a zero or basis initial state"));
            }
        };
        if self.threads == 0 {
            return Err(error("threads must be positive"));
        }
        let shots = self
            .shots
            .filter(|&shots| shots != 0)
            .ok_or_else(|| error("stabilizer requires positive shots"))?;
        let mut state =
            StabilizerState::with_memory_limit(self.num_qubits, self.memory_limit_bytes)?;
        let plan = self.plan()?;
        if !plan.counts {
            return Err(error("stabilizer requires a measurement"));
        }
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut results =
            ShotResults::new(self.num_clbits, self.memory.then_some(shots), &mut budget)?;
        let compilation_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        for shot in 0..shots {
            state.reset();
            let mut bits = basis;
            while bits != 0 {
                state.apply(&Gate::X {
                    target: bits.trailing_zeros() as usize,
                })?;
                bits &= bits - 1;
            }
            let mut rng = Rng::for_shot(self.seed, shot);
            let mut word = 0;
            run_steps(&plan.body, &mut state, &plan.readout, &mut rng, &mut word)?;
            for &measurement in &plan.terminal {
                measure(&mut state, measurement, &plan.readout, &mut rng, &mut word)?;
            }
            let word = ReadoutGroup::apply(&plan.readout_groups, word, &mut rng);
            results.record(shot, word, &mut budget)?;
        }
        let (counts, memory) = results.finish();
        Ok(ProgramOutput {
            schema_version: 1,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes: state.state_bytes(),
            threads: self.threads,
            execution_mode: "stabilizer",
            compilation_seconds,
            execution_seconds: started.elapsed().as_secs_f64(),
            shots: Some(shots),
            seed: Some(self.seed),
            counts: Some(counts),
            memory,
            results: Default::default(),
            snapshots: Default::default(),
            estimates: Default::default(),
            trajectory: None,
        })
    }
}

fn run_steps(
    steps: &[Step<'_>],
    state: &mut StabilizerState,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut u64,
) -> Result<(), SimError> {
    for step in steps {
        match step {
            Step::Clifford(gates) => {
                for gate in gates {
                    state.apply(gate)?;
                }
            }
            Step::Measure(measurement) => measure(state, *measurement, readout, rng, word)?,
            Step::Reset(qubit) => state.reset_qubit(*qubit, || rng.uniform() >= 0.5)?,
            Step::Initialize(targets, initial) => {
                for (bit, &target) in targets.iter().enumerate() {
                    state.reset_qubit(target, || rng.uniform() >= 0.5)?;
                    if let InitialState::Basis { index } = initial
                        && index.checked_shr(bit as u32).unwrap_or(0) & 1 != 0
                    {
                        state.apply(&Gate::X { target })?;
                    }
                }
            }
            Step::If {
                mask,
                value,
                yes,
                no,
            } => {
                let branch = if *word & mask == *value { yes } else { no };
                run_steps(&branch.body, state, readout, rng, word)?;
            }
            Step::Channel(channel) => {
                for gate in channel.sample_paulis(rng).iter().flatten() {
                    state.apply(gate)?;
                }
            }
            Step::Gates(_) | Step::Save(..) | Step::Estimate(..) => {
                unreachable!("stabilizer validates its instruction set")
            }
        }
    }
    Ok(())
}

fn measure(
    state: &mut StabilizerState,
    (qubit, bit): Measurement,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut u64,
) -> Result<(), SimError> {
    let value = state.measure_z(qubit, || rng.uniform() >= 0.5)?;
    write_bit(word, bit, report_bit(readout, qubit, value, rng));
    Ok(())
}
