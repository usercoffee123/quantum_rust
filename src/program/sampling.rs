use super::measurement::{Measurement, Rng, ShotResults, report_bit, write_bit};
use super::{
    Budget, InitialState, Program, ProgramOutput, ReadoutError, ReadoutGroup, SimulationMethod,
    Step,
};
use crate::{Gate, Precision, SimError, error, mps::MpsState, stabilizer::StabilizerState};
use std::time::Instant;

enum SamplingState {
    Stabilizer(StabilizerState),
    Mps(MpsState),
}

impl SamplingState {
    fn prepare(&mut self, mut basis: usize) -> Result<(), SimError> {
        match self {
            Self::Mps(state) => state.reset_basis(basis),
            Self::Stabilizer(state) => {
                state.reset();
                while basis != 0 {
                    state.apply(&Gate::X {
                        target: basis.trailing_zeros() as usize,
                    })?;
                    basis &= basis - 1;
                }
                Ok(())
            }
        }
    }

    fn apply(&mut self, gate: &Gate) -> Result<(), SimError> {
        match self {
            Self::Stabilizer(state) => state.apply(gate),
            Self::Mps(state) => state.apply(gate),
        }
    }

    fn measure(&mut self, qubit: usize, rng: &mut Rng) -> Result<bool, SimError> {
        match self {
            Self::Stabilizer(state) => state.measure_z(qubit, || rng.uniform() >= 0.5),
            Self::Mps(state) => state.measure_z(qubit, || rng.uniform()),
        }
    }

    fn reset(&mut self, qubit: usize, rng: &mut Rng) -> Result<(), SimError> {
        match self {
            Self::Stabilizer(state) => state.reset_qubit(qubit, || rng.uniform() >= 0.5),
            Self::Mps(state) => state.reset_qubit(qubit, || rng.uniform()),
        }
    }

    fn state_bytes(&self) -> usize {
        match self {
            Self::Stabilizer(state) => state.state_bytes(),
            Self::Mps(state) => state.state_bytes(),
        }
    }
}

impl Program {
    pub(super) fn run_sampling(&self, started: Instant) -> Result<ProgramOutput, SimError> {
        if !self.results.is_empty() || !self.estimates.is_empty() {
            return Err(error(
                "this simulation method supports classical sampling results only",
            ));
        }
        let basis = match self.initial_state {
            InitialState::Zero => 0,
            InitialState::Basis { index } => index,
            InitialState::Amplitudes { .. } => {
                return Err(error(
                    "this simulation method requires a zero or basis initial state",
                ));
            }
        };
        if self.threads == 0 {
            return Err(error("threads must be positive"));
        }
        let shots = self
            .shots
            .filter(|&shots| shots != 0)
            .ok_or_else(|| error("this simulation method requires positive shots"))?;
        let (mut state, execution_mode) = match self.method {
            SimulationMethod::Stabilizer => (
                SamplingState::Stabilizer(StabilizerState::with_memory_limit(
                    self.num_qubits,
                    self.memory_limit_bytes,
                )?),
                "stabilizer",
            ),
            SimulationMethod::MatrixProductState => {
                if self.precision != Precision::F64 {
                    return Err(error("matrix product state requires f64 precision"));
                }
                (
                    SamplingState::Mps(MpsState::with_limits(
                        self.num_qubits,
                        self.memory_limit_bytes,
                        self.workspace_limit_bytes,
                    )?),
                    "matrix_product_state",
                )
            }
            SimulationMethod::Statevector => unreachable!("dense simulation has a separate runner"),
        };
        let plan = self.plan()?;
        if !plan.counts {
            return Err(error("this simulation method requires a measurement"));
        }
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut results =
            ShotResults::new(self.num_clbits, self.memory.then_some(shots), &mut budget)?;
        let compilation_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        if self.method == SimulationMethod::MatrixProductState && !plan.dynamic {
            state.prepare(basis)?;
            let mut unused_word = 0;
            let mut unused_rng = Rng::for_shot(self.seed, 0);
            run_steps(
                &plan.body,
                &mut state,
                &plan.readout,
                &mut unused_rng,
                &mut unused_word,
            )?;
            let SamplingState::Mps(tensor) = &mut state else {
                unreachable!("only MPS has a prepared sampling path");
            };
            tensor.prepare_sampling()?;
            for shot in 0..shots {
                let mut rng = Rng::for_shot(self.seed, shot);
                let sampled = tensor.sample_basis(|| rng.uniform())?;
                let mut word = 0;
                for &(qubit, bit) in &plan.terminal {
                    write_bit(
                        &mut word,
                        bit,
                        report_bit(&plan.readout, qubit, sampled[qubit], &mut rng),
                    );
                }
                let word = ReadoutGroup::apply(&plan.readout_groups, word, &mut rng);
                results.record(shot, word, &mut budget)?;
            }
        } else {
            for shot in 0..shots {
                state.prepare(basis)?;
                let mut rng = Rng::for_shot(self.seed, shot);
                let mut word = 0;
                run_steps(&plan.body, &mut state, &plan.readout, &mut rng, &mut word)?;
                for &measurement in &plan.terminal {
                    measure(&mut state, measurement, &plan.readout, &mut rng, &mut word)?;
                }
                let word = ReadoutGroup::apply(&plan.readout_groups, word, &mut rng);
                results.record(shot, word, &mut budget)?;
            }
        }
        let (counts, memory) = results.finish();
        let max_bond_dimension = match &state {
            SamplingState::Stabilizer(_) => None,
            SamplingState::Mps(tensor) => Some(tensor.max_bond_dimension()),
        };
        Ok(ProgramOutput {
            schema_version: 1,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes: state.state_bytes(),
            threads: self.threads,
            execution_mode,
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
            max_bond_dimension,
        })
    }
}

fn run_steps(
    steps: &[Step<'_>],
    state: &mut SamplingState,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut u64,
) -> Result<(), SimError> {
    for step in steps {
        match step {
            Step::LocalGates(gates) => {
                for gate in gates {
                    state.apply(gate)?;
                }
            }
            Step::Measure(measurement) => measure(state, *measurement, readout, rng, word)?,
            Step::Reset(qubit) => state.reset(*qubit, rng)?,
            Step::Initialize(targets, initial) => {
                for (bit, &target) in targets.iter().enumerate() {
                    state.reset(target, rng)?;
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
                unreachable!("sampling methods validate their instruction set")
            }
        }
    }
    Ok(())
}

fn measure(
    state: &mut SamplingState,
    (qubit, bit): Measurement,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut u64,
) -> Result<(), SimError> {
    let value = state.measure(qubit, rng)?;
    write_bit(word, bit, report_bit(readout, qubit, value, rng));
    Ok(())
}
