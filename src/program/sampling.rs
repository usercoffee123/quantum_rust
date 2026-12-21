use super::classical::ClassicalWord;
use super::measurement::{Measurement, Rng, ShotResults, report_bit};
use super::results::{Observable, weighted_expectation};
use super::{
    Budget, InitialState, Moments, PROGRAM_SCHEMA_VERSION, Plan, Program, ProgramOutput, Query,
    ReadoutError, ReadoutGroup, ResultValue, SimulationMethod, Step,
};
use crate::{
    BlasBackend, Gate, Precision, SimError, error, mps::MpsState, stabilizer::StabilizerState,
};
use std::{collections::BTreeMap, time::Instant};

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

    fn expectation(&mut self, pauli: &str) -> Result<f64, SimError> {
        match self {
            Self::Stabilizer(state) => state.expectation_pauli(pauli),
            Self::Mps(state) => state.expectation_pauli(pauli),
        }
    }

    fn query(&mut self, query: &Query, budget: &mut Budget) -> Result<ResultValue, SimError> {
        let Query::Expectation { terms } = query else {
            return Err(error(
                "this simulation method supports Pauli expectation results only",
            ));
        };
        budget.take(32)?;
        Ok(ResultValue::Scalar(weighted_expectation(terms, |pauli| {
            self.expectation(pauli)
        })?))
    }

    fn state_bytes(&self) -> usize {
        match self {
            Self::Stabilizer(state) => state.state_bytes(),
            Self::Mps(state) => state.state_bytes(),
        }
    }
}

impl Program {
    pub(super) fn run_sampling(
        &self,
        method: SimulationMethod,
        started: Instant,
    ) -> Result<ProgramOutput, SimError> {
        if self
            .results
            .iter()
            .any(|result| !matches!(&result.query, Query::Expectation { .. }))
        {
            return Err(error(
                "this simulation method supports Pauli expectation results only",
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
        let (mut state, execution_mode) = match method {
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
                    SamplingState::Mps(MpsState::with_truncation(
                        self.num_qubits,
                        self.memory_limit_bytes,
                        self.workspace_limit_bytes,
                        self.matrix_product_state_max_bond_dimension,
                        self.matrix_product_state_truncation_threshold,
                    )?),
                    "matrix_product_state",
                )
            }
            SimulationMethod::Statevector | SimulationMethod::DensityMatrix => {
                unreachable!("dense simulation has a separate runner")
            }
            SimulationMethod::Automatic => unreachable!("automatic selects a concrete method"),
        };
        let plan = self.plan(method)?;
        let shots = self.shots.unwrap_or(1);
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut shot_results =
            ShotResults::new(self.num_clbits, self.memory.then_some(shots), &mut budget)?;
        let mut moments = Vec::new();
        for label in plan.estimate_labels() {
            budget.take(label.len().saturating_add(128))?;
            moments.push(Moments::default());
        }
        let mut observations = Observations {
            positioned: vec![0.; plan.positioned_estimates.len()],
            snapshots: BTreeMap::new(),
            budget: &mut budget,
            record: true,
        };
        let compilation_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut discarded_weight = 0.;
        let mut exact = BTreeMap::new();
        if plan.dynamic {
            for shot in 0..shots {
                state.prepare(basis)?;
                let mut rng = Rng::for_shot(self.seed, shot);
                let mut word = ClassicalWord::default();
                run_steps(
                    &plan.body,
                    &mut state,
                    &plan.readout,
                    &mut rng,
                    &mut word,
                    &mut observations,
                    plan.max_loop_iterations,
                )?;
                observations.finish_estimates(&mut state, &plan, &mut moments)?;
                for &measurement in &plan.terminal {
                    measure(&mut state, measurement, &plan.readout, &mut rng, &mut word)?;
                }
                if plan.counts {
                    ReadoutGroup::apply(&plan.readout_groups, &mut word, &mut rng);
                    shot_results.record(shot, &word, observations.budget)?;
                }
                if let SamplingState::Mps(tensor) = &state {
                    discarded_weight += tensor.discarded_weight() / shots as f64;
                }
            }
            self.evaluate_local_results(&mut state, &mut exact, observations.budget)?;
        } else {
            state.prepare(basis)?;
            run_steps(
                &plan.body,
                &mut state,
                &plan.readout,
                &mut Rng::for_shot(self.seed, 0),
                &mut ClassicalWord::default(),
                &mut observations,
                plan.max_loop_iterations,
            )?;
            observations.finish_estimates(&mut state, &plan, &mut moments)?;
            self.evaluate_local_results(&mut state, &mut exact, observations.budget)?;
            if let SamplingState::Mps(tensor) = &state {
                discarded_weight = tensor.discarded_weight();
            }
            if plan.counts {
                let terminal = match &mut state {
                    SamplingState::Mps(tensor) => {
                        tensor.prepare_sampling()?;
                        None
                    }
                    SamplingState::Stabilizer(tableau) if shots > 1 => tableau.terminal_plan(
                        plan.terminal.iter().map(|&(qubit, _)| qubit),
                        self.workspace_limit_bytes,
                    )?,
                    SamplingState::Stabilizer(_) => None,
                };
                observations.record = false;
                for shot in 0..shots {
                    let mut rng = Rng::for_shot(self.seed, shot);
                    let mut word = ClassicalWord::default();
                    if let SamplingState::Mps(tensor) = &state {
                        let sampled = tensor.sample_basis(|| rng.uniform())?;
                        for &(qubit, bit) in &plan.terminal {
                            word.write(
                                bit,
                                report_bit(&plan.readout, qubit, sampled[qubit], &mut rng),
                            );
                        }
                    } else if let Some(terminal) = &terminal {
                        let mut draws = 0;
                        for (&(qubit, bit), expression) in plan.terminal.iter().zip(terminal) {
                            let sampled = expression.sample(&mut draws, || rng.uniform() >= 0.5);
                            word.write(bit, report_bit(&plan.readout, qubit, sampled, &mut rng));
                        }
                    } else {
                        if shots > 1 {
                            state.prepare(basis)?;
                            run_steps(
                                &plan.body,
                                &mut state,
                                &plan.readout,
                                &mut rng,
                                &mut word,
                                &mut observations,
                                plan.max_loop_iterations,
                            )?;
                        }
                        for &measurement in &plan.terminal {
                            measure(&mut state, measurement, &plan.readout, &mut rng, &mut word)?;
                        }
                    }
                    ReadoutGroup::apply(&plan.readout_groups, &mut word, &mut rng);
                    shot_results.record(shot, &word, observations.budget)?;
                }
            }
        }
        let (counts, memory) = shot_results.finish();
        let max_bond_dimension = match &state {
            SamplingState::Stabilizer(_) => None,
            SamplingState::Mps(tensor) => Some(tensor.max_bond_dimension()),
        };
        Ok(ProgramOutput {
            schema_version: PROGRAM_SCHEMA_VERSION,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes: state.state_bytes(),
            threads: self.threads,
            execution_mode,
            blas_backend: BlasBackend::Native,
            blas_blocks: 0,
            selected_method: None,
            compilation_seconds,
            execution_seconds: started.elapsed().as_secs_f64(),
            shots: self.shots,
            seed: self.shots.map(|_| self.seed),
            counts: plan.counts.then_some(counts),
            memory,
            results: exact,
            snapshots: observations.snapshots,
            estimates: plan
                .estimate_labels()
                .zip(moments)
                .map(|(label, stats)| (label.to_owned(), stats.finish(shots)))
                .collect(),
            trajectory: None,
            max_bond_dimension,
            mps_discarded_weight: (method == SimulationMethod::MatrixProductState)
                .then_some(discarded_weight),
        })
    }

    fn evaluate_local_results(
        &self,
        state: &mut SamplingState,
        results: &mut BTreeMap<String, ResultValue>,
        budget: &mut Budget,
    ) -> Result<(), SimError> {
        for result in &self.results {
            budget.take(result.label.len().saturating_add(64))?;
            results.insert(result.label.clone(), state.query(&result.query, budget)?);
        }
        Ok(())
    }
}

struct Observations<'a> {
    positioned: Vec<f64>,
    snapshots: BTreeMap<String, ResultValue>,
    budget: &'a mut Budget,
    record: bool,
}

impl Observations<'_> {
    fn finish_estimates(
        &self,
        state: &mut SamplingState,
        plan: &Plan<'_>,
        moments: &mut [Moments],
    ) -> Result<(), SimError> {
        let (positioned, final_estimates) = moments.split_at_mut(self.positioned.len());
        for (stats, &value) in positioned.iter_mut().zip(&self.positioned) {
            stats.push(value)?;
        }
        for (stats, (_, observable)) in final_estimates.iter_mut().zip(&plan.estimates) {
            stats.push(observable.evaluate_local(|pauli| state.expectation(pauli))?)?;
        }
        Ok(())
    }

    fn snapshot(
        &mut self,
        label: &str,
        query: &Query,
        state: &mut SamplingState,
    ) -> Result<(), SimError> {
        if self.record {
            self.budget.take(label.len().saturating_add(64))?;
            self.snapshots
                .insert(label.to_owned(), state.query(query, self.budget)?);
        }
        Ok(())
    }

    fn estimate(
        &mut self,
        index: usize,
        observable: &Observable,
        state: &mut SamplingState,
    ) -> Result<(), SimError> {
        if self.record {
            self.positioned[index] = observable.evaluate_local(|pauli| state.expectation(pauli))?;
        }
        Ok(())
    }
}

fn run_steps(
    steps: &[Step<'_>],
    state: &mut SamplingState,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut ClassicalWord,
    observations: &mut Observations<'_>,
    max_loop_iterations: usize,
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
            Step::If { condition, yes, no } => {
                let branch = if condition.evaluate(word)? { yes } else { no };
                run_steps(
                    &branch.body,
                    state,
                    readout,
                    rng,
                    word,
                    observations,
                    max_loop_iterations,
                )?;
            }
            Step::While { condition, branch } => {
                for iteration in 0.. {
                    if condition.evaluate(word)? == 0 {
                        break;
                    }
                    if iteration == max_loop_iterations {
                        return Err(error("while loop exceeds max_loop_iterations"));
                    }
                    run_steps(
                        &branch.body,
                        state,
                        readout,
                        rng,
                        word,
                        observations,
                        max_loop_iterations,
                    )?;
                }
            }
            Step::Channel(channel) => {
                for gate in channel.sample_paulis(rng).iter().flatten() {
                    state.apply(gate)?;
                }
            }
            Step::Save(label, query) => observations.snapshot(label, query, state)?,
            Step::Estimate(index, observable) => {
                observations.estimate(*index, observable, state)?
            }
            Step::Gates(_) => unreachable!("sampling methods use local gates"),
        }
    }
    Ok(())
}

fn measure(
    state: &mut SamplingState,
    (qubit, bit): Measurement,
    readout: &[Option<ReadoutError>],
    rng: &mut Rng,
    word: &mut ClassicalWord,
) -> Result<(), SimError> {
    let value = state.measure(qubit, rng)?;
    word.write(bit, report_bit(readout, qubit, value, rng));
    Ok(())
}
