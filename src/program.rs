//! Versioned execution of physical circuits with classical instructions and results.

mod measurement;
mod noise;
mod results;

pub use measurement::ReadoutError;
pub use noise::Channel;
pub use results::{Estimate, EstimateRequest, PauliTerm, Query, ResultRequest, ResultValue};

use crate::{
    Amplitude, CompileOptions, CompiledCircuit, Complex16, Complex32, Complex64, CpuExecutor, Gate,
    Precision, SimError, TypedStateVector, error,
};
use measurement::{
    Counts, Measurement, Rng, Sum, TerminalSampling, measure, measure_into, sample_trajectory,
    valid_norm,
};
use results::{Budget, Moments, Observable};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

fn one() -> usize {
    1
}
fn threshold() -> usize {
    65536
}
fn state_budget() -> usize {
    256 << 20
}
fn workspace_budget() -> usize {
    32 << 20
}
fn result_budget() -> usize {
    64 << 20
}
fn enabled() -> bool {
    true
}
const NORM_TOLERANCE: f64 = 1e-6;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub schema_version: u64,
    pub num_qubits: usize,
    #[serde(default)]
    pub num_clbits: usize,
    pub instructions: Vec<Instruction>,
    #[serde(default)]
    pub initial_state: InitialState,
    #[serde(default)]
    pub global_phase: f64,
    #[serde(default)]
    pub precision: Precision,
    #[serde(default = "one")]
    pub threads: usize,
    #[serde(default = "threshold")]
    pub parallel_threshold: usize,
    #[serde(default = "state_budget")]
    pub memory_limit_bytes: usize,
    #[serde(default = "workspace_budget")]
    pub workspace_limit_bytes: usize,
    #[serde(default = "result_budget")]
    pub result_limit_bytes: usize,
    #[serde(default = "enabled")]
    pub optimize: bool,
    #[serde(default = "enabled")]
    pub fusion: bool,
    #[serde(default)]
    pub shots: Option<usize>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub readout_errors: Vec<ReadoutError>,
    #[serde(default)]
    pub results: Vec<ResultRequest>,
    #[serde(default)]
    pub estimates: Vec<EstimateRequest>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InitialState {
    #[default]
    Zero,
    Basis {
        index: usize,
    },
    Amplitudes {
        values: Vec<[f64; 2]>,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Instruction {
    Gate {
        gate: Gate,
    },
    Measure {
        qubit: usize,
        bit: usize,
    },
    Reset {
        qubit: usize,
    },
    If {
        bit: usize,
        value: bool,
        then_gates: Vec<Gate>,
        #[serde(default)]
        else_gates: Vec<Gate>,
        #[serde(default)]
        then_phase: f64,
        #[serde(default)]
        else_phase: f64,
    },
    Save {
        label: String,
        query: Query,
    },
    Channel {
        channel: Channel,
    },
}

#[derive(Debug, Serialize)]
pub struct ProgramOutput {
    pub schema_version: u64,
    pub num_qubits: usize,
    pub num_clbits: usize,
    pub precision: Precision,
    pub state_bytes: usize,
    pub threads: usize,
    pub execution_mode: &'static str,
    pub compilation_seconds: f64,
    pub execution_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counts: Option<BTreeMap<String, u64>>,
    pub results: BTreeMap<String, ResultValue>,
    pub snapshots: BTreeMap<String, ResultValue>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub estimates: BTreeMap<String, Estimate>,
}

enum Step<'a> {
    Gates(CompiledCircuit),
    Measure(Measurement),
    Reset(usize),
    If {
        bit: usize,
        value: bool,
        yes: Branch,
        no: Branch,
    },
    Save(&'a str, &'a Query),
    Channel(&'a Channel),
}

struct Branch {
    gates: Box<CompiledCircuit>,
    phase: f64,
}

struct Plan<'a> {
    body: Vec<Step<'a>>,
    terminal: Vec<Measurement>,
    dynamic: bool,
    counts: bool,
    readout: Vec<Option<ReadoutError>>,
    estimates: Vec<(&'a str, Observable)>,
}

fn physical(gate: &Gate) -> Result<(), SimError> {
    if let Gate::U { matrix: m, .. } = gate {
        for a in 0..2 {
            for b in 0..2 {
                let dot = m[0][a].conj() * m[0][b] + m[1][a].conj() * m[1][b];
                let diff = dot - f64::from(a == b);
                if !diff.norm().is_finite() || diff.norm() > NORM_TOLERANCE {
                    return Err(error("program gates must be unitary"));
                }
            }
        }
    }
    Ok(())
}

impl Program {
    pub fn run(&self) -> Result<ProgramOutput, SimError> {
        let start = Instant::now();
        let plan = self.plan()?;
        let compilation_seconds = start.elapsed().as_secs_f64();
        match self.precision {
            Precision::F64 => self.run_typed::<Complex64>(plan, compilation_seconds),
            Precision::F32 => self.run_typed::<Complex32>(plan, compilation_seconds),
            Precision::F16 => self.run_typed::<Complex16>(plan, compilation_seconds),
        }
    }

    fn compile(&self, gates: &[Gate]) -> Result<CompiledCircuit, SimError> {
        for gate in gates {
            physical(gate)?;
        }
        CompiledCircuit::with_options(
            self.num_qubits,
            gates,
            CompileOptions {
                optimize_cx: self.optimize,
                fusion: self.fusion,
            },
        )
    }

    fn plan(&self) -> Result<Plan<'_>, SimError> {
        if self.schema_version != 1 {
            return Err(error("unsupported program schema_version"));
        }
        if self.num_qubits >= usize::BITS as usize {
            return Err(error("register width overflows address space"));
        }
        if self.num_clbits > 64 {
            return Err(error("programs support at most 64 classical bits"));
        }
        if !self.global_phase.is_finite() {
            return Err(error("global phase must be finite"));
        }
        self.initial_state.validate(self.num_qubits)?;
        let mut readout = vec![None; self.num_qubits];
        for item in &self.readout_errors {
            if !noise::probability(item.p_1_given_0) || !noise::probability(item.p_0_given_1) {
                return Err(error("readout probabilities must be in [0, 1]"));
            }
            let slot = readout
                .get_mut(item.qubit)
                .ok_or_else(|| error("readout qubit outside register"))?;
            if slot.replace(item.clone()).is_some() {
                return Err(error("duplicate readout error for qubit"));
            }
        }
        let tail_start = self
            .instructions
            .iter()
            .rposition(|op| !matches!(op, Instruction::Measure { .. }))
            .map_or(0, |i| i + 1);
        let dynamic = self.instructions[..tail_start].iter().any(|op| {
            matches!(
                op,
                Instruction::Measure { .. }
                    | Instruction::Reset { .. }
                    | Instruction::If { .. }
                    | Instruction::Channel { .. }
            )
        });
        let counts = self
            .instructions
            .iter()
            .any(|op| matches!(op, Instruction::Measure { .. }));
        if self.shots == Some(0) {
            return Err(error("shots must be positive"));
        }
        if (dynamic || counts || !self.estimates.is_empty()) != self.shots.is_some() {
            return Err(error(
                "shots are required for measurement, dynamic instructions or estimates, and omitted otherwise",
            ));
        }
        if dynamic && self.shots.unwrap() > 1 {
            if !counts && self.estimates.is_empty() {
                return Err(error(
                    "multiple dynamic shots require at least one measurement or estimate",
                ));
            }
            if !self.results.is_empty()
                || self
                    .instructions
                    .iter()
                    .any(|op| matches!(op, Instruction::Save { .. }))
            {
                return Err(error(
                    "dynamic multi-shot programs return counts or estimates, not state results or snapshots",
                ));
            }
        }
        let mut labels = BTreeSet::new();
        let mut register_label = |label: &str| -> Result<(), SimError> {
            if label.is_empty() || !labels.insert(label.to_owned()) {
                return Err(error(
                    "result, snapshot and estimate labels must be nonempty and unique",
                ));
            }
            Ok(())
        };
        for result in &self.results {
            register_label(&result.label)?;
            result.query.validate(self.num_qubits)?;
        }
        let mut estimates = Vec::new();
        for request in &self.estimates {
            register_label(&request.label)?;
            Observable::validate(&request.terms, self.num_qubits)?;
            estimates.push((request.label.as_str(), Observable::new(&request.terms)));
        }
        let qubit = |q| {
            if q < self.num_qubits {
                Ok(())
            } else {
                Err(error("qubit outside register"))
            }
        };
        let bit = |b| {
            if b < self.num_clbits {
                Ok(())
            } else {
                Err(error("classical bit outside register"))
            }
        };
        let branch = |gates: &[Gate], phase: f64| {
            if !phase.is_finite() {
                return Err(error("conditional phase must be finite"));
            }
            Ok(Branch {
                gates: Box::new(self.compile(gates)?),
                phase,
            })
        };
        let mut body = Vec::new();
        let mut terminal = Vec::new();
        let mut pending = Vec::new();
        for (i, step) in self.instructions.iter().enumerate() {
            if let Instruction::Gate { gate } = step {
                pending.push(gate.clone());
                continue;
            }
            if !pending.is_empty() {
                body.push(Step::Gates(self.compile(&pending)?));
                pending.clear();
            }
            match step {
                Instruction::Gate { .. } => unreachable!(),
                Instruction::Measure { qubit: q, bit: c } => {
                    qubit(*q)?;
                    bit(*c)?;
                    if i >= tail_start {
                        terminal.push((*q, *c));
                    } else {
                        body.push(Step::Measure((*q, *c)));
                    }
                }
                Instruction::Reset { qubit: q } => {
                    qubit(*q)?;
                    body.push(Step::Reset(*q));
                }
                Instruction::If {
                    bit: c,
                    value,
                    then_gates,
                    else_gates,
                    then_phase,
                    else_phase,
                } => {
                    bit(*c)?;
                    body.push(Step::If {
                        bit: *c,
                        value: *value,
                        yes: branch(then_gates, *then_phase)?,
                        no: branch(else_gates, *else_phase)?,
                    });
                }
                Instruction::Save { label, query } => {
                    register_label(label)?;
                    query.validate(self.num_qubits)?;
                    body.push(Step::Save(label, query));
                }
                Instruction::Channel { channel } => {
                    if self.precision == Precision::F16 {
                        return Err(error("noisy trajectories require f32 or f64 state storage"));
                    }
                    channel.validate(self.num_qubits)?;
                    body.push(Step::Channel(channel));
                }
            }
        }
        if !pending.is_empty() {
            body.push(Step::Gates(self.compile(&pending)?));
        }
        Ok(Plan {
            body,
            terminal,
            dynamic,
            counts,
            readout,
            estimates,
        })
    }

    fn run_typed<A: Amplitude>(
        &self,
        plan: Plan<'_>,
        compilation_seconds: f64,
    ) -> Result<ProgramOutput, SimError> {
        let executor =
            CpuExecutor::new(self.threads)?.with_parallel_threshold(self.parallel_threshold);
        let mut state =
            TypedStateVector::<A>::with_memory_limit(self.num_qubits, self.memory_limit_bytes)?;
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut snapshots = BTreeMap::new();
        let mut counts = Counts::new(self.num_clbits);
        let mut moments = Vec::new();
        for (label, _) in &plan.estimates {
            budget.take(label.len().saturating_add(128))?;
            moments.push(Moments::default());
        }
        let start = Instant::now();
        let execution_mode = if plan.dynamic {
            "trajectory"
        } else if plan.counts {
            "terminal_sampling"
        } else {
            "ideal"
        };
        let repeats = if plan.dynamic { self.shots.unwrap() } else { 1 };
        let joint_tail = plan.dynamic && !plan.terminal.is_empty() && self.results.is_empty();
        for shot in 0..repeats {
            self.initial_state.prepare(self.global_phase, &mut state);
            let mut word = 0u64;
            let mut rng = Rng::for_shot(self.seed, shot);
            for step in &plan.body {
                match step {
                    Step::Gates(circuit) => executor.run_compiled(&mut state, circuit)?,
                    Step::Measure(instruction) => {
                        measure_into(&mut state, *instruction, &plan.readout, &mut word, &mut rng)?;
                    }
                    Step::Reset(q) => {
                        if measure(&mut state, *q, &mut rng)? {
                            executor.run(&mut state, &[Gate::X { target: *q }])?;
                        }
                    }
                    Step::If {
                        bit,
                        value,
                        yes,
                        no,
                    } => {
                        let branch = if (word >> bit & 1 != 0) == *value {
                            yes
                        } else {
                            no
                        };
                        executor.run_compiled(&mut state, &branch.gates)?;
                        if branch.phase != 0. {
                            let coefficient =
                                A::coefficient(Complex64::from_polar(1., branch.phase));
                            for a in &mut state.data {
                                *a = A::store(coefficient * a.load());
                            }
                        }
                    }
                    Step::Save(label, query) => {
                        budget.take(label.len() + 64)?;
                        snapshots.insert((*label).to_owned(), query.evaluate(&state, &mut budget)?);
                    }
                    Step::Channel(channel) => channel.apply(&executor, &mut state, &mut rng)?,
                }
            }
            let norm = if joint_tail || !moments.is_empty() {
                valid_norm(state.norm_sqr())?
            } else {
                1.
            };
            // Ensemble observables see the state before terminal measurement, not the readout.
            for ((_, observable), stats) in plan.estimates.iter().zip(&mut moments) {
                stats.push(observable.evaluate(&state, norm)?)?;
            }
            if plan.dynamic && plan.counts {
                if joint_tail {
                    sample_trajectory(
                        &state,
                        norm,
                        &plan.terminal,
                        &plan.readout,
                        &mut word,
                        &mut rng,
                    );
                } else {
                    // A single dynamic shot with exact final results still exposes collapsed state.
                    for &instruction in &plan.terminal {
                        measure_into(&mut state, instruction, &plan.readout, &mut word, &mut rng)?;
                    }
                }
                counts.record(word, &mut budget)?;
            }
        }
        if !plan.dynamic && !plan.terminal.is_empty() {
            TerminalSampling {
                instructions: &plan.terminal,
                readout: &plan.readout,
                shots: self.shots.unwrap(),
                seed: self.seed,
                workspace_bytes: self.workspace_limit_bytes,
            }
            .sample(&state, &mut counts, &mut budget)?;
        }
        let mut results = BTreeMap::new();
        for result in &self.results {
            budget.take(result.label.len() + 64)?;
            results.insert(
                result.label.clone(),
                result.query.evaluate(&state, &mut budget)?,
            );
        }
        Ok(ProgramOutput {
            schema_version: 1,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes: state.state_bytes(),
            threads: self.threads,
            execution_mode,
            compilation_seconds,
            execution_seconds: start.elapsed().as_secs_f64(),
            shots: self.shots,
            seed: self.shots.map(|_| self.seed),
            counts: plan.counts.then(|| counts.finish()),
            results,
            snapshots,
            estimates: plan
                .estimates
                .into_iter()
                .zip(moments)
                .map(|((label, _), stats)| (label.to_owned(), stats.finish(self.shots.unwrap())))
                .collect(),
        })
    }
}

impl InitialState {
    fn validate(&self, n: usize) -> Result<(), SimError> {
        match self {
            Self::Zero => Ok(()),
            Self::Basis { index } if *index < 1 << n => Ok(()),
            Self::Basis { .. } => Err(error("initial basis index outside register")),
            Self::Amplitudes { values } => {
                if values.len() != 1 << n {
                    return Err(error(
                        "initial amplitudes must have exactly 2^num_qubits entries",
                    ));
                }
                let mut norm = Sum::default();
                for &[re, im] in values {
                    if !re.is_finite() || !im.is_finite() {
                        return Err(error("initial amplitudes must be finite"));
                    }
                    norm.add(Complex64::new(re, im).norm_sqr());
                }
                if !norm.get().is_finite() || (norm.get() - 1.).abs() > NORM_TOLERANCE {
                    return Err(error("initial amplitudes must have unit norm"));
                }
                Ok(())
            }
        }
    }

    fn prepare<A: Amplitude>(&self, phase: f64, state: &mut TypedStateVector<A>) {
        let scalar = Complex64::from_polar(1., phase);
        match self {
            Self::Zero => {
                state.reset();
                state.data[0] = A::store(A::coefficient(scalar));
            }
            Self::Basis { index } => {
                state.data.fill(A::zero());
                state.data[*index] = A::store(A::coefficient(scalar));
            }
            Self::Amplitudes { values } => {
                for (slot, &[re, im]) in state.data.iter_mut().zip(values) {
                    let z = Complex64::new(re, im);
                    *slot = A::store(A::coefficient(if phase == 0. { z } else { z * scalar }));
                }
            }
        }
    }
}
