//! Versioned execution of physical circuits with classical instructions and results.

mod classical;
mod compaction;
mod compiler;
mod initialize;
mod kraus;
mod measurement;
mod noise;
mod results;
mod shot_branching;
mod sweep;
mod trajectory;

pub use classical::{ClassicalBinary, ClassicalExpr, ClassicalUnary};
use classical::{ClassicalWord, Condition};
pub use measurement::{CorrelatedReadout, ReadoutError, ShotMemory};
pub use noise::{Channel, PauliPairTerm};
pub use results::{Estimate, EstimateRequest, PauliTerm, Query, ResultRequest, ResultValue};
pub use sweep::ParameterBinding;
pub use trajectory::{TrajectoryExecution, TrajectoryParallelism};

use crate::{
    Amplitude, BlasBackend, CompiledCircuit, Complex16, Complex32, Complex64, CpuPools, Gate,
    KernelBackend, Precision, SimError, TypedStateVector, error,
};
use measurement::{Measurement, ReadoutGroup, ShotResults, Sum, TerminalSampling};
use results::{Budget, Moments, Observable};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};
use trajectory::{Runner, Schedule};

/// The JSON schema version used by the typed program API.
pub const PROGRAM_SCHEMA_VERSION: u64 = 1;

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
fn loop_limit() -> usize {
    1_000_000
}
fn enabled() -> bool {
    true
}
const NORM_TOLERANCE: f64 = 1e-6;
const MAX_CONDITIONAL_DEPTH: usize = 32;

/// Simulator method accepted by versioned program requests.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SimulationMethod {
    #[default]
    Statevector,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub schema_version: u64,
    #[serde(default)]
    pub method: SimulationMethod,
    pub num_qubits: usize,
    #[serde(default)]
    pub num_clbits: usize,
    /// Internal classical storage beyond the visible output register.
    #[serde(default)]
    pub num_scratch_bits: usize,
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
    #[serde(default = "loop_limit")]
    pub max_loop_iterations: usize,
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
    /// Retained for deserializing existing requests. Execution uses native kernels.
    #[serde(default)]
    pub blas_backend: BlasBackend,
    #[serde(default)]
    pub kernel_backend: KernelBackend,
    #[serde(default)]
    pub shots: Option<usize>,
    #[serde(default)]
    pub memory: bool,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub readout_errors: Vec<ReadoutError>,
    #[serde(default)]
    pub correlated_readout: Vec<CorrelatedReadout>,
    #[serde(default)]
    pub results: Vec<ResultRequest>,
    #[serde(default)]
    pub estimates: Vec<EstimateRequest>,
    #[serde(default = "enabled")]
    pub trajectory_checkpoint: bool,
    #[serde(default)]
    pub trajectory_parallelism: TrajectoryParallelism,
    /// Share dense states across shots until an instruction makes them diverge.
    #[serde(default)]
    pub shot_branching: bool,
    /// Reuse a single basis distribution for eligible trailing Pauli noise.
    /// Opt-in because a fixed seed may produce a different sample in this mode.
    #[serde(default)]
    pub terminal_pauli_sampling: bool,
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
    Store {
        bits: Vec<usize>,
        value: ClassicalExpr,
        #[serde(default)]
        index: Option<ClassicalExpr>,
    },
    Initialize {
        targets: Vec<usize>,
        state: InitialState,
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
    /// Compare the selected classical bits to an already positioned value.
    IfElse {
        mask: u64,
        value: u64,
        then_instructions: Vec<Instruction>,
        #[serde(default)]
        else_instructions: Vec<Instruction>,
        #[serde(default)]
        then_phase: f64,
        #[serde(default)]
        else_phase: f64,
    },
    IfExpr {
        condition: ClassicalExpr,
        then_instructions: Vec<Instruction>,
        #[serde(default)]
        else_instructions: Vec<Instruction>,
        #[serde(default)]
        then_phase: f64,
        #[serde(default)]
        else_phase: f64,
    },
    While {
        condition: ClassicalExpr,
        instructions: Vec<Instruction>,
        #[serde(default)]
        phase: f64,
    },
    For {
        iterations: Vec<LoopBody>,
    },
    Break,
    Continue,
    Save {
        label: String,
        query: Query,
    },
    SaveSampled {
        label: String,
        query: Query,
        #[serde(default)]
        conditional: bool,
        #[serde(default)]
        per_shot: bool,
        #[serde(default)]
        average: bool,
    },
    SaveEstimate {
        label: String,
        terms: Vec<PauliTerm>,
    },
    Channel {
        channel: Channel,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopBody {
    pub instructions: Vec<Instruction>,
    #[serde(default)]
    pub phase: f64,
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
    pub kernel_backend: &'static str,
    pub qblas_wide_blocks: usize,
    pub compilation_seconds: f64,
    pub execution_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counts: Option<BTreeMap<String, u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<ShotMemory>,
    pub results: BTreeMap<String, ResultValue>,
    pub snapshots: BTreeMap<String, ResultValue>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub estimates: BTreeMap<String, Estimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<TrajectoryExecution>,
}

enum Step<'a> {
    Gates(CompiledCircuit),
    Measure(Measurement),
    Reset(usize),
    Store(&'a [usize], &'a ClassicalExpr, Option<&'a ClassicalExpr>),
    Initialize(&'a [usize], &'a InitialState),
    If {
        condition: Condition<'a>,
        yes: Branch<'a>,
        no: Branch<'a>,
    },
    While {
        condition: &'a ClassicalExpr,
        branch: Branch<'a>,
    },
    For(Vec<Branch<'a>>),
    Break,
    Continue,
    Save(Snapshot<'a>),
    Estimate(usize, Observable),
    Channel(&'a Channel),
}

struct Snapshot<'a> {
    label: &'a str,
    query: &'a Query,
    conditional: bool,
    per_shot: bool,
    average: bool,
}

type SnapshotMeans = BTreeMap<(String, String), (usize, usize)>;

impl Snapshot<'_> {
    fn record<A: Amplitude>(
        &self,
        snapshots: &mut BTreeMap<String, ResultValue>,
        word: &ClassicalWord,
        width: usize,
        state: &TypedStateVector<A>,
        budget: &mut Budget,
        means: &mut SnapshotMeans,
    ) -> Result<(), SimError> {
        let mut key = self.label.to_owned();
        let destination = if self.conditional {
            let mut visible = word.clone();
            visible.truncate(width);
            key = visible.hex();
            if !snapshots.contains_key(self.label) {
                budget.take(self.label.len().saturating_add(64))?;
            }
            let grouped = snapshots
                .entry(self.label.to_owned())
                .or_insert_with(|| ResultValue::Conditional(BTreeMap::new()));
            let ResultValue::Conditional(grouped) = grouped else {
                return Err(error("snapshot label was used with a different mode"));
            };
            grouped
        } else {
            snapshots
        };
        if self.per_shot {
            budget.take(key.len().saturating_add(64))?;
            append_sample(destination, &key, self.query.evaluate(state, budget)?)?;
        } else {
            let entry = means
                .entry((self.label.to_owned(), key.clone()))
                .or_default();
            if let Some(value) = destination.get_mut(&key) {
                let sample = self.query.evaluate(state, &mut Budget::new(entry.1))?;
                if self.average {
                    entry.0 += 1;
                    value.update_mean(sample, entry.0)?;
                } else {
                    *value = sample;
                }
            } else {
                budget.take(key.len().saturating_add(64))?;
                let before = budget.remaining();
                destination.insert(key, self.query.evaluate(state, budget)?);
                *entry = (1, before - budget.remaining());
            }
        }
        Ok(())
    }
}

fn append_sample(
    values: &mut BTreeMap<String, ResultValue>,
    label: &str,
    value: ResultValue,
) -> Result<(), SimError> {
    let samples = values
        .entry(label.to_owned())
        .or_insert_with(|| ResultValue::Samples(Vec::new()));
    let ResultValue::Samples(samples) = samples else {
        return Err(error("snapshot label was used with a different mode"));
    };
    samples.push(value);
    Ok(())
}

struct Branch<'a> {
    body: Vec<Step<'a>>,
    phase: f64,
}

struct Plan<'a> {
    body: Vec<Step<'a>>,
    terminal: Vec<Measurement>,
    dynamic: bool,
    has_loop: bool,
    has_sampled_snapshots: bool,
    max_loop_iterations: usize,
    counts: bool,
    hex_counts: bool,
    readout: Vec<Option<ReadoutError>>,
    readout_groups: Vec<ReadoutGroup>,
    estimates: Vec<(&'a str, Observable)>,
    positioned_estimates: Vec<&'a str>,
}

impl<'a> Plan<'a> {
    fn estimate_labels(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.positioned_estimates
            .iter()
            .copied()
            .chain(self.estimates.iter().map(|(label, _)| *label))
    }

    fn estimate_count(&self) -> usize {
        self.positioned_estimates.len() + self.estimates.len()
    }

    fn terminal_pauli(&self) -> Option<(Option<&CompiledCircuit>, &[Step<'a>])> {
        let (prefix, noise) = match self.body.split_first() {
            Some((Step::Gates(prefix), suffix)) => (Some(prefix), suffix),
            _ => (None, self.body.as_slice()),
        };
        (!noise.is_empty()
            && noise.iter().all(
                |step| matches!(step, Step::Channel(channel) if channel.has_terminal_bit_flips()),
            ))
        .then_some((prefix, noise))
    }
}

impl Program {
    /// Construct a program directly from typed instructions, using the same
    /// defaults as a versioned JSON request.
    ///
    /// Set `shots` for measurement or trajectory execution. `run` validates
    /// instructions, result requests, and resource limits.
    pub fn new(num_qubits: usize, num_clbits: usize, instructions: Vec<Instruction>) -> Self {
        Self {
            schema_version: PROGRAM_SCHEMA_VERSION,
            method: SimulationMethod::default(),
            num_qubits,
            num_clbits,
            num_scratch_bits: 0,
            instructions,
            initial_state: InitialState::default(),
            global_phase: 0.,
            precision: Precision::default(),
            threads: one(),
            parallel_threshold: threshold(),
            max_loop_iterations: loop_limit(),
            memory_limit_bytes: state_budget(),
            workspace_limit_bytes: workspace_budget(),
            result_limit_bytes: result_budget(),
            optimize: enabled(),
            fusion: enabled(),
            blas_backend: BlasBackend::Auto,
            kernel_backend: KernelBackend::Native,
            shots: None,
            memory: false,
            seed: 0,
            readout_errors: Vec::new(),
            correlated_readout: Vec::new(),
            results: Vec::new(),
            estimates: Vec::new(),
            trajectory_checkpoint: enabled(),
            trajectory_parallelism: TrajectoryParallelism::default(),
            shot_branching: false,
            terminal_pauli_sampling: false,
        }
    }

    pub fn run(&self) -> Result<ProgramOutput, SimError> {
        self.run_with_pools(&mut CpuPools::default())
    }

    pub fn run_with_pools(&self, pools: &mut CpuPools) -> Result<ProgramOutput, SimError> {
        self.run_with_count_format(pools, false)
    }

    /// Run with hexadecimal count keys for statevector classical registers up to 64 bits.
    pub fn run_with_hex_counts(&self, pools: &mut CpuPools) -> Result<ProgramOutput, SimError> {
        self.run_with_count_format(pools, true)
    }

    fn run_with_count_format(
        &self,
        pools: &mut CpuPools,
        hex_counts: bool,
    ) -> Result<ProgramOutput, SimError> {
        let start = Instant::now();
        let compact = self.compact_for_execution();
        let program = compact.as_ref().unwrap_or(self);
        let mut plan = program.plan()?;
        plan.hex_counts = hex_counts;
        let mut output = program.run_plan(
            &plan,
            program.global_phase,
            program.seed,
            start.elapsed().as_secs_f64(),
            pools,
        )?;
        output.num_qubits = self.num_qubits;
        Ok(output)
    }

    fn run_plan(
        &self,
        plan: &Plan<'_>,
        phase: f64,
        seed: u64,
        compilation_seconds: f64,
        pools: &mut CpuPools,
    ) -> Result<ProgramOutput, SimError> {
        match self.precision {
            Precision::F64 => {
                self.run_typed::<Complex64>(plan, phase, seed, compilation_seconds, pools)
            }
            Precision::F32 => {
                self.run_typed::<Complex32>(plan, phase, seed, compilation_seconds, pools)
            }
            Precision::F16 => {
                self.run_typed::<Complex16>(plan, phase, seed, compilation_seconds, pools)
            }
        }
    }

    fn run_typed<A: Amplitude>(
        &self,
        plan: &Plan<'_>,
        phase: f64,
        seed: u64,
        compilation_seconds: f64,
        pools: &mut CpuPools,
    ) -> Result<ProgramOutput, SimError> {
        if self.threads == 0 {
            return Err(error("threads must be positive"));
        }
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut shot_results = ShotResults::new(
            self.num_clbits,
            self.memory.then(|| self.shots.unwrap()),
            &mut budget,
        )?;
        let mut state =
            TypedStateVector::<A>::with_memory_limit(self.num_qubits, self.memory_limit_bytes)?;
        let terminal = (!plan.terminal.is_empty()).then(|| TerminalSampling {
            instructions: &plan.terminal,
            readout: &plan.readout,
            readout_groups: &plan.readout_groups,
            shots: self.shots.unwrap(),
            seed,
            workspace_bytes: self.workspace_limit_bytes,
        });
        let pauli_tail = if self.terminal_pauli_sampling
            && self.shots.is_some_and(|shots| shots > 1)
            && self.results.is_empty()
            && plan.estimate_count() == 0
            && terminal
                .as_ref()
                .is_some_and(TerminalSampling::fits_workspace)
        {
            plan.terminal_pauli()
        } else {
            None
        };
        let branching = if self.shot_branching && pauli_tail.is_none() {
            shot_branching::Schedule::new(self, plan, state.state_bytes())
        } else {
            None
        };
        let schedule = (pauli_tail.is_none() && branching.is_none())
            .then(|| Schedule::new(self, plan, state.state_bytes()));
        let parallel_gates = match &schedule {
            Some(schedule) => schedule.workers == 1,
            None => branching.is_some() || pauli_tail.is_some_and(|(prefix, _)| prefix.is_some()),
        };
        let gate_workers = if parallel_gates && state.data.len() >= self.parallel_threshold {
            self.threads
        } else {
            1
        };
        let executor = pools
            .executor(gate_workers)?
            .with_parallel_threshold(self.parallel_threshold)
            .with_kernel_backend(self.kernel_backend);
        let mut snapshots = BTreeMap::new();
        let mut snapshot_means = SnapshotMeans::new();
        let mut trajectory = schedule
            .as_ref()
            .filter(|_| plan.dynamic)
            .map(Schedule::metadata);
        let mut moments = Vec::new();
        for label in plan.estimate_labels() {
            budget.take(label.len().saturating_add(128))?;
            moments.push(Moments::default());
        }
        let start = Instant::now();
        let execution_mode = if pauli_tail.is_some() {
            "terminal_pauli_sampling"
        } else if branching.is_some() {
            "shot_branching"
        } else if plan.dynamic {
            "trajectory"
        } else if plan.counts {
            "terminal_sampling"
        } else {
            "ideal"
        };
        if let Some((prefix, noise)) = pauli_tail {
            self.initial_state.prepare(phase, &mut state);
            if let Some(prefix) = prefix {
                executor.run_compiled(&mut state, prefix)?;
            }
            // An X or Y permutes the basis outcomes. Z and global phases leave
            // their probabilities unchanged, so no per-shot state is needed.
            terminal
                .as_ref()
                .unwrap()
                .sample(&state, &mut shot_results, &mut budget, |rng| {
                    noise.iter().fold(0, |flips, step| {
                        let Step::Channel(channel) = step else {
                            unreachable!("terminal Pauli plan contains only channels")
                        };
                        flips ^ channel.terminal_bit_flips(rng)
                    })
                })?;
        } else {
            let repeats = if plan.dynamic { self.shots.unwrap() } else { 1 };
            let checkpoint = if schedule.as_ref().is_some_and(|schedule| schedule.prefix) {
                let mut checkpoint =
                    TypedStateVector::<A>::with_memory_limit(self.num_qubits, state.state_bytes())?;
                self.initial_state.prepare(phase, &mut checkpoint);
                let Step::Gates(prefix) = &plan.body[0] else {
                    unreachable!("checkpoint requires a gate prefix")
                };
                executor.run_compiled(&mut checkpoint, prefix)?;
                Some(checkpoint)
            } else {
                None
            };
            let runner = Runner {
                plan,
                checkpoint: checkpoint.as_ref(),
                initial: &self.initial_state,
                phase,
                seed,
                joint_tail: plan.dynamic && !plan.terminal.is_empty() && self.results.is_empty(),
            };
            let mut accumulate = |shot,
                                  word: &ClassicalWord,
                                  observations: &[f64],
                                  budget: &mut Budget|
             -> Result<(), SimError> {
                for (stats, &value) in moments.iter_mut().zip(observations) {
                    stats.push(value)?;
                }
                if plan.dynamic && plan.counts {
                    if self.num_scratch_bits == 0 {
                        shot_results.record(shot, word, budget)?;
                    } else {
                        let mut visible = word.clone();
                        visible.truncate(self.num_clbits);
                        shot_results.record(shot, &visible, budget)?;
                    }
                }
                Ok(())
            };
            if let Some(branching) = branching {
                trajectory = Some(branching.run(
                    &runner,
                    &executor,
                    &mut state,
                    |shot, word, values| accumulate(shot, word, values, &mut budget),
                )?);
            } else if let Some(schedule) = &schedule {
                if schedule.workers > 1 {
                    runner.run_parallel(
                        schedule,
                        pools,
                        &executor,
                        &mut state,
                        repeats,
                        self.num_clbits,
                        |shot, word, values| accumulate(shot, word, values, &mut budget),
                    )?;
                } else {
                    let mut values = vec![0.; plan.estimate_count()];
                    for shot in 0..repeats {
                        let word = runner.run_one(
                            &executor,
                            &mut state,
                            shot,
                            &mut values,
                            |snapshot, word, state| {
                                snapshot.record(
                                    &mut snapshots,
                                    word,
                                    self.num_clbits,
                                    state,
                                    &mut budget,
                                    &mut snapshot_means,
                                )
                            },
                        )?;
                        accumulate(shot, &word, &values, &mut budget)?;
                    }
                }
            }
            if !plan.dynamic
                && let Some(terminal) = &terminal
            {
                terminal.sample(&state, &mut shot_results, &mut budget, |_| 0)?;
            }
        }
        let mut results = BTreeMap::new();
        for result in &self.results {
            budget.take(result.label.len() + 64)?;
            results.insert(
                result.label.clone(),
                result.query.evaluate(&state, &mut budget)?,
            );
        }
        let (counts, memory) = shot_results.finish_with_count_format(plan.hex_counts);
        Ok(ProgramOutput {
            schema_version: PROGRAM_SCHEMA_VERSION,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes: state.state_bytes(),
            threads: self.threads,
            execution_mode,
            kernel_backend: executor.kernel_name(self.precision),
            qblas_wide_blocks: executor.qblas_wide_blocks(),
            compilation_seconds,
            execution_seconds: start.elapsed().as_secs_f64(),
            shots: self.shots,
            seed: self.shots.map(|_| seed),
            counts: plan.counts.then_some(counts),
            memory,
            results,
            snapshots,
            trajectory,
            estimates: plan
                .estimate_labels()
                .zip(moments)
                .map(|(label, stats)| (label.to_owned(), stats.finish(self.shots.unwrap())))
                .collect(),
        })
    }
}

impl InitialState {
    fn validate(&self, n: usize) -> Result<(), SimError> {
        match self {
            Self::Zero => Ok(()),
            Self::Basis { index } if n >= usize::BITS as usize || *index < 1 << n => Ok(()),
            Self::Basis { .. } => Err(error("initial basis index outside register")),
            Self::Amplitudes { values } => {
                if 1usize.checked_shl(n.try_into().unwrap_or(u32::MAX)) != Some(values.len()) {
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
