//! Versioned execution of physical circuits with classical instructions and results.

mod classical;
mod compaction;
mod density;
mod dispatch;
mod initialize;
mod kraus;
mod measurement;
mod noise;
mod results;
mod sampling;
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
    Amplitude, BlasBackend, CompileOptions, CompiledCircuit, Complex16, Complex32, Complex64,
    CpuPools, Gate, Precision, SimError, TypedStateVector, error,
};
use measurement::{Measurement, ReadoutGroup, ShotResults, Sum, TerminalSampling};
use results::{Budget, Moments, Observable};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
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

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SimulationMethod {
    #[default]
    Statevector,
    Stabilizer,
    MatrixProductState,
    DensityMatrix,
    Automatic,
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
    #[serde(default)]
    pub blas_backend: BlasBackend,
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
    #[serde(default)]
    pub matrix_product_state_max_bond_dimension: Option<usize>,
    #[serde(default)]
    pub matrix_product_state_truncation_threshold: f64,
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
    Save {
        label: String,
        query: Query,
    },
    SaveEstimate {
        label: String,
        terms: Vec<PauliTerm>,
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
    pub blas_backend: BlasBackend,
    pub blas_blocks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_method: Option<SimulationMethod>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bond_dimension: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mps_discarded_weight: Option<f64>,
}

enum Step<'a> {
    Gates(CompiledCircuit),
    LocalGates(Vec<Gate>),
    Measure(Measurement),
    Reset(usize),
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
    Save(&'a str, &'a Query),
    Estimate(usize, Observable),
    Channel(&'a Channel),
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

#[derive(Default)]
struct PlanCompiler<'a> {
    method: SimulationMethod,
    labels: BTreeSet<&'a str>,
    counts: bool,
    has_snapshots: bool,
    has_loop: bool,
    dynamic: bool,
    positioned_estimates: Vec<&'a str>,
}

impl<'a> PlanCompiler<'a> {
    fn register_label(&mut self, label: &'a str) -> Result<(), SimError> {
        if label.is_empty() || !self.labels.insert(label) {
            return Err(error(
                "result, snapshot and estimate labels must be nonempty and unique",
            ));
        }
        Ok(())
    }

    fn conditional(&mut self, depth: usize, phases: [f64; 2]) -> Result<(), SimError> {
        if self.method == SimulationMethod::DensityMatrix {
            return Err(error("density matrix does not support feedback"));
        }
        if depth >= MAX_CONDITIONAL_DEPTH {
            return Err(error(format!(
                "conditional nesting exceeds {MAX_CONDITIONAL_DEPTH} levels"
            )));
        }
        if !phases.into_iter().all(f64::is_finite) {
            return Err(error("conditional phase must be finite"));
        }
        self.dynamic = true;
        Ok(())
    }

    fn compile_body(
        &mut self,
        program: &'a Program,
        instructions: &'a [Instruction],
        depth: usize,
    ) -> Result<Vec<Step<'a>>, SimError> {
        let mut body = Vec::new();
        let mut pending = Vec::new();
        for instruction in instructions {
            if let Instruction::Gate { gate } = instruction {
                pending.push(gate.clone());
                continue;
            }
            if !pending.is_empty() {
                body.push(program.gates_step(&pending, self.method)?);
                pending.clear();
            }
            let step = match instruction {
                Instruction::Gate { .. } => unreachable!(),
                Instruction::Measure { qubit, bit } => {
                    if self.method == SimulationMethod::DensityMatrix {
                        return Err(error("density matrix supports terminal measurements only"));
                    }
                    program.validate_measurement(*qubit, *bit)?;
                    self.dynamic = true;
                    self.counts = true;
                    Step::Measure((*qubit, *bit))
                }
                Instruction::Reset { qubit } => {
                    program.validate_qubit(*qubit)?;
                    self.dynamic |= self.method != SimulationMethod::DensityMatrix;
                    Step::Reset(*qubit)
                }
                Instruction::Initialize { targets, state } => {
                    initialize::validate(program, self.method, targets, state)?;
                    self.dynamic |= self.method != SimulationMethod::DensityMatrix;
                    Step::Initialize(targets, state)
                }
                Instruction::If {
                    bit,
                    value,
                    then_gates,
                    else_gates,
                    then_phase,
                    else_phase,
                } => {
                    program.validate_bit(*bit)?;
                    self.conditional(depth, [*then_phase, *else_phase])?;
                    let compile_branch = |gates: &[Gate], phase| {
                        let mut body = Vec::new();
                        if !gates.is_empty() {
                            body.push(program.gates_step(gates, self.method)?);
                        }
                        Ok(Branch { body, phase })
                    };
                    Step::If {
                        condition: Condition::Bit {
                            index: *bit,
                            value: *value,
                        },
                        yes: compile_branch(then_gates, *then_phase)?,
                        no: compile_branch(else_gates, *else_phase)?,
                    }
                }
                Instruction::IfElse {
                    mask,
                    value,
                    then_instructions,
                    else_instructions,
                    then_phase,
                    else_phase,
                } => {
                    if *mask == 0 || mask.checked_shr(program.num_clbits as u32).unwrap_or(0) != 0 {
                        return Err(error(
                            "conditional mask must select bits inside the classical register",
                        ));
                    }
                    if value & !mask != 0 {
                        return Err(error("conditional value sets bits outside its mask"));
                    }
                    self.conditional(depth, [*then_phase, *else_phase])?;
                    Step::If {
                        condition: Condition::Mask {
                            mask: *mask,
                            value: *value,
                        },
                        yes: Branch {
                            body: self.compile_body(program, then_instructions, depth + 1)?,
                            phase: *then_phase,
                        },
                        no: Branch {
                            body: self.compile_body(program, else_instructions, depth + 1)?,
                            phase: *else_phase,
                        },
                    }
                }
                Instruction::IfExpr {
                    condition,
                    then_instructions,
                    else_instructions,
                    then_phase,
                    else_phase,
                } => {
                    self.conditional(depth, [*then_phase, *else_phase])?;
                    condition.validate(program.num_clbits)?;
                    Step::If {
                        condition: Condition::Expression(condition),
                        yes: Branch {
                            body: self.compile_body(program, then_instructions, depth + 1)?,
                            phase: *then_phase,
                        },
                        no: Branch {
                            body: self.compile_body(program, else_instructions, depth + 1)?,
                            phase: *else_phase,
                        },
                    }
                }
                Instruction::While {
                    condition,
                    instructions,
                    phase,
                } => {
                    self.conditional(depth, [*phase, 0.])?;
                    condition.validate(program.num_clbits)?;
                    self.has_loop = true;
                    Step::While {
                        condition,
                        branch: Branch {
                            body: self.compile_body(program, instructions, depth + 1)?,
                            phase: *phase,
                        },
                    }
                }
                Instruction::Save { label, query } => {
                    if !matches!(
                        self.method,
                        SimulationMethod::Statevector | SimulationMethod::DensityMatrix
                    ) && !matches!(query, Query::Expectation { .. })
                    {
                        return Err(error(
                            "this simulation method supports Pauli expectation snapshots only",
                        ));
                    }
                    if depth != 0 {
                        return Err(error(
                            "snapshots inside conditional branches are not supported",
                        ));
                    }
                    self.register_label(label)?;
                    program.validate_query(self.method, query)?;
                    self.has_snapshots = true;
                    Step::Save(label, query)
                }
                Instruction::SaveEstimate { label, terms } => {
                    if depth != 0 {
                        return Err(error("positioned estimates require top-level instructions"));
                    }
                    self.register_label(label)?;
                    Observable::validate(terms, program.num_qubits)?;
                    let index = self.positioned_estimates.len();
                    self.positioned_estimates.push(label);
                    Step::Estimate(index, Observable::for_method(terms, self.method))
                }
                Instruction::Channel { channel } => {
                    if !matches!(
                        self.method,
                        SimulationMethod::Statevector | SimulationMethod::DensityMatrix
                    ) {
                        if !channel.has_terminal_bit_flips() {
                            return Err(error(
                                "this simulation method supports Pauli channels only",
                            ));
                        }
                    } else if program.precision == Precision::F16 {
                        return Err(error("noisy trajectories require f32 or f64 state storage"));
                    }
                    channel.validate(program.num_qubits)?;
                    self.dynamic |= self.method != SimulationMethod::DensityMatrix;
                    Step::Channel(channel)
                }
            };
            body.push(step);
        }
        if !pending.is_empty() {
            body.push(program.gates_step(&pending, self.method)?);
        }
        Ok(body)
    }
}

fn physical(gate: &Gate) -> Result<(), SimError> {
    if !gate.is_unitary(NORM_TOLERANCE) {
        return Err(error("program gates must be unitary"));
    }
    Ok(())
}

impl Program {
    /// Construct a program directly from typed instructions, using the same
    /// defaults as a versioned JSON request.
    ///
    /// Set `shots` for measurement or trajectory execution. `run` validates
    /// instructions, result requests, and resource limits for the selected method.
    pub fn new(num_qubits: usize, num_clbits: usize, instructions: Vec<Instruction>) -> Self {
        Self {
            schema_version: PROGRAM_SCHEMA_VERSION,
            method: SimulationMethod::default(),
            num_qubits,
            num_clbits,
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
            matrix_product_state_max_bond_dimension: None,
            matrix_product_state_truncation_threshold: 0.,
            terminal_pauli_sampling: false,
        }
    }

    pub fn run(&self) -> Result<ProgramOutput, SimError> {
        self.run_with_pools(&mut CpuPools::default())
    }

    fn outcome_queries(&self) -> impl Iterator<Item = &Query> {
        self.results.iter().map(|request| &request.query).chain(
            self.instructions.iter().filter_map(|instruction| {
                if let Instruction::Save { query, .. } = instruction {
                    Some(query)
                } else {
                    None
                }
            }),
        )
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
        let method = dispatch::select(self);
        let mut output = if method != SimulationMethod::Statevector {
            if self.shot_branching {
                return Err(error("shot branching requires the statevector method"));
            }
            if method == SimulationMethod::DensityMatrix {
                self.run_density(start, pools)?
            } else {
                self.run_sampling(method, start)?
            }
        } else if let Some(compact) = self
            .compact_terminal()
            .or_else(|| self.compact_samples_under_pressure())
        {
            let mut output = compact.run_full(start, pools, hex_counts)?;
            output.num_qubits = self.num_qubits;
            output
        } else {
            self.run_full(start, pools, hex_counts)?
        };
        if self.method == SimulationMethod::Automatic {
            output.selected_method = Some(method);
        }
        Ok(output)
    }

    fn run_full(
        &self,
        start: Instant,
        pools: &mut CpuPools,
        hex_counts: bool,
    ) -> Result<ProgramOutput, SimError> {
        let mut plan = self.plan(SimulationMethod::Statevector)?;
        plan.hex_counts = hex_counts;
        let compilation_seconds = start.elapsed().as_secs_f64();
        self.run_plan(
            &plan,
            self.global_phase,
            self.seed,
            compilation_seconds,
            pools,
        )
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

    fn gates_step<'a>(
        &self,
        gates: &[Gate],
        method: SimulationMethod,
    ) -> Result<Step<'a>, SimError> {
        if method != SimulationMethod::Statevector {
            for gate in gates {
                gate.validate(self.num_qubits)?;
                if method == SimulationMethod::Stabilizer {
                    crate::stabilizer::validate_gate(gate)?;
                } else {
                    physical(gate)?;
                }
            }
            return Ok(Step::LocalGates(gates.to_vec()));
        }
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
        .map(Step::Gates)
    }

    fn plan(&self, method: SimulationMethod) -> Result<Plan<'_>, SimError> {
        if self.schema_version != PROGRAM_SCHEMA_VERSION {
            return Err(error("unsupported program schema_version"));
        }
        if matches!(
            method,
            SimulationMethod::Statevector | SimulationMethod::DensityMatrix
        ) && self.num_qubits >= usize::BITS as usize
        {
            return Err(error("register width overflows address space"));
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
        if self.shots == Some(0) {
            return Err(error("shots must be positive"));
        }
        let mut compiler = PlanCompiler {
            method,
            ..PlanCompiler::default()
        };
        let body = compiler.compile_body(self, &self.instructions[..tail_start], 0)?;
        let mut terminal = Vec::new();
        for instruction in &self.instructions[tail_start..] {
            let Instruction::Measure { qubit, bit } = instruction else {
                unreachable!();
            };
            self.validate_measurement(*qubit, *bit)?;
            terminal.push((*qubit, *bit));
        }
        let dynamic = compiler.dynamic;
        let readout_groups =
            ReadoutGroup::compile(&self.correlated_readout, &terminal, &readout, dynamic)?;
        let counts = compiler.counts || !terminal.is_empty();
        if self.memory && !counts {
            return Err(error("shot memory requires at least one measurement"));
        }
        let estimates_requested =
            !self.estimates.is_empty() || !compiler.positioned_estimates.is_empty();
        let shots_required = dynamic || counts || estimates_requested;
        if method == SimulationMethod::DensityMatrix {
            if counts && self.shots.is_none() {
                return Err(error("shots are required for density matrix measurements"));
            }
        } else if shots_required != self.shots.is_some()
            && (shots_required || !self.outcome_queries().any(Query::is_density_matrix))
        {
            return Err(error(
                "shots are required for measurement, dynamic instructions or estimates, and omitted otherwise",
            ));
        }
        if dynamic && self.shots.unwrap() > 1 {
            if !counts && !estimates_requested {
                return Err(error(
                    "multiple dynamic shots require at least one measurement or estimate",
                ));
            }
            if !self.results.is_empty() || compiler.has_snapshots {
                return Err(error(
                    "dynamic multi-shot programs return counts or estimates, not state results or snapshots",
                ));
            }
        }
        for result in &self.results {
            compiler.register_label(&result.label)?;
            self.validate_query(method, &result.query)?;
        }
        let mut estimates = Vec::new();
        for request in &self.estimates {
            compiler.register_label(&request.label)?;
            Observable::validate(&request.terms, self.num_qubits)?;
            estimates.push((
                request.label.as_str(),
                Observable::for_method(&request.terms, method),
            ));
        }
        Ok(Plan {
            body,
            terminal,
            dynamic,
            has_loop: compiler.has_loop,
            max_loop_iterations: self.max_loop_iterations,
            counts,
            hex_counts: false,
            readout,
            readout_groups,
            estimates,
            positioned_estimates: compiler.positioned_estimates,
        })
    }

    fn validate_query(&self, method: SimulationMethod, query: &Query) -> Result<(), SimError> {
        if method == SimulationMethod::DensityMatrix && query.requires_pure_state() {
            return Err(error("density matrix cannot return pure-state amplitudes"));
        }
        query.validate(self.num_qubits)
    }

    fn validate_qubit(&self, qubit: usize) -> Result<(), SimError> {
        if qubit >= self.num_qubits {
            return Err(error("qubit outside register"));
        }
        Ok(())
    }

    fn validate_bit(&self, bit: usize) -> Result<(), SimError> {
        if bit >= self.num_clbits {
            return Err(error("classical bit outside register"));
        }
        Ok(())
    }

    fn validate_measurement(&self, qubit: usize, bit: usize) -> Result<(), SimError> {
        self.validate_qubit(qubit)?;
        self.validate_bit(bit)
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
        let branching = if pauli_tail.is_some() {
            None
        } else if self.shot_branching {
            shot_branching::Schedule::new(self, plan, state.state_bytes())
        } else if self.method == SimulationMethod::Automatic {
            shot_branching::Schedule::automatic(self, plan, state.state_bytes())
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
            .with_blas_backend(self.blas_backend)?;
        let mut snapshots = BTreeMap::new();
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
                    shot_results.record(shot, word, budget)?;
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
                            |label, query, state| {
                                budget.take(label.len() + 64)?;
                                snapshots
                                    .insert(label.to_owned(), query.evaluate(state, &mut budget)?);
                                Ok(())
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
            blas_backend: executor.blas_backend(),
            blas_blocks: executor.blas_blocks(),
            selected_method: None,
            compilation_seconds,
            execution_seconds: start.elapsed().as_secs_f64(),
            shots: self.shots,
            seed: self.shots.map(|_| seed),
            counts: plan.counts.then_some(counts),
            memory,
            results,
            snapshots,
            trajectory,
            max_bond_dimension: None,
            mps_discarded_weight: None,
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
