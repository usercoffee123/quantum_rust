//! Validate program instructions and compile contiguous unitary segments into a plan.

use super::{
    Branch, ClassicalWord, Condition, Instruction, MAX_CONDITIONAL_DEPTH, NORM_TOLERANCE,
    Observable, PROGRAM_SCHEMA_VERSION, Plan, Program, Query, ReadoutGroup, Snapshot, Step,
    initialize, noise,
};
use crate::{CompileOptions, CompiledCircuit, Gate, Precision, SimError, error};
use std::collections::BTreeSet;

#[derive(Default)]
struct PlanCompiler<'a> {
    labels: BTreeSet<&'a str>,
    counts: bool,
    has_snapshots: bool,
    has_sampled_snapshots: bool,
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

    fn compile_branch(
        &mut self,
        program: &'a Program,
        instructions: &'a [Instruction],
        phase: f64,
        depth: usize,
        in_loop: bool,
    ) -> Result<Branch<'a>, SimError> {
        let body = self.compile_body(program, instructions, depth + 1, in_loop)?;
        Ok(Branch { body, phase })
    }

    fn compile_if(
        &mut self,
        program: &'a Program,
        condition: Condition<'a>,
        then_branch: (&'a [Instruction], f64),
        else_branch: (&'a [Instruction], f64),
        depth: usize,
        in_loop: bool,
    ) -> Result<Step<'a>, SimError> {
        let mut branch = |(instructions, phase)| {
            self.compile_branch(program, instructions, phase, depth, in_loop)
        };
        Ok(Step::If {
            condition,
            yes: branch(then_branch)?,
            no: branch(else_branch)?,
        })
    }

    fn compile_body(
        &mut self,
        program: &'a Program,
        instructions: &'a [Instruction],
        depth: usize,
        in_loop: bool,
    ) -> Result<Vec<Step<'a>>, SimError> {
        let mut body = Vec::new();
        let mut pending = Vec::new();
        for instruction in instructions {
            if let Instruction::Gate { gate } = instruction {
                pending.push(gate.clone());
                continue;
            }
            if !pending.is_empty() {
                body.push(program.gates_step(&pending)?);
                pending.clear();
            }
            let step = match instruction {
                Instruction::Gate { .. } => unreachable!(),
                Instruction::Measure { qubit, bit } => {
                    program.validate_measurement(*qubit, *bit)?;
                    self.dynamic = true;
                    self.counts = true;
                    Step::Measure((*qubit, *bit))
                }
                Instruction::Reset { qubit } => {
                    program.validate_qubit(*qubit)?;
                    self.dynamic = true;
                    Step::Reset(*qubit)
                }
                Instruction::Store { bits, value, index } => {
                    let width = program.classical_width();
                    if bits.is_empty()
                        || (index.is_none() && bits.len() > 64)
                        || bits.iter().any(|&bit| bit >= width)
                        || bits.iter().collect::<BTreeSet<_>>().len() != bits.len()
                    {
                        return Err(error(
                            "store needs distinct destinations inside classical storage",
                        ));
                    }
                    value.validate(width)?;
                    if let Some(index) = index {
                        index.validate(width)?;
                    }
                    self.dynamic = true;
                    Step::Store(bits, value, index.as_ref())
                }
                Instruction::Initialize { targets, state } => {
                    initialize::validate(program, targets, state)?;
                    self.dynamic = true;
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
                    let gate_branch = |gates: &[Gate], phase| {
                        let mut body = Vec::new();
                        if !gates.is_empty() {
                            body.push(program.gates_step(gates)?);
                        }
                        Ok(Branch { body, phase })
                    };
                    Step::If {
                        condition: Condition::Bit {
                            index: *bit,
                            value: *value,
                        },
                        yes: gate_branch(then_gates, *then_phase)?,
                        no: gate_branch(else_gates, *else_phase)?,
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
                    self.compile_if(
                        program,
                        Condition::Mask {
                            mask: *mask,
                            value: *value,
                        },
                        (then_instructions, *then_phase),
                        (else_instructions, *else_phase),
                        depth,
                        in_loop,
                    )?
                }
                Instruction::IfExpr {
                    condition,
                    then_instructions,
                    else_instructions,
                    then_phase,
                    else_phase,
                } => {
                    self.conditional(depth, [*then_phase, *else_phase])?;
                    condition.validate(program.classical_width())?;
                    self.compile_if(
                        program,
                        Condition::Expression(condition),
                        (then_instructions, *then_phase),
                        (else_instructions, *else_phase),
                        depth,
                        in_loop,
                    )?
                }
                Instruction::While {
                    condition,
                    instructions,
                    phase,
                } => {
                    self.conditional(depth, [*phase, 0.])?;
                    condition.validate(program.classical_width())?;
                    self.has_loop = true;
                    Step::While {
                        condition,
                        branch: self.compile_branch(program, instructions, *phase, depth, true)?,
                    }
                }
                Instruction::For { iterations } => {
                    self.conditional(depth, [0.; 2])?;
                    if iterations.len() > program.max_loop_iterations {
                        return Err(error("for loop exceeds max_loop_iterations"));
                    }
                    self.has_loop = true;
                    Step::For(
                        iterations
                            .iter()
                            .map(|iteration| {
                                if !iteration.phase.is_finite() {
                                    return Err(error("loop phase must be finite"));
                                }
                                self.compile_branch(
                                    program,
                                    &iteration.instructions,
                                    iteration.phase,
                                    depth,
                                    true,
                                )
                            })
                            .collect::<Result<_, SimError>>()?,
                    )
                }
                Instruction::Break | Instruction::Continue => {
                    if !in_loop {
                        return Err(error("break and continue require an enclosing loop"));
                    }
                    if matches!(instruction, Instruction::Break) {
                        Step::Break
                    } else {
                        Step::Continue
                    }
                }
                Instruction::Save { label, query } => {
                    self.register_label(label)?;
                    query.validate(program.num_qubits)?;
                    if matches!(query, Query::StatevectorFile { .. }) {
                        return Err(error("file output requires a final result query"));
                    }
                    self.has_snapshots = true;
                    Step::Save(Snapshot {
                        label,
                        query,
                        conditional: false,
                        per_shot: false,
                        average: false,
                    })
                }
                Instruction::SaveSampled {
                    label,
                    query,
                    conditional,
                    per_shot,
                    average,
                } => {
                    if !conditional && !per_shot && !average {
                        return Err(error(
                            "sampled snapshots require conditional, per-shot, or average output",
                        ));
                    }
                    if *average && (*per_shot || !query.supports_average()) {
                        return Err(error("snapshot query does not support this average mode"));
                    }
                    if matches!(
                        query,
                        Query::BinaryStatevector | Query::StatevectorFile { .. }
                    ) {
                        return Err(error("sampled snapshots require an in-memory JSON result"));
                    }
                    self.register_label(label)?;
                    query.validate(program.num_qubits)?;
                    self.has_sampled_snapshots = true;
                    Step::Save(Snapshot {
                        label,
                        query,
                        conditional: *conditional,
                        per_shot: *per_shot,
                        average: *average,
                    })
                }
                Instruction::SaveEstimate { label, terms } => {
                    if depth != 0 {
                        return Err(error("positioned estimates require top-level instructions"));
                    }
                    self.register_label(label)?;
                    Observable::validate(terms, program.num_qubits)?;
                    let index = self.positioned_estimates.len();
                    self.positioned_estimates.push(label);
                    Step::Estimate(index, Observable::new(terms))
                }
                Instruction::Channel { channel } => {
                    if program.precision == Precision::F16 {
                        return Err(error("noisy trajectories require f32 or f64 state storage"));
                    }
                    channel.validate(program.num_qubits)?;
                    self.dynamic = true;
                    Step::Channel(channel)
                }
            };
            body.push(step);
        }
        if !pending.is_empty() {
            body.push(program.gates_step(&pending)?);
        }
        Ok(body)
    }
}

impl Program {
    fn outcome_queries(&self) -> impl Iterator<Item = &Query> {
        self.results.iter().map(|request| &request.query).chain(
            self.instructions.iter().filter_map(|instruction| {
                if let Instruction::Save { query, .. } | Instruction::SaveSampled { query, .. } =
                    instruction
                {
                    Some(query)
                } else {
                    None
                }
            }),
        )
    }

    pub(super) fn compile_options(&self) -> CompileOptions {
        CompileOptions {
            optimize_cx: self.optimize,
            fusion: self.fusion,
        }
    }

    fn gates_step<'a>(&self, gates: &[Gate]) -> Result<Step<'a>, SimError> {
        if gates.iter().any(|gate| !gate.is_unitary(NORM_TOLERANCE)) {
            return Err(error("program gates must be unitary"));
        }
        CompiledCircuit::with_options(self.num_qubits, gates, self.compile_options())
            .map(Step::Gates)
    }

    pub(super) fn plan(&self) -> Result<Plan<'_>, SimError> {
        if self.schema_version != PROGRAM_SCHEMA_VERSION {
            return Err(error("unsupported program schema_version"));
        }
        if self.num_qubits >= usize::BITS as usize {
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
        let mut compiler = PlanCompiler::default();
        self.num_clbits
            .checked_add(self.num_scratch_bits)
            .ok_or_else(|| error("classical storage width overflows address space"))?;
        if ClassicalWord::upper_bytes(self.classical_width())
            .saturating_sub(ClassicalWord::upper_bytes(self.num_clbits))
            > self.workspace_limit_bytes
        {
            return Err(error("classical scratch exceeds workspace_limit_bytes"));
        }
        let body = compiler.compile_body(self, &self.instructions[..tail_start], 0, false)?;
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
        if shots_required != self.shots.is_some()
            && (shots_required || !self.outcome_queries().any(Query::is_density_matrix))
        {
            return Err(error(
                "shots are required for measurement, dynamic instructions or estimates, and omitted otherwise",
            ));
        }
        if dynamic && self.shots.unwrap() > 1 {
            if !counts && !estimates_requested && !compiler.has_sampled_snapshots {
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
            result.query.validate(self.num_qubits)?;
        }
        let mut estimates = Vec::new();
        for request in &self.estimates {
            compiler.register_label(&request.label)?;
            Observable::validate(&request.terms, self.num_qubits)?;
            estimates.push((request.label.as_str(), Observable::new(&request.terms)));
        }
        Ok(Plan {
            body,
            terminal,
            dynamic,
            has_loop: compiler.has_loop,
            has_sampled_snapshots: compiler.has_sampled_snapshots,
            max_loop_iterations: self.max_loop_iterations,
            counts,
            hex_counts: false,
            readout,
            readout_groups,
            estimates,
            positioned_estimates: compiler.positioned_estimates,
        })
    }

    pub(super) fn validate_qubit(&self, qubit: usize) -> Result<(), SimError> {
        if qubit >= self.num_qubits {
            return Err(error("qubit outside register"));
        }
        Ok(())
    }

    pub(super) fn classical_width(&self) -> usize {
        self.num_clbits.saturating_add(self.num_scratch_bits)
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
}
