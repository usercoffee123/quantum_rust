use super::classical::ClassicalWord;
use super::measurement::{Rng, collapse, measure_into, sample_trajectory, valid_norm};
use super::{Channel, InitialState, Plan, Program, Step};
use crate::{
    Amplitude, Complex16, Complex32, Complex64, CpuExecutor, CpuPools, Precision, SimError,
    TypedStateVector, error,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MIN_AUTO_SHOT_WORK_BYTES: usize = 256 << 10;
const MIN_AUTO_SHOTS_PER_WORKER: usize = 4;
const MIN_CHECKPOINT_GATES: usize = 4;
const MIN_CHECKPOINT_SHOTS: usize = 4;
const MAX_BATCH_SHOTS_PER_WORKER: usize = 64;

/// How the CPU thread budget is used for a multi-shot trajectory program.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryParallelism {
    #[default]
    Auto,
    State,
    Shots,
}

#[derive(Debug, Serialize)]
pub struct TrajectoryExecution {
    pub checkpoint: bool,
    pub shot_workers: usize,
    pub state_buffers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_splits: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replayed_shots: Option<usize>,
}

pub(super) struct Schedule {
    pub prefix: bool,
    pub workers: usize,
    batch_per_worker: usize,
}

impl Schedule {
    pub fn new(program: &Program, plan: &Plan<'_>, state_bytes: usize) -> Self {
        let shots = if plan.dynamic {
            program.shots.unwrap()
        } else {
            1
        };
        let buffers = program.memory_limit_bytes / state_bytes;
        let prefix = shots >= MIN_CHECKPOINT_SHOTS
            && buffers >= 2
            && program.trajectory_checkpoint
            && matches!(plan.body.first(), Some(Step::Gates(gates))
                if gates.stats().output_gates >= MIN_CHECKPOINT_GATES
                    && gates.stats().execution_operations > 0);
        // Charge state payloads to the state budget and in-flight result rows to
        // workspace. The public result budget is consumed only in shot order.
        let word_bytes = if program.classical_width() <= 64 {
            size_of::<u64>()
        } else {
            size_of::<ClassicalWord>()
                .saturating_add(ClassicalWord::upper_bytes(program.classical_width()))
        };
        let row_bytes = plan
            .estimate_count()
            .saturating_mul(size_of::<f64>())
            .saturating_add(word_bytes);
        let rows = program.workspace_limit_bytes / row_bytes;
        let available_workers = program
            .threads
            .min(shots)
            .min(buffers - usize::from(prefix))
            .min(rows)
            .max(1);
        let workers = match (plan.has_sampled_snapshots, program.trajectory_parallelism) {
            (false, TrajectoryParallelism::Shots) => available_workers,
            (true, _) | (_, TrajectoryParallelism::State) => 1,
            (false, TrajectoryParallelism::Auto) => {
                let candidate = available_workers.min(shots / MIN_AUTO_SHOTS_PER_WORKER);
                if candidate > 1
                    && state_bytes.saturating_mul(shots) >= MIN_AUTO_SHOT_WORK_BYTES
                    && shots_are_cheaper(program, plan, prefix, state_bytes, shots, candidate)
                {
                    candidate
                } else {
                    1
                }
            }
        };
        let batch_per_worker = (rows / workers)
            .min(MAX_BATCH_SHOTS_PER_WORKER)
            .min(shots.div_ceil(workers));
        Self {
            prefix,
            workers,
            batch_per_worker,
        }
    }

    pub fn metadata(&self) -> TrajectoryExecution {
        TrajectoryExecution {
            checkpoint: self.prefix,
            shot_workers: self.workers,
            state_buffers: self.workers + usize::from(self.prefix),
            branch_splits: None,
            replayed_shots: None,
        }
    }
}

fn shots_are_cheaper(
    program: &Program,
    plan: &Plan<'_>,
    prefix: bool,
    state_bytes: usize,
    shots: usize,
    workers: usize,
) -> bool {
    let amplitude_bytes = match program.precision {
        Precision::F16 => size_of::<Complex16>(),
        Precision::F32 => size_of::<Complex32>(),
        Precision::F64 => size_of::<Complex64>(),
    };
    if state_bytes / amplitude_bytes < program.parallel_threshold {
        return true;
    }

    let (mut serial, gate) = state_passes(&plan.body[usize::from(prefix)..]);
    // Each shot starts with a state initialization or a checkpoint copy.
    serial += 1;
    if !plan.terminal.is_empty() || !plan.estimates.is_empty() {
        serial += 1; // Norm reduction shared by terminal sampling and estimates.
        serial += usize::from(!plan.terminal.is_empty()) + plan.estimates.len();
    }
    let checkpoint_gates = if prefix && let Some(Step::Gates(circuit)) = plan.body.first() {
        circuit.stats().execution_operations
    } else {
        0
    };
    // Treat gate workers as scaling ideally. Include the extra cost of serial
    // checkpoint gates when the thread pool is assigned to shots.
    let state_time = shots as f64 * serial as f64
        + (shots as f64 * gate as f64 + checkpoint_gates as f64) / program.threads as f64;
    let shot_time =
        shots.div_ceil(workers) as f64 * (serial + gate) as f64 + checkpoint_gates as f64;
    shot_time < state_time
}

fn state_passes(steps: &[Step<'_>]) -> (usize, usize) {
    steps.iter().fold((0, 0), |(serial, gate), step| {
        let (s, g) = match step {
            Step::Gates(circuit) => (0, circuit.stats().execution_operations),
            Step::Measure(_) | Step::Reset(_) => (1, 1),
            Step::Initialize(targets, _) => (targets.len(), targets.len() + 1),
            Step::Channel(
                Channel::AmplitudeDamping { gamma, .. } | Channel::PhaseDamping { gamma, .. },
            ) => {
                let pass = usize::from(*gamma != 0.);
                (pass, pass)
            }
            Step::Channel(Channel::Pauli { .. }) => (0, 1),
            Step::Channel(Channel::PauliPair { .. }) => (0, 2),
            Step::Channel(Channel::Kraus { operators, .. }) => (operators.len() + 1, 0),
            Step::If { yes, no, .. } => [yes, no]
                .into_iter()
                .map(|branch| {
                    let (s, g) = state_passes(&branch.body);
                    (s + usize::from(branch.phase != 0.), g)
                })
                .max_by_key(|(s, g)| s + g)
                .expect("a conditional has two branches"),
            Step::While { branch, .. } => state_passes(&branch.body),
            Step::For(iterations) => iterations.iter().fold((0, 0), |(s, g), branch| {
                let (serial, gates) = state_passes(&branch.body);
                (s + serial, g + gates)
            }),
            Step::Store(..) | Step::Break | Step::Continue => (0, 0),
            Step::Save(..) => (0, 0), // Dynamic saves can run only for a single shot.
            Step::Estimate(..) => (2, 0),
        };
        (serial + s, gate + g)
    })
}

#[cfg(test)]
mod schedule_tests {
    use super::*;
    use serde_json::json;

    const STATE_BYTES: usize = 64 << 20;

    fn request() -> serde_json::Value {
        json!({
            "schema_version": 1, "num_qubits": 22, "num_clbits": 1,
            "threads": 4, "shots": 24,
            "instructions": [
                {"op": "gate", "gate": {"gate": "h", "target": 0}},
                {"op": "gate", "gate": {"gate": "h", "target": 1}},
                {"op": "gate", "gate": {"gate": "h", "target": 2}},
                {"op": "gate", "gate": {"gate": "h", "target": 3}},
                {"op": "channel", "channel": {
                    "kind": "amplitude_damping", "target": 0, "gamma": 0.3
                }},
                {"op": "measure", "qubit": 0, "bit": 0}
            ]
        })
    }

    #[test]
    fn auto_can_use_large_states_within_both_budgets() {
        let mut program: Program = serde_json::from_value(request()).unwrap();
        let plan = program.plan().unwrap();
        let schedule = Schedule::new(&program, &plan, STATE_BYTES);
        assert!(schedule.prefix);
        assert_eq!(schedule.workers, 3);

        program.memory_limit_bytes = 3 * STATE_BYTES;
        let plan = program.plan().unwrap();
        assert_eq!(Schedule::new(&program, &plan, STATE_BYTES).workers, 2);

        program.workspace_limit_bytes = size_of::<u64>();
        let plan = program.plan().unwrap();
        assert_eq!(Schedule::new(&program, &plan, STATE_BYTES).workers, 1);
    }

    #[test]
    fn auto_can_keep_gate_workers_on_a_gate_heavy_shot_suffix() {
        let mut request = request();
        request["fusion"] = json!(false);
        request["memory_limit_bytes"] = json!(4 * STATE_BYTES);
        request["instructions"].as_array_mut().unwrap().splice(
            5..5,
            (0..160).map(|_| json!({"op": "gate", "gate": {"gate": "s", "target": 0}})),
        );
        let program: Program = serde_json::from_value(request).unwrap();
        let plan = program.plan().unwrap();
        assert_eq!(Schedule::new(&program, &plan, STATE_BYTES).workers, 1);
    }
}

enum ShotWords {
    Narrow(Vec<u64>),
    Wide(Vec<ClassicalWord>),
}

impl ShotWords {
    fn new(width: usize, len: usize) -> Self {
        if width <= 64 {
            Self::Narrow(vec![0; len])
        } else {
            Self::Wide(vec![ClassicalWord::default(); len])
        }
    }

    fn set(&mut self, index: usize, word: ClassicalWord) {
        match self {
            Self::Narrow(words) => words[index] = word.low,
            Self::Wide(words) => words[index] = word,
        }
    }
}

pub(super) struct Runner<'a, A: Amplitude> {
    pub plan: &'a Plan<'a>,
    pub checkpoint: Option<&'a TypedStateVector<A>>,
    pub initial: &'a InitialState,
    pub phase: f64,
    pub seed: u64,
    pub joint_tail: bool,
}

#[derive(PartialEq)]
enum Flow {
    Next,
    Break,
    Continue,
}

impl<A: Amplitude> Runner<'_, A> {
    pub fn run_one(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        shot: usize,
        observations: &mut [f64],
        mut save: impl FnMut(
            &super::Snapshot<'_>,
            &ClassicalWord,
            &TypedStateVector<A>,
        ) -> Result<(), SimError>,
    ) -> Result<ClassicalWord, SimError> {
        let body = if let Some(checkpoint) = self.checkpoint {
            state.data.copy_from_slice(&checkpoint.data);
            &self.plan.body[1..]
        } else {
            self.initial.prepare(self.phase, state);
            &self.plan.body
        };
        let mut word = ClassicalWord::default();
        let mut rng = Rng::for_shot(self.seed, shot);
        let readout = &self.plan.readout;
        self.run_steps(
            body,
            executor,
            state,
            &mut word,
            &mut rng,
            observations,
            &mut save,
        )?;
        let norm = if self.joint_tail || !self.plan.estimates.is_empty() {
            valid_norm(state.norm_sqr())?
        } else {
            1.
        };
        // Ensemble observables see the state before terminal measurement, not the readout.
        for ((_, observable), value) in self
            .plan
            .estimates
            .iter()
            .zip(&mut observations[self.plan.positioned_estimates.len()..])
        {
            *value = observable.evaluate(state, norm)?;
        }
        if self.joint_tail {
            sample_trajectory(
                state,
                norm,
                &self.plan.terminal,
                readout,
                &mut word,
                &mut rng,
            );
        } else if self.plan.dynamic {
            // A single dynamic shot with exact final results still exposes collapsed state.
            for &instruction in &self.plan.terminal {
                measure_into(executor, state, instruction, readout, &mut word, &mut rng)?;
            }
        }
        Ok(word)
    }

    fn run_steps(
        &self,
        body: &[Step<'_>],
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        word: &mut ClassicalWord,
        rng: &mut Rng,
        observations: &mut [f64],
        save: &mut impl FnMut(
            &super::Snapshot<'_>,
            &ClassicalWord,
            &TypedStateVector<A>,
        ) -> Result<(), SimError>,
    ) -> Result<Flow, SimError> {
        for step in body {
            match step {
                Step::Gates(circuit) => executor.run_compiled(state, circuit)?,
                Step::Measure(instruction) => {
                    measure_into(executor, state, *instruction, &self.plan.readout, word, rng)?
                }
                Step::Reset(q) => {
                    collapse(executor, state, *q, rng, true)?;
                }
                Step::Store(bits, value, index) => word.store(bits, value, *index)?,
                Step::Initialize(targets, initial) => {
                    super::initialize::apply(executor, state, targets, initial, rng)?;
                }
                Step::If { condition, yes, no } => {
                    let branch = if condition.evaluate(word)? { yes } else { no };
                    let flow = self.run_steps(
                        &branch.body,
                        executor,
                        state,
                        word,
                        rng,
                        observations,
                        save,
                    )?;
                    apply_phase(state, branch.phase);
                    if flow != Flow::Next {
                        return Ok(flow);
                    }
                }
                Step::While { condition, branch } => {
                    for iteration in 0.. {
                        if condition.evaluate(word)? == 0 {
                            break;
                        }
                        if iteration == self.plan.max_loop_iterations {
                            return Err(error("while loop exceeds max_loop_iterations"));
                        }
                        let flow = self.run_steps(
                            &branch.body,
                            executor,
                            state,
                            word,
                            rng,
                            observations,
                            save,
                        )?;
                        apply_phase(state, branch.phase);
                        if flow == Flow::Break {
                            break;
                        }
                    }
                }
                Step::For(iterations) => {
                    for branch in iterations {
                        let flow = self.run_steps(
                            &branch.body,
                            executor,
                            state,
                            word,
                            rng,
                            observations,
                            save,
                        )?;
                        apply_phase(state, branch.phase);
                        if flow == Flow::Break {
                            break;
                        }
                    }
                }
                Step::Break => return Ok(Flow::Break),
                Step::Continue => return Ok(Flow::Continue),
                Step::Save(snapshot) => save(snapshot, word, state)?,
                Step::Estimate(index, observable) => {
                    observations[*index] =
                        observable.evaluate(state, valid_norm(state.norm_sqr())?)?;
                }
                Step::Channel(channel) => channel.apply(executor, state, rng)?,
            }
        }
        Ok(Flow::Next)
    }

    pub fn run_parallel(
        &self,
        schedule: &Schedule,
        pools: &mut CpuPools,
        serial: &CpuExecutor,
        first_state: &mut TypedStateVector<A>,
        shots: usize,
        width: usize,
        mut observe: impl FnMut(usize, &ClassicalWord, &[f64]) -> Result<(), SimError>,
    ) -> Result<(), SimError> {
        let mut other_states = (1..schedule.workers)
            .map(|_| {
                TypedStateVector::<A>::with_memory_limit(first_state.n, first_state.state_bytes())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let workers = pools.executor(schedule.workers)?;
        let pool = workers
            .pool()
            .expect("parallel schedule has multiple workers");
        let per_worker = schedule.batch_per_worker;
        let estimates = self.plan.estimate_count();
        let mut lanes: Vec<_> = std::iter::once(first_state)
            .chain(&mut other_states)
            .map(|state| {
                (
                    state,
                    ShotWords::new(width, per_worker),
                    vec![0.; per_worker * estimates],
                )
            })
            .collect();
        let mut first = 0;
        while first < shots {
            let len = (shots - first).min(schedule.workers * per_worker);
            pool.install(|| {
                lanes
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(lane, (state, words, values))| {
                        let offset = lane * per_worker;
                        let len = len.saturating_sub(offset).min(per_worker);
                        for i in 0..len {
                            let word = self.run_one(
                                serial,
                                state,
                                first + offset + i,
                                &mut values[i * estimates..(i + 1) * estimates],
                                |_, _, _| {
                                    unreachable!(
                                        "snapshot requests cannot enter parallel shot execution"
                                    )
                                },
                            )?;
                            words.set(i, word);
                        }
                        Ok::<(), SimError>(())
                    })
            })?;
            // Keep the original shot order for budget checks and bit-for-bit Welford reduction.
            for (lane, (_, words, values)) in lanes.iter().enumerate() {
                let len = len.saturating_sub(lane * per_worker).min(per_worker);
                for i in 0..len {
                    let shot = first + lane * per_worker + i;
                    let narrow;
                    let word = match words {
                        ShotWords::Narrow(words) => {
                            narrow = ClassicalWord {
                                low: words[i],
                                high: Vec::new(),
                            };
                            &narrow
                        }
                        ShotWords::Wide(words) => &words[i],
                    };
                    observe(shot, word, &values[i * estimates..(i + 1) * estimates])?;
                }
            }
            first += len;
        }
        Ok(())
    }
}

pub(super) fn apply_phase<A: Amplitude>(state: &mut TypedStateVector<A>, phase: f64) {
    if phase != 0. {
        let coefficient = A::coefficient(Complex64::from_polar(1., phase));
        for amplitude in &mut state.data {
            *amplitude = A::store(coefficient * amplitude.load());
        }
    }
}
