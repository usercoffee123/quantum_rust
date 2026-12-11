use super::measurement::{Rng, measure, measure_into, sample_trajectory, valid_norm};
use super::{InitialState, Plan, Program, Query, Step};
use crate::{Amplitude, Complex64, CpuExecutor, Gate, SimError, TypedStateVector, error};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAX_AUTO_SHOT_STATE_BYTES: usize = 16 << 20;
const MIN_AUTO_SHOT_WORK_BYTES: usize = 256 << 10;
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
        let parallel = match program.trajectory_parallelism {
            TrajectoryParallelism::Auto => {
                state_bytes <= MAX_AUTO_SHOT_STATE_BYTES
                    && shots / program.threads >= 4
                    && state_bytes.saturating_mul(shots) >= MIN_AUTO_SHOT_WORK_BYTES
            }
            TrajectoryParallelism::State => false,
            TrajectoryParallelism::Shots => true,
        };
        // Charge state payloads to the state budget and in-flight result rows to
        // workspace. The public result budget is consumed only in shot order.
        let row_bytes = plan
            .estimates
            .len()
            .saturating_mul(size_of::<f64>())
            .saturating_add(size_of::<u64>());
        let rows = program.workspace_limit_bytes / row_bytes;
        let workers = if parallel {
            program
                .threads
                .min(shots)
                .min(buffers - usize::from(prefix))
                .min(rows)
                .max(1)
        } else {
            1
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

impl<A: Amplitude> Runner<'_, A> {
    pub fn run_one(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        shot: usize,
        observations: &mut [f64],
        mut save: impl FnMut(&str, &Query, &TypedStateVector<A>) -> Result<(), SimError>,
    ) -> Result<u64, SimError> {
        let body = if let Some(checkpoint) = self.checkpoint {
            state.data.copy_from_slice(&checkpoint.data);
            &self.plan.body[1..]
        } else {
            self.initial.prepare(self.phase, state);
            &self.plan.body
        };
        let mut word = 0u64;
        let mut rng = Rng::for_shot(self.seed, shot);
        let readout = &self.plan.readout;
        self.run_steps(body, executor, state, &mut word, &mut rng, &mut save)?;
        let norm = if self.joint_tail || !observations.is_empty() {
            valid_norm(state.norm_sqr())?
        } else {
            1.
        };
        // Ensemble observables see the state before terminal measurement, not the readout.
        for ((_, observable), value) in self.plan.estimates.iter().zip(observations) {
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
                measure_into(state, instruction, readout, &mut word, &mut rng)?;
            }
        }
        Ok(word)
    }

    fn run_steps(
        &self,
        body: &[Step<'_>],
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        word: &mut u64,
        rng: &mut Rng,
        save: &mut impl FnMut(&str, &Query, &TypedStateVector<A>) -> Result<(), SimError>,
    ) -> Result<(), SimError> {
        for step in body {
            match step {
                Step::Gates(circuit) => executor.run_compiled(state, circuit)?,
                Step::Measure(instruction) => {
                    measure_into(state, *instruction, &self.plan.readout, word, rng)?
                }
                Step::Reset(q) => {
                    if measure(state, *q, rng)? {
                        executor.run(state, &[Gate::X { target: *q }])?;
                    }
                }
                Step::If {
                    mask,
                    value,
                    yes,
                    no,
                } => {
                    let branch = if *word & mask == *value { yes } else { no };
                    self.run_steps(&branch.body, executor, state, word, rng, save)?;
                    if branch.phase != 0. {
                        let coefficient = A::coefficient(Complex64::from_polar(1., branch.phase));
                        for a in &mut state.data {
                            *a = A::store(coefficient * a.load());
                        }
                    }
                }
                Step::Save(label, query) => save(label, query, state)?,
                Step::Channel(channel) => channel.apply(executor, state, rng)?,
            }
        }
        Ok(())
    }

    pub fn run_parallel(
        &self,
        schedule: &Schedule,
        serial: &CpuExecutor,
        first_state: &mut TypedStateVector<A>,
        shots: usize,
        mut observe: impl FnMut(usize, u64, &[f64]) -> Result<(), SimError>,
    ) -> Result<(), SimError> {
        let mut other_states = (1..schedule.workers)
            .map(|_| {
                TypedStateVector::<A>::with_memory_limit(first_state.n, first_state.state_bytes())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(schedule.workers)
            .build()
            .map_err(|err| error(err.to_string()))?;
        let per_worker = schedule.batch_per_worker;
        let estimates = self.plan.estimates.len();
        let mut lanes: Vec<_> = std::iter::once(first_state)
            .chain(&mut other_states)
            .map(|state| {
                (
                    state,
                    vec![0u64; per_worker],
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
                        for (i, word) in words[..len].iter_mut().enumerate() {
                            *word = self.run_one(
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
                        }
                        Ok::<(), SimError>(())
                    })
            })?;
            // Keep the original shot order for budget checks and bit-for-bit Welford reduction.
            for (lane, (_, words, values)) in lanes.iter().enumerate() {
                let len = len.saturating_sub(lane * per_worker).min(per_worker);
                for (i, &word) in words[..len].iter().enumerate() {
                    let shot = first + lane * per_worker + i;
                    observe(shot, word, &values[i * estimates..(i + 1) * estimates])?;
                }
            }
            first += len;
        }
        Ok(())
    }
}
