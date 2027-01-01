//! Select one sampling strategy per execution and collect results in shot order.

use super::measurement::{ShotResults, TerminalSampling};
use super::results::{Budget, Moments};
use super::trajectory::{Runner, Schedule};
use super::{
    ClassicalWord, PROGRAM_SCHEMA_VERSION, Plan, Program, ProgramOutput, ResultValue, Snapshot,
    Step, shot_branching,
};
use crate::{Amplitude, CompiledCircuit, CpuPools, SimError, TypedStateVector, error};
use std::{collections::BTreeMap, time::Instant};

enum Strategy<'a> {
    TerminalPauli {
        sampling: &'a TerminalSampling<'a>,
        prefix: Option<&'a CompiledCircuit>,
        noise: &'a [Step<'a>],
    },
    Branching(shot_branching::Schedule),
    Independent(Schedule),
}

impl<'a> Strategy<'a> {
    fn select(
        program: &Program,
        plan: &'a Plan<'a>,
        terminal: Option<&'a TerminalSampling<'a>>,
        state_bytes: usize,
    ) -> Self {
        if program.terminal_pauli_sampling
            && program.results.is_empty()
            && plan.estimate_count() == 0
            && let Some(sampling) = terminal
            && sampling.shots > 1
            && sampling.fits_workspace()
            && let Some((prefix, noise)) = plan.terminal_pauli()
        {
            return Self::TerminalPauli {
                sampling,
                prefix,
                noise,
            };
        }
        if program.shot_branching
            && let Some(schedule) = shot_branching::Schedule::new(program, plan, state_bytes)
        {
            return Self::Branching(schedule);
        }
        Self::Independent(Schedule::new(program, plan, state_bytes))
    }

    fn parallel_gates(&self) -> bool {
        match self {
            Self::TerminalPauli { prefix, .. } => prefix.is_some(),
            Self::Branching(_) => true,
            Self::Independent(schedule) => schedule.workers == 1,
        }
    }
}

#[derive(Default)]
struct SnapshotValues {
    values: BTreeMap<String, ResultValue>,
    means: BTreeMap<(String, String), SnapshotStats>,
}

#[derive(Default)]
struct SnapshotStats {
    samples: usize,
    bytes: usize,
}

impl Snapshot<'_> {
    fn record<A: Amplitude>(
        &self,
        snapshots: &mut SnapshotValues,
        word: &ClassicalWord,
        width: usize,
        state: &TypedStateVector<A>,
        budget: &mut Budget,
    ) -> Result<(), SimError> {
        let (destination, key) = if self.conditional {
            if !snapshots.values.contains_key(self.label) {
                budget.take(self.label.len().saturating_add(64))?;
            }
            let grouped = snapshots
                .values
                .entry(self.label.to_owned())
                .or_insert_with(|| ResultValue::Conditional(BTreeMap::new()));
            let ResultValue::Conditional(grouped) = grouped else {
                return Err(error("snapshot label was used with a different mode"));
            };
            (grouped, word.visible(width).hex())
        } else {
            (&mut snapshots.values, self.label.to_owned())
        };
        if self.per_shot {
            budget.take(key.len().saturating_add(64))?;
            append_sample(destination, key, self.query.evaluate(state, budget)?)?;
        } else {
            let entry = snapshots
                .means
                .entry((self.label.to_owned(), key.clone()))
                .or_default();
            if let Some(value) = destination.get_mut(&key) {
                let sample = self.query.evaluate(state, &mut Budget::new(entry.bytes))?;
                if self.average {
                    entry.samples += 1;
                    value.update_mean(sample, entry.samples)?;
                } else {
                    *value = sample;
                }
            } else {
                budget.take(key.len().saturating_add(64))?;
                let before = budget.remaining();
                destination.insert(key, self.query.evaluate(state, budget)?);
                entry.samples = 1;
                entry.bytes = before - budget.remaining();
            }
        }
        Ok(())
    }
}

fn append_sample(
    values: &mut BTreeMap<String, ResultValue>,
    label: String,
    value: ResultValue,
) -> Result<(), SimError> {
    let samples = values
        .entry(label)
        .or_insert_with(|| ResultValue::Samples(Vec::new()));
    let ResultValue::Samples(samples) = samples else {
        return Err(error("snapshot label was used with a different mode"));
    };
    samples.push(value);
    Ok(())
}

impl Program {
    pub(super) fn run_typed<A: Amplitude>(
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
        let strategy = Strategy::select(self, plan, terminal.as_ref(), state.state_bytes());
        let gate_workers =
            if strategy.parallel_gates() && state.data.len() >= self.parallel_threshold {
                self.threads
            } else {
                1
            };
        let executor = pools
            .executor(gate_workers)?
            .with_parallel_threshold(self.parallel_threshold)
            .with_kernel_backend(self.kernel_backend);
        let mut snapshots = SnapshotValues::default();
        let mut moments = Vec::new();
        for label in plan.estimate_labels() {
            budget.take(label.len().saturating_add(128))?;
            moments.push(Moments::default());
        }
        let start = Instant::now();
        let mut runner = Runner {
            plan,
            checkpoint: None,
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
                    let visible = word.visible(self.num_clbits);
                    shot_results.record(shot, &visible, budget)?;
                }
            }
            Ok(())
        };
        let (execution_mode, trajectory) = match strategy {
            Strategy::TerminalPauli {
                sampling,
                prefix,
                noise,
            } => {
                self.initial_state.prepare(phase, &mut state);
                if let Some(prefix) = prefix {
                    executor.run_compiled(&mut state, prefix)?;
                }
                // An X or Y permutes the basis outcomes. Z and global phases leave
                // their probabilities unchanged, so no per-shot state is needed.
                sampling.sample(&state, &mut shot_results, &mut budget, |rng| {
                    noise.iter().fold(0, |flips, step| {
                        let Step::Channel(channel) = step else {
                            unreachable!("terminal Pauli plan contains only channels")
                        };
                        flips ^ channel.terminal_bit_flips(rng)
                    })
                })?;

                ("terminal_pauli_sampling", None)
            }
            Strategy::Branching(branching) => {
                let metadata =
                    branching.run(&runner, &executor, &mut state, |shot, word, values| {
                        accumulate(shot, word, values, &mut budget)
                    })?;
                ("shot_branching", Some(metadata))
            }
            Strategy::Independent(schedule) => {
                let checkpoint = if schedule.prefix {
                    let mut checkpoint = TypedStateVector::<A>::with_memory_limit(
                        self.num_qubits,
                        state.state_bytes(),
                    )?;
                    self.initial_state.prepare(phase, &mut checkpoint);
                    let Step::Gates(prefix) = &plan.body[0] else {
                        unreachable!("checkpoint requires a gate prefix")
                    };
                    executor.run_compiled(&mut checkpoint, prefix)?;
                    Some(checkpoint)
                } else {
                    None
                };
                runner.checkpoint = checkpoint.as_ref();
                if schedule.workers > 1 {
                    runner.run_parallel(
                        &schedule,
                        pools,
                        &executor,
                        &mut state,
                        |shot, word, values| accumulate(shot, word, values, &mut budget),
                    )?;
                } else {
                    let mut values = vec![0.; plan.estimate_count()];
                    for shot in 0..schedule.shots {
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
                                )
                            },
                        )?;
                        accumulate(shot, &word, &values, &mut budget)?;
                    }
                }

                if plan.dynamic {
                    ("trajectory", Some(schedule.metadata()))
                } else {
                    if let Some(terminal) = &terminal {
                        terminal.sample(&state, &mut shot_results, &mut budget, |_| 0)?;
                    }
                    let mode = if plan.counts {
                        "terminal_sampling"
                    } else {
                        "ideal"
                    };
                    (mode, None)
                }
            }
        };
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
            snapshots: snapshots.values,
            trajectory,
            estimates: plan
                .estimate_labels()
                .zip(moments)
                .map(|(label, stats)| (label.to_owned(), stats.finish(self.shots.unwrap())))
                .collect(),
        })
    }
}
