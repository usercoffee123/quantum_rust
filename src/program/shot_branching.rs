//! Share exact statevectors among shots with the same execution history.

use super::classical::{ClassicalWord, Condition};
use super::kraus::{Operator, Outcomes};
use super::measurement::{
    Rng, Sum, apply_outcome, draw_outcome, report_basis, report_bit, split, valid_norm,
};
use super::noise::DampingOutcome;
use super::trajectory::{Runner, TrajectoryExecution, apply_phase};
use super::{Channel, InitialState, Plan, Program, Step, initialize};
use crate::{Amplitude, Complex64, CpuExecutor, SimError, TypedStateVector};

const MAX_BATCH_SHOTS: usize = 4096;

pub(super) struct Schedule {
    shots: usize,
    batch: usize,
    max_states: usize,
    node_count: usize,
}

impl Schedule {
    pub fn new(program: &Program, plan: &Plan<'_>, state_bytes: usize) -> Option<Self> {
        let shots = program.shots?;
        let max_states = (program.memory_limit_bytes / state_bytes).min(shots);
        if !plan.dynamic
            || plan.has_loop
            || shots < 2
            || max_states < 2
            || !program.results.is_empty()
        {
            return None;
        }
        let (node_count, max_scratch) = requirements(&plan.body);
        let overhead = node_count.checked_mul(size_of::<Node<'_, '_>>())?;
        let workspace = program
            .workspace_limit_bytes
            .checked_sub(overhead.checked_add(max_scratch)?)?;
        let per_shot = plan
            .estimate_count()
            .checked_mul(size_of::<f64>())?
            .checked_add(size_of::<Shot>())?
            .checked_add(ClassicalWord::upper_bytes(program.num_clbits))?;
        let per_state =
            size_of::<TypedStateVector<Complex64>>() + size_of::<Job>() + size_of::<usize>();
        let max_states = max_states
            .min(MAX_BATCH_SHOTS)
            .min(workspace / (per_state + per_shot));
        let batch = shots
            .min(MAX_BATCH_SHOTS)
            .min((workspace - max_states * per_state) / per_shot);
        (max_states >= 2 && batch >= 2).then_some(Self {
            shots,
            batch,
            max_states,
            node_count,
        })
    }

    pub fn automatic(program: &Program, plan: &Plan<'_>, state_bytes: usize) -> Option<Self> {
        let schedule = Self::new(program, plan, state_bytes)?;
        if state_bytes < (64 << 10)
            || schedule.batch < 16
            || !matches!(
                program.trajectory_parallelism,
                super::TrajectoryParallelism::Auto
            )
        {
            return None;
        }
        let histories = history_bound(&plan.body, plan);
        // Require at least four shots per possible history and worker on average.
        // This leaves room for forks, shot grouping, and trajectory shot parallelism.
        (histories <= schedule.max_states
            && histories
                .saturating_mul(program.threads.max(1))
                .saturating_mul(4)
                <= schedule.batch)
            .then_some(schedule)
    }

    pub fn run<A: Amplitude>(
        &self,
        runner: &Runner<'_, A>,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        mut observe: impl FnMut(usize, &ClassicalWord, &[f64]) -> Result<(), SimError>,
    ) -> Result<TrajectoryExecution, SimError> {
        debug_assert!(runner.checkpoint.is_none());
        let mut nodes = Vec::with_capacity(self.node_count);
        compile(&runner.plan.body, &mut nodes);
        debug_assert_eq!(nodes.len(), self.node_count);
        let mut arena = States::new(state, self.max_states);
        let mut shots = Vec::with_capacity(self.batch);
        let mut pending = Vec::with_capacity(self.max_states);
        let count = runner.plan.estimate_count();
        let mut rows = vec![0.; self.batch * count];
        let mut stats = BranchStats::default();

        for first in (0..self.shots).step_by(self.batch) {
            let len = self.batch.min(self.shots - first);
            shots.clear();
            shots.extend((0..len).map(|index| Shot {
                index,
                rng: Rng::for_shot(runner.seed, first + index),
                word: ClassicalWord::default(),
                key: 0,
                threshold: 0.,
            }));
            let slot = arena.acquire()?;
            runner.initial.prepare(runner.phase, arena.get_mut(slot));
            pending.push(Job {
                start: 0,
                end: len,
                node: 0,
                slot,
            });
            let mut batch = Batch {
                nodes: &nodes,
                runner,
                executor,
                arena: &mut arena,
                rows: &mut rows,
                pending: &mut pending,
                first,
                stats: &mut stats,
            };
            while let Some(job) = batch.pending.pop() {
                batch.run(job, &mut shots[job.start..job.end])?;
                batch.arena.release(job.slot);
            }
            // Welford updates, histogram budgets, and memory use original shot order.
            shots.sort_unstable_by_key(|shot| shot.index);
            for shot in &shots {
                let index = shot.index * count;
                observe(first + shot.index, &shot.word, &rows[index..index + count])?;
            }
        }

        Ok(TrajectoryExecution {
            checkpoint: false,
            shot_workers: 1,
            state_buffers: arena.extra.len() + 1,
            branch_splits: Some(stats.splits),
            replayed_shots: Some(stats.replayed),
        })
    }
}

#[derive(Clone, Copy)]
enum Node<'p, 'a> {
    Apply(&'p Step<'a>),
    Conditional {
        condition: &'p Condition<'a>,
        otherwise: usize,
    },
    Reset(usize),
    Prepare(&'a [usize], &'a InitialState),
    Phase(f64),
    Jump(usize),
}

fn history_bound(steps: &[Step<'_>], plan: &Plan<'_>) -> usize {
    steps.iter().fold(1usize, |histories, step| {
        let outcomes = match step {
            Step::Gates(_) | Step::Estimate(..) => 1,
            Step::Measure((qubit, _)) => {
                if plan.readout[*qubit].is_some() {
                    4
                } else {
                    2
                }
            }
            Step::Reset(_) => 2,
            Step::Initialize(targets, _) => 1usize
                .checked_shl(targets.len().try_into().unwrap_or(u32::MAX))
                .unwrap_or(usize::MAX),
            Step::Channel(Channel::Pauli { x, y, z, .. }) => [*x, *y, *z, 1. - (x + y + z)]
                .into_iter()
                .filter(|p| *p > 0.)
                .count(),
            Step::Channel(Channel::PauliPair { terms, .. }) => {
                terms.iter().filter(|term| term.probability > 0.).count()
            }
            Step::Channel(
                Channel::AmplitudeDamping { gamma, .. } | Channel::PhaseDamping { gamma, .. },
            ) => 1 + usize::from(*gamma != 0.),
            Step::Channel(Channel::Kraus { operators, .. }) => operators.len(),
            Step::If { yes, no, .. } => {
                history_bound(&yes.body, plan).max(history_bound(&no.body, plan))
            }
            // Unknown control and output instructions use the ordinary scheduler.
            _ => usize::MAX,
        };
        histories.saturating_mul(outcomes.max(1))
    })
}

fn requirements(steps: &[Step<'_>]) -> (usize, usize) {
    steps.iter().fold((0usize, 0), |(nodes, scratch), step| {
        let (additional, temporary) = match step {
            Step::If { yes, no, .. } => {
                let (yes_count, yes_scratch) = requirements(&yes.body);
                let (no_count, no_scratch) = requirements(&no.body);
                (
                    yes_count.saturating_add(no_count).saturating_add(4),
                    yes_scratch.max(no_scratch),
                )
            }
            Step::Initialize(targets, state) => {
                let scratch = match state {
                    InitialState::Amplitudes { values } => {
                        values.len().saturating_mul(size_of::<(usize, Complex64)>())
                    }
                    _ => 0,
                };
                (targets.len().saturating_add(1), scratch)
            }
            Step::Channel(Channel::Kraus { operators, .. }) => {
                (1, operators.len().saturating_mul(size_of::<Sum>()))
            }
            _ => (1, 0),
        };
        (nodes.saturating_add(additional), scratch.max(temporary))
    })
}

fn compile<'p, 'a>(steps: &'p [Step<'a>], nodes: &mut Vec<Node<'p, 'a>>) {
    for step in steps {
        match step {
            Step::If { condition, yes, no } => {
                let start = nodes.len();
                nodes.push(Node::Jump(0));
                compile(&yes.body, nodes);
                nodes.push(Node::Phase(yes.phase));
                let jump = nodes.len();
                nodes.push(Node::Jump(0));
                nodes[start] = Node::Conditional {
                    condition,
                    otherwise: nodes.len(),
                };
                compile(&no.body, nodes);
                nodes.push(Node::Phase(no.phase));
                nodes[jump] = Node::Jump(nodes.len());
            }
            Step::Reset(target) => nodes.push(Node::Reset(*target)),
            Step::Initialize(targets, initial) => {
                nodes.extend(targets.iter().copied().map(Node::Reset));
                nodes.push(Node::Prepare(targets, initial));
            }
            _ => nodes.push(Node::Apply(step)),
        }
    }
}

struct Shot {
    index: usize,
    rng: Rng,
    word: ClassicalWord,
    key: usize,
    threshold: f64,
}

#[derive(Clone, Copy)]
struct Job {
    start: usize,
    end: usize,
    node: usize,
    slot: usize,
}

struct States<'a, A: Amplitude> {
    first: &'a mut TypedStateVector<A>,
    extra: Vec<TypedStateVector<A>>,
    free: Vec<usize>,
    limit: usize,
}

impl<'a, A: Amplitude> States<'a, A> {
    fn new(first: &'a mut TypedStateVector<A>, limit: usize) -> Self {
        let mut free = Vec::with_capacity(limit);
        free.push(0);
        Self {
            first,
            extra: Vec::with_capacity(limit - 1),
            free,
            limit,
        }
    }

    fn get_mut(&mut self, slot: usize) -> &mut TypedStateVector<A> {
        if slot == 0 {
            self.first
        } else {
            &mut self.extra[slot - 1]
        }
    }

    fn available(&self) -> usize {
        self.limit - 1 - self.extra.len() + self.free.len()
    }

    fn acquire(&mut self) -> Result<usize, SimError> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        debug_assert!(self.available() > 0);
        self.extra.push(TypedStateVector::with_memory_limit(
            self.first.n,
            self.first.state_bytes(),
        )?);
        Ok(self.extra.len())
    }

    fn fork(&mut self, slot: usize) -> Result<usize, SimError> {
        let dest = self.acquire()?;
        match (slot, dest) {
            (0, other) => self.extra[other - 1].data.copy_from_slice(&self.first.data),
            (other, 0) => self.first.data.copy_from_slice(&self.extra[other - 1].data),
            (left, right) => {
                let (low, high) = self.extra.split_at_mut(left.max(right) - 1);
                let low = &mut low[left.min(right) - 1].data;
                let high = &mut high[0].data;
                if left < right {
                    high.copy_from_slice(low);
                } else {
                    low.copy_from_slice(high);
                }
            }
        }
        Ok(dest)
    }

    fn release(&mut self, slot: usize) {
        self.free.push(slot);
    }
}

enum Event<'a> {
    Measure {
        qubit: usize,
        bit: Option<usize>,
        probabilities: [f64; 2],
        norm: f64,
    },
    Pauli(&'a Channel),
    Damping {
        outcome: DampingOutcome,
        target: usize,
        lowers: bool,
    },
    Kraus {
        outcome: Outcomes,
        operators: &'a [Operator],
    },
    Conditional {
        condition: &'a Condition<'a>,
        otherwise: usize,
    },
}

impl<'a> Event<'a> {
    fn measure<A: Amplitude>(
        state: &TypedStateVector<A>,
        qubit: usize,
        bit: Option<usize>,
    ) -> Result<Self, SimError> {
        let probabilities = split(state, qubit);
        let norm = valid_norm(probabilities[0] + probabilities[1])?;
        Ok(Self::Measure {
            qubit,
            bit,
            probabilities,
            norm,
        })
    }

    fn channel<A: Amplitude>(
        state: &TypedStateVector<A>,
        channel: &'a Channel,
    ) -> Result<Option<Self>, SimError> {
        match channel {
            Channel::Pauli { .. } | Channel::PauliPair { .. } => Ok(Some(Self::Pauli(channel))),
            Channel::AmplitudeDamping { target, gamma }
            | Channel::PhaseDamping { target, gamma } => {
                if *gamma == 0. {
                    return Ok(None);
                }
                Ok(Some(Self::Damping {
                    outcome: DampingOutcome::new(state, *target, *gamma)?,
                    target: *target,
                    lowers: matches!(channel, Channel::AmplitudeDamping { .. }),
                }))
            }
            Channel::Kraus { targets, operators } => Ok(Some(Self::Kraus {
                outcome: Outcomes::new(state, targets, operators)?,
                operators,
            })),
        }
    }

    fn draw(&self, shot: &mut Shot, plan: &Plan<'_>) -> Result<usize, SimError> {
        Ok(match self {
            Self::Measure {
                qubit,
                bit,
                probabilities,
                norm,
            } => {
                let outcome = draw_outcome(*probabilities, *norm, &mut shot.rng);
                if let Some(bit) = bit {
                    let reported = report_bit(&plan.readout, *qubit, outcome, &mut shot.rng);
                    shot.word.write(*bit, reported);
                }
                usize::from(outcome)
            }
            Self::Damping { outcome, .. } => usize::from(outcome.draw(&mut shot.rng)),
            Self::Pauli(channel) => channel.sample_pauli_outcome(&mut shot.rng),
            Self::Kraus { outcome, .. } => outcome.draw(&mut shot.rng),
            Self::Conditional { condition, .. } => usize::from(condition.evaluate(&shot.word)?),
        })
    }

    fn apply<A: Amplitude>(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        next: usize,
        key: usize,
    ) -> Result<usize, SimError> {
        match self {
            Self::Measure {
                qubit,
                bit,
                probabilities,
                ..
            } => {
                apply_outcome(
                    executor,
                    state,
                    *qubit,
                    bit.is_none(),
                    key != 0,
                    *probabilities,
                );
            }
            Self::Damping {
                outcome,
                target,
                lowers,
            } => outcome.apply(executor, state, *target, *lowers, key != 0),
            Self::Pauli(channel) => channel.apply_pauli_outcome(executor, state, key)?,
            Self::Kraus { outcome, operators } => outcome.apply(state, operators, key),
            Self::Conditional { otherwise, .. } if key == 0 => return Ok(*otherwise),
            Self::Conditional { .. } => {}
        }
        Ok(next)
    }
}

#[derive(Default)]
struct BranchStats {
    splits: usize,
    replayed: usize,
}

struct Batch<'b, 'p, 'a, 's, A: Amplitude> {
    nodes: &'b [Node<'p, 'a>],
    runner: &'b Runner<'a, A>,
    executor: &'b CpuExecutor,
    arena: &'b mut States<'s, A>,
    rows: &'b mut [f64],
    pending: &'b mut Vec<Job>,
    first: usize,
    stats: &'b mut BranchStats,
}

impl<A: Amplitude> Batch<'_, '_, '_, '_, A> {
    fn run(&mut self, mut job: Job, mut shots: &mut [Shot]) -> Result<(), SimError> {
        loop {
            let state = self.arena.get_mut(job.slot);
            let Some(node) = self.nodes.get(job.node).copied() else {
                return finish(self.runner, state, shots, self.rows);
            };
            job.node += 1;
            let event = match node {
                Node::Apply(Step::Gates(circuit)) => {
                    self.executor.run_compiled(state, circuit)?;
                    None
                }
                Node::Apply(Step::Measure((qubit, bit))) => {
                    Some(Event::measure(state, *qubit, Some(*bit))?)
                }
                Node::Reset(qubit) => Some(Event::measure(state, qubit, None)?),
                Node::Apply(Step::Channel(channel)) => Event::channel(state, channel)?,
                Node::Conditional {
                    condition,
                    otherwise,
                } => Some(Event::Conditional {
                    condition,
                    otherwise,
                }),
                Node::Prepare(targets, initial) => {
                    initialize::prepare(self.executor, state, targets, initial)?;
                    None
                }
                Node::Phase(phase) => {
                    apply_phase(state, phase);
                    None
                }
                Node::Jump(next) => {
                    job.node = next;
                    None
                }
                Node::Apply(Step::Estimate(index, observable)) => {
                    let value = observable.evaluate(state, valid_norm(state.norm_sqr())?)?;
                    let count = self.runner.plan.estimate_count();
                    for shot in &*shots {
                        self.rows[shot.index * count + index] = value;
                    }
                    None
                }
                Node::Apply(_) => unreachable!("branch compilation retains only dense operations"),
            };
            if let Some(event) = event {
                for shot in &mut *shots {
                    shot.key = event.draw(shot, self.runner.plan)?;
                }
                let key = shots[0].key;
                if shots.iter().all(|shot| shot.key == key) {
                    job.node = event.apply(self.executor, state, job.node, key)?;
                    continue;
                }
                shots.sort_unstable_by_key(|shot| shot.key);
                let groups = shots.chunk_by(|a, b| a.key == b.key).count();
                if groups - 1 > self.arena.available() {
                    // Replay just this group from its original shot streams. Other
                    // groups keep their results and can continue branching.
                    drop(event);
                    return self.replay(job.slot, shots);
                }
                self.stats.splits = self.stats.splits.saturating_add(1);
                for group in shots.chunk_by(|a, b| a.key == b.key).take(groups - 1) {
                    let slot = self.arena.fork(job.slot)?;
                    let state = self.arena.get_mut(slot);
                    let node = event.apply(self.executor, state, job.node, group[0].key)?;
                    let end = job.start + group.len();
                    self.pending.push(Job {
                        start: job.start,
                        end,
                        node,
                        slot,
                    });
                    job.start = end;
                }
                let last = shots.partition_point(|shot| shot.key != shots.last().unwrap().key);
                shots = &mut shots[last..];
                job.node = event.apply(
                    self.executor,
                    self.arena.get_mut(job.slot),
                    job.node,
                    shots[0].key,
                )?;
            }
        }
    }

    fn replay(&mut self, slot: usize, shots: &mut [Shot]) -> Result<(), SimError> {
        let count = self.runner.plan.estimate_count();
        let state = self.arena.get_mut(slot);
        self.stats.replayed = self.stats.replayed.saturating_add(shots.len());
        for shot in shots {
            let offset = shot.index * count;
            shot.word = self.runner.run_one(
                self.executor,
                state,
                self.first + shot.index,
                &mut self.rows[offset..offset + count],
                |_, _, _| unreachable!("branching supports ensemble results only"),
            )?;
        }
        Ok(())
    }
}

fn finish<A: Amplitude>(
    runner: &Runner<'_, A>,
    state: &TypedStateVector<A>,
    shots: &mut [Shot],
    rows: &mut [f64],
) -> Result<(), SimError> {
    let plan = runner.plan;
    let norm = if runner.joint_tail || !plan.estimates.is_empty() {
        valid_norm(state.norm_sqr())?
    } else {
        1.
    };
    let stride = plan.estimate_count();
    for (index, (_, observable)) in plan.estimates.iter().enumerate() {
        let value = observable.evaluate(state, norm)?;
        for shot in &*shots {
            rows[shot.index * stride + plan.positioned_estimates.len() + index] = value;
        }
    }
    if runner.joint_tail {
        for shot in &mut *shots {
            shot.threshold = shot.rng.uniform() * norm;
        }
        shots.sort_unstable_by(|a, b| a.threshold.total_cmp(&b.threshold));
        let mut cdf = Sum::default();
        let mut next = 0;
        let mut last = 0;
        for (index, &amplitude) in state.data.iter().enumerate() {
            let p = amplitude.as_complex64().norm_sqr();
            let total = cdf.add(p);
            if p > 0. {
                last = index;
                while next < shots.len() && shots[next].threshold < total {
                    report_shot(plan, &mut shots[next], index);
                    next += 1;
                }
            }
            if next == shots.len() {
                break;
            }
        }
        for shot in &mut shots[next..] {
            report_shot(plan, shot, last);
        }
    }
    Ok(())
}

fn report_shot(plan: &Plan<'_>, shot: &mut Shot, index: usize) {
    report_basis(
        &plan.terminal,
        &plan.readout,
        &mut shot.word,
        &mut shot.rng,
        index,
    );
}
