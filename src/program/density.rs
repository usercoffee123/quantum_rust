use super::classical::ClassicalWord;
use super::measurement::{ReadoutGroup, Rng, ShotResults, Sum, report_basis, valid_norm};
use super::results::{Budget, Estimate, Observable, Query, ResultValue};
use super::{
    Channel, InitialState, PROGRAM_SCHEMA_VERSION, Program, ProgramOutput, SimulationMethod, Step,
};
use crate::{Complex64 as C, CpuPools, Gate, Precision, SimError, error};
use rayon::prelude::*;
use std::{collections::BTreeMap, time::Instant};

type Matrix = [[C; 4]; 4];

impl Program {
    pub(super) fn run_density(
        &self,
        started: Instant,
        pools: &mut CpuPools,
    ) -> Result<ProgramOutput, SimError> {
        if self.precision != Precision::F64 {
            return Err(error("density matrix requires f64 precision"));
        }
        if self.threads == 0 {
            return Err(error("threads must be positive"));
        }
        let (dimension, entries, state_bytes) = state_layout(self.num_qubits)?;
        if state_bytes > self.memory_limit_bytes {
            return Err(error("density matrix exceeds memory limit"));
        }
        let plan = self.plan(SimulationMethod::DensityMatrix)?;
        let compilation_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut budget = Budget::new(self.result_limit_bytes);
        let mut shot_results = ShotResults::new(
            self.num_clbits,
            self.memory.then(|| self.shots.unwrap()),
            &mut budget,
        )?;
        let workers = if entries >= self.parallel_threshold {
            self.threads
        } else {
            1
        };
        let executor = pools.executor(workers)?;
        let mut state = Density::new(dimension, entries, &self.initial_state)?;
        let mut results = BTreeMap::new();
        let mut snapshots = BTreeMap::new();
        let mut estimates = BTreeMap::new();

        for step in &plan.body {
            match step {
                Step::LocalGates(gates) => {
                    for gate in gates {
                        let (targets, matrix) = gate_matrix(gate);
                        state.apply(&targets[..gate.wires().len()], &[matrix], executor.pool());
                    }
                }
                Step::Channel(channel) => {
                    state.channel(channel, executor.pool(), self.workspace_limit_bytes)?
                }
                Step::Reset(target) => state.apply(&[*target], &damping(1., true), executor.pool()),
                Step::Initialize(targets, initial) => {
                    state.initialize(targets, initial, self.workspace_limit_bytes)?;
                }
                Step::Save(label, query) => {
                    budget.take(label.len().saturating_add(64))?;
                    snapshots.insert((*label).to_owned(), state.evaluate(query, &mut budget)?);
                }
                Step::Estimate(index, observable) => {
                    let label = plan.positioned_estimates[*index];
                    budget.take(label.len().saturating_add(128))?;
                    estimates.insert(label.to_owned(), state.estimate(observable)?);
                }
                _ => unreachable!("density matrix planning rejects dynamic instructions"),
            }
        }
        for result in &self.results {
            budget.take(result.label.len().saturating_add(64))?;
            results.insert(
                result.label.clone(),
                state.evaluate(&result.query, &mut budget)?,
            );
        }
        for &(label, ref observable) in &plan.estimates {
            budget.take(label.len().saturating_add(128))?;
            estimates.insert(label.to_owned(), state.estimate(observable)?);
        }
        if plan.counts {
            let cdf = state.cdf(self.workspace_limit_bytes)?;
            let norm = valid_norm(*cdf.last().unwrap())?;
            let last = cdf.partition_point(|&p| p < norm);
            for shot in 0..self.shots.unwrap() {
                let mut rng = Rng::for_shot(self.seed, shot);
                let threshold = rng.uniform() * norm;
                let index = cdf.partition_point(|&p| p <= threshold).min(last);
                let mut word = ClassicalWord::default();
                report_basis(&plan.terminal, &plan.readout, &mut word, &mut rng, index);
                ReadoutGroup::apply(&plan.readout_groups, &mut word, &mut rng);
                shot_results.record(shot, &word, &mut budget)?;
            }
        }
        let (counts, memory) = shot_results.finish();
        Ok(ProgramOutput {
            schema_version: PROGRAM_SCHEMA_VERSION,
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            precision: self.precision,
            state_bytes,
            threads: self.threads,
            execution_mode: "density_matrix",
            selected_method: None,
            compilation_seconds,
            execution_seconds: started.elapsed().as_secs_f64(),
            shots: self.shots,
            seed: self.shots.map(|_| self.seed),
            counts: plan.counts.then_some(counts),
            memory,
            results,
            snapshots,
            estimates,
            trajectory: None,
            max_bond_dimension: None,
            mps_discarded_weight: None,
        })
    }
}

fn state_layout(qubits: usize) -> Result<(usize, usize, usize), SimError> {
    let dimension = 1usize
        .checked_shl(u32::try_from(qubits).unwrap_or(u32::MAX))
        .ok_or_else(|| error("density matrix dimension overflows address space"))?;
    let entries = dimension
        .checked_mul(dimension)
        .ok_or_else(|| error("density matrix size overflows address space"))?;
    let bytes = entries
        .checked_mul(size_of::<C>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| error("density matrix memory size overflows address space"))?;
    Ok((dimension, entries, bytes))
}

struct Density {
    dimension: usize,
    data: Vec<C>,
}

impl Density {
    fn new(dimension: usize, entries: usize, initial: &InitialState) -> Result<Self, SimError> {
        let mut data = Vec::new();
        data.try_reserve_exact(entries)
            .map_err(|_| error("cannot allocate density matrix"))?;
        data.resize(entries, C::ZERO);
        match initial {
            InitialState::Zero => data[0] = C::ONE,
            InitialState::Basis { index } => data[*index * dimension + *index] = C::ONE,
            InitialState::Amplitudes { values } => {
                for (row, amplitudes) in data.chunks_exact_mut(dimension).zip(values) {
                    let [re, im] = *amplitudes;
                    for (entry, &[other_re, other_im]) in row.iter_mut().zip(values) {
                        *entry = C::new(re, im) * C::new(other_re, -other_im);
                    }
                }
            }
        }
        Ok(Self { dimension, data })
    }

    fn initialize(
        &mut self,
        targets: &[usize],
        initial: &InitialState,
        workspace: usize,
    ) -> Result<(), SimError> {
        let size = 1usize << targets.len();
        require_workspace::<usize>(size, workspace)?;
        let offsets: Vec<_> = (0..size).map(|i| scatter(i, targets)).collect();
        let mask = offsets[size - 1];
        let coefficient = |i| match initial {
            InitialState::Zero => C::new(f64::from(i == 0), 0.),
            InitialState::Basis { index } => C::new(f64::from(i == *index), 0.),
            InitialState::Amplitudes { values } => {
                let [re, im] = values[i];
                C::new(re, im)
            }
        };
        let dimension = self.dimension;
        for row in (0..dimension).filter(|&i| i & mask == 0) {
            for column in (0..dimension).filter(|&i| i & mask == 0) {
                let trace: C = offsets
                    .iter()
                    .map(|&i| self.data[(row | i) * dimension + (column | i)])
                    .sum();
                for (local_row, &r) in offsets.iter().enumerate() {
                    let left = trace * coefficient(local_row);
                    for (local_column, &c) in offsets.iter().enumerate() {
                        self.data[(row | r) * dimension + (column | c)] =
                            left * coefficient(local_column).conj();
                    }
                }
            }
        }
        Ok(())
    }

    fn channel(
        &mut self,
        channel: &Channel,
        pool: Option<&rayon::ThreadPool>,
        workspace: usize,
    ) -> Result<(), SimError> {
        match channel {
            Channel::Pauli { target, x, y, z } => {
                let terms = [
                    (b'I', (1. - x - y - z).max(0.)),
                    (b'X', *x),
                    (b'Y', *y),
                    (b'Z', *z),
                ];
                let matrices = terms.map(|(factor, p)| pauli_matrix(&[factor], p));
                self.apply(&[*target], &matrices, pool);
            }
            Channel::PauliPair { targets, terms } => {
                require_workspace::<Matrix>(terms.len(), workspace)?;
                let matrices: Vec<_> = terms
                    .iter()
                    .map(|term| {
                        let [high, low] = <[u8; 2]>::try_from(term.pauli.as_bytes()).unwrap();
                        pauli_matrix(&[low, high], term.probability)
                    })
                    .collect();
                self.apply(targets, &matrices, pool);
            }
            Channel::AmplitudeDamping { target, gamma } => {
                self.apply(&[*target], &damping(*gamma, true), pool);
            }
            Channel::PhaseDamping { target, gamma } => {
                self.apply(&[*target], &damping(*gamma, false), pool);
            }
            Channel::Kraus { targets, operators } => {
                require_workspace::<Matrix>(operators.len(), workspace)?;
                let matrices: Vec<_> = operators
                    .iter()
                    .map(|matrix| {
                        let mut fixed = [[C::ZERO; 4]; 4];
                        for (row, values) in fixed.iter_mut().zip(matrix) {
                            for (value, &[re, im]) in row.iter_mut().zip(values) {
                                *value = C::new(re, im);
                            }
                        }
                        fixed
                    })
                    .collect();
                self.apply(targets, &matrices, pool);
            }
        }
        Ok(())
    }

    fn apply(&mut self, targets: &[usize], operators: &[Matrix], pool: Option<&rayon::ThreadPool>) {
        let local = 1 << targets.len();
        let offsets = std::array::from_fn::<_, 4, _>(|i| scatter(i, targets));
        let mask = offsets[local - 1];
        let dimension = self.dimension;

        // Finish the left multiplication for every disjoint local column block
        // before contracting with K†. A channel needs the original block for
        // each operator in the sum, so both contractions happen before writeback.
        if operators.len() == 1 {
            let matrix = &operators[0];
            if let Some(pool) = pool {
                apply_unitary_parallel(
                    &mut self.data,
                    dimension,
                    &offsets[..local],
                    mask,
                    matrix,
                    pool,
                );
                return;
            }
        }
        for row in (0..dimension).filter(|&i| i & mask == 0) {
            for column in (0..dimension).filter(|&i| i & mask == 0) {
                let mut input = [[C::ZERO; 4]; 4];
                for (i, &r) in offsets[..local].iter().enumerate() {
                    for (j, &c) in offsets[..local].iter().enumerate() {
                        input[i][j] = self.data[(row | r) * dimension + (column | c)];
                    }
                }
                let mut output = [[C::ZERO; 4]; 4];
                for operator in operators {
                    let mut left = [[C::ZERO; 4]; 4];
                    for i in 0..local {
                        for j in 0..local {
                            for k in 0..local {
                                left[i][j] += operator[i][k] * input[k][j];
                            }
                        }
                    }
                    for i in 0..local {
                        for j in 0..local {
                            for k in 0..local {
                                output[i][j] += left[i][k] * operator[j][k].conj();
                            }
                        }
                    }
                }
                for (i, &r) in offsets[..local].iter().enumerate() {
                    for (j, &c) in offsets[..local].iter().enumerate() {
                        self.data[(row | r) * dimension + (column | c)] = output[i][j];
                    }
                }
            }
        }
    }

    fn trace(&self) -> f64 {
        let mut sum = Sum::default();
        for i in 0..self.dimension {
            sum.add(self.data[i * (self.dimension + 1)].re);
        }
        sum.get()
    }

    fn estimate(&self, observable: &Observable) -> Result<Estimate, SimError> {
        Ok(Estimate {
            mean: observable.evaluate_density(self.dimension, &self.data)?,
            standard_error: None,
            samples: 1,
        })
    }

    fn cdf(&self, workspace: usize) -> Result<Vec<f64>, SimError> {
        require_workspace::<f64>(self.dimension, workspace)?;
        let mut sum = Sum::default();
        Ok((0..self.dimension)
            .map(|i| sum.add(self.data[i * (self.dimension + 1)].re.max(0.)))
            .collect())
    }

    fn evaluate(&self, query: &Query, budget: &mut Budget) -> Result<ResultValue, SimError> {
        match query {
            Query::DensityMatrix { qubits } => self.density_result(qubits.as_deref(), budget),
            Query::AmplitudesSquared { indices } => {
                budget.take(indices.len().saturating_mul(32))?;
                Ok(ResultValue::Probabilities(
                    indices
                        .iter()
                        .map(|&i| self.data[i * (self.dimension + 1)].re)
                        .collect(),
                ))
            }
            Query::Probabilities { qubits } => {
                let size = 1usize << qubits.len();
                budget.take(size.saturating_mul(32))?;
                let mut values = vec![0.; size];
                for i in 0..self.dimension {
                    values[gather(i, qubits)] += self.data[i * (self.dimension + 1)].re;
                }
                Ok(ResultValue::Probabilities(values))
            }
            Query::Expectation { terms } => {
                budget.take(32)?;
                Ok(ResultValue::Scalar(
                    Observable::new(terms).evaluate_density(self.dimension, &self.data)?,
                ))
            }
            Query::NormSquared => {
                budget.take(32)?;
                Ok(ResultValue::Scalar(self.trace()))
            }
            Query::Statevector
            | Query::PackedStatevector
            | Query::BinaryStatevector
            | Query::Amplitudes { .. } => {
                unreachable!("density query validation rejects pure-state output")
            }
        }
    }

    fn density_result(
        &self,
        qubits: Option<&[usize]>,
        budget: &mut Budget,
    ) -> Result<ResultValue, SimError> {
        let size = qubits.map_or(self.dimension, |qubits| 1 << qubits.len());
        budget.take(
            size.saturating_mul(size)
                .saturating_mul(96)
                .saturating_add(size * 24),
        )?;
        let mut result = Vec::with_capacity(size);
        if let Some(qubits) = qubits {
            let mask = scatter(size - 1, qubits);
            for row in 0..size {
                let row = scatter(row, qubits);
                let mut output = Vec::with_capacity(size);
                for column in 0..size {
                    let column = scatter(column, qubits);
                    let value: C = (0..self.dimension)
                        .filter(|&outside| outside & mask == 0)
                        .map(|outside| {
                            self.data[(row | outside) * self.dimension + (column | outside)]
                        })
                        .sum();
                    output.push([value.re, value.im]);
                }
                result.push(output);
            }
        } else {
            result.extend(
                self.data
                    .chunks_exact(size)
                    .map(|row| row.iter().map(|value| [value.re, value.im]).collect()),
            );
        }
        Ok(ResultValue::DensityMatrix(result))
    }
}

fn require_workspace<T>(entries: usize, limit: usize) -> Result<(), SimError> {
    if entries <= limit / size_of::<T>() {
        Ok(())
    } else {
        Err(error("density matrix operation exceeds workspace limit"))
    }
}

fn scatter(index: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &q)| bits | (index >> i & 1) << q)
}

fn gather(index: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &q)| bits | (index >> q & 1) << i)
}

fn gate_matrix(gate: &Gate) -> ([usize; 2], Matrix) {
    let mut matrix = [[C::ZERO; 4]; 4];
    let targets = match *gate {
        Gate::Cx { control, target } | Gate::Cz { control, target } => {
            for i in 0..4 {
                let (j, value) = match gate {
                    Gate::Cx { .. } => (i ^ ((i & 1) << 1), C::ONE),
                    _ if i == 3 => (i, -C::ONE),
                    _ => (i, C::ONE),
                };
                matrix[j][i] = value;
            }
            [control, target]
        }
        _ => {
            for (row, values) in matrix.iter_mut().zip(gate.matrix()) {
                row[..2].copy_from_slice(&values);
            }
            [gate.target(), 0]
        }
    };
    (targets, matrix)
}

fn damping(gamma: f64, lowers: bool) -> [Matrix; 2] {
    let mut matrices = [[[C::ZERO; 4]; 4]; 2];
    matrices[0][0][0] = C::ONE;
    matrices[0][1][1] = C::new((1. - gamma).sqrt(), 0.);
    matrices[1][usize::from(!lowers)][1] = C::new(gamma.sqrt(), 0.);
    matrices
}

fn pauli_matrix(factors: &[u8], probability: f64) -> Matrix {
    let mut matrix = [[C::ZERO; 4]; 4];
    let local = 1 << factors.len();
    for i in 0..local {
        let mut output = i;
        let mut value = C::new(probability.sqrt(), 0.);
        for (bit, &factor) in factors.iter().enumerate() {
            let set = i >> bit & 1 != 0;
            match factor {
                b'X' => output ^= 1 << bit,
                b'Y' => {
                    output ^= 1 << bit;
                    value *= C::new(0., if set { -1. } else { 1. });
                }
                b'Z' if set => value = -value,
                _ => {}
            }
        }
        matrix[output][i] = value;
    }
    matrix
}

fn apply_unitary_parallel(
    data: &mut [C],
    dimension: usize,
    offsets: &[usize],
    mask: usize,
    matrix: &Matrix,
    pool: &rayon::ThreadPool,
) {
    // The general block operation is serial when row groups cannot be borrowed
    // as disjoint slices. Apply K† to rows in parallel, then apply K to columns
    // by transposing in place. This uses no second state-sized allocation.
    let right = |row: &mut [C], adjoint: bool| {
        let local = offsets.len();
        let mut input = [C::ZERO; 4];
        for base in (0..dimension).filter(|&i| i & mask == 0) {
            for (slot, &offset) in input.iter_mut().zip(offsets) {
                *slot = row[base | offset];
            }
            for (i, &offset) in offsets.iter().enumerate() {
                row[base | offset] = (0..local)
                    .map(|j| {
                        input[j]
                            * if adjoint {
                                matrix[i][j].conj()
                            } else {
                                matrix[i][j]
                            }
                    })
                    .sum();
            }
        }
    };
    pool.install(|| {
        data.par_chunks_exact_mut(dimension)
            .for_each(|row| right(row, true))
    });
    transpose(data, dimension);
    pool.install(|| {
        data.par_chunks_exact_mut(dimension)
            .for_each(|row| right(row, false))
    });
    transpose(data, dimension);
}

fn transpose(data: &mut [C], dimension: usize) {
    for i in 0..dimension {
        for j in 0..i {
            data.swap(i * dimension + j, j * dimension + i);
        }
    }
}
