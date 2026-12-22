//! FP64 matrix product states with a movable orthogonality center.

use crate::{Complex64 as C, Gate, SimError, error};
use faer::{MatRef, Par, linalg::svd};
use std::ops::{Index, IndexMut};

const DEFAULT_STATE_LIMIT: usize = 256 << 20;
const DEFAULT_WORKSPACE_LIMIT: usize = 32 << 20;
const JACOBI_MAX_COLUMNS: usize = 32;

struct Tensor {
    left: usize,
    right: usize,
    data: Vec<C>,
}

impl Tensor {
    fn zeros(left: usize, right: usize) -> Self {
        Self {
            left,
            right,
            data: vec![C::ZERO; 2 * left * right],
        }
    }

    fn basis(bit: bool) -> Self {
        let mut result = Self::zeros(1, 1);
        result.data[usize::from(bit)] = C::ONE;
        result
    }

    fn index(&self, left: usize, bit: usize, right: usize) -> usize {
        (2 * left + bit) * self.right + right
    }

    fn get(&self, left: usize, bit: usize, right: usize) -> C {
        self.data[self.index(left, bit, right)]
    }

    fn set(&mut self, left: usize, bit: usize, right: usize, value: C) {
        let index = self.index(left, bit, right);
        self.data[index] = value;
    }
}

/// An open-boundary tensor chain with complex double-precision coefficients.
///
/// Gates and measurements keep the chain in mixed canonical form. Nonlocal
/// gates use physical tensor swaps and a logical wire map. Singular values at
/// the scale of FP64 roundoff are discarded. Growth beyond a configured
/// state or workspace budget is an error.
pub struct MpsState {
    tensors: Vec<Tensor>,
    order: Vec<usize>,
    positions: Vec<usize>,
    center: usize,
    entries: usize,
    state_limit: usize,
    workspace_limit: usize,
    max_bond: Option<usize>,
    truncation_threshold: f64,
    discarded_weight: f64,
}

impl MpsState {
    pub fn new(qubits: usize) -> Result<Self, SimError> {
        Self::with_limits(qubits, DEFAULT_STATE_LIMIT, DEFAULT_WORKSPACE_LIMIT)
    }

    pub fn with_limits(
        qubits: usize,
        state_limit: usize,
        workspace_limit: usize,
    ) -> Result<Self, SimError> {
        Self::with_truncation(qubits, state_limit, workspace_limit, None, 0.)
    }

    /// Limit retained Schmidt coefficients and optionally discard small modes.
    ///
    /// The threshold is the maximum fraction of squared Schmidt weight discarded
    /// at each two-site update. A bond cap may discard additional weight.
    pub fn with_truncation(
        qubits: usize,
        state_limit: usize,
        workspace_limit: usize,
        max_bond: Option<usize>,
        truncation_threshold: f64,
    ) -> Result<Self, SimError> {
        if max_bond == Some(0) || !(0. ..=1.).contains(&truncation_threshold) {
            return Err(error("invalid MPS bond cap or truncation threshold"));
        }
        let bytes = payload_bytes(qubits, qubits.checked_mul(2).ok_or_else(overflow)?)?;
        if bytes > state_limit {
            return Err(error("MPS state exceeds memory limit"));
        }
        let mut tensors = Vec::new();
        let mut order = Vec::new();
        let mut positions = Vec::new();
        tensors.try_reserve_exact(qubits).map_err(allocation)?;
        order.try_reserve_exact(qubits).map_err(allocation)?;
        positions.try_reserve_exact(qubits).map_err(allocation)?;
        for wire in 0..qubits {
            tensors.push(Tensor::basis(false));
            order.push(wire);
            positions.push(wire);
        }
        Ok(Self {
            tensors,
            order,
            positions,
            center: 0,
            entries: 2 * qubits,
            state_limit,
            workspace_limit,
            max_bond,
            truncation_threshold,
            discarded_weight: 0.,
        })
    }

    pub(crate) fn fits_estimated_limits(
        qubits: usize,
        entries: usize,
        peak: usize,
        state_limit: usize,
        workspace_limit: usize,
    ) -> bool {
        let workspace = 40usize
            .saturating_mul(peak)
            .saturating_mul(peak)
            .saturating_mul(size_of::<C>());
        payload_bytes(qubits, entries).is_ok_and(|bytes| bytes <= state_limit)
            && workspace.max(qubits.saturating_add(3 * peak * size_of::<C>())) <= workspace_limit
    }

    pub fn num_qubits(&self) -> usize {
        self.tensors.len()
    }

    /// Tensor coefficients, tensor headers, and both logical wire maps in bytes.
    pub fn state_bytes(&self) -> usize {
        payload_bytes(self.num_qubits(), self.entries).expect("state size was checked")
    }

    pub fn max_bond_dimension(&self) -> usize {
        self.tensors
            .iter()
            .map(|tensor| tensor.right)
            .max()
            .unwrap_or(1)
    }

    /// Sum of discarded squared Schmidt weight fractions since the last reset.
    pub fn discarded_weight(&self) -> f64 {
        self.discarded_weight
    }

    pub fn reset_basis(&mut self, index: usize) -> Result<(), SimError> {
        let n = self.num_qubits();
        if n < usize::BITS as usize && index >= (1usize << n) {
            return Err(error("initial basis index outside register"));
        }
        for wire in 0..n {
            let bit = wire < usize::BITS as usize && index >> wire & 1 == 1;
            let tensor = &mut self.tensors[wire];
            if tensor.left == 1 && tensor.right == 1 {
                tensor.data[usize::from(bit)] = C::ONE;
                tensor.data[usize::from(!bit)] = C::ZERO;
            } else {
                *tensor = Tensor::basis(bit);
            }
            self.order[wire] = wire;
            self.positions[wire] = wire;
        }
        self.center = 0;
        self.entries = 2 * n;
        self.discarded_weight = 0.;
        Ok(())
    }

    pub fn apply(&mut self, gate: &Gate) -> Result<(), SimError> {
        gate.validate(self.num_qubits())?;
        if !gate.is_unitary(1e-6) {
            return Err(error("MPS gates must be unitary"));
        }
        if let Some([a, b]) = gate.pair() {
            let a = self.positions[a];
            let b = self.positions[b];
            let low = a.min(b);
            let high = a.max(b);
            for left in (low + 1..high).rev() {
                self.apply_neighbors(left, PairGate::Swap)?;
                self.order.swap(left, left + 1);
                self.positions[self.order[left]] = left;
                self.positions[self.order[left + 1]] = left + 1;
            }
            let operation = match gate {
                Gate::Cz { .. } => PairGate::Cz,
                Gate::U2 { matrix, .. } => PairGate::Dense {
                    matrix,
                    swap: a > b,
                },
                _ => PairGate::Cx {
                    control_left: a == low,
                },
            };
            return self.apply_neighbors(low, operation);
        }

        let [[a, b], [c, d]] = gate.matrix();
        let tensor = &mut self.tensors[self.positions[gate.target()]];
        for row in tensor.data.chunks_exact_mut(2 * tensor.right) {
            let (zero, one) = row.split_at_mut(tensor.right);
            for (zero, one) in zero.iter_mut().zip(one) {
                (*zero, *one) = (a * *zero + b * *one, c * *zero + d * *one);
            }
        }
        Ok(())
    }

    /// Measure and collapse one logical qubit using a draw in [0, 1).
    pub fn measure_z(
        &mut self,
        wire: usize,
        random: impl FnOnce() -> f64,
    ) -> Result<bool, SimError> {
        let &position = self
            .positions
            .get(wire)
            .ok_or_else(|| error("measurement qubit outside register"))?;
        self.move_center(position)?;
        let tensor = &mut self.tensors[position];
        let mut probabilities = [0.; 2];
        for row in tensor.data.chunks_exact(2 * tensor.right) {
            let (zero, one) = row.split_at(tensor.right);
            probabilities[0] += zero.iter().map(|v| v.norm_sqr()).sum::<f64>();
            probabilities[1] += one.iter().map(|v| v.norm_sqr()).sum::<f64>();
        }
        let result = draw(probabilities, random)?;
        let bit = usize::from(result);
        let scale = probabilities[bit].sqrt().recip();
        for row in tensor.data.chunks_exact_mut(2 * tensor.right) {
            row[(1 - bit) * tensor.right..(2 - bit) * tensor.right].fill(C::ZERO);
            for value in &mut row[bit * tensor.right..(bit + 1) * tensor.right] {
                *value *= scale;
            }
        }
        Ok(result)
    }

    pub fn reset_qubit(
        &mut self,
        wire: usize,
        random: impl FnOnce() -> f64,
    ) -> Result<(), SimError> {
        if self.measure_z(wire, random)? {
            self.apply(&Gate::X { target: wire })?;
        }
        Ok(())
    }

    /// Place the center on the first site once before sampling many shots.
    pub fn prepare_sampling(&mut self) -> Result<(), SimError> {
        self.move_center(0)
    }

    /// Read a single basis outcome in ascending logical qubit order.
    ///
    /// Call [Self::prepare_sampling] once before repeatedly reading the state.
    pub fn sample_basis(&self, mut random: impl FnMut() -> f64) -> Result<Vec<bool>, SimError> {
        if self.num_qubits() == 0 {
            return Ok(Vec::new());
        }
        if self.center != 0 {
            return Err(error("call prepare_sampling before sampling an MPS"));
        }
        let bond = self.max_bond_dimension();
        let bytes = bond
            .checked_mul(3 * size_of::<C>())
            .and_then(|bytes| bytes.checked_add(self.num_qubits() * size_of::<bool>()))
            .ok_or_else(overflow)?;
        self.require_workspace(bytes)?;

        let mut outcome = vec![false; self.num_qubits()];
        let mut incoming = vec![C::ZERO; bond];
        incoming[0] = C::ONE;
        let mut next = vec![[C::ZERO; 2]; bond];
        for (tensor, &wire) in self.tensors.iter().zip(&self.order) {
            let active = &mut next[..tensor.right];
            active.fill([C::ZERO; 2]);
            for (left, &value) in incoming[..tensor.left].iter().enumerate() {
                for (right, pair) in active.iter_mut().enumerate() {
                    pair[0] += value * tensor.get(left, 0, right);
                    pair[1] += value * tensor.get(left, 1, right);
                }
            }
            let mut probabilities = [0.; 2];
            for pair in active.iter() {
                probabilities[0] += pair[0].norm_sqr();
                probabilities[1] += pair[1].norm_sqr();
            }
            let bit = draw(probabilities, &mut random)?;
            outcome[wire] = bit;
            let bit = usize::from(bit);
            let scale = probabilities[bit].sqrt().recip();
            for (dst, pair) in incoming.iter_mut().zip(active) {
                *dst = pair[bit] * scale;
            }
        }
        Ok(outcome)
    }

    /// Contract a Pauli expectation without expanding the statevector.
    /// The rightmost label character is logical wire zero.
    pub fn expectation_pauli(&self, label: &str) -> Result<f64, SimError> {
        if label.len() != self.num_qubits() {
            return Err(error("Pauli word width differs from the register"));
        }
        let bond = self.max_bond_dimension();
        let entries = bond.checked_mul(bond).ok_or_else(overflow)?;
        self.require_workspace(
            entries
                .checked_mul(3 * size_of::<C>())
                .ok_or_else(overflow)?,
        )?;
        let mut environment = vec![C::ZERO; entries];
        let mut next = vec![C::ZERO; entries];
        let mut partial = vec![C::ZERO; entries];
        environment[0] = C::ONE;
        for (tensor, &wire) in self.tensors.iter().zip(&self.order) {
            let (flip, phases) = match label.as_bytes()[label.len() - 1 - wire] {
                b'I' => (0, [C::ONE, C::ONE]),
                b'X' => (1, [C::ONE, C::ONE]),
                b'Y' => (1, [C::I, -C::I]),
                b'Z' => (0, [C::ONE, -C::ONE]),
                _ => return Err(error("invalid Pauli factor")),
            };
            let (l, r) = (tensor.left, tensor.right);
            next[..r * r].fill(C::ZERO);
            for (ket, phase) in phases.into_iter().enumerate() {
                let bra = ket ^ flip;
                partial[..l * r].fill(C::ZERO);
                for i in 0..l {
                    for j in 0..l {
                        let coefficient = environment[i * l + j] * phase;
                        for b in 0..r {
                            partial[i * r + b] += coefficient * tensor.get(j, ket, b);
                        }
                    }
                }
                for a in 0..r {
                    for i in 0..l {
                        let coefficient = tensor.get(i, bra, a).conj();
                        for b in 0..r {
                            next[a * r + b] += coefficient * partial[i * r + b];
                        }
                    }
                }
            }
            std::mem::swap(&mut next, &mut environment);
        }
        let value = environment[0].re;
        if !value.is_finite() {
            return Err(error("MPS expectation is nonfinite"));
        }
        Ok(value)
    }

    /// Contract a single basis amplitude without allocating the full statevector.
    pub fn amplitude(&self, basis: &[bool]) -> Result<C, SimError> {
        if basis.len() != self.num_qubits() {
            return Err(error("basis word width differs from the register"));
        }
        if basis.is_empty() {
            return Ok(C::ONE);
        }
        let bond = self.max_bond_dimension();
        self.require_workspace(bond.checked_mul(2 * size_of::<C>()).ok_or_else(overflow)?)?;
        let mut incoming = vec![C::ZERO; bond];
        let mut next = vec![C::ZERO; bond];
        incoming[0] = C::ONE;
        for (tensor, &wire) in self.tensors.iter().zip(&self.order) {
            let bit = usize::from(basis[wire]);
            next[..tensor.right].fill(C::ZERO);
            for (left, &value) in incoming[..tensor.left].iter().enumerate() {
                for (right, dst) in next[..tensor.right].iter_mut().enumerate() {
                    *dst += value * tensor.get(left, bit, right);
                }
            }
            std::mem::swap(&mut incoming, &mut next);
        }
        Ok(incoming[0])
    }

    fn apply_neighbors(&mut self, left: usize, gate: PairGate<'_>) -> Result<(), SimError> {
        // The tensors outside this pair are already canonical if the center
        // lies on either site. The new decomposition puts it on the right.
        self.move_center(self.center.clamp(left, left + 1))?;
        let a = &self.tensors[left];
        let b = &self.tensors[left + 1];
        let rows = 2 * a.left;
        let cols = 2 * b.right;
        self.svd_workspace(rows, cols, 0)?;
        let mut merged = Matrix::zeros(rows, cols);
        for l in 0..a.left {
            for r in 0..b.right {
                for p in 0..2 {
                    for q in 0..2 {
                        let mut value = C::ZERO;
                        for bond in 0..a.right {
                            value += a.get(l, p, bond) * b.get(bond, q, r);
                        }
                        let (p, q, value) = gate.map(p, q, value);
                        merged[(2 * l + p, q * b.right + r)] = value;
                    }
                }
            }
        }
        if let PairGate::Dense { matrix, swap } = gate {
            let matrix = crate::fusion::reorder_pair_matrix(matrix, swap);
            for l in 0..a.left {
                for r in 0..b.right {
                    let locations = std::array::from_fn::<_, 4, _>(|i| {
                        (2 * l + (i & 1), (i >> 1) * b.right + r)
                    });
                    let input = locations.map(|index| merged[index]);
                    for (index, row) in locations.into_iter().zip(matrix) {
                        merged[index] = row.into_iter().zip(input).map(|(m, x)| m * x).sum();
                    }
                }
            }
        }
        let mut factors = Factors::decompose(merged)?;
        let discarded = factors.truncate(self.max_bond, self.truncation_threshold);
        let rank = factors.rank;
        let entries = self.resize_entries(left, rows, cols, rank)?;
        let mut lower = Tensor::zeros(a.left, rank);
        let mut upper = Tensor::zeros(rank, b.right);
        for l in 0..a.left {
            for p in 0..2 {
                for k in 0..rank {
                    lower.set(l, p, k, factors.u[(2 * l + p, k)]);
                }
            }
        }
        for k in 0..rank {
            for q in 0..2 {
                for r in 0..b.right {
                    upper.set(
                        k,
                        q,
                        r,
                        factors.vh[(k, q * b.right + r)] * factors.values[k],
                    );
                }
            }
        }
        self.replace_neighbors(left, lower, upper, entries, left + 1);
        self.discarded_weight += discarded;
        Ok(())
    }

    fn move_center(&mut self, destination: usize) -> Result<(), SimError> {
        while self.center < destination {
            self.shift_right()?;
        }
        while self.center > destination {
            self.shift_left()?;
        }
        Ok(())
    }

    fn shift_right(&mut self) -> Result<(), SimError> {
        let left = self.center;
        let a = &self.tensors[left];
        let b = &self.tensors[left + 1];
        let rows = 2 * a.left;
        let cols = a.right;
        self.svd_workspace(rows, cols, 2 * b.right)?;
        let factors = Factors::decompose(Matrix::from_fn(rows, cols, |row, col| {
            a.get(row / 2, row % 2, col)
        }))?;
        let rank = factors.rank;
        let entries = self.resize_entries(left, rows, 2 * b.right, rank)?;
        let mut lower = Tensor::zeros(a.left, rank);
        let mut upper = Tensor::zeros(rank, b.right);
        for row in 0..rows {
            for k in 0..rank {
                lower.set(row / 2, row % 2, k, factors.u[(row, k)]);
            }
        }
        for k in 0..rank {
            for bond in 0..a.right {
                let factor = factors.vh[(k, bond)] * factors.values[k];
                for q in 0..2 {
                    for r in 0..b.right {
                        let index = upper.index(k, q, r);
                        upper.data[index] += factor * b.get(bond, q, r);
                    }
                }
            }
        }
        self.replace_neighbors(left, lower, upper, entries, left + 1);
        Ok(())
    }

    fn shift_left(&mut self) -> Result<(), SimError> {
        let left = self.center - 1;
        let a = &self.tensors[left];
        let b = &self.tensors[left + 1];
        let rows = b.left;
        let cols = 2 * b.right;
        self.svd_workspace(rows, cols, 2 * a.left)?;
        let factors = Factors::decompose(Matrix::from_fn(rows, cols, |row, col| {
            b.get(row, col / b.right, col % b.right)
        }))?;
        let rank = factors.rank;
        let entries = self.resize_entries(left, 2 * a.left, cols, rank)?;
        let mut lower = Tensor::zeros(a.left, rank);
        let mut upper = Tensor::zeros(rank, b.right);
        for k in 0..rank {
            for col in 0..cols {
                upper.set(k, col / b.right, col % b.right, factors.vh[(k, col)]);
            }
            for bond in 0..b.left {
                let factor = factors.u[(bond, k)] * factors.values[k];
                for l in 0..a.left {
                    for p in 0..2 {
                        let index = lower.index(l, p, k);
                        lower.data[index] += a.get(l, p, bond) * factor;
                    }
                }
            }
        }
        self.replace_neighbors(left, lower, upper, entries, left);
        Ok(())
    }

    fn resize_entries(
        &self,
        left: usize,
        rows: usize,
        cols: usize,
        rank: usize,
    ) -> Result<usize, SimError> {
        let entries = rows
            .checked_add(cols)
            .and_then(|size| size.checked_mul(rank))
            .and_then(|added| {
                let remaining = self.entries
                    - self.tensors[left].data.len()
                    - self.tensors[left + 1].data.len();
                remaining.checked_add(added)
            })
            .ok_or_else(overflow)?;
        if payload_bytes(self.num_qubits(), entries)? > self.state_limit {
            return Err(error("MPS state exceeds memory limit"));
        }
        Ok(entries)
    }

    fn replace_neighbors(
        &mut self,
        left: usize,
        lower: Tensor,
        upper: Tensor,
        entries: usize,
        center: usize,
    ) {
        self.tensors[left] = lower;
        self.tensors[left + 1] = upper;
        self.entries = entries;
        self.center = center;
    }

    fn svd_workspace(&self, rows: usize, cols: usize, other: usize) -> Result<(), SimError> {
        // Include the input and factor matrices, work arrays, and new
        // tensors while the previous tensors remain resident.
        let rank = rows.min(cols);
        let matrix = rows.checked_mul(cols).ok_or_else(overflow)?;
        let elements = matrix
            .checked_mul(8)
            .and_then(|size| size.checked_add(rank.checked_mul(other)?))
            .ok_or_else(overflow)?;
        let bytes = elements.checked_mul(size_of::<C>()).ok_or_else(overflow)?;
        self.require_workspace(bytes)?;
        if rank > JACOBI_MAX_COLUMNS {
            use svd::ComputeSvdVectors::Thin;
            let scratch =
                svd::svd_scratch::<C>(rows, cols, Thin, Thin, Par::Seq, Default::default());
            // At factorization time the input and the two thin outputs share
            // memory with the solver's scratch. Repacking and tensor writes
            // happen after the solver has released its scratch.
            let storage = matrix
                .checked_mul(5)
                .and_then(|size| size.checked_add(rank))
                .and_then(|size| size.checked_mul(size_of::<C>()))
                .ok_or_else(overflow)?;
            self.require_workspace(
                storage
                    .checked_add(scratch.size_bytes())
                    .ok_or_else(overflow)?,
            )?;
        }
        Ok(())
    }

    fn require_workspace(&self, bytes: usize) -> Result<(), SimError> {
        if bytes > self.workspace_limit || bytes > isize::MAX as usize {
            return Err(error("MPS operation exceeds workspace limit"));
        }
        Ok(())
    }
}

struct Factors {
    u: Matrix,
    vh: Matrix,
    values: Vec<f64>,
    rank: usize,
}

impl Factors {
    fn truncate(&mut self, cap: Option<usize>, threshold: f64) -> f64 {
        let cap = cap.unwrap_or(self.rank);
        if self.rank == 1 || (cap >= self.rank && threshold == 0.) {
            return 0.;
        }
        let total: f64 = self.values.iter().map(|sigma| sigma * sigma).sum();
        let mut discarded = 0.;
        while self.rank > 1 {
            let sigma = self.values[self.rank - 1];
            let next = discarded + sigma * sigma;
            if self.rank <= cap && next > threshold * total {
                break;
            }
            self.rank -= 1;
            discarded = next;
        }
        if discarded != 0. {
            let kept: f64 = self.values[..self.rank]
                .iter()
                .map(|sigma| sigma * sigma)
                .sum();
            let scale = (total / kept).sqrt();
            for sigma in &mut self.values[..self.rank] {
                *sigma *= scale;
            }
        }
        discarded / total
    }

    fn decompose(matrix: Matrix) -> Result<Self, SimError> {
        if matrix.rows.min(matrix.cols) > JACOBI_MAX_COLUMNS {
            return Self::decompose_large(matrix);
        }
        // One-sided Jacobi orthogonalizes the columns without forming MᴴM,
        // so rank-deficient complex inputs do not lose their small modes to
        // a squared condition number.
        let transposed = matrix.rows < matrix.cols;
        let mut work = if transposed { matrix.adjoint() } else { matrix };
        let norm = work
            .data
            .iter()
            .map(|value| value.norm_sqr())
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm <= 0. {
            return Err(error("cannot factor a zero or nonfinite MPS"));
        }
        let tolerance = norm * f64::EPSILON * work.rows as f64;
        let mut vectors = Matrix::from_fn(work.cols, work.cols, |row, col| {
            if row == col { C::ONE } else { C::ZERO }
        });

        for _ in 0..64 {
            let mut changed = false;
            for p in 0..work.cols {
                for q in p + 1..work.cols {
                    let (x, y) = (work.column(p), work.column(q));
                    let a = x.iter().map(|value| value.norm_sqr()).sum::<f64>();
                    let b = y.iter().map(|value| value.norm_sqr()).sum::<f64>();
                    if a.min(b).sqrt() <= tolerance {
                        continue;
                    }
                    let overlap: C = x.iter().zip(y).map(|(x, y)| x.conj() * y).sum();
                    let correlation = overlap.norm();
                    if correlation <= 4. * f64::EPSILON * a.sqrt() * b.sqrt() {
                        continue;
                    }
                    let difference = b - a;
                    let denom = difference.abs() + difference.hypot(2. * correlation);
                    let tangent = (2. * correlation / denom).copysign(difference);
                    let cosine = 1. / tangent.hypot(1.);
                    let sine = overlap / correlation * (cosine * tangent);
                    work.rotate(p, q, cosine, sine);
                    vectors.rotate(p, q, cosine, sine);
                    changed = true;
                }
            }
            if !changed {
                let mut spectrum = (0..work.cols)
                    .map(|index| {
                        let norm = work
                            .column(index)
                            .iter()
                            .map(|value| value.norm_sqr())
                            .sum::<f64>()
                            .sqrt();
                        (index, norm)
                    })
                    .collect::<Vec<_>>();
                spectrum.sort_unstable_by(|(_, a), (_, b)| b.total_cmp(a));
                spectrum.retain(|&(_, value)| value > tolerance);
                let rank = spectrum.len();
                if rank == 0 {
                    return Err(error("MPS decomposition lost all modes"));
                }
                let left = Matrix::from_fn(work.rows, rank, |row, col| {
                    let (index, sigma) = spectrum[col];
                    work[(row, index)] / sigma
                });
                let right = Matrix::from_fn(rank, work.cols, |row, col| {
                    vectors[(col, spectrum[row].0)].conj()
                });
                let (u, vh) = if transposed {
                    (right.adjoint(), left.adjoint())
                } else {
                    (left, right)
                };
                return Ok(Self {
                    u,
                    vh,
                    values: spectrum.into_iter().map(|(_, value)| value).collect(),
                    rank,
                });
            }
        }
        Err(error("MPS singular-value decomposition did not converge"))
    }

    fn decompose_large(matrix: Matrix) -> Result<Self, SimError> {
        let norm = matrix
            .data
            .iter()
            .map(|value| value.norm_sqr())
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm <= 0. {
            return Err(error("cannot factor a zero or nonfinite MPS"));
        }
        let input = MatRef::from_column_major_slice(&matrix.data, matrix.rows, matrix.cols);
        let svd = input
            .thin_svd()
            .map_err(|_| error("MPS singular-value decomposition did not converge"))?;
        let tolerance = norm * f64::EPSILON * matrix.rows.max(matrix.cols) as f64;
        let values: Vec<_> = svd
            .S()
            .column_vector()
            .iter()
            .map(|value| value.re)
            .take_while(|&value| value > tolerance)
            .collect();
        let rank = values.len();
        if rank == 0 {
            return Err(error("MPS decomposition lost all modes"));
        }
        let u = Matrix::from_fn(matrix.rows, rank, |row, col| svd.U()[(row, col)]);
        let vh = Matrix::from_fn(rank, matrix.cols, |row, col| svd.V()[(col, row)].conj());
        Ok(Self {
            u,
            vh,
            values,
            rank,
        })
    }
}

// Dense, column-major local matrices used only for tensor factorization.
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<C>,
}

impl Matrix {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C::ZERO; rows * cols],
        }
    }

    fn from_fn(rows: usize, cols: usize, mut fill: impl FnMut(usize, usize) -> C) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for col in 0..cols {
            for row in 0..rows {
                data.push(fill(row, col));
            }
        }
        Self { rows, cols, data }
    }

    fn adjoint(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |row, col| self[(col, row)].conj())
    }

    fn column(&self, index: usize) -> &[C] {
        &self.data[index * self.rows..(index + 1) * self.rows]
    }

    fn rotate(&mut self, p: usize, q: usize, cosine: f64, sine: C) {
        let (before, after) = self.data.split_at_mut(q * self.rows);
        let x = &mut before[p * self.rows..(p + 1) * self.rows];
        let y = &mut after[..self.rows];
        let conjugate = sine.conj();
        for (x, y) in x.iter_mut().zip(y) {
            (*x, *y) = (cosine * *x - conjugate * *y, sine * *x + cosine * *y);
        }
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = C;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.data[col * self.rows + row]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.data[col * self.rows + row]
    }
}

enum PairGate<'a> {
    Swap,
    Cx { control_left: bool },
    Cz,
    Dense { matrix: &'a [[C; 4]; 4], swap: bool },
}

impl PairGate<'_> {
    fn map(&self, p: usize, q: usize, value: C) -> (usize, usize, C) {
        match self {
            Self::Swap => (q, p, value),
            Self::Cx { control_left: true } => (p, q ^ p, value),
            Self::Cx {
                control_left: false,
            } => (p ^ q, q, value),
            Self::Cz if p & q != 0 => (p, q, -value),
            Self::Cz | Self::Dense { .. } => (p, q, value),
        }
    }
}

fn draw([zero, one]: [f64; 2], random: impl FnOnce() -> f64) -> Result<bool, SimError> {
    let total = zero + one;
    if !total.is_finite() || total <= 0. {
        return Err(error("cannot sample a zero or nonfinite MPS"));
    }
    if one == 0. {
        return Ok(false);
    }
    if zero == 0. {
        return Ok(true);
    }
    let random = random();
    if !(0. ..1.).contains(&random) {
        return Err(error("MPS random draw must be in [0, 1)"));
    }
    Ok(random * total >= zero)
}

fn payload_bytes(qubits: usize, entries: usize) -> Result<usize, SimError> {
    qubits
        .checked_mul(size_of::<Tensor>() + 2 * size_of::<usize>())
        .and_then(|bytes| bytes.checked_add(entries.checked_mul(size_of::<C>())?))
        .ok_or_else(overflow)
}

fn overflow() -> SimError {
    error("MPS allocation size overflows address space")
}

fn allocation(error: std::collections::TryReserveError) -> SimError {
    crate::error(format!("MPS allocation failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_factorization_reconstructs_tall_wide_and_rank_deficient_matrices() {
        let mut seed = 17u64;
        let mut scalar = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) * (1. / (1u64 << 53) as f64) - 0.5
        };
        for (rows, cols, expected_rank) in [
            (2, 2, 1),
            (16, 24, 16),
            (24, 16, 16),
            (24, 32, 3),
            (40, 56, 40),
            (56, 40, 40),
            (48, 40, 4),
        ] {
            let a = Matrix::from_fn(rows, expected_rank, |_, _| C::new(scalar(), scalar()));
            let b = Matrix::from_fn(expected_rank, cols, |_, _| C::new(scalar(), scalar()));
            let value = |row, col| {
                (0..expected_rank)
                    .map(|k| a[(row, k)] * b[(k, col)])
                    .sum::<C>()
            };
            let factors = Factors::decompose(Matrix::from_fn(rows, cols, value)).unwrap();
            assert_eq!(factors.rank, expected_rank);
            for row in 0..rows {
                for col in 0..cols {
                    let entry = (0..factors.rank)
                        .map(|k| factors.u[(row, k)] * factors.values[k] * factors.vh[(k, col)])
                        .sum::<C>();
                    assert!((entry - value(row, col)).norm() < 1e-12);
                }
            }
            for i in 0..factors.rank {
                for j in 0..factors.rank {
                    let lhs: C = (0..rows)
                        .map(|row| factors.u[(row, i)].conj() * factors.u[(row, j)])
                        .sum();
                    let rhs: C = (0..cols)
                        .map(|col| factors.vh[(i, col)] * factors.vh[(j, col)].conj())
                        .sum();
                    let expected = f64::from(i == j);
                    assert!((lhs - expected).norm() < 1e-12);
                    assert!((rhs - expected).norm() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn factorization_distinguishes_a_tiny_mode_from_roundoff() {
        for (value, rank) in [(1e-13, 2), (1e-17, 1)] {
            let matrix = Matrix::from_fn(2, 2, |row, col| match (row, col) {
                (0, 0) => C::ONE,
                (1, 1) => C::new(0., value),
                _ => C::ZERO,
            });
            let factors = Factors::decompose(matrix).unwrap();
            assert_eq!(factors.rank, rank);
            let reconstructed = (0..rank)
                .map(|k| factors.u[(1, k)] * factors.values[k] * factors.vh[(k, 1)])
                .sum::<C>();
            if rank == 2 {
                assert!((reconstructed - C::new(0., value)).norm() < 1e-25);
            }
        }
    }
}
