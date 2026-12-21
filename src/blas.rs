//! Four-qubit fusion through batched, single-threaded GEMM calls.
use crate::fusion::{Operation, collect, compose, is_mixing};
use crate::{Amplitude, BlasBackend, CompilationStats, Gate, Precision};
#[cfg(feature = "rust-blas")]
use blas_rust::{GemmBackend, GemmWorkspace, MatrixRef};
use num_complex::Complex;
use rayon::prelude::*;
use std::any::Any;
use std::cell::RefCell;
#[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
use std::sync::OnceLock;
use std::thread::LocalKey;

const WIDTH: usize = 4;
const DIM: usize = 1 << WIDTH;
const REAL_DIM: usize = 2 * DIM;
const LOW_WIRES: usize = 8;
const MIN_QUBITS: usize = 20;
const MIN_GATES: usize = 32;
const MAX_GATES: usize = 64;
const MIN_MIXING_WORK: usize = 12;
const TILE_GROUPS: usize = 1024;
const TILE_AMPLITUDES: usize = TILE_GROUPS * DIM;
const CHUNK_AMPLITUDES: usize = 4 * TILE_AMPLITUDES;

#[derive(Clone, Copy)]
pub(crate) enum Kernel {
    #[cfg(feature = "rust-blas")]
    RustBlas,
    #[cfg(feature = "openblas")]
    OpenBlas(&'static qiskit_openblas::OpenBlas),
}

impl Kernel {
    pub(crate) fn select(backend: BlasBackend, precision: Precision) -> Option<Self> {
        if precision == Precision::F16 {
            return None;
        }
        match backend {
            #[cfg(feature = "rust-blas")]
            BlasBackend::RustBlas => Some(Self::RustBlas),
            #[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
            BlasBackend::Auto if sme_available(precision) => Some(Self::RustBlas),
            #[cfg(feature = "openblas")]
            BlasBackend::OpenBlas => qiskit_openblas::OpenBlas::shared().ok().map(Self::OpenBlas),
            _ => None,
        }
    }
}

pub(crate) struct Plan {
    steps: Vec<Step>,
    blocks: usize,
}

enum Step {
    Native(Vec<Operation>),
    Dense(DenseGate),
}

impl Plan {
    pub(crate) fn new(n: usize, gates: &[Gate]) -> Option<Self> {
        if n < MIN_QUBITS {
            return None;
        }

        let mut steps = Vec::new();
        let mut blocks = 0;
        let mut committed = 0;
        let mut start = 0;
        while gates.len() - start >= MIN_GATES {
            let Some((len, gate)) = candidate(n, &gates[start..]) else {
                start += 1;
                continue;
            };
            if start > committed {
                steps.push(Step::Native(native(n, &gates[committed..start])));
            }
            steps.push(Step::Dense(gate));
            blocks += 1;
            start += len;
            committed = start;
        }
        if blocks == 0 {
            return None;
        }
        if committed < gates.len() {
            steps.push(Step::Native(native(n, &gates[committed..])));
        }
        Some(Self { steps, blocks })
    }

    pub(crate) fn blocks(&self) -> usize {
        self.blocks
    }

    pub(crate) fn apply<A: Amplitude>(
        &self,
        data: &mut Vec<A>,
        kernel: Kernel,
        parallel: bool,
    ) -> bool {
        let data = data as &mut dyn Any;
        if let Some(data) = data.downcast_mut::<Vec<Complex<f32>>>() {
            self.apply_typed(data, kernel, parallel);
        } else if let Some(data) = data.downcast_mut::<Vec<Complex<f64>>>() {
            self.apply_typed(data, kernel, parallel);
        } else {
            return false;
        }
        true
    }

    fn apply_typed<T: BlasReal>(&self, data: &mut [Complex<T>], kernel: Kernel, parallel: bool)
    where
        Complex<T>: Amplitude,
    {
        for step in &self.steps {
            match step {
                Step::Native(ops) => {
                    for op in ops {
                        op.apply(data, parallel);
                    }
                }
                Step::Dense(gate) => {
                    let apply = |chunk: &mut [Complex<T>]| gate.apply_chunk(chunk, kernel);
                    if parallel {
                        data.par_chunks_mut(CHUNK_AMPLITUDES).for_each(apply);
                    } else {
                        data.chunks_mut(CHUNK_AMPLITUDES).for_each(apply);
                    }
                }
            }
        }
    }
}

fn native(n: usize, gates: &[Gate]) -> Vec<Operation> {
    collect(gates, n, &mut CompilationStats::default())
}

fn support(gate: &Gate) -> usize {
    let target = 1 << gate.target();
    match *gate {
        Gate::Cx { control, .. } | Gate::Cz { control, .. } => target | (1 << control),
        _ => target,
    }
}

fn candidate(n: usize, gates: &[Gate]) -> Option<(usize, DenseGate)> {
    // Keep source order and stop at the first gate outside the local four-wire span.
    let mut wires = 0;
    let mut mixing = 0;
    let mut len = 0;
    let mut edges = [0; WIDTH];
    for gate in gates.iter().take(MAX_GATES) {
        let mask = support(gate);
        let union = wires | mask;
        if union >= 1 << LOW_WIRES
            || union >> union.trailing_zeros() >= DIM
            || matches!(gate, Gate::U { .. })
        {
            break;
        }
        wires = union;
        len += 1;
        if is_mixing(gate) {
            mixing |= mask;
        }
    }
    if len < MIN_GATES || wires.count_ones() != WIDTH as u32 || mixing != wires {
        return None;
    }
    let low = wires.trailing_zeros() as usize;
    let source = &gates[..len];
    // A product of independent one- or two-qubit gates has cheaper native kernels.
    for gate in source {
        let mask = support(gate) >> low;
        if mask.count_ones() == 2 {
            let a = mask.trailing_zeros() as usize;
            let b = mask.ilog2() as usize;
            edges[a] |= mask;
            edges[b] |= mask;
        }
    }
    let mut reached = 1;
    for _ in 1..WIDTH {
        for (wire, neighbors) in edges.iter().enumerate() {
            if reached & (1 << wire) != 0 {
                reached |= neighbors;
            }
        }
    }
    if reached != DIM - 1 {
        return None;
    }

    // Score the existing fused plan, so a long source span already reduced to a
    // few cheap updates does not get selected by source gate count alone.
    let work: usize = native(n, source).iter().map(Operation::mixing_work).sum();
    if work < MIN_MIXING_WORK {
        return None;
    }
    DenseGate::new(low, source).map(|gate| (len, gate))
}

struct DenseGate {
    stride: usize,
    matrix_f32: Box<[f32; REAL_DIM * REAL_DIM]>,
    matrix_f64: Box<[f64; REAL_DIM * REAL_DIM]>,
}

impl DenseGate {
    fn new(low: usize, gates: &[Gate]) -> Option<Self> {
        let wires = std::array::from_fn::<_, WIDTH, _>(|i| low + i);
        let complex = compose::<DIM>(gates, &wires);
        let entries = complex.iter().flatten();
        if entries
            .clone()
            .any(|z| !(z.re as f32).is_finite() || !(z.im as f32).is_finite())
            || entries.filter(|z| z.norm_sqr() > 1e-12).count() < DIM * DIM * 3 / 4
        {
            return None;
        }

        // Each input row is a group of amplitudes as interleaved real/imaginary
        // values. Store the real representation of the complex gate transposed,
        // so row-major GEMM computes one output row per group.
        let mut matrix = Box::new([0.; REAL_DIM * REAL_DIM]);
        for (r, row) in complex.iter().enumerate() {
            for (c, z) in row.iter().enumerate() {
                let re_row = (2 * c) * REAL_DIM + 2 * r;
                let im_row = re_row + REAL_DIM;
                matrix[re_row] = z.re;
                matrix[re_row + 1] = z.im;
                matrix[im_row] = -z.im;
                matrix[im_row + 1] = z.re;
            }
        }
        Some(Self {
            stride: 1 << low,
            matrix_f32: Box::new(matrix.map(|value| value as f32)),
            matrix_f64: matrix,
        })
    }

    fn group_base(&self, group: usize) -> usize {
        (group / self.stride) * (DIM * self.stride) + group % self.stride
    }

    fn apply_chunk<T: BlasReal>(&self, data: &mut [Complex<T>], kernel: Kernel) {
        T::scratch().with_borrow_mut(|scratch| {
            let Scratch {
                input,
                output,
                gemm,
            } = scratch;
            let matrix = T::matrix(self);
            let multiply =
                |gemm: &mut Workspace, input: &[Complex<T>], output: &mut [Complex<T>]| {
                    T::multiply(
                        kernel,
                        gemm,
                        bytemuck::cast_slice(input),
                        matrix,
                        bytemuck::cast_slice_mut(output),
                    );
                };
            if self.stride == 1 {
                for tile in data.chunks_exact_mut(TILE_AMPLITUDES) {
                    multiply(gemm, tile, output);
                    tile.copy_from_slice(output);
                }
                return;
            }
            for start in (0..data.len() / DIM).step_by(TILE_GROUPS) {
                for (group, row) in input.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
                    let base = self.group_base(start + group);
                    for (lane, value) in row.iter_mut().enumerate() {
                        *value = data[base + lane * self.stride];
                    }
                }
                multiply(gemm, input, output);
                for (group, row) in output.as_chunks::<DIM>().0.iter().enumerate() {
                    let base = self.group_base(start + group);
                    for (lane, &value) in row.iter().enumerate() {
                        data[base + lane * self.stride] = value;
                    }
                }
            }
        });
    }
}

#[cfg(feature = "rust-blas")]
fn rust_multiply<T: blas_rust::MatrixScalar>(
    gemm: &mut GemmWorkspace,
    input: &[T],
    matrix: &[T],
    output: &mut [T],
) -> GemmBackend {
    let input = MatrixRef::new(input, TILE_GROUPS, REAL_DIM).unwrap();
    let matrix = MatrixRef::new(matrix, REAL_DIM, REAL_DIM).unwrap();
    gemm.mul_mat_into(input, matrix, output).unwrap()
}

#[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
fn sme_available(precision: Precision) -> bool {
    static FP32: OnceLock<bool> = OnceLock::new();
    static FP64: OnceLock<bool> = OnceLock::new();
    // Ask which kernel the library uses for the exact tile shape and precision.
    fn probe<T: blas_rust::MatrixScalar + Default>() -> bool {
        rust_multiply(
            &mut GemmWorkspace::new(),
            &vec![T::default(); TILE_GROUPS * REAL_DIM],
            &[T::default(); REAL_DIM * REAL_DIM],
            &mut vec![T::default(); TILE_GROUPS * REAL_DIM],
        ) == GemmBackend::Sme
    }
    match precision {
        Precision::F32 => *FP32.get_or_init(probe::<f32>),
        Precision::F64 => *FP64.get_or_init(probe::<f64>),
        Precision::F16 => false,
    }
}

#[derive(Default)]
struct Workspace {
    #[cfg(feature = "rust-blas")]
    rust: Option<GemmWorkspace>,
}

struct Scratch<T> {
    input: Vec<Complex<T>>,
    output: Vec<Complex<T>>,
    gemm: Workspace,
}

trait BlasReal: bytemuck::Pod + Send + Sync {
    fn matrix(gate: &DenseGate) -> &[Self];
    fn scratch() -> &'static LocalKey<RefCell<Scratch<Self>>>;
    fn multiply(
        kernel: Kernel,
        gemm: &mut Workspace,
        input: &[Self],
        matrix: &[Self],
        output: &mut [Self],
    );
}

macro_rules! real_gemm {
    ($real:ty, $matrix:ident, $openblas:ident) => {
        impl BlasReal for $real {
            fn matrix(gate: &DenseGate) -> &[Self] {
                gate.$matrix.as_slice()
            }
            fn scratch() -> &'static LocalKey<RefCell<Scratch<Self>>> {
                thread_local! {
                    static SCRATCH: RefCell<Scratch<$real>> = RefCell::new(Scratch {
                        input: vec![Complex::default(); TILE_AMPLITUDES],
                        output: vec![Complex::default(); TILE_AMPLITUDES],
                        gemm: Workspace::default(),
                    });
                }
                &SCRATCH
            }
            fn multiply(
                kernel: Kernel,
                _gemm: &mut Workspace,
                input: &[Self],
                matrix: &[Self],
                output: &mut [Self],
            ) {
                match kernel {
                    #[cfg(feature = "rust-blas")]
                    Kernel::RustBlas => {
                        rust_multiply(
                            _gemm.rust.get_or_insert_with(GemmWorkspace::new),
                            input,
                            matrix,
                            output,
                        );
                    }
                    #[cfg(feature = "openblas")]
                    Kernel::OpenBlas(blas) => blas.$openblas(input, matrix, output, REAL_DIM),
                }
            }
        }
    };
}

real_gemm!(f32, matrix_f32, sgemm);
real_gemm!(f64, matrix_f64, dgemm);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CompileOptions, CompiledCircuit, Complex32, Complex64, CpuExecutor, TypedStateVector,
    };

    fn dense_source(low: usize) -> Vec<Gate> {
        let mut gates = Vec::new();
        for layer in 0..3 {
            for i in 0..WIDTH {
                let target = low + i;
                let theta = 0.19 * (1 + i + 2 * layer) as f64;
                gates.extend([
                    Gate::Ry { target, theta },
                    Gate::Rz {
                        target,
                        theta: -0.73 * theta,
                    },
                    Gate::Rx {
                        target,
                        theta: 0.61 * theta,
                    },
                ]);
            }
            gates.extend((0..WIDTH).map(|i| Gate::Cx {
                control: low + i,
                target: low + (i + 1) % WIDTH,
            }));
        }
        gates
    }

    #[test]
    fn candidate_preserves_sparse_disconnected_and_high_wire_operations() {
        let sparse: Vec<_> = (0..64)
            .map(|i| Gate::Cx {
                control: i % WIDTH,
                target: (i + 1) % WIDTH,
            })
            .collect();
        let independent: Vec<_> = (0..64)
            .map(|i| Gate::Ry {
                target: i % WIDTH,
                theta: 0.31,
            })
            .collect();
        assert!(candidate(MIN_QUBITS, &sparse).is_none());
        assert!(candidate(MIN_QUBITS, &independent).is_none());
        assert!(candidate(MIN_QUBITS, &dense_source(LOW_WIRES - 3)).is_none());
        assert!(candidate(MIN_QUBITS, &dense_source(2)).is_some());
    }

    #[test]
    fn executor_dispatches_dense_blocks_with_a_native_gate_between_them() {
        let auto = Kernel::select(BlasBackend::Auto, Precision::F32).is_some();
        check_dense_blocks::<Complex32>(BlasBackend::Auto, if auto { 2 } else { 0 }, 2e-6);
        #[cfg(feature = "rust-blas")]
        check_dense_blocks::<Complex64>(BlasBackend::RustBlas, 2, 2e-13);
    }

    fn check_dense_blocks<A: Amplitude>(backend: BlasBackend, blocks: usize, tolerance: f64) {
        let n = MIN_QUBITS;
        let gates = [
            dense_source(0),
            vec![Gate::X { target: n - 1 }],
            dense_source(2),
        ]
        .concat();
        let preparation: Vec<_> = [0, 2, 4, 7, 12, 17]
            .into_iter()
            .map(|target| Gate::H { target })
            .collect();
        let mut reference = TypedStateVector::<A>::new(8).unwrap();
        reference.apply_all(&preparation[..4]).unwrap();
        reference.apply_all(&dense_source(0)).unwrap();
        reference.apply_all(&dense_source(2)).unwrap();

        let circuit = CompiledCircuit::with_options(
            n,
            &gates,
            CompileOptions {
                fusion: true,
                optimize_cx: true,
            },
        )
        .unwrap();
        let mut state = TypedStateVector::<A>::new(n).unwrap();
        state.apply_all(&preparation).unwrap();
        let executor = CpuExecutor::new(2)
            .unwrap()
            .with_blas_backend(backend)
            .unwrap();
        executor.run_compiled(&mut state, &circuit).unwrap();
        assert_eq!(circuit.blas_blocks(), blocks);
        assert_eq!(executor.blas_blocks(), blocks);

        let independent_high_wires = (1 << 12) | (1 << 17);
        let required_high_wire = 1 << (n - 1);
        for (index, &value) in state.amplitudes().iter().enumerate() {
            let high = index & !255;
            let expected = if high & !independent_high_wires == required_high_wire {
                reference.amplitudes()[index & 255].as_complex64() * 0.5
            } else {
                Complex64::default()
            };
            assert!(
                (value.as_complex64() - expected).norm() < tolerance,
                "amplitude {index}"
            );
        }
    }
}
