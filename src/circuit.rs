use crate::fusion::{Operation, collect};
use crate::{Complex64, Gate, SimError, error};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default)]
pub struct CompileOptions {
    pub optimize_cx: bool,
    pub fusion: bool,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct CompilationStats {
    pub input_gates: usize,
    pub output_gates: usize,
    pub cx_runs: usize,
    pub compressed_cx_runs: usize,
    pub compressed_cx_z_runs: usize,
    pub cx_z_gates_saved: usize,
    pub execution_operations: usize,
    pub tiled_blocks: usize,
    pub tiled_operations: usize,
    pub fused_blocks: usize,
    pub fused_source_gates: usize,
    pub structured_fused_blocks: usize,
    pub linear_pair_blocks: usize,
    pub wide_dependency_regions: usize,
    pub rz_folded_runs: usize,
    pub rz_folded_source_gates: usize,
    pub phase_batches: usize,
    pub batched_phase_gates: usize,
}
pub struct CompiledCircuit {
    pub(crate) n: usize,
    pub(crate) source: Vec<Gate>,
    gates: Vec<Gate>,
    pub(crate) operations: Vec<Operation>,
    stats: CompilationStats,
    #[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
    blas_plan: Option<std::sync::OnceLock<Option<crate::blas::Plan>>>,
}
impl CompiledCircuit {
    pub fn new(n: usize, gates: &[Gate]) -> Result<Self, SimError> {
        Self::with_options(
            n,
            gates,
            CompileOptions {
                optimize_cx: true,
                fusion: false,
            },
        )
    }
    pub fn with_options(
        n: usize,
        gates: &[Gate],
        options: CompileOptions,
    ) -> Result<Self, SimError> {
        if n >= usize::BITS as usize {
            return Err(error("register width overflows address space"));
        }
        for g in gates {
            g.validate(n)?;
        }
        let mut stats = CompilationStats {
            input_gates: gates.len(),
            ..Default::default()
        };
        let output = optimize(n, gates, options.optimize_cx, &mut stats);
        stats.output_gates = output.len();
        let operations = if options.fusion {
            collect(&output, n, &mut stats)
        } else {
            output.iter().cloned().map(Operation::Gate).collect()
        };
        stats.execution_operations = operations.len();
        Ok(Self {
            n,
            source: gates.to_vec(),
            gates: output,
            operations,
            stats,
            #[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
            blas_plan: options.fusion.then(std::sync::OnceLock::new),
        })
    }
    #[cfg(feature = "layout-experiment")]
    #[doc(hidden)]
    pub fn layout_experiment_plan(&self) -> Vec<serde_json::Value> {
        self.operations.iter().map(Operation::layout_plan).collect()
    }

    pub fn gates(&self) -> &[Gate] {
        &self.gates
    }
    pub fn stats(&self) -> &CompilationStats {
        &self.stats
    }

    /// Number of dense BLAS blocks in the accelerated plan, if FP32 execution has selected it.
    pub fn blas_blocks(&self) -> usize {
        #[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
        return self
            .blas_plan
            .as_ref()
            .and_then(std::sync::OnceLock::get)
            .and_then(Option::as_ref)
            .map_or(0, crate::blas::Plan::blocks);
        #[cfg(not(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64")))]
        0
    }

    #[cfg(all(feature = "rust-blas", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn blas_plan(&self) -> Option<&crate::blas::Plan> {
        self.blas_plan
            .as_ref()?
            .get_or_init(|| crate::blas::Plan::new(self.n, &self.gates))
            .as_ref()
    }
}
fn is_cx(gate: &Gate) -> bool {
    matches!(gate, Gate::Cx { .. })
}

fn is_signed_linear(gate: &Gate) -> bool {
    matches!(gate, Gate::Cx { .. } | Gate::Z { .. })
}

fn optimize(n: usize, gates: &[Gate], enabled: bool, stats: &mut CompilationStats) -> Vec<Gate> {
    let mut output = Vec::new();
    for block in gates.chunk_by(|a, b| is_signed_linear(a) == is_signed_linear(b)) {
        if !is_signed_linear(&block[0]) {
            output.extend_from_slice(block);
            continue;
        }
        let start = output.len();
        let mut cx_runs = 0;
        let mut compressed = 0;
        // Price the signed rewrite against the existing CX-only plan, not the input.
        for run in block.chunk_by(|a, b| is_cx(a) == is_cx(b)) {
            if is_cx(&run[0]) {
                cx_runs += 1;
                if enabled && run.len() >= 2 {
                    let (rows, _) = signed_map(n, run);
                    let replacement = synthesize(rows, true);
                    if replacement.len() < run.len() {
                        output.extend(replacement);
                        compressed += 1;
                        continue;
                    }
                }
            }
            output.extend_from_slice(run);
        }
        stats.cx_runs += cx_runs;
        if enabled && cx_runs != 0 && block.iter().any(|g| !is_cx(g)) {
            let (rows, phase) = signed_map(n, block);
            let baseline = output.len() - start;
            let num_z = phase.count_ones() as usize;
            if num_z < baseline {
                // Row addition and row swap can produce different circuit lengths.
                let mut cx = synthesize(rows.clone(), false);
                let with_swaps = synthesize(rows, true);
                if with_swaps.len() < cx.len() {
                    cx = with_swaps;
                }
                let cost = num_z + cx.len();
                if cost < baseline {
                    output.truncate(start);
                    // The phase mask is expressed in terms of the block's input bits.
                    output.extend(
                        (0..n)
                            .filter(|wire| phase & (1 << wire) != 0)
                            .map(|target| Gate::Z { target }),
                    );
                    output.extend(cx);
                    stats.compressed_cx_z_runs += 1;
                    stats.cx_z_gates_saved += baseline - cost;
                    continue;
                }
            }
        }
        stats.compressed_cx_runs += compressed;
    }
    output
}

fn signed_map(n: usize, gates: &[Gate]) -> (Vec<usize>, usize) {
    let mut rows: Vec<usize> = (0..n).map(|i| 1 << i).collect();
    let mut phase = 0;
    for g in gates {
        match *g {
            Gate::Cx { control, target } => rows[target] ^= rows[control],
            Gate::Z { target } => phase ^= rows[target],
            _ => unreachable!("only CX and Z belong to a signed linear block"),
        }
    }
    (rows, phase)
}

fn synthesize(mut rows: Vec<usize>, swap: bool) -> Vec<Gate> {
    let n = rows.len();
    let mut elimination = Vec::new();
    for col in 0..n {
        if rows[col] & (1 << col) == 0 {
            let pivot = (col + 1..n)
                .find(|&r| rows[r] & (1 << col) != 0)
                .expect("CX map is invertible");
            let exchange = [(pivot, col), (col, pivot), (pivot, col)];
            for &(control, target) in &exchange[..if swap { 3 } else { 1 }] {
                rows[target] ^= rows[control];
                elimination.push(Gate::Cx { control, target });
            }
        }
        for r in 0..n {
            if r != col && rows[r] & (1 << col) != 0 {
                rows[r] ^= rows[col];
                elimination.push(Gate::Cx {
                    control: col,
                    target: r,
                });
            }
        }
    }
    elimination.reverse();
    elimination
}
pub(crate) fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
