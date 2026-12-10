//! Opt-in FP32 dense-block experiment. The simulator does not link Accelerate.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple {
    use qiskit_rust::{
        CompileOptions, CompiledCircuit, Complex32, Complex64, CpuExecutor, Gate as SourceGate,
        TypedStateVector,
    };
    use rayon::prelude::*;
    use serde_json::{Value, json};
    use std::{cell::RefCell, ffi::c_void, time::Instant};

    #[cfg(feature = "layout-experiment")]
    mod saved {
        include!("accelerate_dense/saved.rs");
    }

    type Pair = [f32; 2];
    const COL_MAJOR: u32 = 102;
    const NO_TRANS: u32 = 111;
    const SINGLE_THREADED: u32 = 1;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn BLASSetThreading(mode: u32) -> i32;
        fn cblas_cgemm(
            order: u32,
            trans_a: u32,
            trans_b: u32,
            m: i32,
            n: i32,
            k: i32,
            alpha: *const c_void,
            a: *const c_void,
            lda: i32,
            b: *const c_void,
            ldb: i32,
            beta: *const c_void,
            c: *mut c_void,
            ldc: i32,
        );
        fn cblas_sgemm(
            order: u32,
            trans_a: u32,
            trans_b: u32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    struct Scratch {
        input: Vec<Pair>,
        output: Vec<Pair>,
    }

    thread_local! {
        static SCRATCH: RefCell<Scratch> = {
            // The setting is local to each caller. Rayon owns parallelism.
            assert_eq!(unsafe { BLASSetThreading(SINGLE_THREADED) }, 0);
            RefCell::new(Scratch { input: Vec::new(), output: Vec::new() })
        };
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Backend {
        Direct,
        ComplexGemm,
        RealGemm,
    }

    impl Backend {
        const ALL: [Self; 3] = [Self::Direct, Self::ComplexGemm, Self::RealGemm];

        fn name(self) -> &'static str {
            match self {
                Self::Direct => "rust_direct",
                Self::ComplexGemm => "accelerate_cgemm",
                Self::RealGemm => "accelerate_sgemm",
            }
        }
    }

    struct Layout<const D: usize> {
        offsets: [usize; D],
        bases: Vec<usize>,
        span_shift: u32,
        group_shift: u32,
        contiguous: bool,
    }

    impl<const D: usize> Layout<D> {
        fn new(wires: &[usize]) -> Self {
            assert_eq!(1 << wires.len(), D);
            assert!(wires.windows(2).all(|w| w[0] < w[1]));
            let mask = wires.iter().fold(0, |m, &wire| m | 1usize << wire);
            let span = 2usize << wires[wires.len() - 1];
            let bases: Vec<_> = (0..span).filter(|i| i & mask == 0).collect();
            let offsets = std::array::from_fn(|lane| {
                wires
                    .iter()
                    .enumerate()
                    .fold(0, |i, (bit, wire)| i | ((lane >> bit) & 1) << wire)
            });
            Self {
                offsets,
                group_shift: bases.len().ilog2(),
                bases,
                span_shift: span.ilog2(),
                contiguous: span == D,
            }
        }

        #[inline]
        fn base(&self, group: usize) -> usize {
            ((group >> self.group_shift) << self.span_shift)
                | self.bases[group & (self.bases.len() - 1)]
        }

        fn grain(&self) -> usize {
            (1 << self.span_shift).max(1 << 16)
        }
    }

    struct Gate<const D: usize> {
        reference: [[Complex64; D]; D],
        direct: [[Complex32; D]; D],
        complex: [[Pair; D]; D],
        real: Vec<f32>,
    }

    impl<const D: usize> Gate<D> {
        fn new(step: usize) -> Self {
            // A DFT with independent row and column phases. This is a dense
            // unitary with nontrivial real and imaginary coefficients at every width.
            let reference = std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    let theta = std::f64::consts::TAU * ((r * c) % D) as f64 / D as f64
                        + 0.131 * (1 + r * r + step * r) as f64
                        - 0.087 * (2 + c * c + (step + 1) * c) as f64;
                    Complex64::from_polar(1. / (D as f64).sqrt(), theta)
                })
            });
            Self::from_matrix(reference)
        }

        fn from_source(source: &[SourceGate]) -> Self {
            let width = D.ilog2() as usize;
            let mut state = TypedStateVector::<Complex64>::new(width).unwrap();
            let mut matrix = [[Complex64::new(0., 0.); D]; D];
            for col in 0..D {
                state.reset();
                for target in (0..width).filter(|bit| col & (1 << bit) != 0) {
                    state.apply(&SourceGate::X { target }).unwrap();
                }
                state.apply_all(source).unwrap();
                for (row, &amplitude) in matrix.iter_mut().zip(state.amplitudes()) {
                    row[col] = amplitude;
                }
            }
            Self::from_matrix(matrix)
        }

        fn from_matrix(reference: [[Complex64; D]; D]) -> Self {
            let direct = reference.map(|row| row.map(|z| Complex32::new(z.re as f32, z.im as f32)));
            let complex = std::array::from_fn(|c| {
                std::array::from_fn(|r| [direct[r][c].re, direct[r][c].im])
            });
            let mut real = vec![0.; 4 * D * D];
            let dim = 2 * D;
            for (c, column) in complex.iter().enumerate() {
                for (r, &[re, im]) in column.iter().enumerate() {
                    real[(2 * c) * dim + 2 * r] = re;
                    real[(2 * c) * dim + 2 * r + 1] = im;
                    real[(2 * c + 1) * dim + 2 * r] = -im;
                    real[(2 * c + 1) * dim + 2 * r + 1] = re;
                }
            }
            Self {
                reference,
                direct,
                complex,
                real,
            }
        }

        #[inline]
        fn mix(&self, x: [Pair; D]) -> [Pair; D] {
            let x = x.map(|[re, im]| Complex32::new(re, im));
            self.direct.map(|r| {
                let mut y = r[0] * x[0];
                for i in 1..D {
                    y += r[i] * x[i];
                }
                [y.re, y.im]
            })
        }

        fn apply_direct(&self, layout: &Layout<D>, chunk: &mut [Pair]) {
            if layout.contiguous {
                for group in chunk.as_chunks_mut::<D>().0 {
                    *group = self.mix(*group);
                }
            } else {
                for g in 0..chunk.len() / D {
                    let base = layout.base(g);
                    let x = layout.offsets.map(|i| chunk[base | i]);
                    for (i, y) in layout.offsets.into_iter().zip(self.mix(x)) {
                        chunk[base | i] = y;
                    }
                }
            }
        }

        fn gemm(&self, method: Backend, input: &[Pair], output: &mut [Pair]) {
            let groups = i32::try_from(input.len() / D).unwrap();
            assert_eq!(input.len(), groups as usize * D);
            assert_eq!(input.len(), output.len());
            match method {
                Backend::ComplexGemm => {
                    let (one, zero): (Pair, Pair) = ([1., 0.], [0., 0.]);
                    let d = D as i32;
                    // Column-major matrices have D rows. Each input column is an
                    // independent group of D complex values. Pairs are two f32s
                    // with no padding and input/output storage cannot alias.
                    unsafe {
                        cblas_cgemm(
                            COL_MAJOR,
                            NO_TRANS,
                            NO_TRANS,
                            d,
                            groups,
                            d,
                            one.as_ptr().cast(),
                            self.complex.as_flattened().as_ptr().cast(),
                            d,
                            input.as_ptr().cast(),
                            d,
                            zero.as_ptr().cast(),
                            output.as_mut_ptr().cast(),
                            d,
                        );
                    }
                }
                Backend::RealGemm => {
                    let d = (2 * D) as i32;
                    // The prepacked real matrix acts directly on interleaved
                    // real/imaginary pairs, so this is still one GEMM per tile.
                    unsafe {
                        cblas_sgemm(
                            COL_MAJOR,
                            NO_TRANS,
                            NO_TRANS,
                            d,
                            groups,
                            d,
                            1.,
                            self.real.as_ptr(),
                            d,
                            input.as_flattened().as_ptr(),
                            d,
                            0.,
                            output.as_flattened_mut().as_mut_ptr(),
                            d,
                        );
                    }
                }
                Backend::Direct => unreachable!(),
            }
        }

        fn apply_gemm(&self, layout: &Layout<D>, chunk: &mut [Pair], method: Backend, tile: usize) {
            SCRATCH.with_borrow_mut(|s| {
                let groups = chunk.len() / D;
                let words = tile.min(groups) * D;
                s.output.resize(words, [0.; 2]);
                if !layout.contiguous {
                    s.input.resize(words, [0.; 2]);
                }
                for g in (0..groups).step_by(tile) {
                    let count = tile.min(groups - g);
                    let words = count * D;
                    let out = &mut s.output[..words];
                    if layout.contiguous {
                        let data = &mut chunk[g * D..g * D + words];
                        self.gemm(method, data, out);
                        data.copy_from_slice(out);
                    } else {
                        let input = &mut s.input[..words];
                        for (j, row) in input.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                            let base = layout.base(g + j);
                            for (v, i) in row.iter_mut().zip(layout.offsets) {
                                *v = chunk[base | i];
                            }
                        }
                        self.gemm(method, input, out);
                        for (j, row) in out.as_chunks::<D>().0.iter().enumerate() {
                            let base = layout.base(g + j);
                            for (&v, i) in row.iter().zip(layout.offsets) {
                                chunk[base | i] = v;
                            }
                        }
                    }
                }
            });
        }

        fn apply(
            &self,
            layout: &Layout<D>,
            state: &mut [Pair],
            method: Backend,
            tile: usize,
            parallel: bool,
        ) {
            let apply = |chunk: &mut [Pair]| match method {
                Backend::Direct => self.apply_direct(layout, chunk),
                _ => self.apply_gemm(layout, chunk, method, tile),
            };
            if parallel {
                state.par_chunks_mut(layout.grain()).for_each(apply);
            } else {
                state.chunks_mut(layout.grain()).for_each(apply);
            }
        }
    }

    #[inline]
    fn initial(i: usize) -> Pair {
        let x = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(9) ^ 0x41a2e7c3;
        [
            ((x & 65535) as f32 - 32768.) / 32768.,
            ((x >> 16) as f32 - 32768.) / 32768.,
        ]
    }

    // Independent bit-by-bit embedding used only by the FP64 reference.
    fn embed(n: usize, wires: &[usize], mut group: usize, mut lane: usize) -> usize {
        let mut index = 0;
        for bit in 0..n {
            let source = if wires.contains(&bit) {
                &mut lane
            } else {
                &mut group
            };
            index |= (*source & 1) << bit;
            *source >>= 1;
        }
        index
    }

    fn reference<const D: usize>(
        n: usize,
        wires: &[usize],
        gates: &[Gate<D>],
        full: bool,
    ) -> Vec<(usize, Complex64)> {
        let count = (1 << n) / D;
        let mut result = Vec::new();
        let groups: Vec<_> = if full {
            (0..count).collect()
        } else {
            (0..67).map(|i| i * (count - 1) / 66).collect()
        };
        for group in groups {
            let indices: [usize; D] = std::array::from_fn(|i| embed(n, wires, group, i));
            let mut x = indices.map(|i| {
                let [re, im] = initial(i);
                Complex64::new(re as f64, im as f64)
            });
            for gate in gates {
                x = gate
                    .reference
                    .map(|row| row.into_iter().zip(x).map(|(a, b)| a * b).sum());
            }
            result.extend(indices.into_iter().zip(x));
        }
        result
    }

    fn check(state: &[Pair], expected: &[(usize, Complex64)]) -> f64 {
        let mut diff = 0.;
        let mut norm = 0.;
        for &(i, target) in expected {
            let [re, im] = state[i];
            diff += (Complex64::new(re as f64, im as f64) - target).norm_sqr();
            norm += target.norm_sqr();
        }
        let err = (diff / norm).sqrt();
        assert!(err < 3e-5, "amplitude reference error {err}");
        err
    }

    #[derive(Clone, Copy)]
    struct Config {
        n: usize,
        workers: usize,
        rounds: usize,
        tile: usize,
        passes: usize,
    }

    fn run_case<const D: usize>(
        cfg: Config,
        pool: &rayon::ThreadPool,
        state: &mut [Pair],
        wires: &[usize],
        label: &str,
    ) -> Vec<Value> {
        eprintln!(
            "{}q, {label} wires {wires:?}, tile {}, {} workers",
            cfg.n, cfg.tile, cfg.workers
        );
        let layout = Layout::<D>::new(wires);
        let gates: Vec<_> = (0..cfg.passes).map(Gate::new).collect();
        let expected = reference(cfg.n, wires, &gates, false);
        let parallel = cfg.workers > 1;
        let prepare = |state: &mut [Pair]| {
            if parallel {
                state
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, a)| *a = initial(i));
            } else {
                for (i, a) in state.iter_mut().enumerate() {
                    *a = initial(i);
                }
            }
        };
        for backend in Backend::ALL {
            // Initialize the library and per-thread scratch before timed passes.
            pool.install(|| gates[0].apply(&layout, state, backend, cfg.tile, parallel));
        }
        let mut rows = Vec::new();
        for trial in 0..cfg.rounds {
            for position in 0..Backend::ALL.len() {
                let backend = Backend::ALL[(position + trial + wires[0]) % Backend::ALL.len()];
                pool.install(|| prepare(state));
                let start = Instant::now();
                pool.install(|| {
                    for gate in &gates {
                        gate.apply(&layout, state, backend, cfg.tile, parallel);
                    }
                });
                let seconds = start.elapsed().as_secs_f64();
                let err = check(state, &expected);
                rows.push(json!({
                    "width": wires.len(), "wires": wires, "layout": label, "backend": backend.name(),
                    "trial": trial + 1, "position": position + 1, "passes": cfg.passes, "seconds": seconds,
                    "probe_count": expected.len(), "relative_l2_error": err
                }));
            }
        }
        rows
    }

    fn block(wires: &[usize], step: usize) -> Vec<SourceGate> {
        let mut source = Vec::new();
        for layer in 0..3 {
            for (j, &target) in wires.iter().enumerate() {
                let theta = 0.19 * (1 + j + 2 * layer + step) as f64;
                source.extend([
                    SourceGate::Ry { target, theta },
                    SourceGate::Rz {
                        target,
                        theta: -0.73 * theta,
                    },
                    SourceGate::Rx {
                        target,
                        theta: 0.61 * theta,
                    },
                ]);
            }
            for (j, &control) in wires.iter().enumerate() {
                source.push(SourceGate::Cx {
                    control,
                    target: wires[(j + 1) % wires.len()],
                });
            }
        }
        source
    }

    fn circuit_case<const D: usize>(
        cfg: Config,
        pool: &rayon::ThreadPool,
        exec: &CpuExecutor,
        state: &mut [Pair],
        wires: &[usize],
        label: &str,
    ) -> Vec<Value> {
        eprintln!(
            "{}q circuit, {label} wires {wires:?}, {} workers",
            cfg.n, cfg.workers
        );
        let layout = Layout::<D>::new(wires);
        let local: Vec<_> = (0..wires.len()).collect();
        let source: Vec<_> = (0..cfg.passes)
            .flat_map(|step| block(wires, step))
            .collect();
        let gates: Vec<_> = (0..cfg.passes)
            .map(|step| Gate::<D>::from_source(&block(&local, step)))
            .collect();
        assert!(
            gates
                .iter()
                .all(|gate| gate.reference.iter().flatten().all(|z| z.norm() > 1e-6))
        );
        let prep: Vec<_> = (0..cfg.n)
            .map(|target| SourceGate::Ry {
                target,
                theta: 1.1 + 0.031 * target as f64,
            })
            .collect();
        let compiled = CompiledCircuit::with_options(
            cfg.n,
            &source,
            CompileOptions {
                optimize_cx: true,
                fusion: true,
            },
        )
        .unwrap();
        let mut native =
            TypedStateVector::<Complex32>::with_memory_limit(cfg.n, state.len() * 8).unwrap();
        let prepare = |native: &mut TypedStateVector<Complex32>| {
            native.reset();
            exec.run(native, &prep).unwrap();
        };
        prepare(&mut native);
        let initial: Vec<_> = native.amplitudes().iter().map(|z| [z.re, z.im]).collect();
        exec.run_compiled(&mut native, &compiled).unwrap();
        let groups = state.len() / D;
        let expected: Vec<_> = (0..67)
            .flat_map(|i| (0..D).map(move |k| embed(cfg.n, wires, i * (groups - 1) / 66, k)))
            .map(|i| {
                let z = native.amplitudes()[i];
                (i, Complex64::new(z.re as f64, z.im as f64))
            })
            .collect();
        let parallel = cfg.workers > 1;
        let apply = |state: &mut [Pair], method: Backend| {
            pool.install(|| {
                for gate in &gates {
                    gate.apply(&layout, state, method, cfg.tile, parallel);
                }
            });
        };
        for method in Backend::ALL {
            state.copy_from_slice(&initial);
            apply(state, method);
            check(state, &expected);
        }

        let methods = [
            None,
            Some(Backend::Direct),
            Some(Backend::ComplexGemm),
            Some(Backend::RealGemm),
        ];
        let mut rows = Vec::new();
        for trial in 0..cfg.rounds {
            for position in 0..methods.len() {
                let method = methods[(position + trial + wires[0]) % methods.len()];
                let seconds = if let Some(method) = method {
                    state.copy_from_slice(&initial);
                    let start = Instant::now();
                    apply(state, method);
                    start.elapsed().as_secs_f64()
                } else {
                    prepare(&mut native);
                    let start = Instant::now();
                    exec.run_compiled(&mut native, &compiled).unwrap();
                    start.elapsed().as_secs_f64()
                };
                let error = if method.is_some() {
                    check(state, &expected)
                } else {
                    assert!(expected.iter().all(|&(i, z)| {
                        let a = native.amplitudes()[i];
                        z == Complex64::new(a.re as f64, a.im as f64)
                    }));
                    0.
                };
                rows.push(json!({
                    "width": wires.len(), "wires": wires, "layout": label,
                    "backend": method.map_or("rust_production", Backend::name), "trial": trial + 1,
                    "position": position + 1, "seconds": seconds, "probe_count": expected.len(),
                    "relative_l2_error": error, "source_gates": source.len(),
                    "wide_blocks": gates.len(), "production_plan": compiled.stats()
                }));
            }
        }
        rows
    }

    pub fn main() {
        let mut args: Vec<_> = std::env::args().skip(1).collect();
        if args.first().is_some_and(|arg| arg == "--saved") {
            #[cfg(feature = "layout-experiment")]
            {
                saved::run(&args[1..]);
                return;
            }
            #[cfg(not(feature = "layout-experiment"))]
            {
                eprintln!("--saved requires --features layout-experiment");
                std::process::exit(2);
            }
        }
        let circuits = args.last().is_some_and(|arg| arg == "--circuits");
        if circuits {
            args.pop();
        }
        if args.len() != 5 {
            eprintln!(
                "Usage: accelerate_dense QUBITS WORKERS ROUNDS TILE_GROUPS PASSES [--circuits]"
            );
            std::process::exit(2);
        }
        let [n, workers, rounds, tile, passes]: [usize; 5] = std::array::from_fn(|i| {
            args[i]
                .parse()
                .expect("arguments must be positive integers")
        });
        assert!((16..=26).contains(&n) && (1..=64).contains(&workers) && rounds >= 1);
        assert!((1..=8192).contains(&tile) && (1..=100).contains(&passes));
        let cfg = Config {
            n,
            workers,
            rounds,
            tile,
            passes,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut state = vec![[0.; 2]; 1 << n];
        let mut rows = Vec::new();
        if circuits {
            let exec = CpuExecutor::new(workers).unwrap();
            rows.extend(circuit_case::<8>(
                cfg,
                &pool,
                &exec,
                &mut state,
                &[0, 1, 2],
                "contiguous",
            ));
            rows.extend(circuit_case::<8>(
                cfg,
                &pool,
                &exec,
                &mut state,
                &[6, 9, 12],
                "strided",
            ));
            rows.extend(circuit_case::<16>(
                cfg,
                &pool,
                &exec,
                &mut state,
                &[0, 1, 2, 3],
                "contiguous",
            ));
            rows.extend(circuit_case::<16>(
                cfg,
                &pool,
                &exec,
                &mut state,
                &[6, 9, 12, 15],
                "strided",
            ));
        } else {
            rows.extend(run_case::<4>(cfg, &pool, &mut state, &[0, 1], "contiguous"));
            rows.extend(run_case::<4>(cfg, &pool, &mut state, &[6, 9], "strided"));
            rows.extend(run_case::<8>(
                cfg,
                &pool,
                &mut state,
                &[0, 1, 2],
                "contiguous",
            ));
            rows.extend(run_case::<8>(
                cfg,
                &pool,
                &mut state,
                &[6, 9, 12],
                "strided",
            ));
            rows.extend(run_case::<16>(
                cfg,
                &pool,
                &mut state,
                &[0, 1, 2, 3],
                "contiguous",
            ));
            rows.extend(run_case::<16>(
                cfg,
                &pool,
                &mut state,
                &[6, 9, 12, 15],
                "strided",
            ));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "qubits": n, "workers": workers, "rounds": rounds, "tile_groups": tile,
                "state_bytes": state.len() * std::mem::size_of::<Pair>(), "precision": "f32",
                "mode": if circuits { "circuit" } else { "dense_kernel" }, "runs": rows
            }))
            .unwrap()
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn full_check<const D: usize>(n: usize, wires: &[usize]) {
            let layout = Layout::<D>::new(wires);
            let gates: Vec<_> = (0..3).map(Gate::new).collect();
            let expected = reference(n, wires, &gates, true);
            for backend in Backend::ALL {
                let mut state: Vec<_> = (0..1 << n).map(initial).collect();
                for gate in &gates {
                    // An odd tile size tests the incomplete last tile as well.
                    gate.apply(&layout, &mut state, backend, 13, false);
                }
                assert!(check(&state, &expected) < 1e-6);
            }
        }

        #[test]
        fn dense_kernels_match_full_fp64_states() {
            full_check::<4>(8, &[0, 1]);
            full_check::<4>(8, &[0, 6]);
            full_check::<8>(10, &[0, 1, 2]);
            full_check::<8>(10, &[2, 6, 9]);
            full_check::<16>(10, &[0, 1, 2, 3]);
            full_check::<16>(10, &[0, 3, 6, 9]);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() {
    apple::main();
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("This experiment requires Accelerate on Apple silicon.");
    std::process::exit(1);
}
