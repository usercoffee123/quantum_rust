use qiskit_rust::program::{ParameterBinding, Program, ProgramOutput, ResultValue};
use qiskit_rust::{
    Amplitude, BlasBackend, CompileOptions, CompiledCircuit, Complex16, Complex32, Complex64,
    CpuPools, Gate, KernelBackend, Precision, SimError, TypedStateVector,
};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use std::{
    io::{self, BufRead, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

fn yes() -> bool {
    true
}
fn one() -> usize {
    1
}
fn threshold() -> usize {
    qiskit_rust::DEFAULT_PARALLEL_THRESHOLD
}
fn budget() -> usize {
    qiskit_rust::DEFAULT_STATE_MEMORY_BYTES
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Benchmark {
    repetitions: usize,
    #[serde(default)]
    warmup: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    num_qubits: usize,
    gates: Vec<Gate>,
    #[serde(default)]
    precision: Precision,
    #[serde(default = "one")]
    threads: usize,
    #[serde(default = "threshold")]
    parallel_threshold: usize,
    #[serde(default = "budget")]
    memory_limit_bytes: usize,
    #[serde(default = "yes")]
    include_state: bool,
    #[serde(default = "yes")]
    include_norm: bool,
    #[serde(default)]
    probe_indices: Vec<usize>,
    #[serde(default)]
    amplitudes_output: Option<PathBuf>,
    #[serde(default)]
    optimize: bool,
    #[serde(default)]
    fusion: Option<bool>,
    #[serde(default)]
    blas_backend: Option<BlasBackend>,
    #[serde(default)]
    kernel_backend: KernelBackend,
    #[serde(default)]
    benchmark: Option<Benchmark>,
}
type RequestResult<T> = Result<T, Box<dyn std::error::Error>>;

impl Benchmark {
    fn measure<A: Amplitude>(
        &self,
        state: &mut TypedStateVector<A>,
        execute: impl Fn(&mut TypedStateVector<A>) -> Result<(), SimError>,
    ) -> RequestResult<Vec<f64>> {
        if self.repetitions == 0 || self.repetitions > 10_000 || self.warmup > 10_000 {
            return Err("invalid benchmark repetitions/warmup".into());
        }
        execute(state)?; // Validate before collecting any timings.
        let mut seconds = Vec::with_capacity(self.repetitions);
        for i in 0..self.warmup + self.repetitions {
            state.reset();
            let start = Instant::now();
            execute(state)?;
            let elapsed = start.elapsed().as_secs_f64();
            if i >= self.warmup {
                seconds.push(elapsed);
            }
        }
        Ok(seconds)
    }
}

fn run_legacy<A: Amplitude>(request: Request, pools: &mut CpuPools) -> RequestResult<Value> {
    if request.threads == 0 {
        return Err("threads must be positive".into());
    }
    let start = Instant::now();
    let fusion = request
        .fusion
        .unwrap_or(request.blas_backend == Some(BlasBackend::Auto));
    let compiled = if request.optimize || fusion || request.kernel_backend != KernelBackend::Native
    {
        Some(CompiledCircuit::with_options(
            request.num_qubits,
            &request.gates,
            CompileOptions {
                optimize_cx: request.optimize,
                fusion,
            },
        )?)
    } else {
        None
    };
    let compilation_seconds = start.elapsed().as_secs_f64();
    let mut state =
        TypedStateVector::<A>::with_memory_limit(request.num_qubits, request.memory_limit_bytes)?;
    if request
        .probe_indices
        .iter()
        .any(|&i| i >= state.amplitudes().len())
    {
        return Err("probe index outside state".into());
    }
    // Small states run serially even when the request asks for multiple threads.
    let gate_workers = if state.amplitudes().len() < request.parallel_threshold {
        1
    } else {
        request.threads
    };
    let executor = pools
        .executor(gate_workers)?
        .with_parallel_threshold(request.parallel_threshold)
        .with_kernel_backend(request.kernel_backend);
    let execute = |s: &mut TypedStateVector<A>| -> Result<(), SimError> {
        if let Some(c) = &compiled {
            executor.run_compiled(s, c)
        } else {
            executor.run(s, &request.gates)
        }
    };
    let seconds = if let Some(benchmark) = &request.benchmark {
        benchmark.measure(&mut state, execute)?
    } else {
        let start = Instant::now();
        execute(&mut state)?;
        vec![start.elapsed().as_secs_f64()]
    };
    let pair = |a: A| {
        let c = a.as_complex64();
        [c.re, c.im]
    };
    let probes: Vec<_> = request
        .probe_indices
        .iter()
        .map(|&i| pair(state.amplitudes()[i]))
        .collect();
    let mut result = json!({
        "precision": request.precision,
        "num_qubits": request.num_qubits,
        "state_bytes": state.state_bytes(),
        "compute_bits": if request.precision == Precision::F64 { 64 } else { 32 },
        "accumulation_bits": 64,
        "threads": request.threads,
        "parallel_threshold": request.parallel_threshold,
        "seconds": seconds,
        "kernel_backend": executor.kernel_name(A::PRECISION),
        "qblas_wide_blocks": executor.qblas_wide_blocks(),
        "norm_sqr": request.include_norm.then(|| state.norm_sqr()),
        "probes": probes,
    });
    if request.include_state {
        result["amplitudes"] = json!(
            state
                .amplitudes()
                .iter()
                .copied()
                .map(pair)
                .collect::<Vec<_>>()
        );
        result["probabilities"] = json!(state.probabilities());
    }
    if let Some(c) = compiled {
        result["compilation"] = json!({"seconds":compilation_seconds,"stats":c.stats()});
    }
    if let Some(path) = request.amplitudes_output {
        let mut file = BufWriter::new(std::fs::File::create(&path)?);
        state.write_complex_f64_le(&mut file)?;
        file.flush()?;
        result["amplitudes_output"] =
            json!({"path":path,"format":"complex-f64-le","bytes":state.amplitudes().len()*16});
    }
    Ok(result)
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    Legacy(Value),
    Program(Box<ProgramOutput>),
    Prepared {
        #[serde(flatten)]
        output: Box<ProgramOutput>,
        prepared_parameter_bind: bool,
    },
}

impl Response {
    fn write(&self, mut stream: impl Write) -> io::Result<()> {
        serde_json::to_writer(&mut stream, self)?;
        stream.write_all(b"\n")?;
        let output = match self {
            Self::Legacy(_) => return Ok(()),
            Self::Program(output) | Self::Prepared { output, .. } => output,
        };
        // Each binary field follows the JSON header in map traversal order.
        for value in output.results.values().chain(output.snapshots.values()) {
            if let ResultValue::BinaryStatevector { bytes, .. } = value {
                stream.write_all(bytes)?;
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct ProgramHeader {
    #[serde(default, deserialize_with = "present")]
    schema_version: bool,
}

// A malformed schema_version still belongs to the versioned program parser.
fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    IgnoredAny::deserialize(d).map(|_| true)
}

fn process(line: &str, pools: &mut CpuPools, hex_counts: bool) -> RequestResult<Response> {
    // Successful legacy gate requests only need one pass over the input.
    match serde_json::from_str::<Request>(line) {
        Ok(request) => match request.precision {
            Precision::F64 => run_legacy::<Complex64>(request, pools),
            Precision::F32 => run_legacy::<Complex32>(request, pools),
            Precision::F16 => run_legacy::<Complex16>(request, pools),
        }
        .map(Response::Legacy),
        Err(_) if serde_json::from_str::<ProgramHeader>(line).is_ok_and(|h| h.schema_version) => {
            let program: Program = serde_json::from_str(line)?;
            let output = if hex_counts {
                program.run_with_hex_counts(pools)?
            } else {
                program.run_with_pools(pools)?
            };
            Ok(Response::Program(Box::new(output)))
        }
        Err(err) => Err(err.into()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedRequest<'a> {
    #[serde(borrow)]
    prepared_program: &'a RawValue,
    rotation_instructions: Vec<usize>,
    #[serde(borrow)]
    bindings: Vec<&'a RawValue>,
}

fn write_request(
    line: &str,
    pools: &mut CpuPools,
    hex_counts: bool,
    mut write: impl FnMut(RequestResult<Response>) -> io::Result<()>,
) -> io::Result<()> {
    if line.contains("\"prepared_program\"")
        && let Ok(request) = serde_json::from_str::<PreparedRequest<'_>>(line)
    {
        write_sweep(request, pools, write)
    } else {
        write(process(line, pools, hex_counts))
    }
}

fn write_sweep(
    request: PreparedRequest<'_>,
    pools: &mut CpuPools,
    mut write: impl FnMut(RequestResult<Response>) -> io::Result<()>,
) -> io::Result<()> {
    if request.bindings.is_empty() {
        return write(Err("prepared sweep requires at least one binding".into()));
    }
    let program = match serde_json::from_str::<Program>(request.prepared_program.get()) {
        Ok(program) => program,
        Err(err) => {
            for _ in &request.bindings {
                write(Err(err.to_string().into()))?;
            }
            return Ok(());
        }
    };
    let bindings = request.bindings.into_iter().map(|row| {
        serde_json::from_str::<ParameterBinding>(row.get()).map_err(|err| SimError(err.to_string()))
    });
    program.run_parameter_sweep(&request.rotation_instructions, bindings, pools, |result| {
        write(
            result
                .map(|output| Response::Prepared {
                    output: Box::new(output),
                    prepared_parameter_bind: true,
                })
                .map_err(Into::into),
        )
    })
}

fn main() {
    let hex_counts = std::env::args_os().skip(1).any(|arg| arg == "--hex-counts");
    let mut failed = false;
    let mut pools = CpuPools::default();
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let mut write = |result: RequestResult<Response>| -> io::Result<()> {
            let value = match result {
                Ok(v) => v,
                Err(e) => {
                    failed = true;
                    Response::Legacy(json!({"error":e.to_string()}))
                }
            };
            value.write(&mut out)
        };
        let result = match line {
            Ok(line) if line.trim_start().starts_with('[') => {
                match serde_json::from_str::<Vec<&RawValue>>(&line) {
                    Ok(batch) => batch.into_iter().try_for_each(|item| {
                        write_request(item.get(), &mut pools, hex_counts, &mut write)
                    }),
                    Err(e) => write(Err(e.into())),
                }
            }
            Ok(line) => write_request(&line, &mut pools, hex_counts, &mut write),
            Err(e) => write(Err(e.into())),
        };
        if result.and_then(|_| out.flush()).is_err() {
            std::process::exit(1);
        }
    }
    if failed {
        std::process::exit(1);
    }
}
