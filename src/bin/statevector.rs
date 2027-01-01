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
fn run<A: Amplitude>(
    r: Request,
    pools: &mut CpuPools,
) -> Result<Value, Box<dyn std::error::Error>> {
    if r.threads == 0 {
        return Err("threads must be positive".into());
    }
    let start = Instant::now();
    let fusion = r
        .fusion
        .unwrap_or(r.blas_backend == Some(BlasBackend::Auto));
    let compiled = if r.optimize || fusion || r.kernel_backend != KernelBackend::Native {
        Some(CompiledCircuit::with_options(
            r.num_qubits,
            &r.gates,
            CompileOptions {
                optimize_cx: r.optimize,
                fusion,
            },
        )?)
    } else {
        None
    };
    let compilation_seconds = start.elapsed().as_secs_f64();
    let mut state = TypedStateVector::<A>::with_memory_limit(r.num_qubits, r.memory_limit_bytes)?;
    if r.probe_indices
        .iter()
        .any(|&i| i >= state.amplitudes().len())
    {
        return Err("probe index outside state".into());
    }
    // Small states run serially even when the request asks for multiple threads.
    let gate_workers = if state.amplitudes().len() < r.parallel_threshold {
        1
    } else {
        r.threads
    };
    let executor = pools
        .executor(gate_workers)?
        .with_parallel_threshold(r.parallel_threshold)
        .with_kernel_backend(r.kernel_backend);
    let execute = |s: &mut TypedStateVector<A>| -> Result<(), SimError> {
        if let Some(c) = &compiled {
            executor.run_compiled(s, c)
        } else {
            executor.run(s, &r.gates)
        }
    };
    let mut seconds = Vec::new();
    if let Some(b) = &r.benchmark {
        if b.repetitions == 0 || b.repetitions > 10000 || b.warmup > 10000 {
            return Err("invalid benchmark repetitions/warmup".into());
        }
        execute(&mut state)?; // preflight validates before collecting any timings
        for i in 0..b.warmup + b.repetitions {
            state.reset();
            let start = Instant::now();
            execute(&mut state)?;
            let t = start.elapsed().as_secs_f64();
            if i >= b.warmup {
                seconds.push(t);
            }
        }
    } else {
        let start = Instant::now();
        execute(&mut state)?;
        seconds.push(start.elapsed().as_secs_f64());
    }
    let pair = |a: A| {
        let c = a.as_complex64();
        [c.re, c.im]
    };
    let mut result = json!({"precision":r.precision,"num_qubits":r.num_qubits,"state_bytes":state.state_bytes(),
        "compute_bits":if r.precision==Precision::F64 {64}else{32},"accumulation_bits":64,
        "threads":r.threads,"parallel_threshold":r.parallel_threshold,"seconds":seconds,
        "kernel_backend":executor.kernel_name(A::PRECISION),"qblas_wide_blocks":executor.qblas_wide_blocks(),
        "norm_sqr":if r.include_norm {Some(state.norm_sqr())}else{None},
        "probes":r.probe_indices.iter().map(|&i|pair(state.amplitudes()[i])).collect::<Vec<_>>()});
    if r.include_state {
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
    if let Some(path) = r.amplitudes_output {
        let mut file = BufWriter::new(std::fs::File::create(&path)?);
        for a in state.amplitudes() {
            let c = a.as_complex64();
            file.write_all(&c.re.to_le_bytes())?;
            file.write_all(&c.im.to_le_bytes())?;
        }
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

fn process(
    line: &str,
    pools: &mut CpuPools,
    hex_counts: bool,
) -> Result<Response, Box<dyn std::error::Error>> {
    // Do not buffer or reparse successful legacy gate requests.
    let r: Request = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(legacy_error) => {
            #[derive(Deserialize)]
            struct ProgramHeader {
                #[serde(default, deserialize_with = "present")]
                schema_version: bool,
            }
            fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
                IgnoredAny::deserialize(d).map(|_| true)
            }
            if serde_json::from_str::<ProgramHeader>(line).is_ok_and(|h| h.schema_version) {
                let program: qiskit_rust::program::Program = serde_json::from_str(line)?;
                // Stream large versioned results directly without a JSON value tree.
                let output = if hex_counts {
                    program.run_with_hex_counts(pools)?
                } else {
                    program.run_with_pools(pools)?
                };
                return Ok(Response::Program(Box::new(output)));
            }
            return Err(legacy_error.into());
        }
    };
    match r.precision {
        Precision::F64 => run::<Complex64>(r, pools),
        Precision::F32 => run::<Complex32>(r, pools),
        Precision::F16 => run::<Complex16>(r, pools),
    }
    .map(Response::Legacy)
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
    mut write: impl FnMut(Result<Response, Box<dyn std::error::Error>>) -> io::Result<()>,
) -> io::Result<()> {
    if line.contains("\"prepared_program\"")
        && let Ok(request) = serde_json::from_str::<PreparedRequest<'_>>(line)
    {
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
            serde_json::from_str::<ParameterBinding>(row.get())
                .map_err(|err| SimError(err.to_string()))
        });
        return program.run_parameter_sweep(
            &request.rotation_instructions,
            bindings,
            pools,
            |result| {
                write(
                    result
                        .map(|output| Response::Prepared {
                            output: Box::new(output),
                            prepared_parameter_bind: true,
                        })
                        .map_err(Into::into),
                )
            },
        );
    }
    write(process(line, pools, hex_counts))
}

fn main() {
    let hex_counts = std::env::args_os().skip(1).any(|arg| arg == "--hex-counts");
    let mut failed = false;
    let mut pools = CpuPools::default();
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let mut write = |result: Result<Response, Box<dyn std::error::Error>>| -> io::Result<()> {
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
