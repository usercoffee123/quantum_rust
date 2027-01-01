# Compare Python and Rust runtimes

## Run the 26-qubit comparison

### 1. Open the checkout

Run the commands below from the repository root, the directory containing
`compare` and `Cargo.toml`. Check that Python 3 and Cargo are available.

```sh
python3 --version
cargo --version
```

On the first run, the launcher creates `.venv-rebuild` if needed, installs
the pinned Python packages, and builds the Rust release binary. Package
downloads need an internet connection.

### 2. Run the benchmark

```sh
./compare three-minute
```

The preset targets roughly three minutes per circuit. The full run took
about 12 minutes on the tested Apple M4, plus first-run setup. The launcher
prints each circuit as it starts and its timings when it finishes. Each
case compares native Rust, QBLAS SIMD, and Qiskit Aer CPU at 26 qubits,
FP32, four threads, and 12 timed trials per backend. The layer counts are
4 for MaxCut QAOA, 4 for the Ising quench, 9 for VQE, and 7 for random SU(4).

For a shorter test, run the same four workloads at 12 qubits. To preview
which 26-qubit cases fit in available memory, use `--dry-run`.

```sh
./compare three-minute --qubits 12 --threads 2 --trials 3
./compare three-minute --dry-run
```

### 3. Read the results

Look for `4 passed`, the timing table, and the `Report` path at the end.
Each run gets a new `benchmark-results/three-minute-<timestamp>/` directory.

| File | Contents |
| --- | --- |
| `REPORT.md` | Timing and speedup table |
| `results.json` | Raw trial times, validation results, and machine settings |
| `cases/` | Saved circuits for replay and worker logs |

`Rust (s)`, `QBLAS SIMD (s)`, and `Aer (s)` are median seconds per simulation
request. Aer runs on the CPU through Python's `AerSimulator` API.
`Aer/QBLAS SIMD` above `1×` means QBLAS SIMD was faster in the paired trials.
`Wall (s)` covers the entire case across all three backends, including
validation, warmup, and the timed trials.

To choose a predictable report path, give `--output` a new or empty directory.

```sh
./compare three-minute --output benchmark-results/my-26q-run
cat benchmark-results/my-26q-run/REPORT.md
```

Press `Ctrl+C` to stop a run. Results from completed cases remain in
`results.json`. If a case was skipped or flagged for swap, its outcome is
in the report. Rerun a single circuit with `--circuits`.

```sh
./compare three-minute --circuits ising
./compare three-minute --help
```

The [saved Apple M4 report](benchmark-results/practitioner-3min.lYsh6F/REPORT.md)
includes the calibrated timings, raw runs, and replay commands.

## Larger practitioner circuits

Run a small check, start the default 24-qubit comparison, or preview a custom sweep.

```sh
./compare practitioner --preset smoke
./compare practitioner
./compare practitioner --circuits maxcut vqe --qubits 24 26 --layers 2 4 --dry-run
```

| Preset | Qubits | Layers | Threads | Timed trials per case |
| --- | --- | --- | ---: | ---: |
| `smoke` | 12 | 1, 3 | 2 | 3 |
| `quick` (default) | 24 | 2 | 4 | 3 |
| `sweep` | 24, 26, 28 | 4, 12 | 4 | 12 |

Each preset uses all four circuits, FP32, and seed 101. Explicit options
override the preset. Use `./compare practitioner --help` to see controls for
threads, trials, precision, seeds, and memory. For example, preview a thread
sweep with `./compare practitioner --preset smoke --threads 1 2 4 --dry-run`.
Both `practitioner` and `statevector` run each distinct thread count in ascending
order and save separate replay files. The original
`./compare --practitioner-suite` command still defaults to the full sweep.

| Workload | What one layer applies | Why it is useful |
| --- | --- | --- |
| MaxCut QAOA (`maxcut`) | Weighted ZZ cost pass on a cycle with long-range matching edges, then an X mixer | Measures an optimization circuit with sparse nonlocal interactions. Complement amplitudes provide a symmetry check. [QAOA paper](https://arxiv.org/abs/1411.4028) |
| Ising quench (`ising`) | Symmetric second-order Trotter step on an open 2D grid, starting from a checkerboard spin state | Models short-time spin dynamics and exercises both short- and long-stride gates. Validation probes include the initial basis state and single-spin flips. [Ising experiment](https://www.nature.com/articles/s41586-023-06096-3) |
| Hardware-efficient VQE (`vqe`) | Bound Y/Z rotations on every wire and an alternating nearest-neighbor CX matching | Measures state preparation for a hardware-efficient variational eigensolver. [Hardware-efficient VQE paper](https://arxiv.org/abs/1704.05018) |
| Random SU(4) (`su4`) | Random matching of wires and a Haar-random SU(4) matrix on each pair | Exercises native dense two-qubit updates with irregular wire positions using Quantum Volume–style circuit construction. [Randomized model circuit paper](https://arxiv.org/abs/1811.12926) |

```sh
./compare practitioner --preset sweep --qubits 24 26 \
  --output benchmark-results/practitioner-run
```

At a fixed width and seed, increasing the layer count appends gates. The
report gives both the layer count and the actual Qiskit circuit depth.

Each trial interleaves native Rust, QBLAS SIMD, and Aer on the same circuit,
with matched precision, thread count, fusion enabled, and output of up to 16
amplitude probes. Times include the public backend call and result extraction.
Circuit generation and full-state or probe validation happen outside the timer.
Add `--kernel-backends native qblas_scalar qblas_simd` to compare the scalar
path too. The suite saves the exact gate tape and its hash for replay, raw
per-trial times and validation checks in `results.json`, and a comparison
table in `REPORT.md`. The practitioner table and live progress show median
times in seconds. Runs with at least ten trials include paired bootstrap intervals.

Replay a saved case from the repository root by passing its job JSON and a
new result path to the benchmark worker.

```sh
.venv-rebuild/bin/python tools/benchmark_statevector.py --worker \
  benchmark-results/practitioner-run/cases/24q-f32-maxcut_qaoa-4d-101.json \
  benchmark-results/practitioner-replay.json
```

FP32 state storage alone is 128 MiB at 24 qubits, 512 MiB at 26, and 2 GiB
at 28. Admission checks allow workspace and the larger validation state where
required. Use `--max-state-gib` for an explicit state cap and `--timeout` to
limit each case. `--strict` makes a skip or invalid run fail automation.
The [practitioner benchmark workflow](.github/workflows/practitioner-benchmarks.yml)
runs the small matrix on relevant PRs and main pushes, offers manual larger
sweeps, and uploads reports, fixtures, and worker logs.

The [Apple M4 sweep](benchmark-results/practitioner-m4-2026-12-23/24-26q/REPORT.md)
records 24- and 26-qubit FP32 measurements with four workers and three trials.
The [VQE retest](benchmark-results/practitioner-m4-2026-12-23/26q-vqe-retry/REPORT.md)
records the repeat measurements for the two cases flagged for swap activity.

### Benchmark OpenQASM 3 files

From the repository root with Python and Cargo installed, run the bundled
QAOA ring and rotation circuits in `examples/qasm` at 8, 16 and 22 qubits.
You can also supply individual files or a directory of `.qasm` and `.qasm3`
files. Directory search is nonrecursive. Give each file a distinct name.

```sh
./compare qasm --all-sizes --dry-run
./compare qasm --sizes 24 26 28 --threads 1 2 4 --precisions f32 --trials 3
./compare qasm
./compare qasm --qasm examples/qasm/08-qaoa.qasm examples/qasm/16-qaoa.qasm
./compare qasm --qasm examples/qasm --threads 2 --precisions f32 f64 --trials 9 --wait 30
```

The default comparison uses FP64, 1, 2 and 4 threads, one warmup, six timed trials
and a 4 GiB state limit. Add `--all-sizes` for all 12 bundled files through 28 qubits.
Each backend uses the same requested thread count. Small states may execute serially.
The chart and CSV compare each engine against its lowest requested thread count
for the same file, precision and seed. A flagged baseline leaves scaling ratios blank.
Expand a chart row for median Rust compilation, execution and remaining request
time. The remainder includes allocation, transport and Python work. It is
computed per trial before taking the median.

Trials round up to a multiple of three to balance
engine order. Use `--max-state-gib` to change the cap. The memory check
includes the FP64 reference through 24 qubits. The dry run checks inputs
and memory only. Use `--output DIR` for a new or empty results directory.

Before each case the profiler samples CPU usage for one second. It waits
up to ten seconds by default if host usage reaches 80%, the visible Linux
cgroup v2 reports throttling, or the remaining quota cannot fit the requested
threads. This includes CPU use by other jobs sharing a visible parent quota. It skips busy cases. During a case, throttling or average host use
of at least 80% marks the result contended. The measurement window includes
worker startup and validation. These checks cannot detect all interference.
Rerun any affected files when the machine is quieter. Skipped, contended,
swapped or failed cases give a nonzero exit code.

Open `comparison.html` for median latency bars, or `comparison.csv` for
milliseconds, gate counts, load and paired speedups. A paired speedup is
the median of Aer time divided by Rust time in each trial. Above 1 favors
Rust. The report excludes timings for flagged cases. Raw samples, checks
and CPU counters are in `results.json`. Saved jobs include the QASM source.

The timer covers the backend call through retrieval of up to 16 amplitudes.
Validation compares full states with Qiskit Statevector through 16 qubits,
then checks 256 amplitudes against FP64 Aer through 24 qubits and matching
precision Aer above that. Final measurements are removed. Bind parameters
first and omit mid-circuit measurements, resets and control flow.

The original practitioner command also accepts QASM inputs without the
additional CPU load checks or chart.

```sh
./compare practitioner --qasm first.qasm second.qasm --dry-run
./compare practitioner --qasm first.qasm second.qasm --precisions f32 f64 --trials 6
```

Each file defines its own qubit count and circuit. The benchmark uses
Qiskit's importer and times bound unitary circuits on 1–32 qubits. It drops
terminal measurements to compare the state before readout. Use the
`qiskit-rust --qasm-version 3` simulator command for shot results.

Import and gate decomposition happen before timing. Each saved case JSON
embeds the OpenQASM source and circuit hash, so replay uses the same job
format as the built-in cases. To refresh an existing checkout environment,
run `.venv-rebuild/bin/python -m pip install -r tools/requirements-retry-aer.txt`.

## Compare QBLAS with Aer

The matched statevector harness can interleave the original Rust kernels,
QBLAS scalar, QBLAS SIMD, and Aer on the same circuits. The `dense_local`
case runs connected gates on four low wires to exercise the wide planner.
Random matching and QAOA circuits exercise different wire layouts and gate
structure. The report records the effective ISA, wide block counts, per-trial
times, and amplitude checks.

```sh
cargo build --locked --release --bin statevector
.venv-rebuild/bin/python tools/benchmark_statevector.py --quick --qubits 16 22 \
  --workers 2 --repetitions 12 --families dense_local random_matching qaoa_ring \
  --kernel-backends native qblas_scalar qblas_simd \
  --binary target/release/statevector --output benchmark-results/qblas-comparison
```

For comparison of the prepared kernels with state initialization outside
the timer, use the [standalone QBLAS benchmark](crates/qblas/README.md).
The [QBLAS workflow](.github/workflows/qblas-benchmarks.yml) runs the circuit
comparison on Linux x86-64 and macOS ARM64 and uploads the raw results.

Apple M4 measurements are available for the [two-worker circuit suite](benchmark-results/qblas-m4-2026-12-23/matched-12/REPORT.md),
the [four-worker 22-qubit replay](benchmark-results/qblas-m4-2026-12-23/local-4t/REPORT.md),
and [prepared scalar and NEON kernels](benchmark-results/qblas-m4-2026-12-23/matched-12/prepared-kernels.csv).

## Matched statevector benchmark at 4, 8, 16, 24, and 30 qubits

```sh
./compare statevector --quick --dry-run
./compare statevector --quick
./compare statevector
```

This suite times the public `RustBackend` and Qiskit `AerSimulator` APIs on the
same elementary circuits and saves the exact gates, per-trial samples,
validation results, and a Markdown table. The table uses the median of the
paired Aer/Rust ratios. A ratio above one favors Rust. Rust uses its native
statevector kernels with fusion enabled.

The full suite uses brickwork, random matching, and QAOA-style ring circuits
at depths 4 and 12 with seeds 101, 202, and 303. The quick suite uses depth 4,
seed 101, and three timed pairs. Each request starts a new state and returns
16 amplitudes from a warmed worker. Both backends use one requested CPU
worker at 4 and 8 qubits and four at 16, 24, and 30. `--qubits`, `--precisions`,
and `--families` select subsets, and `--output` sets the report directory.

The 30-qubit default uses FP32, seed 101, and depth 4. An 8 GiB FP32 state
needs 10 GiB of available memory for admission, including headroom. The
runner checks memory before launching a case and before starting each large
request. It records skips and suppresses ratios for 30-qubit runs that cause
system swap. Use a larger-memory host and `--qubits 30 --precisions f64` for
the 16 GiB FP64 state. The 30-qubit cases include cross-engine probe checks
and a validation-only circuit with an exact analytic reference.

## General runtime comparator

Run this from the project directory:

```sh
./compare
```

The launcher uses the installed `.venv-rebuild` environment, builds Rust in release
mode once, and prints one table comparing Rust, Python Qiskit Statevector and
optimized Qiskit Aer. Defaults are 16 and 20 qubits, one and four workers, FP64,
mixed and scrambled-Bell circuits, fusion enabled, one warmup and five measured
requests per engine. Each case runs in an isolated Python worker, sequentially.

The table reports milliseconds. `Py/Rust` and `Aer/Rust` divide the other runtime
by Rust's runtime: above one favors Rust; below one favors the other backend.
There is no minimum speed requirement. Actual runs may differ from the saved
examples because affinity, temperature and unrelated desktop activity are uncontrolled.

## Common comparisons

```sh
./compare --suite --qubits 20
./compare --suite --qubits 20 22 --repetitions 3 --output benchmark-results/matched-suite
./compare --suite --qubits 26 --dry-run
```

The suite runs Rust and Qiskit Aer at matching FP32 and FP64 precision with
four workers by default. Its circuit families cover random entangling
connectivity, scrambled Bell pairs, mixed gates, CX strides, and diagonal
gates. Qiskit Aer is the native simulator called through Python. The pure
Qiskit Statevector path is FP64 and can be requested separately with
`--engines python`. The dry run checks memory admission and lists cases before
allocation. Use `--families`, `--depth`, or `--layers` to narrow a large run or
increase its circuit depth.

Each case saves the exact Rust request under `cases/`. Use that request for
the [macOS profiling workflow](README.md#automated-macos-profiling) once the
timing run finishes.

```sh
# Fast check of the complete pipeline:
./compare --qubits 12 --threads 4 --repetitions 3

# Representative comparison with all three backends:
./compare --qubits 16 20 --threads 4 --repetitions 3

# Equal-precision FP64/FP32 comparison with Aer, plus Python FP64 reference times:
./compare --qubits 20 --threads 1 4 --precisions f64 f32

# Isolate the benefit of fusion on both Rust and Aer:
./compare --qubits 20 --threads 4 --fusion both

# Broader entangling connectivity:
./compare --qubits 20 --families scrambled_bell random_matching

# Controlled-gate and diagonal diagnostics, including target position:
./compare --qubits 20 --families cx_stride diagonal --target high --depth 256

# Explicitly measure CX circuit compression as well:
./compare --qubits 20 --families cx_stride --depth 1000 --optimize-cx

# Use only one Python backend alongside Rust:
./compare --engines python
./compare --engines aer

# Inspect allocations and explicit memory skips without building or native imports:
./compare --qubits 16 20 24 28 --dry-run

# Choose a new output directory, or redisplay its saved table later:
./compare --output benchmark-results/my-comparison
./compare --report benchmark-results/my-comparison/results.json
```

Run `./compare --help` for all controls, including seeds, circuit layers, memory
budget, validation cap and per-case timeout. Existing nonempty output directories
are refused so previous results remain available. Without `--output`, every run
gets a new timestamped directory.

## Follow-up benchmark matrix

Start with the original 20-qubit random-matching case to complete the
three-engine comparison. Keep eight layers, seed 42, FP64, four requested Rust
and Aer workers, fusion enabled, and CX compression disabled. Every backend
gets one warmup and three measured requests. The 20-qubit case checks the full
complex state.

```sh
./compare --qubits 20 --families random_matching --threads 4 --precisions f64 \
  --engines python aer --layers 8 --seed 42 --fusion on --warmup 1 --repetitions 3
```

For a focused Rust/Aer comparison, run random-matching and CX-stride circuits
at 20 and 22 qubits, with fusion on and off. The 20-qubit cases use full-state
validation and the 22-qubit cases use probe validation at the default cap.
The 22-qubit FP64 state is 64 MiB per engine.

```sh
./compare --qubits 20 22 --threads 4 --precisions f64 \
  --families random_matching cx_stride --engines aer --fusion both \
  --depth 64 --layers 8 --seed 42 --warmup 1 --repetitions 3
```

Report the median and sample range for every passing row. The random-matching
case tests a dense state with rotations and entangling gates across the register.
The CX-stride case starts from Bell pairs and then permutes their computational
basis support with CX gates. At 22 qubits, the runner propagates paired and
mismatched Bell indices through the CX sequence to select 33 expected nonzero
and 34 expected zero locations deterministically. The backend comparison then
checks the complex amplitudes at those locations.

### 22-qubit CX compression

Run the CX-stride case with Rust CX compression enabled and full-state
validation. Both engines receive the same source circuit and run in FP64 with
four workers and fusion enabled.

```sh
./compare --qubits 22 --threads 4 --families cx_stride --engines aer \
  --fusion on --optimize-cx --full-check-max-qubits 22 \
  --warmup 1 --repetitions 5
```

The compiler reduced 86 source gates to 26 execution operations. All
4,194,304 amplitudes passed comparison with Aer, with a maximum complex
amplitude error of 2.43e-17. The five measured fresh requests had a 34.76 ms
Rust median (29.02–47.17 ms) and a 46.53 ms Aer median (42.12–77.07 ms).
Aer metadata confirmed fusion was applied. The uncompressed matrix case
recorded medians of 77.82 ms for Rust and 44.24 ms for Aer.

A separate Rust-only sweep compared paired traversal grains of 2,048, 4,096
and 8,192 amplitudes, with two warmups and seven measured samples per binary and
workload. The 8,192 setting had the lowest median gate time on the CX-stride
circuit, while the directed CX cases favored different settings and sample
ranges overlapped. The default remains 4,096 amplitudes.

## Metal FP32 prototype

Metal is an opt-in benchmark on macOS with Xcode. The regular comparison
commands use the portable CPU backend. From the repository root, run the
calibrated 26-qubit MaxCut case against native Rust and QBLAS SIMD.

```sh
./compare metal
```

The launcher prepares the benchmark Python environment and builds the
standalone Metal executable when you select this command. It prints a
summary and saves `REPORT.md`, `results.json`, and the replay requests
in `benchmark-results/metal-<timestamp>/`.

```sh
./compare metal --qubits 12 --trials 3
./compare metal --circuit su4 --qubits 28
./compare metal --help
```

Choose `maxcut`, `ising`, `vqe`, or `su4` with `--circuit`. Use `--output` for
a new or empty results directory. Use `--replay` to run just the saved Metal
request and print its amplitudes as JSON.

```sh
./compare metal --output benchmark-results/metal-maxcut-26q
./compare metal --replay benchmark-results/metal-maxcut-26q/metal-request.json
```

The prototype holds one FP32 state buffer across Metal dispatches and reads
the requested amplitudes at the end. Request timings include allocation,
initialization, gate processing, and probe output. Both builds and Metal
pipeline compilation happen before timing. The practitioner circuits use a
full-state FP64 reference through 14 qubits and 256 deterministic probes at
larger sizes. [Measured speedups and integration notes](METAL_FP32_REPORT.md)

Use `--layers` to increase depth or `--qubits 28` to test a wider state.
The 28-qubit FP32 case uses a 2 GiB buffer and the launcher checks for about
5 GiB of available host memory before running it. It also checks the Metal
buffer limit and recommended working set. Use the outcomes and swap counters
in `results.json` to identify valid timings.

## Python environment

Create the wheel-based environment from a checkout using a Python interpreter
that supports the pinned packages. The reported reconstruction used Python 3.9.6
on ARM64 macOS.

```sh
python3 -m venv .venv-rebuild
.venv-rebuild/bin/python -m pip install -r tools/requirements-retry-aer.txt
```

Use `QISKIT_BENCH_PYTHON=/path/to/python ./compare` to select a different Python
environment. The unified runner records the versions of its installed Qiskit and
Aer packages. The historical source-based tools require a separate checkout at
`vendor/qiskit`. [Historical setup instructions](README.md#set-up-the-historical-qiskit-source-checkout)

## What the times include

The primary comparison uses fresh-state requests. Each engine allocates and
initializes a new state, executes the identical source circuit and returns the
same complex amplitude probes. Rust parsing, worker-pool creation and compilation
are included. Python Statevector initialization, evolution and probe extraction
are included. Aer job handling and fusion are included. Imports, circuit
construction, native process startup, and correctness checks are excluded.

Rust's internal gate timer and compilation timer are also saved as diagnostics.
They are not used in the headline ratios. This avoids comparing a Rust kernel
time against Python's larger request time. JSON request encoding happens before
the Rust request timer; response parsing is included.

Engine order is shuffled deterministically using the seed, then rotated between
trials. All engines run sequentially. Warmup results are discarded. Every engine
gets its own timing samples for each configuration, rather than silently reusing
a Python baseline collected under a different run order.

Python Statevector always uses FP64 with numerical-library threads limited to one.
It is a separate baseline from Aer. Python ratios appear only for FP64 Rust; at
multiple Rust workers those ratios still compare different requested resources.
Aer matches the row's FP64 or FP32 precision and requested workers. Aer has no
FP16 storage mode, so that result is explicitly unsupported and has no speed ratio.
The Workers column is a configured count: small Rust states can use the documented
serial fallback. Its threshold and Aer's confirmed state-update count are saved.

## Optimizations and lessons retained

The runner follows the methods and distinctions in [the original matched Aer
report](AER_25_QUBIT_COMPARISON.md), [the performance report](PERFORMANCE_REPORT.md),
[the fusion diagnostic](FUSION_INSENSITIVE_COMPARISON.md), [the size sweep](SIZE_SWEEP_REPORT.md),
and [the subsequent kernel results](OPTIMIZATION_RESULTS.md).

- Fusion defaults on for both Rust and Aer. Rust automatically uses its structured
  Ry/Rz kernel where eligible, real-coefficient arithmetic, control-aware CX/CZ
  traversal and specialized diagonal kernels. Compilation statistics verify which
  fused blocks were selected.
- CX compression defaults off. Turning it on is labelled separately because it
  reduces executed gate count; it is not a per-gate kernel improvement.
- Aer is forced to CPU statevector simulation, including Clifford CX workloads.
  Truncation is disabled, the zero threshold is zero, and parallel experiments and
  shots are limited to one. Fusion keeps its normal block-size limit. Actual
  state-update workers and fusion metadata are recorded.
- OpenMP limits are set in each isolated worker before importing numerical
  libraries. BLAS and Accelerate limits are one to avoid nested oversubscription.
- Full complex states and norm drift are validated outside timing through 20
  qubits by default. Rust exports binary FP64 values rather than giant JSON states.
  Above the cap, the table explicitly says `probes`, not `full`. Use
  `--full-check-max-qubits` to adjust the cap if memory permits.
- Accuracy uses relative L2 and scaled peak error as well as norm drift, so tiny
  amplitudes cannot pass just because a fixed absolute tolerance is large. It
  preserves global phase and never renormalizes the simulated state. Any failed
  preflight or timed probe check suppresses speed ratios and makes the command fail.
- Memory admission checks the largest FP64 reference buffer, a conservative eight
  times payload estimate for reference/scratch work, live available memory and
  headroom. These are estimates, not reservations. Unsafe cases become explicit
  skips. Timeouts terminate the isolated worker's process group, including Rust.

The mixed circuit is a structured local-gate workload, scrambled Bell preserves
maximal half-cut entanglement by construction, and random matching broadens
connectivity. CX-stride and diagonal circuits are specialized diagnostics. Use
multiple families before making a general performance claim.

## Saved results

Each output directory contains:

| Artifact | Contents |
| --- | --- |
| `REPORT.md` | Side-by-side table and timing interpretation |
| `results.csv` | Median/min/max times, ratios, status and Rust gate/compile diagnostics |
| `results.json` | All raw samples, trial order, accuracy metrics, versions and metadata |
| `cases/*.request.json` | Exact circuits, gates, angles, probes, precision and optimization flags |
| `cases/*.job.json` | Isolated worker configuration |
| `cases/*.result.json` | Worker checkpoints and final per-case results |
| `cases/*.log` | Dependency, backend or timeout diagnostics |

Source, binary, lockfile, harness, circuit and request hashes make the measured
inputs identifiable. Progress is checkpointed after every case and every measured
trial. Errors and skips remain visible, with no fabricated durations. The existing
Git convention ignores new benchmark directories by default. Selected recorded
runs are included in the initial repository snapshot; virtual environments, build
output and the preserved platform-specific executable remain local.

The implementation is [tools/compare_runtimes.py](tools/compare_runtimes.py).
Its correctness and orchestration tests are in
[tools/tests/test_compare_runtimes.py](tools/tests/test_compare_runtimes.py).
Run the whole Python tooling suite in the installed environment with:

```sh
.venv-rebuild/bin/python -B -m unittest discover -s tools/tests -v
```

## General CPU optimization suite

Build the before and after `statevector` binaries in release mode and pass their
paths in baseline-first order. The harness launches a fresh process for every
sample and reverses binary order on alternate rounds.

```sh
python3 tools/benchmark_general_cpu.py /path/to/baseline /path/to/candidate \
  --qubits 16 23 --gates 64 --rounds 3 > benchmark-results/general-cpu.jsonl
```

The default suite crosses four seeded circuit families, two wire layouts, two
state sizes and FP32/FP64. The local layout mixes runs on low wires with
register-wide operations. Use `--families entangling --layouts low-control`
to isolate controlled gates on bit zero. Each row includes gate times, peak
process RSS, compiler statistics and a full-state pass-equivalent estimate.
The byte estimate counts a read and write for each planned operation. Actual
traffic depends on gate sparsity and cache residency.

## Exact saved 26-qubit Rust vs Aer suite

Replay the 29 checked-in workloads plus the two saved long circuits. The long
circuits are regenerated from their original seeds and use the original probe
indices. To run a subset, pass `--cases` with a case-name regex.

```sh
cargo build --release --locked --offline --bin statevector
.venv-rebuild/bin/python tools/benchmark_saved_26q.py \
  --out benchmark-results/26q-rust-vs-aer
```

The full suite takes about 25–30 minutes on the Apple Silicon reference
machine with one trial. It matches FP32 and FP64 independently, uses one CPU
worker for both simulators, and checks sampled amplitudes against Aer FP64.
The timings use fresh states. Fusion is on for full circuits and off for the
phase microbenchmarks. Use `--resume` to continue the same checkpoint or
`--rounds` with a fresh output directory for repeated measurements.

The isolated CX/Z experiment uses the same Rust executable and measures the
effect of rewriting a signed linear block before submitting the circuit. Aer
still receives the original circuit, and the Rust rewrite time is included.
This is a prototype and does not change the production compiler.

```sh
.venv-rebuild/bin/python tools/benchmark_cx_phase_rewrite.py \
  benchmark-results/26q-rust-vs-aer/workloads.json \
  --out benchmark-results/26q-rust-vs-aer/cx-phase-rewrite.json
```

To measure the production rewrite, give both Rust builds and Aer the **same**
workload. Save the pre-change binary before rebuilding the candidate.

```sh
.venv-rebuild/bin/python tools/benchmark_saved_26q.py \
  --baseline-binary target/benchmark-baselines/before-cx-phase \
  --cases '^cx_stride(_phase_512)?$' --rounds 3 \
  --out benchmark-results/26q-production-cx-z
```

The runner also accepts an explicit workload JSON and `--qubits` for other
register sizes. Use `--fp64-only` to repeat an FP64 loss and `--threads 4`
with an OpenMP-enabled Aer build. The runner checks Aer’s reported worker
count before timing a multiworker suite and again on each measured run. Do
not compare a four-worker Rust run to a macOS Aer wheel that reports only one
worker.

### Replay the 700-layer scrambled Bell circuit

The historical 25-qubit comparison used seed 42, 700 layers, and four CPU
workers. Reconstruct the gate list with the same generator. The reconstructed
list has 43,425 gates and 8,412 CX gates. Its first 21,725 gates match the
available 350-layer replay fixture gate for gate. The 700-layer raw artifact
linked from the historical report is absent from the checkout. [Historical
measurements](BENCHMARK_CHECKPOINT.md#what-has-actually-been-measured) ·
[Original generator settings](tools/find_four_minute_circuit.py)

```sh
cargo build --release --locked --offline --bin statevector
run_dir=$(mktemp -d)
PYTHONPATH=tools .venv-rebuild/bin/python -B - "$run_dir/input.json" <<'PY'
import hashlib
import json
import random
import sys
from pathlib import Path
from benchmark_aer import entangled_gates

width = 25
gates = entangled_gates(width, 700, 42, "scrambled_bell")
digest = hashlib.sha256(json.dumps(gates, sort_keys=True).encode()).hexdigest()
assert digest == "cd287d66438c60d800a62a902b2c498fa7cdac76a4e3657119925580432c99da"
probes = sorted({
    0, 1, 1_234_567, (1 << width) - 1,
    *random.Random(42).sample(range(1 << width), 64),
})
workloads = {
    "scrambled_bell_700": {"gates": gates, "probe_indices": probes, "fusion": True},
}
Path(sys.argv[1]).write_text(json.dumps(workloads))
PY
.venv-rebuild/bin/python -B tools/benchmark_saved_26q.py "$run_dir/input.json" \
  --qubits 25 --threads 4 --fp64-only --rounds 1 --out "$run_dir/replay"
echo "$run_dir/replay/results.json"
```

Each FP64 state uses 512 MiB before simulator overhead. The replay enables
fusion on both engines, checks 68 complex amplitudes including the four
historical probes, and checks Aer’s reported worker count. One paired trial
uses a fresh state per engine and takes several minutes. For a comparison
with alternating engine order, set `--rounds 3` and use a new output directory.
The eight-layer prefix passed all 68 checks at four workers on Apple M4
with Aer 0.17.2. Its maximum absolute probe error was `6.70e-19`.

## FP32 Accelerate dense-block experiment

[The standalone example](examples/accelerate_dense.rs) links Apple Accelerate
on Apple silicon with macOS 15 or newer. It does not change the production
simulator. It compares direct complex Rust arithmetic, complex `cgemm`, and
one real `sgemm` using a prepacked representation of each complex matrix.
Rayon controls parallelism and each worker requests single-threaded BLAS.

```sh
cargo test --locked --offline --example accelerate_dense
cargo build --locked --offline --release --example accelerate_dense
target/release/examples/accelerate_dense 24 4 5 1024 4
target/release/examples/accelerate_dense 24 4 3 1024 4 --circuits
```

Arguments are register width, CPU workers, rounds, independent amplitude
groups per tile, and dense blocks per run. Without `--circuits`, the example
measures fixed dense unitaries on contiguous and strided two-, three-, and
four-qubit layouts. The circuit mode also times the production
compiler with fusion and CX optimization enabled. It uses the same source
rotations and CX gates as the hand-grouped wide matrices. Timings include
gathering, BLAS, and writeback, but exclude state preparation and matrix
composition. These are gate-body tests, not full-program speedups.

Three-trial medians for the four-worker 24-qubit FP32 circuit tests on Apple M4.

| Active wires | Layout | Production Rust | Same wide blocks, direct Rust | Wide blocks, real SGEMM |
| --- | --- | ---: | ---: | ---: |
| 3 | Contiguous | 359.13 ms | 104.18 ms | 17.26 ms |
| 3 | Strided | 248.86 ms | 100.83 ms | 28.94 ms |
| 4 | Contiguous | 438.43 ms | 209.69 ms | 16.32 ms |
| 4 | Strided | 366.96 ms | 209.61 ms | 25.72 ms |

All sampled amplitudes passed. The largest relative L2 error versus
production Rust was 4.03e-7. The small full-state test also compares the
dense kernels to independent FP64 results. A separate CPU sample confirms
dispatch through `cblas_sgemm`, but the inner kernel symbols do not identify
whether SME instructions were selected.

[Circuit timings](benchmark-results/accelerate-dense-2026-12-10/24q-4t-circuits.json) ·
[Four-worker kernel timings](benchmark-results/accelerate-dense-2026-12-10/24q-4t-tile1024-final.json) ·
[One-worker kernel timings](benchmark-results/accelerate-dense-2026-12-10/24q-1t-tile1024-final.json)

### Wide fusion on the saved circuits

The [audit tool](tools/audit_wide_fusion.py) walks the 31 exact saved 26-qubit
workloads. It looks for connected 3- or 4-wire blocks with a mixing gate on
every wire. It can move a gate past disjoint operations within a 64-gate
lookahead, but stops at a gate that touches both the block and an outside wire.
The FP32 runner only packs blocks whose highest wire is 15 or lower to
bound the gather layout. The default 8- and 12-gate cutoffs selected 3-wire
blocks on six workloads and no 4-wire blocks. No adjacent-only run met those
cutoffs. The phase-stride circuit had no qualifying wide block.

```sh
python3 -B tools/audit_wide_fusion.py --out /tmp/audit-wide-three.json
python3 -B tools/audit_wide_fusion.py --min-three 65 --min-four 10 --out /tmp/audit-wide-four.json
cargo build --release --locked --offline --features layout-experiment --example accelerate_dense
target/release/examples/accelerate_dense --saved /tmp/audit-wide-three.json 4 3 1024 '!136_layers'
target/release/examples/accelerate_dense --saved /tmp/audit-wide-four.json 4 3 1024 '!136_layers'
```

The experimental runner compares the entire stock circuit against compiled
stock segments plus the selected SGEMM blocks. It times gate execution,
records compilation separately, and checks the saved complex amplitude probes
and whole-state norm. The small integration test checks every amplitude against
unfused FP64 gates. The 4-wire run is a separate, more permissive recipe to test
opportunity at that width. Replacing wide blocks can cut across existing native
fusion, so isolated dense-kernel speedups do not predict the full-circuit times.

Three-trial 26-qubit FP32 medians on Apple M4 with four workers. Ratios above
1 favor wide fusion. A dash means that recipe selected no blocks.

| Saved circuit | Stock / 3-wire | Stock / 4-wire |
| --- | ---: | ---: |
| `diagonal-global` | — | 0.97× |
| `diagonal-local` | 0.91× | — |
| `diagonal-low-control` | 0.96× | 1.01× |
| `mixed-local` | 1.06× | 0.99× |
| `random_matching` | 0.85× | 0.97× |
| `scrambled_bell` | 1.06× | 1.00× |

On `random_matching_136_layers`, a separate one-trial run per recipe went
from 29.19 s to 35.23 s for 3-wire fusion and from 31.57 s to 32.60 s
for 4-wire fusion. Pass `136_layers` as the last argument and use one round
to reproduce those runs.

The same 3-wire screen at 25 qubits returned 0.97× for `random_matching` and
0.92× for `scrambled_bell` in three trials each. The deeper 25-qubit case and
the saved 28-qubit cases were audited for candidates without timing a wide plan.

The results do not justify enabling wide SGEMM in production. The next version
of the planner would need to account for which native fused operations it
replaces, not just count its source gates.

The checked-in audit summaries omit expanded gate recipes. The commands above
regenerate them from the saved workload sources.

[26-qubit 3-wire audit](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/audit-summary.json) ·
[26-qubit 4-wire audit](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/audit-four-wire-summary.json) ·
[3-wire timings](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/three-wire-4t.json) ·
[4-wire timings](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/four-wire-4t.json) ·
[Long 3-wire run](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/long-three-wire-4t.json) ·
[Long 4-wire run](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/long-four-wire-4t.json) ·
[25-qubit audit](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/history-25q-audit-summary.json) ·
[25-qubit timings](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/historical-25q-4t.json) ·
[28-qubit audit](benchmark-results/general-cpu/wide-fusion-saved-2026-12-10/history-28q-audit-summary.json)

## Program API regression checks

The versioned API is tested separately from the ideal gate-only benchmark
suite. Test coverage includes seeded counts at one and four workers,
streamed terminal sampling, conditional execution, a small exact
density-matrix oracle for noisy counts and Pauli estimates, and Aer comparisons
for the Python adapter. Stochastic comparisons check distributions, not
equality with Aer’s random-number sequence.

For noisy trajectories, joint terminal sampling replaced a separate collapse
for each measured qubit when no exact final state is requested. In five
alternating trials on Apple M4, a 16-qubit FP64 circuit with 192 noisy shots
took 1.015 s before and 0.098 s after for 16 terminal bits. The same circuit
with one terminal bit stayed at 0.097–0.098 s. Both pass the same Bell parity
and marginal distribution checks, where applicable. Reproduce the comparison
with a saved pre-change release binary.

```sh
cargo build --release --locked --offline --bin statevector
python3 -B tools/benchmark_noisy_readout.py --baseline-binary /path/to/old/statevector --out /tmp/noisy-readout.json
```

[Noisy terminal timings](benchmark-results/general-cpu/noisy-terminal-2026-12-10/results.json)

A four-worker replay of `mixed-local` and `cx_stride_phase_512` at 26 qubits
compared the legacy gate-only requests before and after the program API
change. All complex probes matched exactly. Five alternating trials per
binary gave FP64 wall-time medians of 0.992 s and 0.928 s for mixed-local,
and 0.683 s and 0.685 s for phase-stride. These are two representative
regression checks, not a full new suite.
[Raw results](benchmark-results/program-v1-regression-2026-12-10/results.json)

## December 11 CPU and Python latency checks

The legacy CLI now skips Rayon pool creation below its existing parallel
threshold. In 240 interleaved warm 12-qubit FP64 comparisons with four
requested workers, median JSONL request time fell from 46.96 µs to 28.04 µs.
The gate timer stayed at 9.58 µs and the probes matched exactly. Across bursts
of 5,000 requests, median system CPU time fell from 448 ms to 10.4 ms. This
measures thread startup and teardown overhead, not a faster gate kernel.
[Legacy latency](benchmark-results/general-cpu/latency-dense-cpu-2026-12-11/legacy-latency.json) ·
[Process counters](benchmark-results/general-cpu/latency-dense-cpu-2026-12-11/process-profile.json)

Rust beat Aer in 18 of 18 matched dense CPU comparisons by median wall time
(1.19× to 4.89×). The screen ran four 24-qubit workloads in FP32 and FP64 at
one and four workers, plus a separate 20-qubit FP64 replay of 136 layers of
random matching. Each case used three order-rotated trials and checked raw
complex probes against Aer FP64. The closest case was 24-qubit mixed-global
FP64 with four workers, at 365 ms for Rust versus 436 ms for Aer. In a separate
replay of the historical 29-qubit FP64, four-worker case, Rust won all three
pairs, with medians of 28.659 s versus 63.350 s for Aer. All 201 complex
probes passed and no new swap-outs occurred during the measured rounds.
[Dense CPU screen](benchmark-results/general-cpu/latency-dense-cpu-2026-12-11/dense-summary.json) ·
[29-qubit follow-up](benchmark-results/general-cpu/29q-random-matching-fp64-4t-2026-12-11/REPORT.md)

Python callers can amortize executable startup with `RustRunner`. For the
same pre-lowered two-qubit Bell request at 64 shots, restarting the worker
took 2.240 ms median versus 0.058 ms using an open worker in 31 alternating
pairs. Seeded counts matched. An eight-circuit bound parameter sweep took
18.188 ms using repeated one-shot calls and 0.455 ms using `run_many`, with
Qiskit lowering alone taking 0.106 ms per sweep. Opening and closing the
worker are excluded from the warm measurements. These are Rust adapter
measurements, not comparisons with Aer. [Runner samples](benchmark-results/qiskit-runner/results.json)

```sh
cargo build --release --locked --offline --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_qiskit_runner.py \
  --output benchmark-results/qiskit-runner/results.json
```

## Public CPU backend workflows

Build a release binary and use the benchmark environment above.

```sh
cargo build --release --locked --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_aer_workflows.py --out /tmp/aer-workflows.json
```

The harness compares a warm `RustBackend` with Aer CPU statevector for terminal
sampling, statevector saves, parameter sweeps, and calibrated delay and feedback.
It uses a shared circuit and seed for each pair, one worker, one warmup, and
alternating measured runs. It checks saved amplitudes and sampled frequencies
before reporting wall-time medians. Use `--cases`, `--bindings`, and `--shots`
to vary the workflow or batch size.

## Ordered shot memory

This replay uses 1,024 shots per request and five order-rotated trials, with
one warmup per configuration. Rust and Aer both use CPU statevector in FP64
under the same thread cap. Timings include Rust JSON round trips or Aer job
submission and result extraction. They exclude process startup, Qiskit
lowering and correctness checks. The benchmark checks the expected outcome
support and marginal, memory histograms, and unchanged seeded counts when
memory is enabled. Repeated Rust requests must also agree in shot order.

| Case | Thread cap | Rust memory (ms) | Aer memory (ms) | Aer / Rust |
| --- | ---: | ---: | ---: | ---: |
| 16 qubits, compact terminal readout | 1 | 0.243 | 1.592 | 6.54× |
| 17 qubits, streamed full readout | 1 | 0.729 | 2.043 | 2.80× |
| 10 qubits, mid-circuit feedback | 1 | 6.702 | 24.375 | 3.64× |
| 16 qubits, compact terminal readout | 4 | 0.270 | 1.485 | 5.49× |
| 17 qubits, streamed full readout | 4 | 0.730 | 1.693 | 2.32× |
| 10 qubits, mid-circuit feedback | 4 | 2.883 | 12.209 | 4.23× |

Without memory, counts matched the `e8f80b0` binary and median times stayed
near baseline. Rust stores memory as packed words and streams the binary
strings without an intermediate JSON tree. Both terminal and trajectory paths
produce the same seeded counts with or without memory. [One-worker samples](benchmark-results/general-cpu/shot-memory-2026-12-11/1t.json) ·
[Four-worker samples](benchmark-results/general-cpu/shot-memory-2026-12-11/4t.json)

```sh
cargo build --release --locked --offline --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_shot_memory.py --out /tmp/shot-memory-1t.json
.venv-rebuild/bin/python -B tools/benchmark_shot_memory.py --threads 4 --out /tmp/shot-memory-4t.json
```

## Shared terminal Pauli sampling

The opt-in `terminal_pauli_sampling` path builds the prefix distribution
once, samples it for each shot, and applies its one- or two-wire Pauli flips
before readout.
It preserves the relative order of noise draws, basis sampling, and readout
draws. Exact seeded bitstrings can differ from the trajectory path because
the basis distribution is sampled in a different order. Counts and shot
memory are both supported. Requests needing quantum trajectory results or
more scratch than allowed fall back to the ordinary path.

These archived median wall times cover 16 qubits, FP64, and 192 shots with
memory, using five rotated trials and one warmup per configuration. Aer
automatic selected stabilizer in the archived run. The current benchmark
runs Aer statevector.

| Worker budget | Rust trajectories | Rust shared | Aer automatic | Aer statevector |
| --- | ---: | ---: | ---: | ---: |
| 1 | 44.914 | 0.607 | 3.660 | 2,017.835 |
| 4 | 14.475 | 0.607 | 3.214 | 908.490 |

The opt-out trajectory counts and shot memory matched the `488da28` binary
exactly. The shared run passed Bell parity, marginal, and memory histogram
checks. [Raw timings](benchmark-results/general-cpu/terminal-pauli-2026-12-11/16q-memory.json)

In a separate 14-qubit, 256-shot, one-worker check, an imported two-qubit
depolarizing error took 0.102 ms with shared sampling versus 1.421 ms with
Aer automatic. Adding an RX gate after the noise made Rust fall back to
trajectories. That case took 17.575 ms in Rust and 88.785 ms in Aer
statevector. [Imported-pair samples](benchmark-results/general-cpu/terminal-pauli-2026-12-11/14q-imported-pair.json)

```sh
cargo build --release --locked --offline --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_terminal_pauli.py --memory --out /tmp/terminal-pauli.json
```

## Multi-term Pauli expectations

Diagonal terms now share one probability read for up to eight terms. Each
term retains its compensated sum and the results are combined in the original
weight order. X/Y terms keep the existing path. This adds no workspace or
state-sized precomputed table.

These are median wall times in milliseconds for a 14-qubit, FP64, 96-shot
circuit with amplitude damping, with five rotated trials per configuration.
Both engines ran on CPU. Aer used statevector and the same thread cap. The
reproducer checks estimates against an independent two-Kraus oracle.

| Workers | Diagonal terms | Previous Rust | Grouped Rust | Aer |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 12.70 | 12.55 | 44.15 |
| 1 | 64 | 254.06 | 45.85 | 214.19 |
| 1 | 96 | 411.08 | 76.68 | 394.31 |
| 4 | 64 | 83.17 | 18.09 | 88.00 |
| 4 | 96 | 108.70 | 19.67 | 86.10 |

A 32-term mixed X/Y/Z control took 133.44 ms before and 131.61 ms after.
All 40 paired seeded Rust results had identical means, standard errors, and
sample counts. [One-worker samples](benchmark-results/general-cpu/pauli-observables-2026-12-11/diagonal-1t.json) ·
[Four-worker samples](benchmark-results/general-cpu/pauli-observables-2026-12-11/diagonal-4t.json) ·
[Mixed control](benchmark-results/general-cpu/pauli-observables-2026-12-11/mixed-1t.json)

```sh
.venv-rebuild/bin/python -B tools/benchmark_pauli_observables.py \
  --terms 1 8 32 64 96 --out /tmp/pauli-observables.json
```

### Remaining feature priorities

- **Positioned saves.** Leading full-register Qiskit `initialize` and the
  bounded Aer Pauli noise importer are now available. Next, support saving
  weighted Pauli expectations at specified circuit points without confusing
  exact state queries with trajectory averages.
- **Archived Aer timings on Clifford circuits.** Aer took 11.48 ms for 128
  shots of a 41-qubit repetition circuit with six measurement and reset rounds
  using its stabilizer engine. A dense FP64 statevector at that width requires
  32 TiB. At 13 qubits and 32 shots, Aer measured 1.19 ms for stabilizer and
  159.30 ms for statevector. [Method samples](benchmark-results/general-cpu/shot-memory-2026-12-11/aer-simulation-methods.jsonl) ·
  [Method reproducer](benchmark-results/general-cpu/shot-memory-2026-12-11/aer_simulation_methods.py)

## Shared prefixes and parallel trajectory shots

[The trajectory benchmark](tools/benchmark_noisy_trajectories.py) runs the
same noisy and dynamic statevector circuits in Rust and Qiskit Aer. It compares
the pre-change binary, checkpointing with gate workers, checkpointing with
shot workers, and the default scheduler. Aer runs on CPU with qubit truncation
disabled and the same precision and worker limit. The harness verifies that
the Aer build supports the requested worker count and records the shot and
state worker counts chosen by Aer. Seeds are paired across modes. Counts and
estimates must agree exactly between Rust modes on the benchmark fixtures,
and both engines must pass their analytical distribution checks.
Wall times include sending and reading the Rust request or running Aer and
reading its result. They exclude process startup, circuit construction, and
one warmup per mode. The old Rust timings use a release build of `7699dfe`.

```sh
cargo build --release --locked --offline --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_noisy_trajectories.py \
  --baseline-binary /path/to/old/statevector --out /tmp/noisy-16q.json
.venv-rebuild/bin/python -B tools/benchmark_noisy_trajectories.py \
  --qubits 20 --shots 64 --cases damping feedback expectation \
  --baseline-binary /path/to/old/statevector --out /tmp/noisy-20q.json
```

Three-trial median wall times on Apple M4 for 16 qubits, FP64, and 192 shots.
The pre-change and new columns for four workers use the same requested CPU budget.

| Workload | Old Rust, 1 worker | New Rust, 1 worker | Old Rust, 4 workers | New Rust, 4 workers | Aer, 4 workers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pauli noise and full readout | 100.9 ms | 41.6 ms | 96.6 ms | 13.6 ms | 574.8 ms |
| Amplitude damping | 138.6 ms | 84.1 ms | 144.7 ms | 24.9 ms | 142.5 ms |
| Mid-circuit feedback and reset | 186.9 ms | 132.9 ms | 192.3 ms | 40.5 ms | 220.3 ms |
| Noisy Pauli expectation | 155.9 ms | 104.2 ms | 170.7 ms | 30.6 ms | 112.2 ms |

In the early-damping case, the first noise event follows one gate, so there is
no checkpoint. With four workers, shot parallelism still reduced wall time
from 213.5 ms to 62.3 ms. Aer took 159.2 ms on the same case.

In the final 20-qubit, 64-shot runs with four workers, the default scheduler
took 157.9 ms for damping, 244.5 ms for feedback, and 195.4 ms for expectation.
Checkpointing with gate workers instead took 491.3 ms, 762.0 ms, and 593.4 ms.
The default used four 16 MiB shot states and one checkpoint. For the 4-qubit,
32-shot early-damping test, the default avoided the pool and took about 0.04 ms
compared with 0.07 ms for forcing shot workers.

At 22 qubits and 24 damping shots, one active trajectory with gate workers
took 747.5 ms. Explicit shot scheduling took 304.4 ms with three shot workers
and a checkpoint. A fourth shot worker would exceed the 256 MiB state budget.
This case stays opt-in because the faster configuration uses the entire state
budget. For comparison, Aer took 1,724.5 ms with its four-worker budget.

[16-qubit raw results](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/16q.json) ·
[Early-damping results](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/16q-early.json) ·
[20-qubit scheduling sweep](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/20q.json) ·
[20-qubit tuned scheduler](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/20q-auto.json) ·
[22-qubit scheduling sweep](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/22q.json) ·
[4-qubit scheduler overhead](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/4q.json)
