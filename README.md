# Qiskit Rust simulator

Run quantum circuits on a Rust CPU statevector simulator through Qiskit, a
Rust library, or a persistent JSON worker.

- [Compare OpenQASM 3 files with Aer](#profile-openqasm-3-files)
- [Run a Qiskit circuit](#use-as-a-qiskit-backend) or [use the OpenQASM CLI](#openqasm-command-line)
- [Build from source](#build-and-benchmark-from-the-checkout) and [find the implementation](#code-map)
- [Choose precision](#choose-precision) and [CPU threads](#choose-cpu-threads)
- [Use the Rust API](#run-the-rust-code) or [send program requests](#versioned-program-api)

## Profile OpenQASM 3 files

Run `./compare qasm` to compare native Rust, QBLAS SIMD and Qiskit Aer on
8-, 16- and 22-qubit circuits at 1, 2 and 4 threads. Add `--all-sizes` to
include 24, 26 and 28 qubits. Open `comparison.html` in the printed results
directory for the chart. To use your own files, run
`./compare qasm --qasm path/to/circuits/`.
[Inputs, load checks and output formats](BENCHMARKING.md#benchmark-openqasm-3-files)

## Run the 26-qubit comparison

Open a terminal in the repository root, with `python3` and `cargo` available.

```sh
./compare three-minute
```

The launcher sets up Python dependencies, builds Rust in release mode, and
times native Rust, QBLAS SIMD, and Qiskit Aer CPU on four circuits. It prints
the results table and the path to `REPORT.md`. Allow about 12 minutes on
the tested Apple M4, plus first-run setup.

See the [step-by-step benchmark guide](BENCHMARKING.md#run-the-26-qubit-comparison)
for a quick check, output locations, and how to read the timings.

On macOS with Xcode, opt in to the experimental GPU comparison with
`./compare metal`. The package, default Rust build, and regular comparison
commands use the portable CPU backend. [Run Metal](BENCHMARKING.md#metal-fp32-prototype)

## Use as a Qiskit backend

Install from a Git checkout with Rust and Cargo available.

```sh
python -m pip install .
```

```python
from qiskit import QuantumCircuit
from qiskit_rust import RustBackend

circuit = QuantumCircuit(2, 2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure([0, 1], [0, 1])

with RustBackend(shots=1024, seed_simulator=42) as backend:
    result = backend.run(circuit, memory=True).result()
    print(result.get_counts())
```

`RustBackend.run` accepts bound circuits and Aer-style `parameter_binds` and
returns Qiskit job and result objects. A context-managed backend reuses its
worker across jobs. Ideal sweeps reuse lowering and prepare the Rust plan
once when the circuit's parameterized gates can be expressed as symbolic
rotations, including gates such as `RZZ`. Use ordinary Aer save instructions
to get statevectors, amplitudes, probabilities, reduced density snapshots, and
Pauli expectations. The dictionary forms of statevector
and probability saves honor `zero_threshold`. Compatible workers transfer full
statevector saves as binary complex doubles, counted against `result_limit_bytes`.

Use `backend.sampler()` or `backend.estimator()` to share the same simulator
configuration and worker with a Qiskit V2 primitive. You can also construct
`RustSamplerV2` and `RustEstimatorV2` directly.

The sampler accepts PUBs with parameter arrays and optional per-PUB shot
counts. `backend.sampler()` uses the backend's configured shot count unless
you pass `default_shots`. Each named classical register gets a `BitArray` in
register bit order, including reordered and overlapping views.

```python
with RustBackend(shots=32, seed_simulator=42) as backend:
    sampled = backend.sampler().run([circuit]).result()
    print(sampled[0].data.c.get_counts())
```

Qiskit's `BackendSamplerV2(backend=backend)` also works for ordinary contiguous
classical registers. Use `RustSamplerV2` for arbitrary register views.

The estimator accepts Qiskit V2 estimator PUBs for ideal circuits and evaluates
weighted Pauli expectations directly in Rust. Observable arrays and
parameter arrays broadcast according to the PUB shape. Apply a transpiled
circuit's layout to observables with `SparsePauliOp.apply_layout` before
submission. Estimator `precision` is the standard deviation of seeded Gaussian
noise added to the estimate. Backend `precision` selects amplitude storage.

```python
ideal = QuantumCircuit(1)
ideal.h(0)
with RustBackend() as backend:
    estimate = backend.estimator().run([(ideal, "X")]).result()[0]
    print(estimate.data.evs)
```

The simulator runs statevectors. You can omit `method` or pass
`method="statevector"`. Result metadata reports the execution mode, including
terminal sampling and noisy trajectories. `backend.max_statevector_qubits`
reports the fully active capacity at the configured precision and memory budget.
Pass `num_qubits` to describe a particular register layout.

### Supported circuit contract

The native gate basis is H, X, Y, Z, S, T, RX, RY, RZ, CX, CZ, and unitary
2×2 and 4×4 matrices. Identity and barriers have no state effect. Delays affect state
when a supported noise model supplies delay errors. The adapter uses Qiskit to
decompose other gates and isometries into the selected basis. For an arbitrary
unitary, the first operand is its least-significant matrix-index bit. The
adapter validates the matrix and checks any synthesis against it. Ideal circuits
send two-qubit matrices directly. Inputs with gate-noise models keep the
decomposition used to place noise rules.
Synthesis cost grows with the width of the operator. Bind circuit parameters
before direct adapter calls or pass `parameter_binds` to `RustBackend.run`.

State preparation accepts basis states or amplitudes. Measurements can occur
at the end of a circuit or during execution. Noisy statevector trajectories
support Pauli and one- or two-qubit Kraus channels in FP32 and FP64. Reduced
density snapshots trace out qubits from the statevector at the save point.

Dynamic circuits accept nested `if_else`, `switch_case`, static `for_loop`,
and bounded `while_loop`, including `break` and `continue` in loops. Conditions
can use measured bits, register views, and circuit-local `Bool` and `Uint`
variables. `store` can write a variable, classical register, bit, or indexed
element. Expressions support Boolean operations, unsigned arithmetic,
comparisons, bit operations, shifts, and casts through 64 bits. Wider registers
support equality, inequality, direct indexing, and Boolean conversion. Set
`max_loop_iterations=n` to change the loop limit.

The noise adapter applies one- and two-qubit Aer gate rules to the original
operation and ordered operands, with local rules taking precedence. Set
`noise_model` on the backend before calling `transpile` so its target can use
the model's supported basis gates. Use `optimization_level=0` when simulating
the gate sequence of a circuit already in that basis. The target accepts
`delay` with or without a noise model. The adapter supports calibrated delay
relaxation, independent readout assignments, and eligible joint two-qubit
terminal readout. Readout errors modify the classical value. The quantum state
collapses according to the actual measurement outcome.

The first qubit of a subsystem save is the low bit in its output. Full
statevector and amplitude saves use the circuit's full qubit order and include
idle wires. Count-only and memory-only execution can omit untouched quantum
wires from allocation. Each classical write overwrites the previous value in
its destination slot. Unwritten slots remain zero. Raw Qiskit result counts
and memory use hex with classical slot zero as the low bit. Qiskit formats them
by register when the registers cover contiguous slots in circuit order. For
gaps or aliases, the bitstring retains all slots and `creg_memory_slots`
in the experiment header records each register's view.

Use unique save labels per circuit. Saves can appear inside control-flow blocks.
For trajectory results, `pershot=True` returns the saved values in shot order,
and `conditional=True` groups values by the classical word at the save point.
Probability, squared-amplitude, density-matrix, and Pauli expectation saves
can average across trajectories. A single exact final state after stochastic
operations requires one shot. Use per-shot saves to inspect individual states
from a multi-shot run. The result budget also covers snapshots.

| Workflow | Installed interface exercised by CI |
| --- | --- |
| Parameterized circuits and batched measurements | `RustBackend.run`, `RustSamplerV2` |
| Ideal circuits and Pauli observables | `RustRunner`, `RustEstimatorV2` |
| OpenQASM 2, OpenQASM 3 measurement feedback and loop exits | `qiskit-rust` command |
| A 26-qubit circuit with selected amplitude output | `qiskit-rust` command |

### Backend errors and options

Invalid input and lowering failures raise from `run`. Unsupported circuit
instructions identify their position and name where available. Decomposition
failures identify transpilation as the failing step. A native execution error
marks its experiment unsuccessful and records `metadata["error"]` with the
stage and message. The synchronous job reports `DONE` or `ERROR`, has a stable
job ID, and returns its completed result immediately. Its `cancel()` returns
`False`. Successful experiment metadata includes the requested and selected
method, execution mode, state bytes, precision, worker count, and timings.

Supported Aer aliases include `device="CPU"`, `meas_level=2`,
`precision="double"` or `"single"`, `max_parallel_threads`, `max_memory_mb`,
`statevector_parallel_threshold`, `fusion_enable`, and `shot_branching_enable`.
Pass executor settings directly, for example
`RustBackend(threads=4, memory_limit_bytes=512 << 20, fusion=False)`. You can
use the same keywords in `set_options`, `run`, and the circuit adapter. The
`backend_options` dictionary and Aer aliases still work. Conflicting settings
for the same option in one call raise an error. Per-run settings override the
backend defaults for that run.

Use `run_async` for cancellable jobs. Its `timeout` limits execution in
seconds. The separate `job.result(timeout=...)` limits how long the caller
waits. Each background job owns its worker, so cancellation preserves other
jobs on the same backend.

```python
job = backend.run_async(circuit, shots=1024, timeout=60)
result = job.result(timeout=65)
```

### OpenQASM command line

```sh
qiskit-rust bell.qasm --memory --seed 42
qiskit-rust preparation.qasm --statevector
```

Circuits with measurements default to 1,024 shots. Set `--shots` to override
that count. For OpenQASM 3, pass `--qasm-version 3`. Qiskit's installed importer
determines which source constructs the CLI accepts. Use a `QuantumCircuit` for
standalone `Bool` and `Uint` variables and `store` assignments.

```sh
qiskit-rust large.qasm --qasm-version 3 --precision f32 --estimate-memory --amplitudes 0 1
qiskit-rust large.qasm --qasm-version 3 --precision f32 --memory-limit-mib 512 --amplitudes 0 1 --timeout 180
qiskit-rust preparation.qasm --statevector-output state.bin --result-limit-mib 512
```

`--estimate-memory` prints the dense state size for the declared circuit width
and the final query's result-budget charge without running the circuit.
Count-only CPU circuits may allocate less when they can omit idle wires.
The default state, scratch, and result budgets are 256, 32, and 64 MiB.
Override them with `--memory-limit-mib`, `--workspace-limit-mib`, and
`--result-limit-mib`, respectively. `--amplitudes` returns `[real, imag]` pairs
in the order you request. `--statevector-output` writes interleaved little-endian
float64 real and imaginary values in basis-index order, using 16 bytes per
amplitude at every simulation precision. The response contains the file path,
format, and byte length. The destination must be a new file.

### Opt-in Metal on macOS

CPU is the default. On a Mac with the Apple Command Line Tools, select Metal
with `RustBackend(device="Metal", precision="f32")` or the command below.
The first Metal run builds and caches its worker. Metal accepts ideal bound
circuits starting in the zero state and supports terminal amplitude and
squared-amplitude queries. Use CPU execution for measurement, noise, dynamic
control, and full-state exports.

```sh
qiskit-rust ideal.qasm --qasm-version 3 --device Metal --precision f32 --amplitudes 0 1
```

### CPU wheels

The Tests workflow builds and smoke-tests Python 3.11 CPU wheels on Linux,
macOS, and Windows. Extract the artifact for your platform and pass the wheel's
path to `pip` inside a virtual environment. The wheel includes the native worker.

```sh
python -m pip install path/to/your-wheel.whl
```

## Build and benchmark from the checkout

To run the general runtime comparison, set up the wheel-based environment
from the repository root. The pinned dependencies were tested with Python
3.9.6 on ARM64 macOS.

```sh
python3 -m venv .venv-rebuild
.venv-rebuild/bin/python -m pip install -r tools/requirements-retry-aer.txt
./compare general
```

The runner builds the Rust release binary, compares it with Python Qiskit
Statevector and Qiskit Aer, validates the results, and saves a report, CSV and
raw samples. Use `./compare practitioner --preset smoke` for a short check on
four scalable circuits or `./compare practitioner --qasm circuit.qasm` to
benchmark an OpenQASM 3 file. Run `./compare --help` for all benchmark commands.
See [BENCHMARKING.md](BENCHMARKING.md) for timing, precision, threads and
fusion controls.

The Rust implementation was reconstructed on November 17, 2026 from the surviving
tests and reports. Build and run it with:

```sh
cargo test --locked --all-targets
cargo build --release --locked
cargo run --release --example bell
echo '{"num_qubits":2,"threads":4,"fusion":true,"gates":[{"gate":"h","target":0},{"gate":"cx","control":0,"target":1}]}' | target/release/statevector
```

For the broader precision and worker-count parity suite, use the same Python
environment. If you only need parity, install `tools/requirements-rebuild.txt`.

```sh
.venv-rebuild/bin/python tools/verify_rebuild.py
```

This harness checks all three storage precisions, serial/threaded execution, and optimization
on/off against Qiskit's full state, then benchmarks identical FP64 circuits.
See [the reconstruction results](REBUILD_RESULTS.md) and the
[subsequent kernel optimizations and matched Aer comparison](OPTIMIZATION_RESULTS.md).
A CPU simulator with selectable FP64, FP32, and experimental FP16 storage.
The engine is Rust. Python provides a Qiskit circuit adapter, reference
comparisons, and profiling tools. The unified runner uses installed packages,
while the historical runners require the historical Qiskit source checkout.

Supported: zero-state initialization, H/X/Y/Z/S/T, RX/RY/RZ, CX/CZ, arbitrary finite
2×2 and 4×4 matrices, full probabilities, and norm checks. Qubit zero is the least-significant
amplitude-index bit. Gates update a contiguous buffer in place, using safe Rust.
For `Gate::U2` the first target is the least-significant bit of the matrix's local
basis. The low-level statevector checks finiteness. The program API also checks
unitarity for custom matrices.

The core uses configurable Rayon workers, CX compression, and gate fusion.
The [versioned program API](#versioned-program-api) also supports measurements,
classical control, selected noise channels, typed state queries, and noisy Pauli estimates.

Z, S, T, and RZ use specialized diagonal paths automatically. Z/S operate directly
on stored signs and components, including FP16; T updates only target-one amplitudes;
RZ applies two phase multiplications per pair. `Gate::U` retains the general matrix
implementation as a reference. See [the diagonal optimization results](DIAGONAL_OPTIMIZATION_REPORT.md).

## Code map

For a Qiskit job, follow the request from Python to Rust in this order.

1. [RustBackend](tools/qiskit_rust_backend.py) validates the circuit batch and
   chooses a worker. [Options](tools/qiskit_rust_options.py) resolves per-run
   overrides. [Parameter binding](tools/qiskit_rust_parameters.py) prepares
   sweeps that can share a plan.
2. [The adapter](tools/qiskit_rust_adapter.py) lowers circuits into
   [versioned programs](src/program.rs). [RustRunner](tools/qiskit_rust_runner.py)
   sends them to the [statevector worker](src/bin/statevector.rs).
3. [Compaction](src/program/compaction.rs) removes eligible idle wires.
   [The compiler](src/program/compiler.rs) prepares gates, branches, observations
   and measurements. [The runtime](src/program/runtime.rs) chooses how to
   execute shots and collects their results.
4. [The CPU executor](src/execution.rs) runs gates using the native path or
   [QBLAS](crates/qblas/README.md). [Result queries](src/program/results.rs)
   produce the requested outputs.

For benchmark changes, start with [the launcher](compare).
[The QASM profiler](tools/profile_qasm.py) selects files, checks CPU load and
writes charts. [The shared benchmark suite](tools/benchmark_statevector.py)
plans cases, checks memory, validates outputs and times paired trials.

## Choose precision

Precision refers to each real/imaginary component, not the whole complex amplitude.

| Mode | Storage per complex amplitude | Gate arithmetic | Probability/norm reduction |
|---|---:|---|---|
| `f64` (default) | 16 bytes | FP64 | FP64 |
| `f32` | 8 bytes | FP32 | FP64 |
| `f16` (experimental) | 4 bytes | FP32, rounded to FP16 on writeback | FP64 |

In Rust, select `StateVector64`, `StateVector32`, or `StateVector16` when creating
the state. `StateVector` remains an alias for `StateVector64` for compatibility.
These aliases use one generic implementation specialized at compile time.

```rust
use qiskit_rust::{Gate, StateVector32};

fn main() -> Result<(), qiskit_rust::SimError> {
    let mut state = StateVector32::new(10)?;
    state.apply(&Gate::H { target: 0 })?;
    Ok(())
}
```

For the CLI, add `"precision":"f32"`, `"f64"`, or `"f16"` to the JSON request.
Each request selects a fresh state; this does not convert an already-running state.
The state stays in its selected storage format during execution: FP16 does not
allocate a full-size FP32 shadow buffer. Coefficients are prepared in FP64 then
rounded to the selected arithmetic type before the gate kernel. Exported JSON
amplitudes are promoted to FP64 for transport, outside the timed region.

FP16 is IEEE binary16, not BF16. It loses information on every write, can underflow
small amplitudes, and can accumulate substantial error in deep circuits. Norm drift
is reported without automatic renormalization. FP16 is an accuracy-qualified
experiment, and smaller storage does not guarantee faster execution. Unsupported
precision names are rejected rather than silently falling back.

## Choose CPU threads

`apply` and `apply_all` remain serial. To use a persistent worker pool, create a
`CpuExecutor` and reuse it across states and circuit runs:

```rust
use qiskit_rust::{CpuExecutor, Gate, StateVector32};

fn main() -> Result<(), qiskit_rust::SimError> {
    let executor = CpuExecutor::new(4)?;
    let mut state = StateVector32::new(18)?;
    executor.run(&mut state, &[Gate::H { target: 17 }])?;
    Ok(())
}
```

One thread uses the serial path without a worker pool; zero threads is an error.
By default, states with fewer than 65,536 amplitudes stay serial even when the
executor has multiple workers. This is a provisional scheduling threshold, not
a hardware-independent optimum. `with_parallel_threshold(0)` forces the parallel
path for testing, and a larger threshold can avoid overhead on cheap workloads.

Workers receive disjoint amplitude pairs using safe mutable slices. Low target
bits are grouped into coarse chunks. High target bits split corresponding lower
and upper slices into paired chunks, so even the highest bit can use multiple
workers. CX and CZ traverse active control-one pairs. Gates retain their order
and coefficients, and norm and
probability reductions remain serial FP64. Threaded gate results are tested for
exact agreement with the serial implementation in all three storage modes.

The CLI accepts `"threads":4` and optional `"parallel_threshold":65536`. The default
remains one thread. A request creates an executor outside the timed region and
reuses it for preflight, warmup, and benchmark repetitions. States below the
threshold skip pool creation. The response still reports the requested thread count.

## Run the Rust code

```sh
cargo test --locked
cargo run --example bell
cargo build --release --locked
```

The Rust library can run independently of Python and any external BLAS library. State buffers default to a
256 MiB limit (up to 24 qubits at FP64, 25 at FP32, 26 at FP16); `StateVector::with_memory_limit` allows an
explicit override. Checked dimensions and fallible allocation reject oversized
requests. The budget covers the state buffer, not JSON, probabilities, Qiskit's
scratch memory, or overall resident memory.

## Optional circuit optimization and fusion

Add `"optimize": true` to a CLI request to compile the input once before
preflight, warmups, and timed repetitions. Optimization is disabled by default. Add `"fusion": true` to enable dense
one-/two-qubit fusion independently, or combine both flags.
The response adds `compilation.seconds` and `compilation.stats` (input/output
gate counts, CX-run count, and compressed-run count). The existing `seconds`
samples measure execution of the compiled gates and exclude compilation;
end-to-end request latency includes compilation.

The Rust compiler represents consecutive CX gates as a binary linear map and
uses Gauss-Jordan elimination to synthesize an equivalent, shorter CX sequence.
Within a contiguous CX/Z block, it also tracks the sign of each input basis
state as a parity mask. The compiler uses this signed rewrite only if it is
shorter than compressing the CX runs alone. Any gate other than CX or Z ends
the block. Optional dense fusion runs afterward. The gate-count comparison
does not guarantee faster execution on every circuit.

Library callers can compile once and reuse the immutable circuit:

```rust
use qiskit_rust::{CompiledCircuit, CpuExecutor, Gate, StateVector64};

fn main() -> Result<(), qiskit_rust::SimError> {
    let gates = vec![Gate::Cx { control: 0, target: 1 }; 100];
    let circuit = CompiledCircuit::new(2, &gates)?;
    let executor = CpuExecutor::new(4)?;
    let mut state = StateVector64::new(2)?;
    executor.run_compiled(&mut state, &circuit)?;
    Ok(())
}
```

For fusion, use `CompiledCircuit::with_options(num_qubits, &gates,
CompileOptions { optimize_cx: true, fusion: true })` and execute with
`CpuExecutor::run_compiled`. `CompiledCircuit::new` retains CX compression only.
`gates()` returns the gates after CX compression but before fusion; executing
that slice directly bypasses dense fusion.

The fusion collector groups consecutive gates on at most two qubits, with a
32-gate cap for the generic consecutive path. It can also defer independent
rotations until a controlled gate uses their wires. It uses FP64 composition
without removing global phase.
Generic one-qubit blocks need at least two gates, and generic two-qubit blocks
need at least four. Native 4×4 matrices already use the dense two-qubit kernel.
Fusion can merge consecutive matrices on the same pair across intervening
matrices on disjoint qubits. Scalar blocks without mixing keep their specialized
permutation and diagonal paths.
Two Ry/Rz pairs can use a separable kernel, with a lane permutation if a CX
follows. Independent two-wire groups within a CX run can use an exact
in-place permutation. Long standalone diagonal runs can use one pass with
precomputed phases and CZ parity. FP16 replays the original gates for these
diagonal runs.
The execution paths use disjoint mutable slices and bounded scratch. No
full-state copy or dense full-system operator is built.

The compilation statistics include `execution_operations`, `fused_blocks`, and
`fused_source_gates`; `output_gates` remains the gate count before dense fusion.
Statistics describe the compiled plan. Nonfinite FP64 compositions keep their
source gates. If fused coefficients overflow the selected compute precision,
execution falls back to those source gates. Source-gate validation still occurs
before any state mutation. Nonunitary finite U matrices remain supported.

Fusion changes arithmetic order and removes intermediate storage roundings,
particularly in FP16, so fused results are numerically equivalent within error
budgets rather than bit-identical. Disable fusion for original per-gate rounding.
CX compression alone still preserves the stored amplitudes exactly.

Compilation validates the entire original circuit before rewriting, uses at most
one machine-word bitset per qubit for the binary map, and requires fewer than
`usize::BITS` qubits. Execution rejects a compiled-circuit/state register-width
mismatch before mutation. CX/Z compression only permutes and changes signs
of stored amplitudes, so it introduces no rounding in FP64, FP32, or FP16.

On the saved 25-qubit FP64 CX-heavy workload, native compilation reduced
34,175 gates to 347. Three fresh-state requests had a median latency of 2.469 s,
including compilation (about 0.2 ms), and all 258 probes matched the original
run exactly. This is circuit compression, not a per-gate kernel speedup;
see the [measurement details](benchmark-results/2026-11-12-native-compiler/REPORT.md).

On a separate 25-qubit FP64, four-thread rotation-heavy circuit, fusion alone
reduced median request latency from 5.568 s to 3.288 s (1.69x), including
compilation, with CX compression disabled. See the [fusion implementation and
validation report](benchmark-results/2026-11-12-fusion/REPORT.md).

## Set up the historical Qiskit source checkout

The current repository has a `.gitmodules` declaration and lacks a tracked
submodule entry. To use the historical source-based tools, check out the
revision recorded in the original Aer comparison manually. [Historical Aer report](AER_25_QUBIT_COMPARISON.md)

```sh
git clone https://github.com/Qiskit/qiskit.git vendor/qiskit
git -C vendor/qiskit checkout --detach 9ab2106352f603bf411e1387a758f6d9667c7c1c
python3 -m venv .venv
.venv/bin/python -m pip install -e ./vendor/qiskit
```

Use Python 3.11 or newer, a Rust toolchain meeting the checkout's manifest
minimum, and the platform's native compiler and linker. The editable installation
builds Qiskit's native extension. The legacy comparison script verifies that
imports resolve inside `vendor/qiskit`.

## Historical source-based parity tests

```sh
.venv/bin/python tools/compare_qiskit.py parity
# Select a subset:
.venv/bin/python tools/compare_qiskit.py parity --precisions f32 f16
# Exercise selected worker counts (the default is 1, 2, and 4):
.venv/bin/python tools/compare_qiskit.py parity --threads 1 4
```

The harness builds Rust in release mode and compares every complex amplitude,
probabilities, and norm against `qiskit.quantum_info.Statevector`. It covers empty
states, each supported gate at several bit positions, both control/target orders,
arbitrary complex unitaries, GHZ states, seeded random circuits, and uncompute.
All three modes are compared against a Qiskit FP64 reference, including global phase.
The small-circuit suite uses the following explicit regression budgets; they do not
guarantee accuracy for arbitrary circuit sizes or depths:

| Mode | Amplitude/probability absolute tolerance | Relative tolerance | Norm drift tolerance |
|---|---:|---:|---:|
| FP64 | `1e-11` | `1e-11` | `1e-11` |
| FP32 | `3e-6` | `3e-5` | `1e-5` |
| FP16 | `3e-3` | `2e-2` | `2e-2` |

The harness also reports worst amplitude error, norm drift, minimum normalized
fidelity, and total variation distance of normalized probability distributions.
Normalization is used only to calculate comparison metrics; the simulator's state
is not renormalized.
Rust tests separately check known states, exhaustive small controlled-gate basis
transitions, a dense reference matrix application, inverse rotations, invalid inputs,
and memory bounds. Parity tests need Python; `cargo test` remains standalone.
Precision tests also verify storage sizes, per-mode allocation limits, FP32
coefficient rounding, and FP16 subnormal preservation/underflow.
Parity runs force the parallel threshold to zero for multiworker cases, so small
circuits actually exercise the threaded kernels. A 14-qubit case exercises work
partitioning within large-stride blocks. Rust tests also cover the default fallback,
the default parallel path, all control/target orders, and pair-coverage invariants.

## Performance tests

For a **matched FP64 comparison against optimized Qiskit Aer at 25 qubits**:

```sh
.venv/bin/python -m pip install -r tools/requirements-aer.txt
.venv/bin/python tools/benchmark_aer.py --qubits 25 --layers 8 --threads 1 4 --repetitions 3 --warmup 1
```

This runs two seeded 521-gate circuits: maximally entangled Bell pairs scrambled
within each side of the 12|13 partition, and random unrestricted entangling matchings
with non-Clifford rotations on every qubit. Full states are compared against Aer
outside the timed region; exact reduced-state entropies check entanglement. The
Bell construction preserves 12 ebits across the half partition by construction.
Temporary binary state exports avoid multi-gigabyte JSON and are deleted after
verification.

Primary measurements use equal requested CPU thread counts, FP64 on both engines,
Aer CPU `statevector` mode, default Aer fusion enabled, and equivalent amplitude-probe
output. Fresh-state allocation and initialization are included on both sides.
Rust request timing includes parsing and pool construction; Aer request timing
includes job submission and internal circuit handling. Process startup and circuit
construction are excluded. Trials alternate engine order. Separate worker processes
set OpenMP limits before importing Aer, and the runner asserts Aer's reported
state-update thread count. Fusion-disabled Aer timings are diagnostic only.
Results are checkpointed under `benchmark-results/2026-11-08-aer25/`.
See [measured results and methodology](AER_25_QUBIT_COMPARISON.md): Aer was 1.14–1.68× faster on these matched workloads.

For **every integer qubit count from 4 through 30**, use the memory-aware size sweep:

```sh
python3 tools/benchmark_sizes.py --dry-run
python3 tools/benchmark_sizes.py
# Larger states, with live memory checks, four workers, and Qiskit through 20 qubits:
.venv/bin/python tools/benchmark_sizes.py --max-state-mib 4096 --memory-reserve-mib 1024 --qiskit-check --qiskit-max-qubits 20
# Tests for resource planning and the large-state reference model:
python3 -m unittest discover -s tools/tests -v
```

The default range is 4..30 inclusive, in FP64, FP32, and FP16. The default state
budget is 256 MiB; higher counts are explicit `skipped` records, not fabricated
timings. Increase `--max-state-mib` only for a machine with sufficient memory.
Every case is also limited to a quarter of physical RAM and must leave the specified
headroom in the live available-memory estimate. `--physical-memory-fraction` can
explicitly raise that fraction up to one-half. The available-memory check is an
estimate, not an OS reservation. A 30-qubit state alone needs 16 GiB at FP64, 8 GiB
at FP32, or 4 GiB at FP16. Default safety checks therefore require more RAM than the
state payload. `--dry-run` reports the plan without allocating states.

The circuit prepares every qubit with H, then applies `--depth` mixed gates (default
12) to low, middle, and high target bits. Its remaining qubits stay in a uniform
product state. An independent eight-amplitude FP64 reference predicts selected
global amplitudes at every size, avoiding a second exponential allocation. Error
is scaled relative to the expected peak amplitude, so the check stays meaningful
when amplitudes become tiny. Full norm drift is checked separately. This structured
oracle does not certify arbitrary large circuits or replace broader parity tests.

`--qiskit-check` cross-checks the reduced reference with Qiskit for every size.
`--qiskit-max-qubits 20` additionally measures equivalent full Qiskit state-vector
runs through that count, reusing each FP64 reference timing across Rust modes.
Larger Qiskit references are marked skipped; no Qiskit timing is extrapolated.
Without those options the size sweep requires only Python's standard library and
the Rust toolchain. Qiskit comparisons use its `Statevector`, not Aer.

Results go to `benchmark-results/sizes-4-30.json` and are checkpointed after every
case. They include raw gate-execution samples, process wall time, memory estimates,
accuracy metrics, explicit skips/failures, and peak RSS when supported on macOS.
If native RSS instrumentation is blocked, RSS is null and the measurements still
run. Initialization, pool creation, IPC, norm/probe checks, and export are outside
the gate timer. H preparation is inside it, so the total gate count grows as
`num_qubits + depth`. The default uses four workers, three timed samples, and no
additional configured warmup; the CLI still performs an untimed preflight.
Use `--threads`, `--repetitions`, and `--warmup` to expand the matrix.

The completed [4–30-qubit sweep report](SIZE_SWEEP_REPORT.md) includes all 81 planned
size/precision combinations, the measured 30-qubit FP16 case, resource skips, and
raw timings/CSV data.

The [Qiskit runtime comparison](QISKIT_RUNTIME_COMPARISON.md) pairs those Rust
measurements with equivalent Qiskit FP64 circuits through 25 qubits. To extend the
recorded comparisons under the same memory policy:

```sh
.venv/bin/python tools/compare_size_results.py
```

For the earlier target-position and worker-count sweeps:

```sh
.venv/bin/python tools/compare_qiskit.py bench
# A shorter run:
.venv/bin/python tools/compare_qiskit.py bench --qubits 10 14 18 --depth 32 --repetitions 5 --warmup 1
# Compare storage/accuracy/performance across all modes:
.venv/bin/python tools/compare_qiskit.py bench --precisions f64 f32 f16 --qubits 10 14 --output benchmark-results/precisions.json
# Measure thread scaling in every storage mode:
.venv/bin/python tools/compare_qiskit.py bench --precisions f64 f32 f16 --threads 1 2 4 --qubits 14 18 --depth 32 --repetitions 5 --output benchmark-results/threading.json
```

To compare the specialized diagonal paths with equivalent general matrices in the
same release binary (Python standard library only):

```sh
python3 tools/benchmark_diagonal.py
python3 tools/benchmark_diagonal.py --gates rz --precisions f16 --qubits 20 --threads 1 4
```

This comparison includes identical H preparation and alternates which variant runs
first. It reports whole-sequence speedup and preserves raw timing samples.

Benchmarks use identical circuits. The default is FP64 in both implementations;
`--precisions` selects additional Rust modes against the FP64 Qiskit reference.
Lower-precision timing ratios compare different numerical precision and must be
interpreted alongside recorded error and storage sizes. The sweep stays within
24 qubits to bound the FP64 reference state, even if Rust's storage is smaller.
Benchmarks sweep low,
middle, and high target bits through rotation and mixed controlled-gate workloads.
All qubits are placed in superposition before the measured sequence. The requested
`--depth` counts workload gates; each run also includes `num_qubits` preparation H
gates, and the report records the total. The script sets numerical-library thread
limits to one before importing NumPy/Qiskit. Rust uses the requested `--threads`
counts (default one); the Qiskit reference remains limited to one numerical worker.
Multiworker Rust versus Qiskit ratios are therefore not equal-resource comparisons.
Use the separately recorded Rust speedup over one thread to assess thread scaling.

Each implementation measures gate execution internally. State initialization,
Python circuit construction and `to_instruction`, process startup, JSON transport,
and result serialization are excluded. Rust's validation/dispatch and Qiskit's
instruction interpretation plus internal output/scratch allocation remain timed.
Worker-pool construction is also excluded; dispatch and gate synchronization are timed.
This is a library execution comparison, not a matched low-level kernel benchmark.
Warmups are discarded and the initial Rust/Qiskit execution order alternates between
workloads. Timed samples for the deterministic Qiskit FP64 reference are reused across
Rust precision and worker-count combinations for the same workload. Only one reference
state is retained. Raw samples plus medians/min/max and environment metadata are saved to
`benchmark-results/qiskit.json`. Probe amplitudes and norms are checked for every
benchmark case; run the full parity command as well.
Each result records Rust storage/compute/accumulation precision, state bytes,
Qiskit reference bytes, probe error, norm drift, worker count, scheduling threshold,
and `rust_speedup_over_one_thread` when the same sweep includes a one-thread run.
Source-status scans are bounded; `qiskit_dirty: null` means the dirty-state check
was unavailable, rather than that the checkout was clean. Timing samples are saved
before optional source-status metadata is collected.
Speedups can be below one; no minimum performance is asserted. Set
`--parallel-threshold 0` to measure forced scheduling on smaller states.

See [the full test and performance analysis](PERFORMANCE_REPORT.md) for the November 8,
2026 run, including precision tradeoffs, thread scaling, and the norm-reduction fix.

The printed ratio is Qiskit's median divided by Rust's median. **The baseline is
Qiskit's Python `Statevector`, not Qiskit Aer.** These numbers do not establish
performance against Aer. The harness intentionally has no fragile timing threshold
or pass/fail speed requirement. Hardware and memory effects can change results.

## 28-qubit dense-gate threading sweep

This CPU benchmark used a 2 GiB FP32 statevector on an Apple M4. Each path
prepared the same state with 28 rotations and applied the same eleven dense
four-qubit gates. Each dense gate is a 16×16 complex matrix.

| CPU workers | Production Rust | Direct Rust | Qiskit Aer | Accelerate BLAS | Rust BLAS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.298 | 28.348 | 65.554 | 3.828 | 3.985 |
| 2 | 27.858 | 14.991 | 33.856 | 2.974 | 2.988 |
| 4 | 17.903 | 9.959 | 21.135 | 2.163 | 2.111 |
| 8 | 13.642 | 7.722 | 16.084 | 1.946 | 1.898 |
| 1-to-8 speedup | 3.83× | 3.67× | 4.08× | 1.97× | 2.10× |

- **CPU workers** is the number of threads assigned to state updates for one
  simulation. Each timing cell is one run in elapsed seconds. The last row
  divides the one-worker time by the eight-worker time within each column.
- **Production Rust** is the regular simulator before automatic BLAS dispatch
  was added. It starts from 556 elementary gates, including state preparation,
  and uses its own compiler to fuse and schedule them. Rayon distributes
  amplitude updates across workers. [Production compiler](src/fusion.rs)
- **Direct Rust** is the standalone benchmark's dense kernel. It applies the
  eleven prebuilt matrices with Rust complex arithmetic and uses Rayon to
  distribute independent amplitude groups. [Dense kernel](examples/accelerate_dense.rs)
- **Qiskit Aer** is the CPU statevector simulator in Aer 0.17.2. It applies
  the same prebuilt matrices with OpenMP state-update workers. Aer fusion
  was disabled to preserve the supplied gate boundaries.
- **Accelerate BLAS** applies the prebuilt matrices using Apple's Accelerate
  single-precision matrix multiplication (`cblas_sgemm`).
  [Accelerate benchmark code](examples/accelerate_dense.rs)
- **Rust BLAS** uses the same matrix and tile layout with the `blas_rust`
  library, which selected its Arm SME kernel. In both BLAS columns, Rayon
  distributes tiles and each matrix multiply runs on one worker.
  [Historical BLAS implementation](RUST_BLAS_PLAN.md)

Times include state allocation, preparation, gate execution, and reading
99 amplitude probes. The Aer times also include job dispatch. Matrix
construction and Rust circuit compilation are outside the timer. All paths
passed the probe checks against an FP64 reference.

The former production BLAS dispatcher started from elementary gates and
selected eligible blocks automatically. [Production dispatch results](RUST_BLAS_PLAN.md#original-fp32-dispatch-validation)

## JSON command-line interface

The `statevector` binary accepts one JSON request per line on stdin and emits one
JSON result per line. Complex values are `[real, imaginary]` pairs.

```sh
echo '{"num_qubits":2,"gates":[{"gate":"h","target":0},{"gate":"cx","control":0,"target":1}]}' | target/release/statevector
```

Optional request fields: `precision` (default `"f64"`), `threads` (default one),
`parallel_threshold` (default 65,536 amplitudes), `memory_limit_bytes`, `include_state` (default true),
`probe_indices`, and `benchmark: {"repetitions": 7, "warmup": 2}`. Turn off
`include_state` for large benchmarks to avoid exporting the full state. Responses
include squared norm, optional amplitudes/probabilities, probes, and timing samples.
Invalid requests emit an `error` result and cause a nonzero process exit; subsequent
valid lines are still processed. Unknown JSON fields are rejected.

With the optional `benchmark` object, the CLI resets one allocated state buffer
to the all-zero basis state before each warmup and repetition. The internal
samples measure gate execution, and the response reports the final repetition's
state. The separate `./compare` runner measures fresh-state request latency.

`include_norm: false` omits the full norm scan and returns `norm_sqr: null` for
small-output request benchmarks. The default remains true. Optional
`amplitudes_output` writes interleaved real/imaginary FP64 little-endian values to
the specified file, outside internal benchmark timers. This exports the full
state without JSON expansion; the response records the format and byte count.

### Statevector kernels

The simulator uses in-place Rust kernels for dense one- and two-qubit gates,
diagonal updates, and controlled operations. Fusion can combine small gates
and run compatible updates together in cache-sized tiles. Set `fusion` to
choose whether to use the compiled fusion plan.

Set `kernel_backend` to `"qblas_scalar"` or `"qblas_simd"` in a JSON request
or `RustBackend`. QBLAS prepares small dense matrices in FP32 or FP64. It
estimates whether fusing a contiguous three- or four-wire gate sequence will
save work and applies the selected matrices in place. The native backend is
the default and also handles FP16. See the [QBLAS crate](crates/qblas/README.md)
and [benchmark instructions](BENCHMARKING.md#compare-qblas-with-aer).

```python
with RustBackend(precision="f32", kernel_backend="qblas_simd", fusion=True) as backend:
    result = backend.run(circuit).result()
```

`kernel_backend` in the response reports the selected implementation.
`qblas_wide_blocks` counts applied three- and four-wire matrices, including
applications in repeated or sampled execution. The OpenQASM command accepts
the same selection through `--kernel-backend`.

Saved requests with `blas_backend` set to `"auto"` or `"native"` run the native
kernels. In a legacy `gates` request, an explicit `"auto"` still enables
fusion when `fusion` is omitted. For requests that explicitly selected
`"rust_blas"`, remove `blas_backend` and set `fusion` to `true`.

Rust callers can set `CompileOptions::fusion` in place of
`CpuExecutor::with_blas_backend`. The removal also drops `blas_backend` and
`blas_blocks` from response metadata. Legacy JSON reports fusion counts in
`compilation.stats`.

## Versioned program API

The original `gates` requests still work. To use classical bits, shots,
noise, or labeled results, send `schema_version: 1` with ordered
`instructions`. The optional `method` field accepts `"statevector"`.

```json
{
  "schema_version": 1,
  "num_qubits": 2,
  "num_clbits": 2,
  "shots": 1024,
  "seed": 42,
  "instructions": [
    {"op": "gate", "gate": {"gate": "h", "target": 0}},
    {"op": "gate", "gate": {"gate": "cx", "control": 0, "target": 1}},
    {"op": "measure", "qubit": 0, "bit": 0},
    {"op": "measure", "qubit": 1, "bit": 1}
  ]
}
```

Rust callers can build the same program with typed instructions, queries, and
results. `Program::new` supplies the version-1 defaults. `Program::run`
validates the program through the same execution path as the CLI. Use
`run_with_pools` to reuse worker pools or `run_parameter_sweep` with typed
`ParameterBinding` rows for numeric rotation sweeps.

```rust
use qiskit_rust::{Gate, program::{Instruction, Program}};

fn main() -> Result<(), qiskit_rust::SimError> {
    let mut program = Program::new(1, 1, vec![
        Instruction::Gate { gate: Gate::X { target: 0 } },
        Instruction::Measure { qubit: 0, bit: 0 },
    ]);
    program.shots = Some(4);
    let output = program.run()?;
    assert_eq!(output.counts.unwrap()["1"], 4);
    Ok(())
}
```

The result has seeded `counts`, using fixed-width bitstrings with classical
bit zero on the right. The default seed is zero. If the measurements are all
at the end and there is no state-changing noise or classical control, Rust
evolves the circuit once and samples without changing the final state.
Set `"memory": true` to also return one final classical bitstring per shot,
in shot order, including with parallel execution. Repeated writes to one bit
leave its last value. The memory histogram matches `counts` and enabling it
does not change the sampled values. Shot memory requires a measurement and
is charged to `result_limit_bytes` before allocating its buffer.
`workspace_limit_bytes` (default 32 MiB) bounds scratch for terminal
sampling and parallel shot result batches. Full readouts can stream over the
state without a second state-sized probability table. On noisy or dynamic circuits, each trajectory
samples the terminal measurements together, preserving entangled bit
correlations. Mid-circuit measurements still collapse the state, as do
terminal measurements when a single dynamic shot requests exact final results.
The joint sampler is reproducible at a fixed seed across worker counts, but
does not use the same random draws as earlier versions that collapsed each bit.

For gate-only programs followed by terminal measurements, the simulator can
compact untouched quantum wires before allocation when the input is zero or a
basis state and the output is counts or shot memory. The response reports the
declared width as `num_qubits` and the actual allocation as `state_bytes`.

- A measurement takes a qubit and destination bit. `{"op":"reset","qubit":0}`
  resets one qubit by measuring it internally. An `if_else` compares
  `(classical_word & mask) == value`. Use `"mask":5,"value":4` to require bit 2
  to be one and bit 0 to be zero. `then_instructions` and optional
  `else_instructions` can include gates, measurement, reset, channels, and
  snapshots, and nested conditionals (up to 32 levels). Optional
  `then_phase` and `else_phase` apply at the end of the selected branch.
  Version-1 gate-only `if` requests with `bit`, Boolean `value`, `then_gates`,
  and optional `else_gates` remain supported.
- A `channel` instruction wraps `{"kind":"pauli","target":0,"x":0.01}`,
  `pauli_pair`, `amplitude_damping`, or `phase_damping`. Damping takes `target` and
  `gamma`. Pauli errors take `x`, `y`, and `z` probabilities, with remaining
  probability assigned to identity. For a correlated error, use
  `{"kind":"pauli_pair","targets":[2,0],"terms":[{"pauli":"II","probability":0.9},{"pauli":"IX","probability":0.1}]}`.
  The rightmost Pauli acts on the first target, so `IX` applies X to qubit 2
  here. The pair draws once from the joint distribution, whose explicit
  probabilities must sum to one. Noisy trajectories use FP32 or FP64
  storage. An optional `readout_errors` array takes `qubit`, `p_1_given_0`,
  and `p_0_given_1` for each affected qubit. Readout errors change the
  reported classical bit, not the state collapse.
- Use `{"kind":"kraus","targets":[...],"operators":[...]}` for a
  trace-preserving channel on one or two ordered qubits. Each operator is a
  square matrix of `[real, imag]` values. The first target is the low
  matrix-index bit. Rust calculates branch probabilities and normalized
  amplitudes in FP64 and stores the sampled state at the requested precision.
- For joint terminal readout, set `correlated_readout` to a list of
  `{"qubits":[q0,q1],"probabilities":[...]}` groups. Each 4×4 table maps a
  true row to a reported column, with `q0` in the low bit. Each group
  requires two uniquely measured qubits and exclusive classical destinations.
  Individual readout errors can still apply to other qubits.
- To set `initial_state`, use `{"kind":"basis","index":1}` or
  `{"kind":"amplitudes","values":[[0,0],[1,0]]}`. Custom amplitudes are
  validated for finite values, length, and unit norm. Versioned programs
  require unitary ordinary gates. Legacy `Gate::U` behavior is unchanged.
  An in-circuit `{"op":"initialize","targets":[...],"state":{...}}`
  resets the specified qubits, then prepares a zero, basis, or amplitude
  state on those wires. The first target is the low bit of the local state.
- A final `results` entry has a `label` and a `query`. A `save` instruction
  uses the same fields to take an intermediate snapshot. Queries include
  `statevector`, `amplitudes` with `indices`, `norm_squared`,
  `amplitudes_squared` with `indices`, `probabilities` with ordered `qubits`,
  `density_matrix` with optional ordered `qubits`, and `expectation` with Pauli
  `terms`. For example, `{"kind":"expectation","terms":[{"pauli":"ZI","weight":2}]}`
  asks for twice the Z expectation on qubit one of a two-qubit register.
  The first requested qubit is the low output bit for subset probabilities.
  Output is bounded by `result_limit_bytes` (default 64 MiB). A final query
  `{"kind":"statevector_file","path":"state.bin"}` writes a binary statevector
  to a new file. A `save_sampled` instruction accepts `conditional`, `per_shot`,
  and `average` flags alongside its `label` and `query`.
- An `estimates` entry such as `{"label":"energy","terms":[{"pauli":"ZI","weight":2}]}`
  requests a weighted Pauli expectation averaged across trajectories. It takes
  `shots` but needs no measurements. The estimate sees the state before trailing
  measurements and after any mid-circuit measurement, feedback, or noise.
  Each label returns `mean`, `samples`, and `standard_error`. The error is the
  sample standard deviation of the per-trajectory expectations divided by
  `sqrt(shots)`, and is `null` for a single shot. It does not include the extra
  uncertainty of measuring each Pauli experimentally. Without trajectory
  variation, an ideal program evaluates once and returns zero error for two
  or more shots.
  A top-level `save_estimate` instruction with the same `label` and `terms`
  reports ensemble statistics at its position in the circuit.

Use `shots` for measurement, reset, classical control, channels, or estimates.
Omit it when none apply. Dynamic multi-shot requests can return counts,
estimates, and sampled snapshots. Use one shot for exact final results. For an ideal
circuit sampled once at the end, exact results describe the state before
measurement. Fusion and CX compression are on by default for this API, with
no fusion across measurement, reset, classical control, noise, or snapshot
boundaries. Positioned estimates and in-circuit initialization also mark
execution boundaries.

Multi-shot trajectories can reuse a checkpoint of the leading gate block.
Rust does this when there are at least four shots, at least four gates left in
that block after gate rewrites, and room for another state vector. Set
`trajectory_checkpoint: false` to replay the whole circuit on each shot.

Set `"shot_branching":true` to share dense statevectors across shots
through successive measurements, resets, noise, and classical feedback.
When shots take different outcomes, the executor divides them into branches
and carries each group through the rest of the circuit. Shot memory and
ensemble estimates preserve the ordinary trajectory runner's seeded
results and shot order. The state and workspace budgets limit concurrent
branches and in-flight shots. If the branch limit is reached, the affected
group replays from its original seeds. The `trajectory` response reports
`branch_splits` and `replayed_shots` when branching runs. In Python, pass
`backend_options={"shot_branching": True}`.

`trajectory_parallelism` defaults to `"auto"`. It weighs independent shot
workers against gate workers using the shot count, available state and
workspace budgets, and estimated state passes for gates, checkpointing, and
serial work such as measurement. Use `"state"` to run one trajectory at a time
and let gates use the thread pool, or `"shots"` to prefer independent shot
workers. `memory_limit_bytes` caps total state storage, including any
checkpoint, so fewer shot workers may run than requested. `workspace_limit_bytes`
also limits the number of in-flight result rows. The optional `trajectory`
output reports `checkpoint`, `shot_workers`, and `state_buffers`, while
`state_bytes` still describes one state vector. Shot seeds and estimate
aggregation follow the original shot order.

`terminal_pauli_sampling: true` reuses a single sampling distribution when
an ideal prefix is followed only by Pauli channels and terminal measurements.
Counts and shot memory both work. If the circuit needs quantum results,
non-Pauli trajectories, or more sampling workspace than allowed, it falls
back to ordinary trajectories. The option is off by default because enabling
it can change the exact outcomes for an existing seed, even though it samples
the same distribution. With it enabled, a fixed seed and sampler are still
reproducible across worker counts.

The [Qiskit adapter](tools/qiskit_rust_adapter.py) lowers bound
`QuantumCircuit` objects to this program format and formats counts by
classical register. For a QASM 2 circuit with measurements, run:

```sh
cargo build --release --locked --offline
.venv-rebuild/bin/python -B tools/qiskit_rust_adapter.py bell.qasm --shots 1024 --seed 42
```

The adapter delegates gate decomposition and OpenQASM parsing to Qiskit.
It supports classical-bit and register equality in Qiskit's `if_test` and
OpenQASM 2 `if(c==value)`. The [circuit contract](#supported-circuit-contract)
lists the supported classical expressions and control-flow instructions.
For QASM 3, pass `--qasm-version 3`. The checkout requirements include the importer.
Python callers can use `simulate(circuit, shots=1024, seed=42)`, or use
`to_program(circuit)` to edit the native instructions before running them.
The first nontrivial circuit operation can be a full-register Qiskit
`initialize` with an integer, binary label, or amplitude vector. The adapter
maps operand order to the native initial state without decomposing it into
gates. Partial and later initialization lower to a reset-and-prepare
instruction. Text labels use `0`, `1`, `+`, `-`, `r`, and `l`.
Pass `memory=True` (or `--memory` on the adapter CLI) for shot memory. When
classical registers unambiguously cover the bits, the adapter groups memory
strings the same way it groups counts.
Both functions accept `estimates=[{"label": "z", "terms": [{"pauli": "Z"}]}]`
for a one-qubit circuit.
Qiskit Aer unconditional average Pauli save instructions lower to
positioned estimates. Pass explicit joint readout tables through `correlated_readout`.
Pass trajectory options through `backend_options`.
Adapter gate-noise rules name the lowered gates and insert channels before
Rust optimization, including in conditional branches. Use `noise_model=...`
for the Aer noise subset described in the [circuit contract](#supported-circuit-contract).
Use one noise interface per circuit.
For sweeps, reuse one
worker across bound circuits instead of launching a process for each call.

```python
from tools.qiskit_rust_runner import RustRunner

with RustRunner() as runner:
    outputs = list(runner.run_many(bound_circuits, shots=1024, seed=42))
```

Each circuit starts with a fresh quantum state, and the worker reuses its last
matching Rayon thread pool. `run_many` is lazy and preserves
input order. When iterating manually, catch `RustRequestError` around `next()`
to continue after a rejected request. For pre-lowered native requests,
`runner.run_programs(programs)` sends one batch and returns an ordered list
containing either a result or a `RustRequestError` for each item. The JSONL
worker accepts an array and emits one response line per item. The one-shot `simulate` function is
still available. Rust callers can also deserialize `qiskit_rust::program::Program`
and call `run()` directly.

A [350-layer highly entangled workload](FOUR_MINUTE_CIRCUIT.md) measured 4 min 5 sec in Rust at 25 qubits, FP64, four threads.

Doubling to [700 layers](DEEP_CIRCUIT_COMPARISON.md) measured 7:55 in Rust and 4:56 in Aer, with the same 25 qubits, FP64, and four threads.

See the [benchmark checkpoint](BENCHMARK_CHECKPOINT.md) and [fusion-insensitive CX comparison](FUSION_INSENSITIVE_COMPARISON.md) for the current status and a controlled fusion diagnostic.

The [scaled fusion-insensitive workload](LONG_FUSION_INSENSITIVE_COMPARISON.md) measured 4:10 in Rust, 4:32 in Aer with fusion/audit enabled, and 4:22 in the fusion-disabled control.

[CPU and cache profiling](RUST_CPU_CACHE_PROFILE.md) identifies the CX traversal hotspot, hardware L1D event ratios, and measured state-size/target effects.

## Automated macOS profiling

Use the Instruments wrapper to profile a saved comparison case or CLI request.
Start with a dry run to confirm the case and capture settings.

```sh
./compare --suite --qubits 20 --layers 256 --families random_matching \
  --output benchmark-results/profile-input

python3 tools/profile_rust_macos.py --benchmark-run benchmark-results/profile-input \
  --case-id 20q-random_matching-f64-4t-fusion-1 --dry-run

python3 tools/profile_rust_macos.py --benchmark-run benchmark-results/profile-input \
  --case-id 20q-random_matching-f64-4t-fusion-1 \
  --output benchmark-results/profile-20q-f64
```

Use the matching FP32 case ID to compare profiles across precisions. A positional
request JSON path also works. The profiler verifies the saved request hash when
selecting a case from a comparison directory.

Requires macOS and full Xcode with Instruments. `rustfilt`, when installed, makes
Rust names readable; otherwise raw symbols remain available. The script builds
release code with optimization level 3, full debug information and frame pointers
in `target/profiling`, leaving the regular benchmark binary untouched. It refuses
to record while another `statevector` worker is active unless explicitly passed
`--allow-concurrent`. Do not use that override for performance comparisons.

Default captures are a 20-second Time Profiler window and separate two-second
CPU-bottleneck, L1 data-cache, data-TLB and instruction-TLB windows.
`--counters` selects modes. `--time-seconds`, `--counter-seconds` and
`--skip-seconds` control the capture windows and
startup exclusion. The script checks the actual selected hardware counting mode
in the exported trace before interpreting its events. Unsupported counters remain
explicit in the counter availability table. Captures stop at the recording limit
or when the request finishes. Use a deep enough circuit to leave useful samples
after the startup cutoff.

Each output directory contains `REPORT.md`, exclusive/inclusive function rankings,
source-line hotspots, thread/P-core/E-core distributions, a hoverable
`flamegraph.svg`, folded stacks, vendor counter summaries and event ratios, raw
Instruments traces, compressed XML, hashes, commands, and memory/thermal context.
Optional disassembly supports checking vectorization and hot-loop instructions.
Counter captures can grow quickly: durations are capped at five seconds, disk
headroom is checked, and existing capture directories are not overwritten.

For offline analysis of existing exports, without building or executing Rust:

```sh
python3 tools/profile_rust_macos.py --analyze-only benchmark-results/profile-20q-f64
python3 -m unittest discover -s tools/tests -p 'test_profile_rust_macos.py' -v
```

The effective profiling request preserves precision, threads, gates, fusion and
CX-compression settings, but suppresses full-state/norm output, removes binary
export paths and disables repeated benchmark requests. The output directory
contains the effective request and records hashes for both versions. CPU samples describe running CPU time,
not wall-time waits; speculative L1 miss/uop ratios are not DRAM miss rates or
stall-time percentages. Use uninstrumented timing runs to validate optimizations.

When circuit fusion is enabled, eligible two-qubit blocks with one Ry followed by one Rz on each wire automatically use the structured arithmetic kernel. Other blocks use the general dense kernel. No additional build feature is required.
