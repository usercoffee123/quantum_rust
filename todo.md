# Simulator roadmap

The CPU simulator now has a Qiskit `BackendV2` integration and an end-to-end workflow comparison with Aer.

Rust provides dense CPU statevectors in FP16, FP32, and FP64, a packed Clifford tableau, and an FP64 matrix product state method. It supports terminal sampling, dynamic circuits, noisy trajectories, and opt-in dense shot branching. The matched Aer 0.17.2 Linux CPU screen favored Rust in all 18 comparisons by **1.22×–2.48×**. The 40-qubit depth-two MPS fixture used bond dimension 2 and took **0.81 ms Rust vs. 20.13 ms Aer**. These are results for the tested workloads. [Program API](src/program.rs) · [Linux results](https://github.com/usercoffee123/quantum_rust/actions/runs/49193863689) · [Sampling benchmark](tools/benchmark_sampling_methods.py)

## Open work

### Current implementation pass

The tested workflows include counts and memory, saved states, prepared
parameter sweeps, calibrated noisy feedback, and exact density-matrix saves.
The clean macOS wheel passed, and the Linux wheel job is ready for CI.
[Public workflow benchmark](tools/benchmark_aer_workflows.py) · [Linux wheel job](.github/workflows/tests.yml)

### 1. Integrate with Qiskit workflows

- [x] Add `RustBackend`, a Qiskit `BackendV2` with a `Target`. Tests cover parameterized and dynamic transpilation, ordered `Job` and `Result` batches, counts and memory, and per-experiment errors. The persistent worker serializes overlapping requests to keep each response with its job. [Backend](tools/qiskit_rust_backend.py) · [Backend tests](tools/tests/test_qiskit_rust_backend.py) · [Concurrent jobs and register views](tools/tests/test_qiskit_rust_backend_registers.py)
- [x] Package the Python adapter and simulator binary in a platform wheel. A clean macOS ARM64 environment with Qiskit 2.2.3 loaded the packaged worker and returned the expected counts and memory from a transpiled circuit. [Installation example](README.md#use-as-a-qiskit-backend)
- [ ] Verify the clean wheel build and install on Linux. The CI job runs the installed simulator outside the source checkout.
- [x] Validate ideal `BackendSamplerV2` and `BackendEstimatorV2` circuits against Aer, including parameter broadcasting, permuted observable layouts, and named classical register data.
- [ ] Extend primitive parity coverage to noisy and dynamic workloads where the result semantics match.
- [x] Measure an eight-circuit parameter sweep on Apple M4, one worker, and 64 shots per circuit. Across 15 rotated trials, including binding, the median was **0.442 ms** through the warm `RustBackend` and **0.706 ms** through Aer. The warm per-request JSONL runner was **0.493 ms** with binding excluded, and a pre-lowered Rust batch was **0.129 ms**. The Rust entry points returned identical seeded counts. [Sweep benchmark](tools/benchmark_qiskit_runner.py)
- [x] Reuse lowering and a prepared native plan for ideal parameter sweeps with native rotations. Check batched binding and snapshot results against Aer, and refresh angle-dependent blocks when needed.
- [x] Support classical expressions over measured bits and registers, wide classical output, static for loops and bounded while loops. Continue using the Qiskit QASM importer for existing workflows. Standalone classical variables and loop jumps remain open.

[Current adapter](tools/qiskit_rust_adapter.py) · [Batch runner](tools/qiskit_rust_runner.py) · [Qiskit custom backend guide](https://quantum.cloud.ibm.com/docs/guides/custom-backend)

### 2. Make simulation method selection automatic

- [x] Add an opt-in `automatic` method that selects stabilizer for eligible Clifford sampling programs within the memory budget and uses statevector otherwise. Report `selected_method` and preserve explicit engine options. The Rust suite covers wide Clifford circuits, nested feedback, dense output requests, and memory-aware fallback to dense compaction. [Selector](src/program/dispatch.rs) · [Tests](tests/automatic.rs)
- [x] Select MPS for eligible terminal circuits using a conservative bond, work and memory estimate. Select shot branching for dynamic circuits with a bounded set of shared histories.
- [x] Add MPS bond limits and a configurable truncation threshold with discarded-weight reporting. Check truncated results against dense references.
- [ ] Test method selection on shallow line circuits, highly entangled circuits, and dynamic circuits. Record the method actually used, peak memory, and observable or sample agreement.

[Current method dispatch](src/program.rs) · [MPS implementation](src/mps.rs) · [Aer method options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html#simulation-method-option)

### 3. Expand noise and observable coverage

- [x] Import calibrated one- and two-qubit gate errors, delay relaxation, and supported readout assignments. Check calibrated feedback against Aer on a circuit transpiled to the same backend target.
- [x] Add a small-circuit density-matrix method for exact noisy expectations and marginals with terminal measurement. The independent noisy Bell oracle and Aer checks cover channel application and reduced density matrices.
- [x] Add Pauli expectations for MPS and stabilizer with dense differential tests and analytic cases above the dense width limit.

[Native channels](src/program/noise.rs) · [Aer noise importer](tools/qiskit_rust_noise.py) · [Density-matrix oracle](tests/program.rs) · [Aer backend noise models](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.NoiseModel.html)

### 4. Measure harder circuits and larger machines

- [x] Recover the historical 25-qubit, 700-layer scrambled Bell workload. The seed-42 reconstruction matches the saved 350-layer prefix gate for gate. The eight-layer, four-worker FP64 smoke passed all 68 amplitude probes with maximum absolute error `6.70e-19`. [Reproduction commands](BENCHMARKING.md#replay-the-700-layer-scrambled-bell-circuit)
- [ ] Complete the full 700-layer replay on current Rust and Aer with matched FP64, CPU workers, and probe outputs.
- [ ] Extend the shared benchmark suite to routed MPS circuits with higher bond dimensions, variational parameter batches, calibrated noisy circuits, and more than four CPU workers. Run matched explicit methods and default configurations, and record wall time, peak memory, accuracy, and setup costs.
- [ ] If GPU or multi-device workloads become a target, measure where Metal overtakes Rust CPU on Apple hardware. For an Aer GPU comparison, match the accelerator hardware, precision, circuit, and output handling. Measure transfer and initialization separately from gate execution.

[Historical 700-layer case](BENCHMARK_CHECKPOINT.md#what-has-actually-been-measured) · [Deep replay notes](timing_results.md#L350) · [Linux replay](.github/workflows/linux-dense-benchmark.yml) · [Metal prototype](tools/benchmark_metal.py) · [Aer GPU options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html#gpu-simulation)

## Completed work and benchmark history

### 1. Compact inactive qubits

The original Rust runner sized its state from the declared quantum register. Aer enables truncation by default and can remove wires irrelevant to the requested output. The matched dense replay sets `enable_truncation=False` to compare execution at the same state width.

A fresh one-worker FP64 diagnostic declared 23 qubits and used five wires, `[0, 3, 8, 15, 22]`. It applies H to the first wire, CX along the chain, RZ(0.31) on wire 8, and measures the five wires in that order into five classical bits. These are nine order-rotated medians after a warmup, with 1,024 shots per request. Rust used a warm worker and pre-lowered requests. All four paths passed the expected GHZ support and marginal checks. Both Rust requests returned the same seeded counts.

| Run | Simulated qubits | FP64 state payload | Median wall time |
| --- | ---: | ---: | ---: |
| Rust, original circuit | 23 | 128 MiB | 31.73 ms |
| Aer, default truncation | 5 | 512 B | 0.60 ms |
| Rust, manually remapped circuit | 5 | 512 B | 0.11 ms |
| Aer, truncation disabled | 23 | 128 MiB | 94.12 ms |

With automatic compaction implemented, a new nine-trial comparison measured **38.49 ms** before and **0.15 ms** after on the same declared 23-qubit request. Rust reduced the state payload from 128 MiB to 512 bytes and returned identical seeded counts. Aer with truncation measured **0.73 ms** in the same comparison.

- [x] Compact untouched wires before allocation for terminal counts and shot memory from zero or basis initial states. Remap quantum wire indices, preserve the classical bit mapping, and account for state memory using the compact width.
- [x] Compare a discontiguous circuit with a nonzero basis input and readout error against its fully used compact equivalent. Check that full-state queries still use the declared layout.
- [x] Add the idle-wire fixture to the benchmark suite with both Aer truncation settings. Run `.venv-rebuild/bin/python -B tools/benchmark_active_wires.py` against a release binary.

[Rust state allocation](src/program.rs#L514) · [Dense replay configuration](tools/benchmark_saved_26q.py#L76) · [Aer truncation and runtime options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html)

### 2. Improve noisy-shot scheduling and measurement

The original automatic trajectory scheduler allowed parallel shots for states up to 16 MiB. A 22-qubit FP64 amplitude-damping replay with 24 shots and a four-worker budget took **766.37 ms** with the original automatic policy and **323.90 ms** with forced shot workers. The modes returned identical seeded Rust results. Aer CPU statevector took **2,562.48 ms** under the same worker cap. These are three order-rotated medians after warmup. The forced policy used three shot workers and one checkpoint within the 256 MiB state budget.

- [x] Replace the fixed state-size cutoff with a policy that considers how many states fit, shot count, and estimated passes for gates, checkpointing, and serial work. The 22-qubit damping replay went from **1,032.70 ms** to **390.42 ms** at four workers, using three shot workers in the new automatic mode. Seeded counts matched in all three rotated trials.
- [x] Combine collapse and reset into one paired update. The 16-qubit, six-round low/high-target fixtures checked seeded agreement. At four workers, the new automatic path took **73.8 ms** and **60.2 ms** versus **184.0 ms** and **186.4 ms** on the pre-roadmap binary. These whole-request figures include scheduling changes. A 16-way chunked reduction experiment regressed the high-target case, so the probability scan keeps paired serial traversal.
- [x] Add interleaved errors, repeated low/high measurements, and mixed Pauli observables to the noisy suite. Adjacent X/Y terms with a common flip mask share amplitude loads. On the mixed 16-qubit fixture with 48 shots, the four-worker median went from **34.2 ms** to **25.7 ms** and seeded estimates matched.
- [x] Add opt-in dense shot branching for measurements, reset, initialization, feedback, Pauli noise, damping and Kraus channels. Preserve seeded counts, ordered memory, and positioned and final estimates. Bound the state arena and replay only the affected groups if the branch frontier exceeds that limit. The benchmark uses a non-Clifford feedback circuit; the regression suite also covers noise, nested feedback, and tight budgets. [Branching executor](src/program/shot_branching.rs) · [Regression tests](tests/shot_branching.rs)

On the 18-qubit non-Clifford feedback fixture, branching reduced median
request time from **1,592.18 ms to 13.49 ms** at 256 shots, using two state
buffers with identical seeded counts and memory. Aer 0.17.2 took
**4,511.72 ms** with ordinary statevector trajectories and **35.45 ms**
in a separate replay with Aer shot branching enabled. A 14-qubit diagnostic
with repeated feedback, amplitude damping, resets, and positioned and final
estimates took **205.65 ms without Rust branching and 5.86 ms with it** at
192 shots. Counts, memory, and estimates matched exactly.
- [x] Reuse the prefix distribution for eligible trailing one- and two-wire Pauli noise. The opt-in path applies sampled X/Y flips during readout and preserves the relative order of noise, basis, and readout draws. Seeded samples can differ from the trajectory path because the basis distribution is sampled in a different order.

[Scheduler](src/program/trajectory.rs#L36) · [Measurement and collapse](src/program/measurement.rs#L66) · [Observable evaluation](src/program/results.rs#L203) · [Replay script](tools/benchmark_noisy_trajectories.py) · [Saved 22-qubit comparison](benchmark-results/general-cpu/noisy-trajectories-2026-12-10/22q.json) · [Shared terminal Pauli timings](BENCHMARKING.md#shared-terminal-pauli-sampling)

### 3. Improve fully dense CPU scaling

The saved matched dense screen favored Rust in all 18 cases. The completed 29-qubit FP64 replay took **28.659 s Rust vs. 63.350 s Aer** at four workers with an 8 GiB state. Rust won all three pairs, all 201 probe checks passed, and the measured rounds recorded zero new swap-outs.

The historical replay used Qiskit 2.2.3 and Aer 0.17.2. The table shows three order-rotated wall-time medians on Apple M4 with matched FP64 precision and CPU state-update workers. Both engines used fusion. All 67 raw complex probes per trial passed without global-phase alignment.

| Workload | Workers | Rust | Aer | Aer / Rust |
| --- | ---: | ---: | ---: | ---: |
| 24-qubit mixed-global | 1 | 534.06 ms | 1,787.17 ms | 3.35× |
| 24-qubit mixed-global | 4 | 332.77 ms | 694.82 ms | 2.09× |
| 20-qubit random matching, 136 layers | 4 | 633.36 ms | 2,443.31 ms | 3.86× |

Rust scaled **1.60×** from one to four workers on mixed-global, while Aer scaled **2.57×**. That Rust plan uses standalone and tiled gates. The 20-qubit random-matching plan already recognizes all **1,360** two-qubit blocks as structured operations. The saved wider SGEMM fusion experiments mostly broke even or regressed on full circuits.

The first fixed-plan experiment compared the current traversal with reduced inner Rayon nesting and four times the partition size. Four-worker FP64 medians were 495.0, 489.5, and 652.2 ms. FP32 medians were 278.0, 289.8, and 266.0 ms. Exact probes and plan statistics matched in four rotated rounds after warmup. The apparent wins were within trial variation. Use random matching to isolate quad traversal, since this mixed-global fixture has zero fused blocks.

- [x] Sweep pair/quad traversal for three wire placements, FP32 and FP64, and one and four workers. Gate and wall timers used the same plan and 67 probes. Reduced nesting helped selected high-stride FP64 quad cases but regressed other cases. Larger partitions also traded gains for regressions. Keep the existing production traversal.
- [x] Audit mixed-local, mixed-global, phase stride, and short and long random matching before changing the fusion cost model. The plan audit reports passes and kernel mix below.
- [x] Replay the same dense workload set on Linux x86-64. Rust was faster in all 18 comparisons, from **1.30× to 2.48×** at one worker and **1.22× to 2.31×** at four workers. All amplitude checks passed. [Linux replay and artifacts](https://github.com/usercoffee123/quantum_rust/actions/runs/49193863689)
- [x] Replay the former 29-qubit FP64 four-worker loss with sufficient memory headroom. The production plan reduced the 605-gate fixture from 262 execution operations in the November plan to 139 in the replay.

[Pair traversal](src/execution.rs#L86) · [Quad traversal](src/fusion.rs#L197) · [Dense replay and reproduction](benchmark-results/general-cpu/latency-dense-cpu-2026-12-11/REPORT.md) · [29-qubit report](benchmark-results/general-cpu/29q-random-matching-fp64-4t-2026-12-11/REPORT.md) · [Wide fusion results](BENCHMARKING.md#wide-fusion-on-the-saved-circuits) · [Aer 0.17.2 AVX2 source](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/src/simulators/statevector/transformer_avx2.hpp)

| Fixture | Source gates | Top-level sweeps | Top-level kernel mix |
| --- | ---: | ---: | --- |
| 24q phase stride | 568 | 33 | 12 H, 20 CX, 1 phase batch |
| 24q mixed-local | 88 | 28 | 24 direct gates, 4 tiled blocks |
| 24q mixed-global | 88 | 66 | 62 direct gates, 4 tiled blocks |
| 24q random matching, 8 layers | 504 | 120 | 24 direct gates, 96 structured quads |
| 20q random matching, 136 layers | 6,820 | 1,307 | 15 direct gates, 33 tiled blocks, 1,259 structured quads |

The sweep count treats one tiled block as one traversal of the register. Each tiled block applies multiple operations per cache tile. Sparse gates can touch only a subset of each sweep.

### 4. Add simulation methods as workloads justify them

Aer’s stabilizer backend ran 128 shots of a 41-qubit repetition circuit with six measurement/reset rounds in **11.48 ms**. A dense FP64 state for that circuit requires **32 TiB**. On the 13-qubit version with 32 shots, Aer stabilizer took **1.19 ms**, compared with **159.30 ms** for Aer statevector.

- [x] Prototype a packed Clifford tableau in Rust with measurement and reset. The 41-qubit, 128-shot, six-round repetition fixture uses 1,992 bytes of tableau storage. Randomized small circuits agree with independent dense evolution and collapse.
- [x] Expose `method="stabilizer"` in the program API and Python adapter. At 128 shots with memory, the 41-qubit fixture took **3.71 ms Rust vs. 11.79 ms Aer** at one worker. The 13-qubit fixture took **0.55 vs. 2.44 ms**. Counts and ordered memory matched the exact syndrome.
- [x] Benchmark the exact density-matrix path against the independent noisy Bell oracle. Aer took **0.77 ms** on the two-qubit fixture and every density-matrix entry agreed within **1e-14**. A production Rust density-matrix backend remains workload-driven. A 12-qubit FP64 density matrix requires 256 MiB before workspace.
- [x] Add the FP64 matrix product state method to the Rust library, JSONL runner, and Qiskit adapter. The tensor chain supports arbitrary one-qubit unitaries, nonlocal CX/CZ, reset, feedback and Pauli noise. It prepares ideal circuits once before repeated Born sampling. Tests compare complex amplitudes against dense simulation and exercise low-depth circuits and nonlocal gates above the dense index-width limit. [MPS implementation](src/mps.rs) · [Regression tests](tests/mps.rs)

In the depth-two line fixture with 256 shots, Rust MPS took **0.45 ms** at
20 qubits and **0.81 ms** at 40 qubits. Aer MPS took **9.81 ms** and **20.13 ms**.
Rust dense took **32.67 ms** at 20 qubits. The 40-qubit Rust chain had maximum
bond dimension 2 and used **7,232 bytes** of state storage. Sampled per-wire
marginals agreed across methods. These are one-worker FP64 medians of five
rounds after warmup on Apple M4. Use
`.venv-rebuild/bin/python -B tools/benchmark_sampling_methods.py` with a release build to replay both
the line and feedback fixtures. [Benchmark harness](tools/benchmark_sampling_methods.py)

[Packed tableau](src/stabilizer.rs) · [Stabilizer tests](tests/stabilizer.rs) · [Aer method samples](benchmark-results/general-cpu/shot-memory-2026-12-11/aer-simulation-methods.jsonl) · [Aer simulation methods](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html#simulation-method-option) · [Density-matrix oracle](tests/program.rs)

### 5. Reduce overhead for small circuits and parameter sweeps

`RustRunner` reuses the subprocess. The saved pre-lowered two-qubit Bell benchmark fell from **2.240 ms cold to 0.058 ms warm** with identical seeded counts. The eight-circuit sweep went from **18.188 to 0.455 ms**, with Qiskit lowering alone taking **0.106 ms** per sweep. These timings compare Rust adapter paths. `run_many` lowers each bound circuit and sends a separate JSON request. `run_programs` batches pre-lowered requests. The worker reuses its last matching Rayon pool and plans each request independently.

- [x] Benchmark overhead and compare a warm eight-circuit sweep with Aer. A focused Rust diagnostic measured **37.79 µs** to create and drop a four-worker pool and **0.04 µs** for a reused executor. Serializing a small Rust result into an in-memory sink took **0.08 µs**. The warm sweep benchmark measured **0.64 ms** through the Rust adapter and **1.09 ms** through an Aer batch. The pre-lowered Rust batch took **0.14 ms**. Run `tools/benchmark_qiskit_runner.py --aer` to reproduce the request comparison.
- [x] Reuse the last matching worker pool per process and add `RustRunner.run_programs` for native batches. Batch responses preserve order and report per-item errors while allowing later items to complete.
- [x] Add a context-managed Python runner and `run_many` for bound circuits. A rejected request leaves later requests usable.
- [x] Skip unused Rayon pools below the legacy CLI parallel threshold. The 12-qubit four-worker request improved from **46.96 to 28.04 µs** median with the gate timer at **9.58 µs**.

[Python runner](tools/qiskit_rust_runner.py) · [Program planning](src/program.rs#L383) · [JSON worker](tools/rust_jsonl.py) · [Recorded latency benchmarks](BENCHMARKING.md#december-11-cpu-and-python-latency-checks)

### 6. Extend dynamic-circuit and noise compatibility

- [x] Add positioned Pauli expectation saves with ensemble statistics. The weighted, permuted-wire Qiskit fixture matched Aer on both sides of the phase gate, returning **0.5** and **−1**.
- [x] Add validated one- and two-qubit Kraus channels. Check finite coefficients and trace preservation, skip zero-probability branches, and test damping against an analytic expectation and two-wire application against an exact permutation.
- [x] Add two-qubit terminal assignment tables and a separate reset-and-prepare instruction for in-circuit initialization. Test correlated readout with remapped wires and partial initialization of an entangled state against Aer.
- [x] Support classical-register equality, nested instruction blocks, branch-local phase, measurement, reset, and noise in branches.
- [x] Return ordered per-shot classical words for terminal sampling and trajectories, with output budgeting and histogram checks.
- [x] Lower leading full-register Qiskit `initialize` directly to the initial-state field.
- [x] Support correlated two-qubit Pauli channels and import the bounded Aer Pauli noise subset using native instruction identity and ordered operands.

[Rust program API](src/program.rs) · [Rust channels](src/program/noise.rs) · [Qiskit adapter](tools/qiskit_rust_adapter.py) · [Aer noise importer](tools/qiskit_rust_noise.py) · [Aer save instructions](https://qiskit.github.io/qiskit-aer/apidocs/circuit.html)

## Verification

The implementation at `25c5cba` passed 106 Rust tests and 79 Python tests. The verification commands were `cargo test --locked --offline --all-features`, `cargo fmt --check`, and `.venv-rebuild/bin/python -B -m unittest discover -s tools/tests` after rebuilding the release binary.

The backend and automatic-dispatch pass passed **109 Rust tests** and
**84 Python tests** with the same commands. The installed macOS ARM64
wheel smoke test also verified that automatic mode reported
`selected_method="stabilizer"` and returned the expected ordered shot memory.
