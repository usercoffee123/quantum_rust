# Qiskit Functionality Roadmap

This roadmap prioritizes turning the Rust project into a robust Qiskit-compatible
backend and primitive provider. It intentionally does not treat recompiling the
full Terra/Aer ecosystem as an initial target.

## Aer compatibility audit

Small correctness checks at `5fb9a1f` used Qiskit 2.2.3 and Aer 0.17.2.
The archived Apple Silicon screen already shows competitive dense CPU
execution on selected workloads. Prioritize correctness across transpilation,
noise, execution, and results before extending performance coverage.
[Archived CPU comparison](benchmark-results/general-cpu/latency-dense-cpu-2026-12-11/REPORT.md)

1. **Preserve noise through transpilation.** With a deterministic X error on
   `sx`, the circuit `sx(0)`, `rx(-pi/2, 0)`, then measurement returned
   `{"1": 4}` before transpilation and `{"0": 4}` after Rust's target
   translated `sx` into `rx`. Aer retained `{"1": 4}` with `sx` and `rx`
   declared in the noise model's basis. Preserve the configured noisy basis,
   reject unsupported joint readout placements explicitly, and lower direct
   `kraus` instructions. Cover a calibrated `from_backend` workflow with the
   same target, coupling map, and noise model.
   [Rust target](tools/qiskit_rust_backend.py) · [Aer backend configuration](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html#from_backend)
2. **Select methods using the full request and memory budget.** A 25-qubit
   circuit with `ry(0.37, 0)`, `cx(0, 24)`, and terminal measurements failed
   in `automatic` with a 1 MiB state limit and ran with explicit MPS under
   the same limit. A Bell circuit requesting both a statevector and a reduced
   density matrix ran on Aer and failed on Rust because automatic selected
   density-matrix execution. Add pure-state density marginals, check every
   requested output during dispatch, and report why a method was selected.
   [Rust dispatch](src/program/dispatch.rs)
3. **Finish repeated primitive workflows.** Reuse prepared execution for
   SamplerV2 parameter batches. Expose the existing density and trajectory
   expectation paths through EstimatorV2 for noisy circuits. Add classical
   variables and `Store`, loop exits, and conditional or averaged saves for
   dynamic workflows. [Rust primitives](tools/qiskit_rust_primitives.py)
4. **Make jobs and installs dependable.** Isolate lowering failures per
   experiment, add bounded asynchronous execution with cancellation and
   timeouts, and test the minimum and current supported Qiskit and Aer
   versions. Build release wheels for Linux and macOS and smoke-test them
   outside the checkout. [CI workflow](.github/workflows/tests.yml)

## P0 - Supported circuit contract

- [x] Define and document the explicitly supported circuit contract in the README.
  - [x] Quantum gates and instruction families.
  - [x] Classical instructions and expressions.
  - [x] Control-flow operations.
  - [x] Noise operations.
  - [x] Save/result operations.
  - [x] Layout, qubit ordering, and classical register conventions.
- [ ] Add a strict error policy for unsupported circuits:
  - [ ] Never silently change circuit meaning.
  - [ ] Report the unsupported operation and its source location.
  - [ ] Distinguish unsupported by lowering, transpilation, and execution.
- [x] Establish a cross-method parity matrix for supported circuits. Counts and
  memory fixtures exercise all methods with terminal measurements and all
  applicable methods with feedback.
- [x] Document limitations and approximations in the public README and backend options.

## P0 - Circuit lowering and gate coverage

- [x] Add native lowering tests for every supported Qiskit standard gate.
- [ ] Complete common one-qubit gates:
  - [x] P/U1 (adapter lowering with Qiskit Statevector parity tests).
  - [x] U2/U3 (generic Qiskit decomposition; Statevector parity test).
  - [x] SX/SXdg (native adapter lowering with Qiskit Statevector parity tests).
- [x] Complete the current controlled and two-qubit gate coverage:
  - [x] Controlled X/Y/Z/P/RX/RY/RZ/U and SWAP via generic Qiskit decomposition (Statevector parity test).
  - [x] iSWAP, DCX, ECR, RXX/RYY/RZZ, XXPlusYY, XXMinusYY via generic Qiskit decomposition (Statevector parity test).
- [x] Add reliable arbitrary n-qubit `UnitaryGate` handling through validated
  Qiskit synthesis, subject to the selected method and available resources.
- [x] Add native or validated decomposition for:
  - [x] Arbitrary two-qubit unitaries.
  - [x] Three-qubit+ unitaries.
  - [x] Isometry and initialize operations.
- [ ] Audit global-phase handling for every lowering/decomposition path.
- [ ] Audit parameterized gate and parameter-expression handling.
- [x] Verify low/high bit ordering for gates with permuted `qargs`.
- [ ] Verify layout/permutation behavior for full and subsystem state saves.
- [ ] Treat idle wires explicitly:
  - [ ] Sampling/counts behavior.
  - [ ] Full-state save behavior.
  - [ ] State allocation and compaction.

## P0 - Rust circuit/program API

- [x] Complement the JSON program boundary with a typed `Program::new` API and
  a direct Rust execution example in the README.
- [ ] Add a typed Rust circuit representation for:
  - [ ] Gates and arbitrary operators.
  - [ ] Measurements and resets.
  - [ ] Initial states.
  - [ ] Classical expressions.
  - [ ] Control flow.
  - [ ] Save/result requests.
- [ ] Add typed parameter binding and parameter-expression support.
- [ ] Prevalidate:
  - [ ] Qubit and classical indices.
  - [ ] Matrix dimensions and finiteness.
  - [ ] Unitarity where required.
  - [ ] Memory budgets.
- [ ] Publish versioned schemas and compatibility/error guarantees.
- [ ] Reduce JSON/program construction overhead for small circuits and sweeps.

## P0 - Backend correctness and Qiskit/Aer parity

- [ ] Audit [tools/qiskit_rust_backend.py](/Users/computer/Documents/qiskit_rust/tools/qiskit_rust_backend.py) against BackendV2 and Aer semantics.
- [x] Complete count and memory behavior:
  - [x] Repeated and nonconsecutive measurements.
  - [x] Multiple classical registers and aliases.
  - [x] Gaps and register views.
  - [x] Hex and register-formatted count labels.
  - [x] Mid-circuit versus terminal measurement.
- [ ] Add robust job/result behavior:
  - [x] Stable job IDs and status for synchronous jobs.
  - [x] Structured per-experiment execution errors.
  - [ ] Cancellation and async execution contracts.
  - [ ] Timeout/resource failure behavior.
- [ ] Audit `Target` gate entries and transpilation behavior.
- [x] Document and validate the supported Aer option aliases and reject unknown options clearly.
- [ ] Standardize result metadata:
  - [x] Selected and requested method.
  - [ ] Execution mode and trajectory policy.
  - [ ] State/method memory estimates.
  - [x] Seed and shot data.
  - [x] Compilation/execution timing.
- [ ] Add clean-wheel tests on macOS and Linux.
- [x] Verify binary discovery and installed-wheel behavior outside the source
  checkout on macOS ARM64.

## P0 - Dynamic circuits and classical control

- [ ] Audit expression lowering in [tools/qiskit_rust_classical.py](/Users/computer/Documents/qiskit_rust/tools/qiskit_rust_classical.py).
- [ ] Expand supported classical expressions:
  - [ ] Boolean and integer arithmetic.
  - [ ] Comparisons and bit operations.
  - [ ] Register and clbit expressions.
- [ ] Complete control flow:
  - [x] Nested if/switch/for/while.
  - [x] Static loop parameters.
  - [ ] Standalone classical variables.
  - [x] Document unsupported break/continue semantics.
- [x] Validate repeated measurements/reset/feedback ordering.
- [x] Add wide-classical and register-alias tests, including register equality,
  inequality, indexing, and Boolean casts beyond 64 bits.
- [x] Add bounded-loop and resource-exhaustion tests.
- [x] Test dynamic circuits under all applicable simulation methods.

## P1 - Primitive parity

- [x] Provide a documented V2 sampler with named `BitArray` data, parameter
  broadcasting, and backend-supported noisy and dynamic circuits.
- [ ] Extend [tools/qiskit_rust_primitives.py](/Users/computer/Documents/qiskit_rust/tools/qiskit_rust_primitives.py):
  - [ ] Parameter broadcasting.
  - [ ] Multiple observables per circuit.
  - [ ] Permuted observable layouts.
  - [ ] Named registers and classical data.
  - [ ] Noise and dynamic-circuit semantics where supported.
- [ ] Complete RustEstimatorV2 observable coverage:
  - [ ] SparsePauliOp and more general observable containers.
  - [ ] Mixed Pauli terms and phase conventions.
  - [ ] Parameter-shape broadcasting.
- [ ] Separate deterministic unitary caching from stochastic reset/trajectory RNG.
- [x] Document precision (estimate noise) versus amplitude storage precision.
- [x] Export Sampler/Estimator entry points consistently through [tools/__init__.py](/Users/computer/Documents/qiskit_rust/tools/__init__.py).
- [ ] Compare primitive outputs against Aer for ideal, noisy, and dynamic workloads.

## P1 - Noise and channels

- [ ] Extend [tools/qiskit_rust_noise.py](/Users/computer/Documents/qiskit_rust/tools/qiskit_rust_noise.py):
  - [ ] General one- and two-qubit Kraus channels.
  - [ ] Arbitrary supported Kraus arities.
  - [ ] Thermal reset and relaxation.
  - [ ] General readout assignments.
- [ ] Audit Aer `NoiseModel` rule placement and operation matching.
- [ ] Reject unsupported/custom noise explicitly rather than partially dropping semantics.
- [ ] Define which methods support:
  - [ ] Statevector trajectories.
  - [ ] Density matrices.
  - [ ] Stabilizer.
  - [ ] MPS.
- [ ] Add density-matrix parity for arbitrary supported channels.
- [ ] Expand noisy primitive, save, and dynamic-circuit coverage.

## P1 - Simulation methods

- [ ] Stabilizer:
  - [ ] Document exact supported Clifford instruction set.
  - [ ] Expand measurement/reset/feedback coverage.
  - [ ] Validate fallback rules and memory limits.
- [ ] MPS:
  - [ ] Broader nonlocal-gate and layout tests.
  - [ ] Document bond-dimension and truncation semantics.
  - [ ] Improve/fix contraction and state/save behavior.
  - [ ] Report peak and retained memory.
- [ ] Density matrix:
  - [ ] Broaden terminal and mid-circuit support.
  - [ ] Define noise/channel coverage.
  - [ ] Report memory and workspace budgets accurately.
- [ ] Automatic dispatch:
  - [ ] Test shallow line circuits.
  - [ ] Test highly entangled circuits.
  - [ ] Test dynamic circuits.
  - [ ] Test memory-aware fallback.
  - [ ] Make selected method and peak-memory reporting consistent.
- [ ] Complete 700-layer dense replay and document the matched configuration.

## P1 - Saved results and Aer save instructions

- [ ] Audit [tools/qiskit_rust_saves.py](/Users/computer/Documents/qiskit_rust/tools/qiskit_rust_saves.py).
- [ ] Complete state/density/probability/amplitude save parity.
- [ ] Add and test:
  - [x] Save statevector dict and statevector/probability thresholds.
  - [x] Save amplitudes and squared amplitudes by arbitrary index list.
  - [ ] Subsystem probabilities/density matrices.
  - [x] Mid-circuit snapshots for ideal circuits and single trajectories.
  - [ ] Pauli expectation saves.
- [ ] Preserve Aer/Python result types and subtypes.
- [ ] Verify binary statevector transport and result limits.
- [x] Test snapshot labels and duplicate-label behavior.

## P1 - Interchange and compiler integration

- [ ] Support a clearly documented QASM 2 subset and test round trips.
- [ ] Support a clearly documented QASM 3 subset and test round trips.
- [ ] Add QPY import/export or robust delegation to Qiskit.
- [ ] Integrate backend target:
  - [ ] Basis-gate translation.
  - [ ] Coupling-map routing.
  - [ ] Layout/permutation elision.
- [ ] Add simulator-specific optimization passes:
  - [ ] Gate fusion.
  - [ ] Commutation/cancellation.
  - [ ] Idle-wire compaction.
  - [ ] Sparse/specialized gate paths.
- [ ] Keep hardware compiler objectives separate from simulator execution-plan objectives.

## P1 - Quantum information (only if this is intended beyond a backend)

- [ ] Decide the scope: backend/simulator only versus SDK competitor.
- [ ] If SDK scope is retained, prioritize:
  - [ ] Statevector and density-matrix classes.
  - [ ] Operator and channel classes.
  - [ ] Pauli/SparsePauliOp algebra.
  - [ ] Partial trace and subsystem operations.
  - [ ] Fidelity and entanglement helpers.
  - [ ] Stabilizer/Clifford tools.
  - [ ] Random states/unitaries.
- [ ] Prefer Qiskit interoperability/reuse over rewriting the full quantum-information stack.

## P2 - Ecosystem and packaging

- [ ] Complete Linux clean-wheel build/install verification.
- [x] Test macOS ARM64 packaging with a clean wheel install.
- [ ] Test macOS x86-64 packaging.
- [ ] Harden binary discovery and subprocess worker startup.
- [ ] Add a supported Rust library example and stable public API.
- [ ] Decide on supported Python/Qiskit version matrix.
- [ ] Document CPU precision, memory, threads, and method tradeoffs.
- [ ] Add CI matrices for:
  - [ ] Core Rust.
  - [ ] Python adapter/backend.
  - [ ] Primitive parity.
  - [ ] Wheel packaging.
  - [ ] Linux dense benchmarks.
- [ ] Add fuzz/regression tests for malformed JSON/program inputs.

## P2 - GPU and accelerator work

- [ ] Define whether GPU/Metal is in the supported product scope.
- [ ] Stabilize Metal prototype behind an explicit feature/API.
- [ ] Measure CPU versus accelerator including:
  - [ ] Initialization.
  - [ ] Data transfer.
  - [ ] State update.
  - [ ] Shot/result transfer.
- [ ] Match precision and output handling against Aer accelerator runs.
- [ ] Avoid claiming GPU performance from execution-only timings.

## P2 - Performance and validation

- [ ] Expand matched Aer benchmarks to:
  - [ ] Routed MPS circuits.
  - [ ] Higher bond dimensions.
  - [ ] Variational parameter batches.
  - [ ] Calibrated noisy circuits.
  - [ ] More than four CPU workers.
- [ ] Record wall time, setup cost, peak memory, accuracy, and seed agreement.
- [ ] Keep correctness fixtures independent of historical reports.
- [ ] Add a reproducible current-machine benchmark suite rather than relying on archived reports.

## Suggested first implementation tranche

1. Document and test the supported gate/circuit contract.
2. Harden native lowering and arbitrary-unitary/decomposition behavior.
3. Fix BackendV2 counts/register/job/result edge cases.
4. Complete dynamic-classical and save-instruction parity.
5. Complete primitive parameter-broadcast/noise/dynamic coverage.
6. Expand noise and channel support.
7. Only then expand compiler/interchange and quantum-information scope.
