# Remaining work

Reviewed against `d33a1e4`. Start with the shared-machine reruns and the
backend correctness checks. See the [code map](README.md#code-map) for
implementation entry points and the [supported circuit contract](README.md#supported-circuit-contract)
for current behavior.

## P0 — Finish the Rust vs Aer comparison

- [ ] Rerun the nine skipped or throttled cases from the post-cleanup FP32
  check. Seven of the sixteen cases passed without contention. Each row
  below lists only the thread counts that need another run.

  | OpenQASM 3 file | Requested CPU threads |
  | --- | --- |
  | `08-qaoa.qasm` | 1 |
  | `16-qaoa.qasm` | 2 |
  | `22-qaoa.qasm` | 1, 2 |
  | `22-rotations.qasm` | 2 |
  | `24-qaoa.qasm` | 1, 2 |
  | `24-rotations.qasm` | 1, 2 |

  Run one file at a time when the shared machine has capacity. For example,

  ```sh
  ./compare qasm --qasm examples/qasm/22-qaoa.qasm --threads 1 2 \
    --precisions f32 --seeds 101 --trials 3 --wait 30
  ```

- [ ] Complete four-thread verification at 8, 16, 22 and 24 qubits on the
  cleaned-up release. At 26 and 28 qubits, collect one-, two- and four-thread
  results. The original four-thread run flagged 26-qubit rotations and both
  28-qubit circuits for CPU throttling.
- [ ] Publish a comparison using matching circuit hashes, seeds, precision,
  binary and harness versions. Count only passed cases. Leave scaling blank
  when the baseline was skipped or contended. Keep the original and
  post-cleanup reports separate. Follow the [timing and validation guide](BENCHMARKING.md#benchmark-openqasm-3-files).

## P0 — Correctness and failure handling

- [ ] Isolate circuit lowering failures in mixed batches. Test a valid circuit
  on either side of an unsupported instruction. Preserve order and identify
  the circuit, instruction and failure stage in each error.
- [ ] Stress overlapping asynchronous jobs, cancellation, timeout and worker
  failure. Verify that surviving jobs retain their results and that a shared
  worker remains usable. Decide how to bound concurrent worker creation.
- [ ] Audit global phase, parameter expressions, idle wires and permuted
  layouts across direct lowering, transpilation and prepared sweeps. Compare
  full states and ordered subsystem saves against Qiskit.
- [ ] Test state, workspace and result limits together on noisy feedback
  circuits with conditional and per-shot saves. Check failure before an
  oversized allocation and recovery on the next request.
- [ ] Test calibrated transpilation with a matched target, coupling map and
  noise model. Check local error precedence, direct Kraus instructions and
  unsupported joint readout placements against Aer.

## P1 — Backend and primitive coverage

- [ ] Reuse prepared plans for eligible [SamplerV2](tools/qiskit_rust_primitives.py)
  parameter batches. Check broadcasting, named registers, shot grouping
  and seeded output against individually bound circuits.
- [ ] Extend the ideal-only estimator to noisy trajectory expectations.
  Define uncertainty and seed semantics, then test mixed Pauli terms,
  permuted layouts and multiple observables against Aer.
- [ ] Audit [noise conversion](tools/qiskit_rust_noise.py) for thermal reset,
  relaxation and higher-arity channels. Reject unsupported rules explicitly.
- [ ] Compare [save results](tools/qiskit_rust_saves.py) with Aer for
  subsystem order, conditional averaging, result types and subtypes.
- [ ] Publish the versioned program and sweep schemas, compatibility policy
  and error guarantees. Fuzz malformed JSON, invalid matrices, indices and
  partial batches. Verify one response per expected experiment.
- [ ] Test OpenQASM 2 and 3 round trips for the supported subsets. Document
  what survives translation and decide whether to delegate QPY to Qiskit.

## P2 — Performance, packaging and scope

- [ ] Measure small-request serialization, compilation and execution
  separately. Profile rotation kernels and QAOA mixers before optimizing.
  Track peak state and workspace memory alongside latency and accuracy.
- [ ] Benchmark variational parameter batches, calibrated noisy circuits and
  more than four workers on a machine with sufficient free capacity.
- [ ] Reproduce the [700-layer replay](BENCHMARKING.md#replay-the-700-layer-scrambled-bell-circuit)
  and archive the generated input hash. The original raw fixture is missing.
- [ ] Define supported Python, Qiskit and Aer versions. Extend [CI](.github/workflows/tests.yml)
  to test minimum and current versions. Decide whether to support Intel macOS
  wheels and test binary discovery outside the checkout.
- [ ] Validate the experimental Metal path on Apple hardware. Report setup,
  transfers, execution and end-to-end time at matched precision.
- [ ] Decide whether standalone quantum-information classes belong in the
  project before building equivalents of Qiskit operators, channels,
  subsystem utilities or stabilizer tools.
