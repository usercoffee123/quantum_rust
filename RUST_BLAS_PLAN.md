# Historical Rust BLAS dispatch for statevector simulation

This records the dispatcher and measurements from before the simulator moved
to native kernels for all circuits. [Archived checkout](https://github.com/usercoffee123/quantum_rust/tree/09fde1c)

## Goal

Use BLAS for dense sections of an ordinary statevector circuit where a
batched matrix multiply saves work. The production compiler identifies those
sections from elementary gates. Native kernels handle sparse gates, phases,
permutations, and other circuits outside the BLAS selector.

## Implementation in the archived checkout

- Standard builds used the pinned `rust_blas` library. Automatic dispatch for
  FP32 and FP64 used Rust BLAS when it selected an Arm SME kernel for the tile
  shape. [Historical build and usage](https://github.com/usercoffee123/quantum_rust/blob/09fde1c/README.md#choose-a-blas-backend)
- The selector looks for connected four-qubit blocks on consecutive wires
  among the lowest eight in registers of at least 20 qubits. It checks the
  resulting matrix density and estimates the work already handled by the
  native fused plan before selecting a block. [Selector and kernels](https://github.com/usercoffee123/quantum_rust/blob/09fde1c/src/blas.rs)
- Rayon distributes statevector tiles. Each tile uses single-threaded BLAS.
  The compiled circuit caches the dispatch plan across repeated executions.
  JSON responses and Python result metadata expose the provider used and
  the number of blocks. [Execution entry point](https://github.com/usercoffee123/quantum_rust/blob/09fde1c/src/execution.rs)

## Original FP32 dispatch validation

The production binary received the original 556 elementary gates for the
28-qubit FP32 workload and selected 11 BLAS blocks. These Apple M4 wall times
include fresh state allocation, computation, and probe extraction. Each cell
is one measured run.

| CPU workers | Previous production path | Production with BLAS dispatch | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 50.79 s | 4.18 s | 12.1× |
| 4 | 16.62 s | 1.89 s | 8.8× |

All 99 amplitude probes matched the independent FP64 reference, with a relative
L2 error of about `3.57e-7` for the BLAS runs. The saved diagonal-local,
mixed-local, and random-matching controls selected zero BLAS blocks and
returned probes identical to the previous binary. The versioned program API
and Python `RustBackend` passed the same dense-workload check. Raw timings
are available in the [local benchmark results](benchmark-results/general-cpu/28q-production-blas-dispatch/results.json)
under the Git-ignored benchmark directory.

The Rust test suites passed with and without the feature. A Linux cross-target
`cargo check` passed with the feature flag enabled.

## Historical comparison with OpenBLAS and Aer

The Apple M4 replay used the saved dense circuit on 24 qubits, four CPU
workers, 99 amplitude probes, and Qiskit Aer 0.17.2 with fusion enabled. Each
time is the median of three warmed `run().result()` calls, including result
retrieval. Both BLAS providers selected 11 blocks at both precisions.

| Workload | Precision | Rust native | Rust BLAS | OpenBLAS | Qiskit Aer |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense | FP32 | 1.161 s | 0.122 s | 0.132 s | 1.458 s |
| Dense | FP64 | 1.389 s | 0.242 s | 0.237 s | 1.664 s |
| Diagonal control | FP32 | 0.078 s | 0.075 s | 0.079 s | 4.917 s |

The maximum relative L2 difference against Aer was `6.61e-7` for dense FP32,
`2.66e-15` for dense FP64, and `2.47e-6` for the diagonal control. The control
selected zero BLAS blocks with every provider setting. The raw samples and
replay script are in the [local benchmark directory](benchmark-results/blas-backend-comparison/).

## Evaluation proposed at the time

- Measure repeated runs on saved circuits with dense candidate blocks across
  more wire layouts, circuit depths, and worker counts. Use those results to
  refine the cutoff for choosing BLAS over the native fused plan.
- Extend the matched Aer comparison to more circuit families and systems.
- Evaluate wider wire layouts before expanding the selector.
