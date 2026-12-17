# Rust BLAS dispatch for statevector simulation

## Goal

Use `blas_rust` for dense sections of an ordinary statevector circuit where a
batched matrix multiply saves work. The production compiler identifies those
sections from elementary gates. Native kernels handle sparse gates, phases,
permutations, and other circuits outside the BLAS selector.

## Current implementation

- The opt-in `rust-blas` Cargo feature enables the path on Apple silicon
  using the pinned `vendor/rust_blas` submodule.
  Dispatch is automatic for eligible FP32 statevector requests with fusion
  enabled. The planner checks that the library selects its Arm SME kernel for
  the matrix shape it will use. [Build and usage](README.md#fp32-dense-fusion-with-rust-blas)
- The selector looks for connected four-qubit blocks on consecutive wires
  among the lowest eight in registers of at least 20 qubits. It checks the
  resulting matrix density and estimates the work already handled by the
  native fused plan before selecting a block. [Selector and kernels](src/blas.rs)
- Rayon distributes statevector tiles. Each tile uses single-threaded BLAS.
  The compiled circuit caches the dispatch plan across repeated executions.
  Legacy JSON responses expose the selected block count as
  `compilation.blas_blocks`. [Execution entry point](src/execution.rs)

## Validation so far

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

## Remaining evaluation

- Measure repeated runs on saved circuits with dense candidate blocks across
  more wire layouts, circuit depths, and worker counts. Use those results to
  refine the cutoff for choosing BLAS over the native fused plan.
- Compare production Rust and Qiskit Aer from the same elementary gate input
  with both backends' normal optimization settings.
- Evaluate wider wire layouts and other precisions separately before expanding
  the selector.
