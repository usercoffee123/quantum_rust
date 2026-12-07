# Rust CPU performance findings at 28 qubits

**Start with FP64 phase gates.** The first two experiments should be an isolated, same-pass-count RZ kernel improvement and a compiler pass that combines consecutive same-wire phases. The first targets the measured hotspot. The second removes state-vector passes when optimization is enabled. Keep these experiments separate so the benchmark tells us which change helped.

## What the profiling showed

The benchmark ran 29 circuits at each precision on a single Rust worker and a single Aer state-update worker. The CPU and hardware-counter passes used the exact measured Rust release binary. All 58 Rust circuit/precision pairs produced CPU, L1 data-cache, data TLB, and instruction TLB captures.

| Median across 29 cases | Rust FP64 | Rust FP32 |
|---|---:|---:|
| Benchmark wall time spent executing gates | 97.8% | 99.3% |
| L1 data-cache load misses per 100 speculative load micro-ops | 16.83 | 10.24 |
| L1 data-cache store misses per 100 speculative store micro-ops | 7.70 | 1.67 |
| L1 data TLB misses per 100 speculative accesses | 0.385 | 0.162 |
| Data page walks per 1,000 cycles | 0.0462 | 0.0076 |
| Instruction page walks per 1,000 cycles | 0.0002 | 0.0001 |

Rust beat Aer in **25 of 29 FP64 cases** and **29 of 29 FP32 cases**. The median Aer-to-Rust time ratio was **1.42× for FP64** and **1.69× for FP32**. Compared with 27 qubits, Rust wall time increased by a median **2.17× for FP64** and **2.00× for FP32**. A 28-qubit state holds 4 GiB in FP64 or 2 GiB in FP32. Reducing how often gates traverse that state is worth testing before trying to shave time off compilation or request handling.

| FP64 cases where Aer was faster | Rust wall time | Aer wall time | Rust CPU samples in specialized kernels |
|---|---:|---:|---:|
| Diagonal, global | 19.020 s | 18.147 s | 98.0% |
| Mixed, local | 22.837 s | 19.995 s | 91.4% |
| RZ microbenchmark, low wire | 28.803 s | 23.239 s | 98.8% |
| RZ microbenchmark, high wire | 25.395 s | 21.736 s | 98.4% |

In all four cases, the top exclusive Rust hotspot was the FP64 instantiation of `execution::apply`. That identifies the hot code, not why Aer is faster. In the FP64 entangling windows, global had about **25.3 L1 load misses per 100 load micro-ops**, versus **13.0** for local. The low-wire FP64 RZ window also had more data page walks than the high-wire window, **0.0375 vs 0.0038 per 1,000 cycles**. Those differences make traversal worth testing, but the CPU stacks and counters came from separate runs and short windows. The counters do not measure time stalled, L2 data-cache behavior, or DRAM traffic. Instruction page walks were rare in the captured windows, so instruction TLB tuning is not a first target.

## What to try first

1. **Make the existing FP64 RZ pass cheaper.** In [execution.rs](src/execution.rs), RZ already avoids a dense matrix application. Its two diagonal coefficients still flow through the general pair traversal, and both amplitudes are multiplied and stored. Compare that loop with a dedicated phase loop that handles contiguous halves for high target bits and interleaved patterns for low target bits. Inspect optimized ARM64 assembly before introducing intrinsics. Try explicit FP64 SIMD only if the compiler still emits a materially worse loop. Benchmark low, middle, and high targets with fusion disabled and verify that the number of passes is unchanged.

2. **Eliminate redundant phase passes in compiled circuits.** [fusion.rs](src/fusion.rs) deliberately leaves RZ-only groups as individual operations in its rotation-run path and does not use dense fusion for purely diagonal groups in its general path. Add a narrow same-wire RZ fold first. Combine angles within an uninterrupted run, leaving barriers and unrelated gate ordering intact. Then test whether a small diagonal-only phase block covering Z, S, T, RZ, and CZ can apply accumulated phases in one sweep without paying for a dense matrix. Count state traversals and compare end-to-end against the optimized diagonal and mixed workloads. A fusion-off microbenchmark should remain a kernel benchmark and is not evidence for a compiler-pass speedup. Validate raw complex amplitudes and handle global phase and angle rounding explicitly.

3. **Tune the tiling that already exists.** The compiler groups eligible local operations into 4,096-amplitude tiles, which occupy 64 KiB in FP64 and 32 KiB in FP32. Before changing tile size, check `tiled_blocks`, `tiled_operations`, and execution-operation counts for mixed-local and the diagonal layouts. Sweep a small range around the existing footprint, vary the minimum profitable group length, and compare against tiling disabled. For low-control CX and CZ, compare existing traversal with a specialized contiguous or striped kernel on matched control/target pairs. Use global, local, and low-control cases to catch regressions. Do not assume that a lower cache-miss ratio means lower wall time.

4. **Measure translation before changing allocation.** If the traversal variants expose a repeatable time difference, hold gate arithmetic and operation count fixed and vary the target stride or tile footprint. Compare elapsed cycles, data TLB misses, and page walks on the same named gate phase. Investigate larger pages or allocation changes only if the controlled experiment shows that translation remains material. The existing results do not justify making that the first optimization.

Keep dense fused rotation and Bell workloads in the regression suite. They exercise different execution paths, so a phase-kernel win is not evidence that a broader fusion change will help them. Keep FP32 available when its error budget is acceptable, but do not substitute it for optimizing FP64.

## How to verify improvements

- **Establish noise first.** Repeat the unprofiled 28-qubit cases that lost to Aer. Use at least five measured runs where practical, alternate baseline and candidate on identical inputs, and report median and range. Start with one worker to match this benchmark. Check multiworker scaling separately.
- **Isolate mechanisms.** Compare baseline vs. kernel-only, compiler-only, and combined variants. Save gate wall time, end-to-end wall time, executed operations, and the relevant cache/TLB counters. Use longer or repeated captures of the same isolated gate phase before interpreting changes in counters. Add direct bandwidth or stall evidence before calling a path DRAM-bound.
- **Gate on correctness and regressions.** Check full-state complex amplitudes and norm on smaller circuits, then repeat the 28-qubit amplitude probes. Include low, middle, and high targets, mixed gate order, and both precisions. Confirm speed gains exceed run-to-run variation, then rerun all 29 cases to detect regressions.

## Evidence

- [Timing tables and 27-to-28-qubit scaling](timing_results.md)
- [Per-case CPU hotspots, cache counters, TLB counters, and trace links](benchmark-results/general-cpu/28q-rust-profile/REPORT.md)
- [Raw 28-qubit timings and compiler statistics](benchmark-results/general-cpu/28q-four-cpu-backends/results.json)

## Follow-up experiment

The dedicated serial RZ traversal in [execution.rs](src/execution.rs) uses adjacent pairs for wire zero and streams the two contiguous halves independently for other wires. It preserves the arithmetic and number of state passes. The previous profiled binary was the baseline. Each run used 28 qubits, one worker, 28 H gates followed by 16 RZ gates, and fusion disabled. The table shows medians of three alternating-order trials, including H preparation.

| Precision | Target wire | Baseline gate time | Candidate gate time | Speedup |
|---|---:|---:|---:|---:|
| FP64 | 0 | 8.525 s | 8.470 s | 1.006× |
| FP64 | 14 | 8.337 s | 8.237 s | 1.012× |
| FP64 | 27 | 8.283 s | 8.261 s | 1.003× |
| FP32 | 0 | 8.489 s | 7.546 s | 1.125× |
| FP32 | 14 | 8.207 s | 7.359 s | 1.115× |
| FP32 | 27 | 8.189 s | 7.373 s | 1.111× |

The FP32 H-only control moved from 6.574 s to 6.545 s, versus a reduction of 0.816–0.943 s in the RZ workloads. All sampled amplitudes matched exactly and the Rust test suite passed. The experiment supports retaining the traversal for FP32-heavy workloads, but the FP64 improvement was small and does not explain the Aer gap. The benchmark does not establish an improvement for threaded execution or the mixed suite.

The vendored Qiskit Python reference uses reshape, transpose, and NumPy dot for generic operator evolution. That is separate from Aer. Aer’s Python wrapper assembles the circuit and hands it to C++. Ordinary RZ in Aer multiplies both amplitudes in place, so its diagonal kernel is not skipping half the state. Aer also has a separate native diagonal-fusion pass, which is a useful design reference for cutting memory passes in optimized workloads. The RZ timing here had fusion disabled, so that pass does not explain these timings.

- [Raw traversal experiment samples](benchmark-results/rz-dedicated-traversal/results-28.json)
- [H-only control samples](benchmark-results/rz-dedicated-traversal/results-28-h-only.json)
- [Aer 0.17.2 diagonal execution](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/src/simulators/statevector/transformer.hpp#L242-L351)
- [Aer 0.17.2 fusion passes](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/src/transpile/fusion.hpp#L751-L755)


## Consecutive same-wire RZ folding

With fusion enabled, the compiler folds up to 64 consecutive same-wire RZ gates with bounded angles into one rotation. FP64 and FP32 use the folded gate. FP16 replays the original gates to preserve per-gate storage rounding. The baseline already includes the dedicated RZ traversal.

This test uses one worker at 28 qubits, with 28 H preparation gates followed by 16 RZ gates. Times are gate-time medians from three alternating-order trials per binary. They include the preparation.

| Precision | Target wire | Baseline | Folded | Speedup | Scaled peak probe error |
|---|---:|---:|---:|---:|---:|
| F64 | 0 | 8.320 s | 6.542 s | 1.272× | 5.98e-16 |
| F64 | 14 | 8.116 s | 6.615 s | 1.227× | 5.98e-16 |
| F64 | 27 | 6.610 s | 6.640 s | 0.995× | 6.75e-16 |
| F32 | 0 | 7.425 s | 6.556 s | 1.133× | 1.19e-07 |
| F32 | 14 | 7.276 s | 6.536 s | 1.113× | 1.19e-07 |
| F32 | 27 | 6.462 s | 6.534 s | 0.989× | 0.00e+00 |

The high-wire case already had dense fusion of the 16 rotations with two H gates in the baseline. The other two targets did not. The low-wire baseline did tile the rotations, so it was not making 16 independent full-state sweeps. These are results for runs of consecutive rotations, not a claim about the full 29-case suite.

The Rust test suite passed. The new test covers global phase at 2π, a gate between RZ runs, FP16 rounding, and the large-angle fallback.

- [Raw timing samples and compiler statistics](benchmark-results/rz-fold/results-28.json)
- [Benchmark runner](benchmark-results/rz-fold/run.py)
