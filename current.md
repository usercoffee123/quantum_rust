# Current status — 26-qubit Rust vs Qiskit Aer

December 10, 2026. The production CX/Z rewrite closes both original 26-qubit losses. The 28-qubit FP64 follow-up also beat Aer in fresh runs of all four previously reported one-worker losses.

| Previously losing case | Patched Rust | Aer | Aer/Rust |
|---|---:|---:|---:|
| 26q phase stride, FP64 | 1.775 s | 2.622 s | 1.48× |
| 26q phase stride, FP32 | 1.318 s | 2.453 s | 1.86× |
| 28q global diagonal, FP64 | 6.903 s | 18.845 s | 2.73× |
| 28q mixed local, FP64 | 7.810 s | 19.705 s | 2.52× |
| 28q low-wire RZ, FP64 | 14.782 s | 21.143 s | 1.43× |
| 28q high-wire RZ, FP64 | 14.875 s | 22.683 s | 1.52× |

26q figures are medians of three order-rotated trials. Each 28q cell is a
single screening run. All probes passed. The old RZ losses did not
reproduce on the pre-change binary either, so they are not credited to the new
optimizations. [26q production rewrite](benchmark-results/general-cpu/26q-production-cx-z-2026-12-10/results.json) · [28q diagonal and RZ](benchmark-results/general-cpu/28q-production-followup-2026-12-10/diagonal-and-rz-1t/results.json) · [28q mixed](benchmark-results/general-cpu/28q-production-followup-2026-12-10/mixed-local-1t/results.json)

## Earlier baseline and prototype

- Stock Rust beat Qiskit Aer in **60 of 62 comparisons** across 31 saved 26-qubit entries. Both used one CPU worker and matched FP32 or FP64 precision. Median Rust speedups were **1.59× FP64** and **1.91× FP32**. All 93 sampled-amplitude checks against Aer FP64 passed.
- The only loss was `cx_stride_phase_512` in both precisions. An exact signed CX/Z rewrite reduced the Rust plan from **570 to 68 operations**. The prototype rewrites the input before invoking the stock Rust binary, and the timings include the rewrite itself.

| Precision | Stock Rust | Rust with rewrite | Aer |
|---|---:|---:|---:|
| FP64 | 12.359 s | 2.041 s | 3.032 s |
| FP32 | 8.283 s | 1.580 s | 3.010 s |

These are three-trial medians. Aer’s verbose plan contains 13 fused wire pairs. Its dependency-aware two-wire fusion can see across unrelated gates, while Rust’s current CX compression stops at every Z.

## What profiling changed

- Twelve fresh Instruments profiles covered CPU hotspots, L1 data cache, data and instruction TLBs, and pipeline counters. The CX/Z rewrite was **6.05× faster in FP64** even though data page walks rose from 0.106 to 0.118 per 1,000 cycles in the sampled windows. Removing state sweeps matters more here than improving translation rates.
- On `random_matching_136_layers`, fused execution accounted for **92.8% of FP64 CPU samples**. All 1,768 fused blocks use the generic 4×4 kernel. A separate locality experiment on the eight-layer workload held all 104 fused matrices fixed and reduced plan operations from 130 to 112, but changed median wall time by only **0.26%**.
- Mixed-local had roughly a third of mixed-global’s L1 data miss rate and still ran slightly slower. Its hottest application frame was the generic one-qubit update. The hardware counters are from separate, bounded windows. They do not measure full-circuit totals, DRAM traffic, or stall time.

## Production changes

1. [Signed CX/Z compression](src/circuit.rs) tracks the linear map and sign parity and keeps the previous CX-only plan when it is no longer than the candidate. It cuts the phase-stride execution plan from 570 to 68 operations, with the plain CX control unchanged at 40.
2. [Diagonal batching](src/diagonal.rs) folds standalone Z/S/T/RZ/CZ runs after dense fusion. It uses one sweep and a bounded coefficient table for wide runs, and preserves per-gate FP16 rounding.
3. [Structured rotations and wider dependency fusion](src/fusion.rs) use a lane permutation for final CX gates and plan across short rotation runs when the estimated execution cost is substantially lower. The historic 28-qubit deep global rotation plan goes from 2,658 top-level operations to 200.
4. [Native H and Ry kernels](src/execution.rs) use real coefficients in FP64 and FP32 and preserve the previous FP16 arithmetic.
5. [Independent CX-pair fusion](src/fusion.rs) folds disjoint two-wire groups into exact in-place permutations. The phase-stride plan now has 39 operations, down from 59 before this pass.

The combined build won **60/60** in the broader 26-qubit one-worker screen,
with all 90 amplitude checks passing. Median Aer/Rust ratios were 2.67× FP64
and 3.73× FP32. This screen excluded the 136-layer random-matching workload
and used one trial per comparison. [Regression results](benchmark-results/general-cpu/26q-production-screen-2026-12-10/results.json)

The four-worker FP64 phase-stride replay initially still favored Aer. After
the CX-pair pass, the three-trial median was **0.686 s Rust vs 0.927 s Aer**.
The pre-pair Rust binary measured 0.876 s in the same replay. Only the two CX
plans changed in the saved suite, and both won the final one- and four-worker
replays. [Four-worker CX replay](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/26q-linear-pairs-4t/results.json)

The historical 350-layer scrambled-Bell FP64 circuit took **48.919 s Rust vs
140.463 s Aer** at four workers. The 3,116-gate 28-qubit deep rotation replay
also favors Rust at four workers in both precisions. The deep diagonal
Rust-only retest passed against the saved Aer amplitudes but uses historical
Aer timings. [Complete timing notes](timing_results.md#december-10-production-optimization-follow-up)

[Benchmark results](benchmark-results/general-cpu/26q-aer-diagnosis-2026-12-10/REPORT.md) · [Profiling and source review](benchmark-results/general-cpu/26q-cache-tlb-2026-12-10/REPORT.md) · [Reproduction commands](BENCHMARKING.md#exact-saved-26-qubit-rust-vs-aer-suite)
