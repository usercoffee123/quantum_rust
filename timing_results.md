# 26-qubit CPU timing results

Rust was faster than Qiskit Aer in all 29 matched cases at both precisions. Speedups are Aer wall time divided by Rust wall time, computed per case.

- **F64** — 1.56× median speedup, ranging from 1.19× (diagonal-high-target) to 2.91× (entangling-local).
- **F32** — 1.56× median speedup, ranging from 1.18× (micro-s-low) to 3.02× (entangling-low-control).

## Method

Wall times in seconds. One fresh-state measurement per backend and circuit, using one Rust thread and one Aer state-update worker. Aer order rotated in the original pass. The one-thread Rust pass ran afterward. Each row uses the same gates and amplitude probes across all backends. Circuit construction is excluded. Fusion is on except for the single-gate microbenchmarks. Qiskit 2.2.3, Aer 0.17.2.

The suite covers four families across global, local, and low-control layouts, plus high-target mixed and diagonal variants, scrambled Bell, random matching, CX stride, and 12 diagonal microbenchmarks. The regular depth-based cases use 64 generated gates after preparation. The two Bell-scrambling workloads use eight layers. The microbenchmarks repeat Z, S, T, or RZ on wire 0, 13, or 25.

Aer used one state-update worker despite a four-thread limit, so the table uses a separate one-thread Rust pass. These are single measurements on this machine, not repeated-trial averages. The original four-thread Rust measurements are retained in the raw results.

All 87 sampled-amplitude comparisons passed against one-thread Rust FP64 with precision-specific tolerances. This checks the sampled amplitudes, not the full state vector.

## Full results

Times are in seconds. Gate counts include preparation.

| Circuit | Gates | Rust FP64 | Aer FP64 | Rust FP32 | Aer FP32 |
|---|---:|---:|---:|---:|---:|
| rotation-global | 90 | 1.851 | 2.967 | 1.523 | 2.965 |
| rotation-local | 90 | 1.799 | 2.801 | 1.491 | 2.935 |
| rotation-low-control | 90 | 1.817 | 2.859 | 1.489 | 2.863 |
| entangling-global | 90 | 3.025 | 6.879 | 2.631 | 6.760 |
| entangling-local | 90 | 2.695 | 7.852 | 2.523 | 7.471 |
| entangling-low-control | 90 | 3.371 | 9.734 | 3.192 | 9.634 |
| diagonal-global | 90 | 2.701 | 4.454 | 2.391 | 4.825 |
| diagonal-local | 90 | 2.630 | 3.595 | 2.471 | 3.582 |
| diagonal-low-control | 90 | 2.945 | 5.082 | 2.699 | 5.144 |
| mixed-global | 90 | 3.602 | 4.908 | 3.353 | 5.496 |
| mixed-local | 90 | 3.760 | 4.678 | 3.650 | 4.503 |
| mixed-low-control | 90 | 3.691 | 5.219 | 3.578 | 5.206 |
| mixed-high-target | 90 | 1.930 | 2.672 | 1.764 | 2.480 |
| diagonal-high-target | 90 | 2.119 | 2.514 | 1.930 | 2.607 |
| scrambled_bell | 538 | 14.195 | 18.513 | 11.844 | 17.597 |
| random_matching | 546 | 15.310 | 19.963 | 12.670 | 19.762 |
| cx_stride | 90 | 1.295 | 2.504 | 1.073 | 2.490 |
| micro-z-low | 90 | 3.238 | 4.475 | 2.684 | 4.136 |
| micro-z-middle | 90 | 2.476 | 4.466 | 2.097 | 4.151 |
| micro-z-high | 90 | 2.361 | 4.180 | 1.961 | 4.029 |
| micro-s-low | 90 | 3.168 | 3.905 | 2.667 | 3.160 |
| micro-s-middle | 90 | 2.504 | 3.345 | 2.074 | 3.129 |
| micro-s-high | 90 | 2.357 | 3.174 | 1.951 | 3.033 |
| micro-t-low | 90 | 3.205 | 4.811 | 2.924 | 4.507 |
| micro-t-middle | 90 | 2.537 | 4.550 | 2.118 | 4.209 |
| micro-t-high | 90 | 2.394 | 4.428 | 1.970 | 4.178 |
| micro-rz-low | 90 | 3.568 | 5.155 | 3.492 | 4.839 |
| micro-rz-middle | 90 | 3.305 | 5.266 | 3.239 | 4.844 |
| micro-rz-high | 90 | 3.206 | 6.921 | 3.180 | 4.938 |

## Reproduction files

- [Raw results and backend metadata](benchmark-results/general-cpu/26q-four-cpu-backends/results.json)
- [Benchmark runner](benchmark-results/general-cpu/26q-four-cpu-backends/run.py)
- [Matched-thread Rust pass](benchmark-results/general-cpu/26q-four-cpu-backends/match_threads.py)

Rust release binary SHA-256 — `76e1120c4c91c089279c4c48db222701a47f4e4cf972ccc370074a99a9569817`

## 27-qubit CPU timing results

Same 29 cases and depth settings as the 26-qubit suite, with one Rust thread and one Aer state-update worker. Backend order rotates across cases. One fresh-state wall-clock measurement per backend and case. Gate counts include preparation. The high target moves from wire 25 to 26. Bell-pair preparation adds an H gate for the unpaired wire.

- **F64** — Rust was faster in 29/29 cases. Median Aer/Rust time ratio 1.60×. Largest Rust speedup 2.75× (entangling-local).
- **F32** — Rust was faster in 29/29 cases. Median Aer/Rust time ratio 1.69×. Largest Rust speedup 2.94× (entangling-local).

### Scaling from 26 to 27 qubits

Median of the 29 per-case wall-time ratios (27-qubit time divided by 26-qubit time). The state vector doubles in size, but the odd register width also changes the Bell circuits and high-wire cases.

| Rust FP64 | Aer FP64 | Rust FP32 | Aer FP32 |
|---:|---:|---:|---:|
| 2.05× | 2.08× | 2.06× | 2.07× |

### Full results

Times in seconds. 87/87 sampled-amplitude comparisons passed against one-thread Rust FP64. These checks cover sampled amplitudes, not the full state vector.

| Circuit | Gates | Rust FP64 | Aer FP64 | Rust FP32 | Aer FP32 |
|---|---:|---:|---:|---:|---:|
| rotation-global | 91 | 3.785 | 6.353 | 3.291 | 6.193 |
| rotation-local | 91 | 5.898 | 6.237 | 3.132 | 6.056 |
| rotation-low-control | 91 | 3.811 | 6.136 | 3.112 | 6.084 |
| entangling-global | 91 | 6.113 | 14.074 | 5.548 | 13.318 |
| entangling-local | 91 | 5.837 | 16.050 | 5.175 | 15.204 |
| entangling-low-control | 91 | 6.894 | 17.762 | 6.563 | 17.500 |
| diagonal-global | 91 | 5.434 | 9.277 | 4.805 | 9.722 |
| diagonal-local | 91 | 5.375 | 8.678 | 5.092 | 8.274 |
| diagonal-low-control | 91 | 5.911 | 10.586 | 5.447 | 10.477 |
| mixed-global | 91 | 7.310 | 10.184 | 6.742 | 11.389 |
| mixed-local | 91 | 7.593 | 9.764 | 7.371 | 9.317 |
| mixed-low-control | 91 | 7.412 | 10.089 | 7.262 | 10.079 |
| mixed-high-target | 91 | 3.774 | 5.568 | 3.600 | 5.411 |
| diagonal-high-target | 91 | 5.018 | 5.679 | 4.203 | 5.481 |
| scrambled_bell | 563 | 30.233 | 39.265 | 25.071 | 38.672 |
| random_matching | 563 | 30.454 | 38.702 | 25.230 | 38.535 |
| cx_stride | 91 | 4.608 | 8.755 | 3.420 | 8.264 |
| micro-z-low | 91 | 8.841 | 9.668 | 5.419 | 8.386 |
| micro-z-middle | 91 | 5.032 | 9.522 | 4.369 | 8.662 |
| micro-z-high | 91 | 4.987 | 8.552 | 4.208 | 8.243 |
| micro-s-low | 91 | 6.420 | 7.969 | 5.369 | 6.679 |
| micro-s-middle | 91 | 6.564 | 7.199 | 4.238 | 6.405 |
| micro-s-high | 91 | 4.834 | 8.835 | 4.206 | 6.400 |
| micro-t-low | 91 | 7.036 | 9.829 | 6.077 | 8.980 |
| micro-t-middle | 91 | 5.260 | 9.341 | 4.364 | 8.797 |
| micro-t-high | 91 | 5.300 | 8.926 | 4.035 | 8.472 |
| micro-rz-low | 91 | 7.142 | 11.268 | 7.080 | 9.749 |
| micro-rz-middle | 91 | 6.845 | 10.592 | 6.771 | 10.115 |
| micro-rz-high | 91 | 6.637 | 10.617 | 6.563 | 15.620 |

- [Raw 27-qubit results and backend metadata](benchmark-results/general-cpu/27q-four-cpu-backends/results.json)
- [27-qubit benchmark runner](benchmark-results/general-cpu/27q-four-cpu-backends/run.py)
- [27-qubit run log](benchmark-results/general-cpu/27q-four-cpu-backends/run.log)

Rust release binary SHA-256 — `76e1120c4c91c089279c4c48db222701a47f4e4cf972ccc370074a99a9569817`

## 28-qubit CPU timing results

Same 29 cases and depth settings as the 27-qubit suite, with one Rust thread and one Aer state-update worker. Backend order rotates across cases. One fresh-state wall-clock measurement per backend and case. Gate counts include preparation. The middle target moves from wire 13 to 14, and the high target moves from wire 26 to 27. Bell-pair preparation now pairs all wires.

- **F64** — Rust was faster in 25/29 cases. Median Aer/Rust time ratio 1.42×. Largest Rust speedup 2.31× (micro-rz-middle).
- **F32** — Rust was faster in 29/29 cases. Median Aer/Rust time ratio 1.69×. Largest Rust speedup 2.80× (entangling-local).

### Scaling from 27 to 28 qubits

Median of the 29 per-case wall-time ratios (28-qubit time divided by 27-qubit time). The state vector doubles in size, but the change to an even register width also changes the Bell circuits and high-wire cases.

| Rust FP64 | Aer FP64 | Rust FP32 | Aer FP32 |
|---:|---:|---:|---:|
| 2.17× | 2.06× | 2.00× | 2.07× |

### Full results

Times in seconds. 87/87 sampled-amplitude comparisons passed against one-thread Rust FP64. These checks cover sampled amplitudes, not the full state vector.

| Circuit | Gates | Rust FP64 | Aer FP64 | Rust FP32 | Aer FP32 |
|---|---:|---:|---:|---:|---:|
| rotation-global | 92 | 8.037 | 11.408 | 6.366 | 11.981 |
| rotation-local | 92 | 12.149 | 18.733 | 6.401 | 13.369 |
| rotation-low-control | 92 | 11.819 | 12.454 | 6.403 | 12.217 |
| entangling-global | 92 | 12.740 | 28.832 | 11.009 | 29.641 |
| entangling-local | 92 | 16.473 | 32.138 | 10.851 | 30.426 |
| entangling-low-control | 92 | 20.233 | 39.422 | 13.218 | 35.545 |
| diagonal-global | 92 | 19.020 | 18.147 | 9.627 | 17.973 |
| diagonal-local | 92 | 11.373 | 17.322 | 10.373 | 17.117 |
| diagonal-low-control | 92 | 12.565 | 19.429 | 11.209 | 18.992 |
| mixed-global | 92 | 21.764 | 25.291 | 13.486 | 22.813 |
| mixed-local | 92 | 22.837 | 19.995 | 14.894 | 18.246 |
| mixed-low-control | 92 | 15.093 | 24.758 | 14.549 | 23.003 |
| mixed-high-target | 92 | 8.185 | 12.676 | 7.500 | 11.208 |
| diagonal-high-target | 92 | 9.637 | 12.126 | 8.146 | 12.230 |
| scrambled_bell | 588 | 74.263 | 89.437 | 53.823 | 91.867 |
| random_matching | 588 | 66.223 | 91.546 | 54.071 | 89.409 |
| cx_stride | 92 | 5.994 | 11.378 | 4.762 | 11.125 |
| micro-z-low | 92 | 15.147 | 19.189 | 11.043 | 17.487 |
| micro-z-middle | 92 | 16.938 | 18.000 | 8.517 | 17.314 |
| micro-z-high | 92 | 10.708 | 17.815 | 8.302 | 17.259 |
| micro-s-low | 92 | 14.759 | 16.649 | 11.035 | 13.485 |
| micro-s-middle | 92 | 10.717 | 15.721 | 8.485 | 13.447 |
| micro-s-high | 92 | 11.258 | 13.813 | 8.310 | 13.164 |
| micro-t-low | 92 | 13.490 | 20.335 | 12.154 | 18.671 |
| micro-t-middle | 92 | 10.514 | 18.832 | 8.580 | 17.721 |
| micro-t-high | 92 | 22.257 | 29.469 | 8.602 | 18.098 |
| micro-rz-low | 92 | 28.803 | 23.239 | 14.600 | 21.252 |
| micro-rz-middle | 92 | 14.509 | 33.472 | 12.780 | 21.837 |
| micro-rz-high | 92 | 25.395 | 21.736 | 13.137 | 20.490 |

- [Raw 28-qubit results and backend metadata](benchmark-results/general-cpu/28q-four-cpu-backends/results.json)
- [28-qubit benchmark runner](benchmark-results/general-cpu/28q-four-cpu-backends/run.py)
- [28-qubit run log](benchmark-results/general-cpu/28q-four-cpu-backends/run.log)
- [28-qubit Rust CPU, cache, and TLB profiling](benchmark-results/general-cpu/28q-rust-profile/REPORT.md)

Rust release binary SHA-256 — `76e1120c4c91c089279c4c48db222701a47f4e4cf972ccc370074a99a9569817`

## 28-qubit Rust rerun after the RZ optimizations

Same 29 circuits, optimization flags, probe indices, and one-worker settings as the original 28-qubit suite. Rust was remeasured with the dedicated RZ traversal and consecutive same-wire RZ folding. The Aer timings and old Rust timings are historical, not fresh interleaved measurements. Wall times are single fresh-state runs in seconds and include preparation. Fusion remains off for the gate microbenchmarks, so those cases do not exercise the fold.

- **FP64** — median old/new Rust wall-time ratio 1.011× and gate-time ratio 1.011×. New Rust was faster than the saved Aer result in 24/29 cases (median Aer/new Rust time ratio 1.52×).
- **FP32** — median old/new Rust wall-time ratio 1.002× and gate-time ratio 1.002×. New Rust was faster than the saved Aer result in 27/29 cases (median Aer/new Rust time ratio 1.75×).

Amplitude checks against the original Rust build passed for 58/58 runs. Circuits with folded RZ runs: rotation-global (1), rotation-local (4), rotation-low-control (1), diagonal-local (1), mixed-global (1), mixed-local (1), mixed-low-control (1).

### Fusion-plan regression

The eager fold can split rotation regions before the existing dense fusion pass sees them. For rotation-local, the plan went from 9 to 24 execution operations and from 92 to 42 source gates covered by dense fusion, despite folding four short RZ runs. The historical wall times are noisy, but this plan change is direct evidence of a regression in the optimization strategy. A follow-up should preserve existing dense fusion and fold only RZ operations it leaves standalone.

A separate alternating-order FP64 comparison held the RZ traversal fixed and isolated the eager fold. Rotation-local median wall time was 7.865 s before folding and 14.273 s with folding (1.81× the old wall time, three trials per build).

[Raw paired comparison](benchmark-results/general-cpu/28q-rz-fold-rerun/rotation-local-paired.json)

| Circuit | Old Rust FP64 | New Rust FP64 | Aer FP64 saved | Old Rust FP32 | New Rust FP32 | Aer FP32 saved |
|---|---:|---:|---:|---:|---:|---:|
| rotation-global | 8.037 | 14.233 | 11.408 | 6.366 | 12.260 | 11.981 |
| rotation-local | 12.149 | 23.620 | 18.733 | 6.401 | 12.799 | 13.369 |
| rotation-low-control | 11.819 | 14.023 | 12.454 | 6.403 | 12.353 | 12.217 |
| entangling-global | 12.740 | 16.958 | 28.832 | 11.009 | 10.815 | 29.641 |
| entangling-local | 16.473 | 11.640 | 32.138 | 10.851 | 10.785 | 30.426 |
| entangling-low-control | 20.233 | 20.636 | 39.422 | 13.218 | 13.058 | 35.545 |
| diagonal-global | 19.020 | 11.936 | 18.147 | 9.627 | 9.611 | 17.973 |
| diagonal-local | 11.373 | 19.917 | 17.322 | 10.373 | 9.681 | 17.117 |
| diagonal-low-control | 12.565 | 12.192 | 19.429 | 11.209 | 10.690 | 18.992 |
| mixed-global | 21.764 | 15.627 | 25.291 | 13.486 | 13.018 | 22.813 |
| mixed-local | 22.837 | 15.494 | 19.995 | 14.894 | 14.426 | 18.246 |
| mixed-low-control | 15.093 | 21.040 | 24.758 | 14.549 | 13.729 | 23.003 |
| mixed-high-target | 8.185 | 8.150 | 12.676 | 7.500 | 7.586 | 11.208 |
| diagonal-high-target | 9.637 | 14.716 | 12.126 | 8.146 | 7.631 | 12.230 |
| scrambled_bell | 74.263 | 64.855 | 89.437 | 53.823 | 53.824 | 91.867 |
| random_matching | 66.223 | 74.710 | 91.546 | 54.071 | 54.112 | 89.409 |
| cx_stride | 5.994 | 5.927 | 11.378 | 4.762 | 4.846 | 11.125 |
| micro-z-low | 15.147 | 14.540 | 19.189 | 11.043 | 11.040 | 17.487 |
| micro-z-middle | 16.938 | 10.468 | 18.000 | 8.517 | 8.631 | 17.314 |
| micro-z-high | 10.708 | 10.236 | 17.815 | 8.302 | 8.220 | 17.259 |
| micro-s-low | 14.759 | 13.453 | 16.649 | 11.035 | 11.111 | 13.485 |
| micro-s-middle | 10.717 | 13.526 | 15.721 | 8.485 | 8.480 | 13.447 |
| micro-s-high | 11.258 | 10.074 | 13.813 | 8.310 | 8.323 | 13.164 |
| micro-t-low | 13.490 | 14.526 | 20.335 | 12.154 | 13.145 | 18.671 |
| micro-t-middle | 10.514 | 10.589 | 18.832 | 8.580 | 8.702 | 17.721 |
| micro-t-high | 22.257 | 12.650 | 29.469 | 8.602 | 8.345 | 18.098 |
| micro-rz-low | 28.803 | 14.724 | 23.239 | 14.600 | 10.705 | 21.252 |
| micro-rz-middle | 14.509 | 19.523 | 33.472 | 12.780 | 9.962 | 21.837 |
| micro-rz-high | 25.395 | 13.958 | 21.736 | 13.137 | 10.179 | 20.490 |

- [Raw rerun results and compiler statistics](benchmark-results/general-cpu/28q-rz-fold-rerun/results.json)
- [Rerun log](benchmark-results/general-cpu/28q-rz-fold-rerun/run.log)

New Rust release binary SHA-256 — `e7142b3969fe6923dd8152aa8061677f9c7fb0fef925409706a756f2c0853c2c`

## 26-qubit circuit screening for post-fusion RZ folding

Screening uses the 17 non-microbenchmark circuits from the saved 26-qubit suite. Both Rust builds use one worker and the same dedicated RZ traversal. The only candidate change is folding adjacent standalone RZ operations after dense fusion. The order alternates, and wall times in seconds are the median of three paired trials for the three rotation circuits and one pair elsewhere.

All 46 paired amplitude checks passed. Dense and structured fusion counts were identical for every circuit. Median old/new time ratio was 0.999× in FP64 and 0.999× in FP32. The post-fusion fold activated in diagonal-local, mixed-global, mixed-local, mixed-low-control.

| Circuit | FP64 before | FP64 after | FP32 before | FP32 after | RZ runs folded |
|---|---:|---:|---:|---:|---:|
| rotation-global | 1.846 | 1.847 | 1.516 | 1.487 | 0 |
| rotation-local | 1.815 | 1.845 | 1.484 | 1.514 | 0 |
| rotation-low-control | 1.846 | 1.814 | 1.519 | 1.485 | 0 |
| entangling-global | 2.968 | 3.053 | 2.596 | 2.614 | 0 |
| entangling-local | 2.700 | 2.700 | 2.539 | 2.504 | 0 |
| entangling-low-control | 3.313 | 3.346 | 3.166 | 3.199 | 0 |
| diagonal-global | 2.715 | 2.671 | 2.245 | 2.208 | 0 |
| diagonal-local | 2.572 | 2.578 | 2.329 | 2.349 | 1 |
| diagonal-low-control | 2.967 | 2.923 | 2.568 | 2.541 | 0 |
| mixed-global | 3.569 | 3.593 | 3.146 | 3.162 | 1 |
| mixed-local | 3.755 | 3.702 | 3.593 | 3.519 | 1 |
| mixed-low-control | 3.668 | 3.680 | 3.387 | 3.412 | 1 |
| mixed-high-target | 1.940 | 1.909 | 1.806 | 1.776 | 0 |
| diagonal-high-target | 2.151 | 2.180 | 1.819 | 1.851 | 0 |
| scrambled_bell | 14.208 | 14.269 | 11.730 | 11.721 | 0 |
| random_matching | 15.210 | 15.215 | 12.544 | 12.552 | 0 |
| cx_stride | 1.299 | 1.291 | 1.069 | 1.079 | 0 |

- [Raw 26-qubit screening data and plans](benchmark-results/general-cpu/26q-post-fusion-rz/results.json)
- [Runner](benchmark-results/general-cpu/26q-post-fusion-rz/run.py)

## 26-qubit amplitude-layout screen

Across 17 full FP64 circuits with fusion disabled, the split-array NEON prototype was 1.078× faster at the median in request wall time and 1.069× faster in gate time than interleaved NEON. All 69 measured variants passed sampled amplitude checks. The production state-vector layout is unchanged.

[Full layout experiment and raw timings](benchmark-results/general-cpu/26q-layout/REPORT.md)

## Full 26-qubit amplitude-layout comparison

The full FP64 comparison used one worker and identical plans from the production compiler. Split-array NEON won 9 of 17 fusion-on circuits (1.037× median wall speedup) and 11 of 12 fusion-off phase cases (1.064× median wall speedup). Across all 29 cases, the median gate-time ratio was 1.010×. All 105 runs passed sampled-amplitude checks. The layout remains experimental, and the production default is unchanged.

[Full 29-case timings and raw results](benchmark-results/general-cpu/26q-layout-full/REPORT.md)

## December 10 26-qubit Rust vs Aer rerun

Unmodified Rust won **60 of 62** same-precision comparisons across 31 saved
entries. Both backends used one CPU worker. The median Aer/Rust wall-time ratio
was **1.59× in FP64** and **1.91× in FP32**. All 93 sampled-amplitude checks
against Aer FP64 passed.

The only losing workload was `cx_stride_phase_512`. A separate experiment
rewrote consecutive CX/Z blocks as a binary-linear map plus a sign parity.
It reduced Rust's plan from 570 to 68 operations and beat Aer in both
precisions. In three order-rotated trials, FP64 medians were 12.359 s for
unmodified Rust, 2.041 s for the rewrite, and 3.032 s for Aer. FP32 medians
were 8.283 s, 1.580 s, and 3.010 s, respectively. The experiment includes the
rewrite time and leaves the production compiler unchanged.

The first production patch should integrate the signed rewrite with the CX
compression pass. Then target the narrow high-target diagonal and mixed-local
margins, and specialize the recurring Ry/Rz-plus-CX block on the long
random-matching circuit for the largest absolute time savings.

[All timings and per-circuit next steps](benchmark-results/general-cpu/26q-aer-diagnosis-2026-12-10/REPORT.md) · [Reproduction instructions](BENCHMARKING.md#exact-saved-26-qubit-rust-vs-aer-suite)

### Hardware profiling follow-up

Fresh Instruments captures cover 12 of the 26-qubit workload/precision
variants, with one simulator worker. The CX/Z rewrite was 6.05× faster in
unprofiled FP64 timings even though its sampled data page-walk rate increased.
The long random-matching profile put 92.8% of FP64 CPU samples in fused
execution. These results favor removing passes and specializing the fused
arithmetic before tuning TLB behavior or changing the state layout.

[Hotspots, cache and TLB counters, and pinned Qiskit/Aer source review](benchmark-results/general-cpu/26q-cache-tlb-2026-12-10/REPORT.md)

## December 10 production optimization follow-up

The first production patch closes both losses in the saved one-worker 26-qubit
suite. The signed CX/Z rewrite emits 72 gates and 68 execution operations
from the 570-gate phase-stride input. The plain CX-stride control still
executes 40 operations. All sampled complex amplitudes passed without phase
alignment.

| 26-qubit case | Precision | Pre-change Rust | Signed CX/Z Rust | Aer |
|---|---|---:|---:|---:|
| Phase stride | FP64 | 10.468 s | 1.775 s | 2.622 s |
| Phase stride | FP32 | 6.638 s | 1.318 s | 2.453 s |
| Plain CX stride | FP64 | 1.284 s | 1.332 s | 2.540 s |
| Plain CX stride | FP32 | 1.038 s | 1.037 s | 2.401 s |

These are fresh-state wall-time medians of three order-rotated trials with
Qiskit 2.2.3 and Aer 0.17.2. Both simulators received the original gates.
[Focused results](benchmark-results/general-cpu/26q-production-cx-z-2026-12-10/results.json)

The four FP64 losses from the original 28-qubit one-worker screen were replayed
on the exact inputs. Rust was ahead in each replay. The previously measured
RZ losses did not reproduce on the pre-change binary either.

| 28-qubit FP64 case | Pre-change Rust | Patched Rust | Aer |
|---|---:|---:|---:|
| Diagonal, global | 10.907 s | 6.903 s | 18.845 s |
| Mixed, local | 16.675 s | 7.810 s | 19.705 s |
| RZ, low wire | 15.362 s | 14.782 s | 21.143 s |
| RZ, high wire | 15.132 s | 14.875 s | 22.683 s |

28-qubit figures are single screening runs, not repeated-trial medians. The
diagonal/RZ binary adds phase batching to the signed rewrite. The mixed-local
binary also includes the real-coefficient H/Ry kernels and the fusion updates.
[Diagonal and RZ results](benchmark-results/general-cpu/28q-production-followup-2026-12-10/diagonal-and-rz-1t/results.json) · [Mixed-local results](benchmark-results/general-cpu/28q-production-followup-2026-12-10/mixed-local-1t/results.json)

The combined build won **60/60** comparisons in the 26-qubit one-worker
regression screen. The median Aer/Rust ratio was **2.67× FP64** and
**3.73× FP32**, with all 90 sampled-amplitude checks passing. This was one
trial per workload and precision, and it excludes the 136-layer
random-matching workload. On the shorter random-matching case, the combined
build used 104 structured blocks and ran in 6.823 s FP64 versus Aer’s
21.211 s. The stock compiler had used generic 4×4 updates for those blocks.
[26-qubit regression screen](benchmark-results/general-cpu/26q-production-screen-2026-12-10/results.json)

The four-worker replay independently verifies each backend’s worker count.
The two 25-qubit Bell circuits use the historical 521-gate inputs and three
trials. The deep 28-qubit rotation circuit uses its saved 3,116-gate input and
one trial per precision. The new dependency planner cuts its plan from
2,658 operations to 200.

| Four-worker case | Precision | Patched Rust | Aer |
|---|---|---:|---:|
| 25q scrambled Bell | FP64 | 1.312 s | 3.012 s |
| 25q random matching | FP64 | 1.454 s | 3.153 s |
| 25q scrambled Bell, 350 layers | FP64 | 48.919 s | 140.463 s |
| 28q deep global rotation | FP64 | 38.070 s | 57.465 s |
| 28q deep global rotation | FP32 | 32.556 s | 51.865 s |

The 350-layer circuit was measured once on each backend and all 67 probe
amplitudes passed. At one worker, the two 521-gate circuits also led Aer at
FP64 (3.447 s vs 9.420 s for scrambled Bell, and 3.463 s vs 9.143 s for random
matching). The 700-layer circuit was not rerun.

[25q Bell results](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/25q-bell-4t-verified/results.json) · [25q 350-layer results](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/25q-deep-bell-4t/results.json) · [28q deep rotation results](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/28q-deep-rotation-4t/results.json)

At four workers, the first combined build still lost the phase-stride FP64
case (0.873 s Rust vs 0.822 s Aer). Fusing independent CX pairs into exact
in-place permutations reduced the plan from 59 to 39 operations. In the
fresh three-way replay, Rust’s FP64 median was 0.686 s, versus 0.876 s for the
pre-pair build and 0.927 s for Aer. The FP32 medians were 0.366 s Rust and
0.835 s Aer. The plain CX control also stayed ahead at both precisions.

Only the two CX plans changed across the 31 saved 26-qubit entries after the
pair pass. Both were replayed with the final binary at one and four workers
and passed each amplitude check. [Four-worker CX replay](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/26q-linear-pairs-4t/results.json) · [One-worker CX replay](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/26q-linear-pairs-1t/results.json)

The 5,479-gate deep global diagonal circuit now uses 18 operations, with
one phase batch covering its 5,451 diagonal gates. A fresh four-worker Rust
run took 1.889 s FP64 and 1.003 s FP32, with both probe sets matching saved
Aer FP64 amplitudes. The Aer wall times of 283.060 s and 274.367 s are
historical and were not retimed in this pass.
[Rust rerun and saved Aer reference](benchmark-results/general-cpu/historical-loss-replay-2026-12-10/28q-deep-diagonal-rust-vs-saved-aer.json)
