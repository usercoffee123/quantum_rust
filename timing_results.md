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
