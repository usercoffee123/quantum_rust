# 26-qubit single-thread Rust vs Qiskit Aer

Rust was faster in **51/58** matched comparisons across all 29 circuits.

| Precision | Rust faster | Median speedup | Range | Total Rust | Total Aer |
|---|---:|---:|---:|---:|---:|
| FP64 | 25/29 | 1.44× | 0.43–4.35× | 182.28 s | 242.89 s |
| FP32 | 26/29 | 1.88× | 0.84–6.56× | 143.03 s | 227.04 s |

Speedup is Aer wall time divided by Rust wall time. Values above 1 favor Rust. Totals sum the 29 per-circuit times.

## Method

Qiskit 2.2.3, Qiskit Aer 0.17.2, and the current Rust checkout built in release mode without experimental features on macOS-27.2.1-arm64-arm-64bit. The checkout had local Rust changes, and the raw results record the base commit, Rust source diff hash, and release binary hash.

The benchmark ran the exact 29 workloads from the earlier 26-qubit suite, including 17 circuits and 12 phase microbenchmarks. Both backends ran the same ordered gates and amplitude probes at matching precision. Fusion was off for the 12 microbenchmarks and on elsewhere. Each of the 116 measurements starts with a fresh state. Backend order rotates across circuits. Circuit construction and Rust process startup are outside the timer. Rust request processing and Aer job handling are included. These are single measurements, not repeated-trial averages.

Rust reported one thread and Aer reported one state-update worker in every measurement.

87/87 comparisons passed sampled-amplitude checks against Rust FP64 using the repository's precision-specific tolerances. The checks do not cover the full state vector.

## Where Aer was faster

- **FP64** — `mixed-global`, `random_matching`, `micro-z-high`, `micro-s-middle`.
- **FP32** — `mixed-low-control`, `scrambled_bell`, `random_matching`.

Aer's largest lead was on FP64 `mixed-global`, at 6.11 s versus Rust's 14.27 s.

## Full timings

| Circuit | Gates | Rust FP64 (s) | Aer FP64 (s) | FP64 speedup | Rust FP32 (s) | Aer FP32 (s) | FP32 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| rotation-global | 90 | 1.945 | 2.972 | 1.53× | 1.522 | 2.981 | 1.96× |
| rotation-local | 90 | 2.368 | 3.060 | 1.29× | 1.715 | 3.216 | 1.88× |
| rotation-low-control | 90 | 1.961 | 4.153 | 2.12× | 1.724 | 3.340 | 1.94× |
| entangling-global | 90 | 3.312 | 7.972 | 2.41× | 2.910 | 7.398 | 2.54× |
| entangling-local | 90 | 3.576 | 15.565 | 4.35× | 2.812 | 8.036 | 2.86× |
| entangling-low-control | 90 | 3.346 | 9.896 | 2.96× | 3.166 | 9.663 | 3.05× |
| diagonal-global | 90 | 2.701 | 5.623 | 2.08× | 2.260 | 5.079 | 2.25× |
| diagonal-local | 90 | 4.896 | 7.666 | 1.57× | 2.804 | 4.469 | 1.59× |
| diagonal-low-control | 90 | 4.502 | 6.608 | 1.47× | 3.198 | 5.890 | 1.84× |
| mixed-global | 90 | 14.275 | 6.107 | 0.43× | 5.384 | 7.127 | 1.32× |
| mixed-local | 90 | 3.843 | 5.444 | 1.42× | 5.121 | 5.230 | 1.02× |
| mixed-low-control | 90 | 4.767 | 7.571 | 1.59× | 5.927 | 5.708 | 0.96× |
| mixed-high-target | 90 | 2.851 | 3.988 | 1.40× | 2.799 | 3.069 | 1.10× |
| diagonal-high-target | 90 | 2.952 | 3.315 | 1.12× | 2.562 | 3.319 | 1.30× |
| scrambled_bell | 538 | 21.512 | 31.014 | 1.44× | 28.107 | 23.651 | 0.84× |
| random_matching | 546 | 36.693 | 26.596 | 0.72× | 25.644 | 23.883 | 0.93× |
| cx_stride | 90 | 3.376 | 4.717 | 1.40× | 1.878 | 4.196 | 2.23× |
| micro-z-low | 90 | 6.507 | 7.865 | 1.21× | 4.702 | 8.979 | 1.91× |
| micro-z-middle | 90 | 2.928 | 6.267 | 2.14× | 3.480 | 6.893 | 1.98× |
| micro-z-high | 90 | 6.548 | 5.730 | 0.88× | 2.407 | 5.419 | 2.25× |
| micro-s-low | 90 | 4.279 | 5.259 | 1.23× | 3.263 | 4.205 | 1.29× |
| micro-s-middle | 90 | 5.487 | 4.503 | 0.82× | 2.524 | 4.561 | 1.81× |
| micro-s-high | 90 | 3.471 | 9.938 | 2.86× | 3.428 | 4.464 | 1.30× |
| micro-t-low | 90 | 5.146 | 7.352 | 1.43× | 4.350 | 28.557 | 6.56× |
| micro-t-middle | 90 | 3.641 | 6.224 | 1.71× | 2.419 | 4.938 | 2.04× |
| micro-t-high | 90 | 3.062 | 5.177 | 1.69× | 2.224 | 4.792 | 2.15× |
| micro-rz-low | 90 | 8.204 | 11.118 | 1.36× | 4.781 | 8.555 | 1.79× |
| micro-rz-middle | 90 | 7.722 | 8.817 | 1.14× | 6.163 | 11.495 | 1.86× |
| micro-rz-high | 90 | 6.404 | 12.372 | 1.93× | 3.757 | 7.929 | 2.11× |

## Reproduce

From the repository root:

```sh
cargo build --release --bin statevector --offline
.venv-rebuild/bin/python benchmark-results/general-cpu/26q-single-thread-rust-aer/run.py --resume
.venv-rebuild/bin/python benchmark-results/general-cpu/26q-single-thread-rust-aer/report.py
```

The runner checks the build and workload metadata before resuming. To run from scratch, use a fresh output directory at the same folder depth.

[CSV](results.csv) · [Raw results](results.json) · [Exact workloads](workloads.json) · [Runner](run.py) · [Run log](run.log)
