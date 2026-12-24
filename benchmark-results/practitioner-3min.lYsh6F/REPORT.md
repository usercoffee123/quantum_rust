# Three-minute statevector comparisons

December 24, 2026. Apple M4, macOS-27.2.1-arm64-arm-64bit, Qiskit 2.2.3, Qiskit Aer 0.17.2.
All selected cases use 26 qubits, a 512 MiB FP32 state, four threads, seed 101,
fusion, one warmup per engine, and 12 timed trials per engine in rotated order.
Each case checked cross-engine agreement on 256 amplitudes before timing
requests that returned 16 amplitude probes.

Backend columns show median end-to-end seconds per request. Wall time
includes validation, warmup, all three engines, and report generation.

| Circuit and topology | Layers | Circuit depth | Two-qubit gates | Native Rust (s) | QBLAS SIMD (s) | Aer (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [MaxCut QAOA, ring with long-range matching](maxcut-2/REPORT.md) | 4 | 113 | 156 | 2.553 | 2.563 | 7.629 | 179.4 |
| [Ising quench, open 2D grid](ising-1/REPORT.md) | 4 | 29 | 164 | 3.068 | 1.796 | 8.508 | 187.8 |
| [Hardware-efficient VQE, alternating nearest neighbors](vqe-2/REPORT.md) | 9 | 27 | 113 | 2.184 | 1.954 | 7.917 | 166.9 |
| [Random SU(4), random two-qubit matchings](su4-2/REPORT.md) | 7 | 7 | 91 | 4.379 | 1.614 | 7.058 | 184.7 |

## Speedups against Aer

Ratios are medians of paired trials. Parentheses give 95% bootstrap intervals.

| Circuit | Aer / native Rust | Aer / QBLAS SIMD |
| --- | ---: | ---: |
| MaxCut QAOA, ring with long-range matching | 2.97× (2.957–2.991×) | 2.97× (2.965–2.973×) |
| Ising quench, open 2D grid | 2.77× (2.76–2.78×) | 4.75× (4.71–4.78×) |
| Hardware-efficient VQE, alternating nearest neighbors | 3.60× (3.57–3.62×) | 4.01× (3.97–4.05×) |
| Random SU(4), random two-qubit matchings | 1.61× (1.58–1.64×) | 4.43× (4.34–4.47×) |

## Run selection and replay

The comparison uses the passing run closest to 180 seconds for each topology.
The 12-layer VQE and eight-layer SU(4) runs served as calibration.
The first MaxCut attempt was excluded after the older macOS psutil counter
increased. The harness now reads actual swap-outs from vm_stat on macOS.
[psutil counter issue](https://github.com/giampaolo/psutil/pull/3117)

Commands, elapsed times, and paths to raw results are in [runs.json](runs.json).
Paths are relative to the checkout. To replay a saved circuit, build the release
binary and run the worker from the repository root.

```sh
cargo build --locked --release --bin statevector
.venv-rebuild/bin/python tools/benchmark_statevector.py --worker \
  benchmark-results/practitioner-3min.lYsh6F/ising-1/cases/26q-f32-ising_quench-4d-101.json \
  "$(mktemp -t statevector-replay)"
```

| Circuit | Layers | Attempt | Wall (s) | Outcome |
| --- | ---: | ---: | ---: | --- |
| [MaxCut QAOA, ring with long-range matching](maxcut-1/REPORT.md) | 4 | 1 | 183.0 | swapped |
| [MaxCut QAOA, ring with long-range matching](maxcut-2/REPORT.md) | 4 | 2 | 179.4 | passed |
| [Ising quench, open 2D grid](ising-1/REPORT.md) | 4 | 1 | 187.8 | passed |
| [Hardware-efficient VQE, alternating nearest neighbors](vqe-1/REPORT.md) | 12 | 1 | 234.0 | passed |
| [Random SU(4), random two-qubit matchings](su4-1/REPORT.md) | 8 | 1 | 213.4 | passed |
| [Hardware-efficient VQE, alternating nearest neighbors](vqe-2/REPORT.md) | 9 | 2 | 166.9 | passed |
| [Random SU(4), random two-qubit matchings](su4-2/REPORT.md) | 7 | 2 | 184.7 | passed |
