# Statevector circuit width sweep

Rust and Qiskit Aer were compared on all five circuit families at 4, 8, 16, 24, and 28 qubits, using 1, 2, 4, and 8 state-update threads. The test used the current Rust release binary with native two-qubit matrix support, Qiskit 2.2.3, and Aer 0.17.2 on the same Apple M4 as the [previous benchmark](statevector_bencmarking.md).

## Circuit scaling

| Qubits | Grid | QAOA weighted edges | Ising grid edges | Random two-qubit unitaries | Repetition data / check qubits |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 2×2 | 5 | 4 | 6 | 2 / 2 |
| 8 | 2×4 | 14 | 10 | 12 | 4 / 4 |
| 16 | 4×4 | 37 | 24 | 24 | 8 / 8 |
| 24 | 4×6 | 61 | 38 | 36 | 12 / 12 |
| 28 | 4×7 | 73 | 45 | 42 | 14 / 14 |

- **Max-Cut QAOA.** Use the upper-left rectangle of the original 4×7 radio graph. Retain weights and edge order from the original list, renumber the retained sites in row-major order, and keep both QAOA layers and angles.
- **Ising quench.** Use the open rectangle in the table with the original Néel preparation, horizontal-then-vertical edge order, couplings, and two symmetric Trotter steps.
- **Variational ansatz.** Regenerate the same Ry/Rz and nearest-neighbor CX layers on a ring of the selected width with NumPy seed 2802.
- **Random two-qubit unitaries.** Generate a three-layer Qiskit Quantum Volume model circuit at the selected width with seed 2803.
- **Repetition-code syndrome.** Use half the wires for data and half for neighboring parity checks on a ring. Inject X at data wire `min(5, data_qubits - 1)`. At four qubits, the two check wires both read the parity of the same data pair.

All five regenerated 28-qubit circuits matched the original saved QPY circuits. Each circuit starts in the all-zero state and ends with one Z measurement per qubit. [Original circuit definitions](statevector_bencmarking.md#circuit-inputs)

## Timing and validation

Both engines use an FP32 CPU statevector, fusion, 2,048 terminal shots, all qubits active, and simulator seed 4367. Each setting has three paired trials with alternating engine order. Every timed sample uses a fresh Python process and an untimed 32-shot warmup. The timer covers the public `run().result()` call, including backend compilation and sampling. Widths are run in ascending order, with thread counts descending within each case and trial. There are 100 circuit × width × thread settings and 600 timed calls.

The runner checks the reported width and worker count, terminal sampling, and shot totals. Repetition-code runs also check the two analytic outcomes. Separate runs at four threads compare up to 32 final complex amplitudes for each of the 25 circuit/width combinations, with a relative L2 tolerance of `3e-5`. All checks passed. The largest relative L2 error was `1.412e-6`, on the 24-qubit Ising circuit. [Probe data and build fingerprints](benchmark-results/circuit-width-sweep-2026-12-21/results.json)

## Results

Each cell shows **Rust / Aer** median wall time over three trials. Rust led in 64 of the 100 settings, including all 40 at 24 and 28 qubits. At 4, 8, and 16 qubits, Rust led in 8 of 20 settings at each width. Aer led on every QAOA and Ising setting through 16 qubits. At 16 qubits and eight threads, the Rust QAOA public-call median was 83.09 ms and the reported native-execution median was 1.72 ms. The public timing includes the adapter's gate lowering.

### 4, 8, and 16 qubits (milliseconds)

| Qubits | Circuit | 1 thread | 2 threads | 4 threads | 8 threads |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Max-Cut QAOA | 13.474 / 0.627 | 13.452 / 0.643 | 13.718 / 0.646 | 13.354 / 0.664 |
| 4 | Ising quench | 11.171 / 0.634 | 11.282 / 0.667 | 11.582 / 0.628 | 11.356 / 0.650 |
| 4 | Variational ansatz | 0.419 / 0.626 | 0.462 / 0.697 | 0.449 / 0.591 | 0.433 / 0.698 |
| 4 | Random unitaries | 0.725 / 0.537 | 0.718 / 0.611 | 0.730 / 0.616 | 0.723 / 0.557 |
| 4 | Repetition syndrome | 0.318 / 0.555 | 0.353 / 0.610 | 0.353 / 0.537 | 0.352 / 0.659 |
| 8 | Max-Cut QAOA | 31.613 / 1.079 | 32.442 / 1.057 | 31.878 / 1.197 | 31.624 / 1.091 |
| 8 | Ising quench | 23.902 / 1.024 | 23.982 / 1.008 | 23.895 / 1.056 | 23.932 / 1.034 |
| 8 | Variational ansatz | 0.665 / 1.030 | 0.684 / 1.024 | 0.696 / 1.071 | 0.678 / 1.102 |
| 8 | Random unitaries | 1.105 / 0.861 | 1.065 / 0.857 | 1.076 / 0.794 | 1.051 / 0.852 |
| 8 | Repetition syndrome | 0.435 / 0.958 | 0.431 / 0.924 | 0.433 / 0.969 | 0.440 / 0.939 |
| 16 | Max-Cut QAOA | 84.102 / 9.465 | 82.968 / 5.843 | 82.818 / 4.342 | 83.086 / 4.949 |
| 16 | Ising quench | 57.086 / 9.582 | 55.946 / 5.767 | 55.166 / 4.356 | 56.190 / 4.574 |
| 16 | Variational ansatz | 3.425 / 5.405 | 2.804 / 3.501 | 2.628 / 2.787 | 2.999 / 2.810 |
| 16 | Random unitaries | 5.215 / 5.898 | 4.124 / 3.533 | 3.648 / 2.672 | 4.176 / 2.801 |
| 16 | Repetition syndrome | 1.012 / 2.974 | 0.915 / 1.864 | 0.869 / 1.373 | 1.054 / 1.456 |

### 24 and 28 qubits (seconds)

| Qubits | Circuit | 1 thread | 2 threads | 4 threads | 8 threads |
| ---: | --- | ---: | ---: | ---: | ---: |
| 24 | Max-Cut QAOA | 1.023 / 2.842 | 0.646 / 1.490 | 0.466 / 0.871 | 0.397 / 0.801 |
| 24 | Ising quench | 1.289 / 2.870 | 0.743 / 1.474 | 0.489 / 0.850 | 0.399 / 0.802 |
| 24 | Variational ansatz | 0.518 / 1.191 | 0.282 / 0.612 | 0.236 / 0.355 | 0.208 / 0.324 |
| 24 | Random unitaries | 1.065 / 1.713 | 0.586 / 0.877 | 0.401 / 0.508 | 0.317 / 0.470 |
| 24 | Repetition syndrome | 0.170 / 0.652 | 0.125 / 0.336 | 0.107 / 0.196 | 0.100 / 0.192 |
| 28 | Max-Cut QAOA | 16.685 / 56.436 | 10.094 / 32.902 | 6.976 / 20.471 | 5.196 / 12.886 |
| 28 | Ising quench | 22.369 / 54.344 | 12.637 / 31.985 | 8.265 / 19.811 | 6.022 / 12.440 |
| 28 | Variational ansatz | 9.394 / 23.510 | 5.124 / 13.201 | 3.939 / 7.482 | 3.468 / 4.912 |
| 28 | Random unitaries | 18.798 / 31.577 | 11.172 / 17.173 | 7.228 / 10.455 | 5.334 / 6.912 |
| 28 | Repetition syndrome | 2.918 / 11.541 | 2.183 / 6.167 | 1.902 / 3.659 | 1.817 / 2.780 |

[Timing CSV with ranges and speed ratios](benchmark-results/circuit-width-sweep-2026-12-21/results.csv) · [Raw timing and counts](benchmark-results/circuit-width-sweep-2026-12-21/samples.jsonl) · [Circuit and build manifest](benchmark-results/circuit-width-sweep-2026-12-21/run.json)

## Reproduce

Build the current Rust release binary and use the pinned [benchmark Python environment](statevector_bencmarking.md#run-the-four-circuit-sweep). Use a fresh output path.

```sh
cargo build --locked --release --bin statevector
caffeinate -i .venv-rebuild/bin/python -B tools/benchmark_practitioner_circuits.py \
  --qubits 4 8 16 24 28 --threads 1 2 4 8 --repetitions 3 \
  --cases maxcut-qaoa ising-quench variational-ansatz random-unitaries repetition-syndrome \
  --out benchmark-results/circuit-width-replay
```

[Runner](tools/benchmark_practitioner_circuits.py)
