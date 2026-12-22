# Small-circuit profiling and fixes

This investigation covers the 36 settings where Rust trailed Aer in the [original width sweep](latest_timing_results.md#results). The inputs were the exact saved QPY files for Max-Cut QAOA, the Ising quench, random two-qubit unitaries at 4–16 qubits, and the 16-qubit variational ansatz at eight threads. Each simulation used FP32 CPU statevectors, fusion, 2,048 terminal shots, and seed 4367.

## Backend verification

The installed Aer 0.17.2 controller links Apple's Accelerate framework and contains its own OpenMP statevector kernels. Every one of the 108 original Rust calls across the selected settings reported the native backend with zero BLAS blocks. Even the repository's historical OpenBLAS-enabled planner skipped circuits under 20 qubits. These profiles therefore compare the Rust and Aer execution paths that produced the circuit timings. [Binary linkage and historical dispatch](benchmark-results/small-circuit-profiles-2026-12-21/backend-linkage.txt) · [Original timing journal](benchmark-results/circuit-width-sweep-2026-12-21/samples.jsonl)

## How the profiles were recorded

The slow-side Rust binary and Python adapter were saved before editing. The profiling harness repeats each conditioned input in its own timestamped window, which gives Instruments samples even for calls that last less than a millisecond. It uses one recording at a time. Each window sets the requested state-update thread count through the engine API and verifies that count in result metadata. The profile processes stay open between windows and can retain idle threads. Time Profiler separates the Rust Python API process from its native worker. CPU Counters records L1D and data/instruction translation metrics for those two PIDs and for the Aer process in separate passes. System Trace records scheduled thread intervals and the two core classes.

The baseline also includes separate Python `cProfile` windows. Their elapsed timings include profiler overhead. They identify functions and the work performed by the Python adapter. Timed comparison results are collected by a separate uninstrumented runner. [Capture code](benchmark-results/small-circuit-profiles-2026-12-21/capture_batches.py) · [Python breakdown for all 36 settings](benchmark-results/small-circuit-profiles-2026-12-21/python-hotspots.csv)

## What caused the losses

- **QAOA and Ising.** Rust's Python adapter sent every RZZ instruction through a separate Qiskit transpilation call. At 4 qubits and eight threads, the profiled QAOA call spent 16.05 of 17.31 ms in transpilation. At 8 qubits and two threads this was 45.75 of 48.50 ms. At 16 qubits and eight threads it was 125.09 of 136.20 ms. The existing native compiler already recognizes the resulting CNOT–Rz–CNOT pattern as a parity rotation.
- **Random two-qubit unitaries.** At 4 qubits and eight threads, each profiled Rust call spent about 0.147 ms creating a standard gate map and 0.099 ms in Qiskit's unitary predicate. At 16 qubits and eight threads the corresponding costs were 0.175 and 0.425 ms, with another 0.314 ms encoding the native request and 0.202 ms decoding the response. These measurements include instrumentation overhead.
- **Terminal sampling.** The Rust worker trace sampled `ClassicalWord::write` inside terminal sampling. Width and layout are known for these jobs, and a full-register identity measurement can pack the sampled bits in one operation. The accumulated-probability table can also be constructed in the same pass that reads the state.
- **Native two-qubit updates.** In the 16-qubit, eight-thread random-unitary window, 53.7% of the 1,986 Rust worker samples landed in fused-gate application stacks and 39.1% in Rayon stacks. In Aer, 55.8% of 5,277 samples landed in its C++ controller and 42.2% in OpenMP stacks. Aer’s most frequent native leaf was its specialized `apply_matrix_n<2>` kernel at 36.1%. These percentages describe sampled CPU stacks within each PID. The Rust API process is profiled separately.
- **Native parity and variational updates.** `ParityPhaseBatch::new` accounted for about 21% of the 115 Rust worker samples in the 16-qubit, eight-thread QAOA window. In the 16-qubit, eight-thread variational window, 14.3% of the 230 worker samples were associated with sampling and results, 33.0% with fused-gate application, and 33.9% with Rayon.

## Fixes

- Lower standard Qiskit RZZ directly into the exact CNOT–Rz–CNOT sequence. Preserve operand order, symbolic bindings, and any original labeled noise rule.
- Build Qiskit's standard gate metadata lazily when the noise path consults it. Keep the existing entrywise complex Gram-matrix tolerance for unitary validation and serialize validated matrices from a contiguous NumPy view.
- Build parity phase tables by extending the completed low-wire prefix one bit at a time and applying only the terms that depend on the new highest low bit. Preserve cross-wire handling and the original exact FP16 replay path.
- Skip Rayon iterator layers in fused two-qubit updates when a state, block, or stripe maps to one work unit. The existing parallel partitioning still applies when that layer supplies multiple units.
- Build the CDF for full-register terminal sampling in a single pass. Pack the sampled classical word directly for an identity mapping without readout error, preserving seeded Pauli flips and leaving the general mapped and noisy cases on their existing path.

[Qiskit adapter](tools/qiskit_rust_adapter.py) · [Parity phase tables](src/diagonal.rs) · [Fused two-qubit traversal](src/fusion.rs) · [Terminal sampling](src/program/measurement.rs)

## Baseline hardware counters and scheduling

Each hardware result is matched to the original circuit, width, requested state-update thread count, execution metadata, and Instruments PID. Counter rates divide the summed speculative events by the corresponding summed denominator. They describe the captured intervals within each window. Scheduler means divide scheduled running time by the trimmed wall-clock interval, and peaks count simultaneous running threads over those same intervals. A brief scheduler peak can include the Rust native worker's main thread as well as its Rayon threads. [Per-window rates, occupancy, and coverage](benchmark-results/small-circuit-profiles-2026-12-21/hardware-windows.csv) · [Trace parser](benchmark-results/small-circuit-profiles-2026-12-21/analyze_counters_scheduler.py)

System Trace recorded running events for both Rust processes and for the attached Aer process in all 36 settings. With 16 qubits and eight requested threads, the Rust worker averaged 0.10 running threads for QAOA, 0.22 for Ising, 3.28 for the variational ansatz, and 2.78 for random unitaries. The table adds the Rust API process and shows Aer occupancy from the matching settings. Scheduled running occupancy covers the repeated-call windows and includes simulator kernels, runtime spinning, and other runtime overhead. [Rust scheduler analysis](benchmark-results/small-circuit-profiles-2026-12-21/rust-scheduler.analysis.json) · [Aer scheduler windows](benchmark-results/small-circuit-profiles-2026-12-21/hardware-windows.csv)

| 16 qubits, 8 requested threads | Rust total mean / peak | Aer total mean / peak | Rust performance-core mean / peak | Aer performance-core mean / peak | Rust efficiency-core mean / peak | Aer efficiency-core mean / peak |
|---|---:|---:|---:|---:|---:|---:|
| Max-Cut QAOA | 1.06 / 9 | 7.68 / 9 | 1.02 / 4 | 2.77 / 4 | 0.03 / 5 | 4.91 / 6 |
| Ising quench | 1.15 / 9 | 7.78 / 8 | 1.06 / 4 | 2.89 / 3 | 0.09 / 5 | 4.88 / 6 |
| Variational ansatz | 3.61 / 9 | 7.78 / 9 | 2.21 / 4 | 2.82 / 3 | 1.40 / 6 | 4.97 / 6 |
| Random two-qubit unitaries | 3.20 / 9 | 7.71 / 9 | 1.74 / 4 | 2.80 / 4 | 1.46 / 6 | 4.91 / 6 |

The original Rust L1D exports use a 60 ms trim at each window boundary, the Rust scheduler uses 20 ms, and the short TLB and Aer traces use 10 ms. Counter intervals must lie entirely within the retained window. Scheduler intervals are clipped to its boundaries. Aer counter windows whose events span less than half of the window are flagged as partial. Rates with fewer than 10 retained intervals are flagged as sparse. The per-window CSV preserves attempts, indicates the source used in each summary, and includes the monitored PID and the fraction of the window spanned by counter events. [Coverage and summary script](benchmark-results/small-circuit-profiles-2026-12-21/summarize_hardware.py)

The medians below use one covered window per setting and process, with each window's rate computed from its summed counters. All 36 settings have coverage in every requested counter mode and scheduler target.

| Median counter rate across 36 settings | Rust Python API | Rust native worker | Aer Python process |
|---|---:|---:|---:|
| L1D load misses per 100 load micro-ops | 3.349 | 1.103 | 1.011 |
| L1D store misses per 100 store micro-ops | 3.076 | 2.275 | 1.775 |
| L1D writebacks per 1,000 cycles | 7.596 | 2.884 | 4.954 |
| L1 data TLB misses per 100 access events | 1.279 | 0.1986 | 0.2142 |
| L2 TLB misses per 1,000 cycles in data pass | 0.6746 | 0.2977 | 0.1885 |
| Data page walks per 1,000 cycles | 0.6754 | 0.3169 | 0.1928 |
| L1 instruction TLB misses per 1,000 cycles | 0.4818 | 0.1337 | 0.07967 |
| L2 TLB misses per 1,000 cycles in instruction pass | 0.7126 | 0.6013 | 0.3283 |
| Instruction page walks per 1,000 cycles | 0.7149 | 0.6135 | 0.3325 |

Longer Rust worker retries resolved four sparse windows. The data TLB pass initially retained 5 intervals for 8-qubit Ising and 7 for 16-qubit QAOA. The instruction TLB pass initially retained 5 for 8-qubit QAOA and 8 for 8-qubit Ising. All four ran at one requested thread. In the Aer L1D pass at four threads, the first 16-qubit Ising window had no target events, and the neighboring random-unitary window had events across only the final 19.5% of its trimmed interval. An attached two-window retry recovered both. Short singleton recordings recovered the remaining eight-thread L1D settings after save failures. Two Aer eight-thread instruction TLB windows had possible overlap with parsing a previous trace. An independent recording recovered both with the parser stopped, and the summary uses that retake. [All windows and coverage flags](benchmark-results/small-circuit-profiles-2026-12-21/hardware-windows.csv) · [Clean Aer instruction TLB retake](benchmark-results/small-circuit-profiles-2026-12-21/aer-parent-itlb-t8-clean-pair3.analysis.json)

## Validation

The locked offline release build passed, along with 130 Rust tests and 148 Python tests. At four threads, all 10 saved QPY inputs passed the FP32 amplitude probe comparison with Aer 0.17.2. Relative L2 errors ranged from `3.63e-8` for 4-qubit random unitaries to `9.84e-7` for the 16-qubit Ising quench, below the `3e-5` tolerance. [Per-input probe results](benchmark-results/small-circuit-profiles-2026-12-21/fixed-probes.json)

## Before-and-after timings

The December 22, 2026 retiming ran on an Apple M4 with four performance cores and six efficiency cores, macOS 27.2.1, and Qiskit 2.2.3. Five trials per engine and setting produced 540 timed calls with Instruments stopped. Each call ran in a fresh process after warmup. The runner rotated the order of archived Rust, patched Rust, and Aer and timed the public backend call through result retrieval. The table reports median wall times in milliseconds. Rust speedup divides the archived Rust median by the patched Rust median. [Raw samples](benchmark-results/small-circuit-profiles-2026-12-21/before-after-samples.jsonl) · [CSV with ranges and native timings](benchmark-results/small-circuit-profiles-2026-12-21/before-after.csv) · [JSON with binary fingerprints](benchmark-results/small-circuit-profiles-2026-12-21/before-after.json)

Patched Rust improved by 1.05× to 36.90× across all 36 settings and beat Aer in 27. Aer retained the lower median for 8-qubit QAOA at 2, 4, and 8 threads, 8-qubit Ising at 4 and 8 threads, 16-qubit variational ansatz at 8 threads, and 16-qubit random unitaries at 2, 4, and 8 threads. The largest gap was the eight-thread random-unitary circuit at 3.787 ms in Rust versus 3.043 ms in Aer, about 24% longer. The trial ranges overlapped in seven of the nine losses. All five Rust trials were slower than all five Aer trials for the two- and eight-thread random-unitary settings at 16 qubits.

| Circuit | Qubits | Threads | Rust baseline (ms) | Rust patched (ms) | Aer (ms) | Rust speedup | Lower median |
|---|---:|---:|---:|---:|---:|---:|---|
| Max-Cut QAOA | 4 | 1 | 13.843 | 0.375 | 0.685 | 36.90× | Rust |
| Max-Cut QAOA | 4 | 2 | 14.075 | 0.401 | 0.699 | 35.07× | Rust |
| Max-Cut QAOA | 4 | 4 | 13.841 | 0.400 | 0.672 | 34.60× | Rust |
| Max-Cut QAOA | 4 | 8 | 14.042 | 0.404 | 0.732 | 34.77× | Rust |
| Ising quench | 4 | 1 | 11.809 | 0.369 | 0.668 | 32.03× | Rust |
| Ising quench | 4 | 2 | 11.919 | 0.397 | 0.725 | 29.99× | Rust |
| Ising quench | 4 | 4 | 12.020 | 0.388 | 0.683 | 30.97× | Rust |
| Ising quench | 4 | 8 | 11.864 | 0.402 | 0.757 | 29.49× | Rust |
| Random two-qubit unitaries | 4 | 1 | 0.748 | 0.508 | 0.581 | 1.47× | Rust |
| Random two-qubit unitaries | 4 | 2 | 0.770 | 0.529 | 0.651 | 1.45× | Rust |
| Random two-qubit unitaries | 4 | 4 | 0.755 | 0.524 | 0.583 | 1.44× | Rust |
| Random two-qubit unitaries | 4 | 8 | 0.787 | 0.535 | 0.669 | 1.47× | Rust |
| Max-Cut QAOA | 8 | 1 | 33.502 | 1.110 | 1.119 | 30.19× | Rust |
| Max-Cut QAOA | 8 | 2 | 32.553 | 1.144 | 1.099 | 28.46× | Aer |
| Max-Cut QAOA | 8 | 4 | 32.250 | 1.112 | 1.104 | 29.00× | Aer |
| Max-Cut QAOA | 8 | 8 | 32.481 | 1.167 | 1.105 | 27.83× | Aer |
| Ising quench | 8 | 1 | 24.305 | 1.055 | 1.081 | 23.03× | Rust |
| Ising quench | 8 | 2 | 24.370 | 1.040 | 1.062 | 23.43× | Rust |
| Ising quench | 8 | 4 | 24.519 | 1.068 | 1.051 | 22.96× | Aer |
| Ising quench | 8 | 8 | 24.612 | 1.104 | 1.031 | 22.30× | Aer |
| Random two-qubit unitaries | 8 | 1 | 1.116 | 0.810 | 0.894 | 1.38× | Rust |
| Random two-qubit unitaries | 8 | 2 | 1.161 | 0.836 | 0.891 | 1.39× | Rust |
| Random two-qubit unitaries | 8 | 4 | 1.117 | 0.820 | 0.946 | 1.36× | Rust |
| Random two-qubit unitaries | 8 | 8 | 1.158 | 0.842 | 0.878 | 1.38× | Rust |
| Max-Cut QAOA | 16 | 1 | 84.616 | 5.489 | 9.558 | 15.42× | Rust |
| Max-Cut QAOA | 16 | 2 | 83.079 | 4.675 | 5.848 | 17.77× | Rust |
| Max-Cut QAOA | 16 | 4 | 82.971 | 4.175 | 4.294 | 19.87× | Rust |
| Max-Cut QAOA | 16 | 8 | 83.970 | 4.523 | 4.853 | 18.57× | Rust |
| Ising quench | 16 | 1 | 58.134 | 5.414 | 9.698 | 10.74× | Rust |
| Ising quench | 16 | 2 | 57.588 | 3.970 | 5.754 | 14.51× | Rust |
| Ising quench | 16 | 4 | 58.384 | 3.439 | 4.653 | 16.98× | Rust |
| Ising quench | 16 | 8 | 56.053 | 3.821 | 4.574 | 14.67× | Rust |
| Variational ansatz | 16 | 8 | 3.221 | 3.081 | 2.845 | 1.05× | Aer |
| Random two-qubit unitaries | 16 | 2 | 4.274 | 3.970 | 3.596 | 1.08× | Aer |
| Random two-qubit unitaries | 16 | 4 | 3.876 | 3.283 | 2.762 | 1.18× | Aer |
| Random two-qubit unitaries | 16 | 8 | 4.276 | 3.787 | 3.043 | 1.13× | Aer |
