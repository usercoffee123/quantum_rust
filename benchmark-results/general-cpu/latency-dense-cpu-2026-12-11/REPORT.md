# Legacy request latency and matched dense CPU replay

December 11, 2026 on arm64 macOS. The candidate was `664a81b` plus the legacy CLI pool guard, before unrelated changes in this iteration. The patch skips starting a Rayon pool when the state is smaller than the parallel threshold. It keeps the requested worker count in JSON, rejects zero workers, and still honors a forced parallel threshold of zero.

## Small legacy requests

A 12-qubit FP64 four-gate circuit used persistent JSONL processes and requested four complex probes without a full state or norm. There were 20 warmups and 240 measured requests per cell, rotating before and after binaries and thread settings. Every returned probe and the requested-worker and threshold metadata matched the reference for the configuration.

| Requested workers and threshold | Baseline request (µs) | Patched request (µs) | Baseline gates (µs) | Patched gates (µs) |
|---|---:|---:|---:|---:|
| One, default | 28.67 | 27.31 | 9.58 | 9.67 |
| Four, default | 46.96 | 28.04 | 9.58 | 9.58 |
| Four, forced parallel | 54.90 | 53.31 | 13.33 | 13.90 |

With four workers requested below the default threshold, warm request latency fell **40%** without a measurable change to the gate timer. This comparison excludes process startup and request encoding. It includes transport, fresh state allocation, compiling/executing the circuit and parsing the result.

Separate child-process resource measurements used four order-rotated bursts of 5,000 below-threshold requests per binary. Median child system CPU dropped from 448 ms to 10.4 ms, user CPU from 287 ms to 85 ms, and involuntary context switches from 50,045 to 86. Voluntary context switches were 5,000 in both. These are process-wide counters, not stack samples. The sandbox denied `sample` inspection of the child. [Latency samples](legacy-latency.json) · [Process profile](process-profile.json)

## Rust vs Aer on bounded dense CPU workloads

Rust won **18 of 18** measured medians, from **1.19× to 4.89×** in this screen. Qiskit 2.2.3 and Aer 0.17.2 used CPU statevector simulation with matched precision and one or four actual state-update workers, as verified by Aer metadata. Both engines used fusion and Rust also enabled its production CX pass. Each row uses three order-rotated trials. Each engine starts from a fresh state each time and only one executes at a time. Imports, circuit construction, process startup and correctness checks were excluded. Rust timing includes JSON transport and response parsing. Aer timing includes job execution and result creation, before Python extracts the saved amplitudes.

Correctness compares 66–67 raw complex amplitudes per trial with Aer FP64, with no global-phase alignment. All probe checks passed. The phase-stride fixture includes both occupied and unoccupied basis indices. The 20-qubit long case is the 136-layer workload shape generated at a smaller width, not the original 26-qubit fixture.

| Qubits | Workload | Workers | Precision | Rust (ms) | Aer (ms) | Aer / Rust | Max absolute probe error |
|---:|---|---:|---|---:|---:|---:|---:|
| 24 | cx_stride_phase_512 | 1 | f64 | 197.75 | 558.41 | 2.82× | 1e-17 |
| 24 | cx_stride_phase_512 | 1 | f32 | 118.81 | 547.14 | 4.61× | 1.9e-09 |
| 24 | mixed-local | 1 | f64 | 456.69 | 1087.17 | 2.38× | 2e-18 |
| 24 | mixed-local | 1 | f32 | 336.39 | 1055.61 | 3.14× | 3.2e-10 |
| 24 | mixed-global | 1 | f64 | 448.25 | 1371.09 | 3.06× | 1e-18 |
| 24 | mixed-global | 1 | f32 | 284.25 | 1388.62 | 4.89× | 1.1e-10 |
| 24 | random_matching_8_layers | 1 | f64 | 1556.72 | 4604.94 | 2.96× | 1.1e-18 |
| 24 | random_matching_8_layers | 1 | f32 | 1473.11 | 4533.63 | 3.08× | 3.3e-10 |
| 24 | cx_stride_phase_512 | 4 | f64 | 146.20 | 176.43 | 1.21× | 1e-17 |
| 24 | cx_stride_phase_512 | 4 | f32 | 75.71 | 182.23 | 2.41× | 1.9e-09 |
| 24 | mixed-local | 4 | f64 | 236.41 | 425.86 | 1.80× | 2e-18 |
| 24 | mixed-local | 4 | f32 | 147.30 | 382.07 | 2.59× | 3.2e-10 |
| 24 | mixed-global | 4 | f64 | 364.68 | 435.78 | 1.19× | 1e-18 |
| 24 | mixed-global | 4 | f32 | 191.77 | 569.42 | 2.97× | 1.1e-10 |
| 24 | random_matching_8_layers | 4 | f64 | 663.87 | 1462.52 | 2.20× | 1.1e-18 |
| 24 | random_matching_8_layers | 4 | f32 | 484.64 | 1480.48 | 3.05× | 3.3e-10 |
| 20 | random_matching_136_layers | 1 | f64 | 1445.11 | 5834.12 | 4.04× | 1.5e-17 |
| 20 | random_matching_136_layers | 4 | f64 | 402.27 | 1346.93 | 3.35× | 1.5e-17 |

Four-worker FP64 mixed-global and phase stride were the closest comparisons. The four-worker FP64 random-matching trials also varied, with Rust measured at 0.639, 0.664 and 1.728 seconds. This screen does not establish parity across all hardware or sizes. In particular, the unresolved 29-qubit FP64 four-worker fixture uses an 8 GiB state alone and was not attempted on this 16 GiB host. The largest FP64 state here was 256 MiB and VM swap-in/out counters stayed at zero. [Summary and individual trials](dense-summary.json) · [24q one-worker raw](24q-1t.json.gz) · [24q four-worker raw](24q-4t.json.gz) · [20q long one-worker raw](20q-long-1t.json.gz) · [20q long four-worker raw](20q-long-4t.json.gz)

## Reproduction

Run from the repository root. Set `BASELINE` to a release `statevector` binary built at `664a81b` before the pool guard and `PATCHED` to the release binary that includes the guard. Timings and binary hashes are recorded in the JSON outputs.

```sh
report=benchmark-results/general-cpu/latency-dense-cpu-2026-12-11
scratch=$(mktemp -d)
python=.venv-rebuild/bin/python
"$python" "$report/legacy_latency.py" "$BASELINE" "$PATCHED" "$scratch/latency.json" --rounds 240
"$python" "$report/profile_legacy_process.py" "$BASELINE" "$PATCHED" "$scratch/profile.json"
"$python" "$report/make_workloads.py" 24 "$scratch/workloads-24q.json"
"$python" "$report/make_workloads.py" 20 "$scratch/workloads-20q-long.json" --long-only
for workers in 1 4; do
  "$python" tools/benchmark_saved_26q.py "$scratch/workloads-24q.json" \
    --qubits 24 --threads "$workers" --rounds 3 --binary "$PATCHED" --out "$scratch/24q-${workers}t"
  "$python" tools/benchmark_saved_26q.py "$scratch/workloads-20q-long.json" \
    --qubits 20 --threads "$workers" --rounds 3 --binary "$PATCHED" --out "$scratch/20q-long-${workers}t" --fp64-only
done
"$python" "$report/summarize_dense.py" "$scratch/dense-summary.json" \
  "$scratch/24q-1t" "$scratch/24q-4t" "$scratch/20q-long-1t" "$scratch/20q-long-4t"
```
