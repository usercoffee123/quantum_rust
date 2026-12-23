# Random two-qubit unitary statevector profile

In the original build, Aer was 2.08× faster at eight threads because it did substantially less gate work. Aer retained the arbitrary matrices and executed 39 full-state updates. Rust lowered the matrices to elementary gates and fused them into 124 matrix updates requiring 120 state traversals. Both engines averaged almost eight running workers during gate execution. The [native two-qubit follow-up](#native-two-qubit-follow-up) measures the updated path.

This profile uses the saved 28-qubit, depth-three circuit with 42 arbitrary two-qubit unitaries. Both simulators use a 2 GiB FP32 CPU statevector, terminal measurement of all qubits, 2,048 shots, and simulator seed 4367. The machine is an Apple M4 with four performance cores, six efficiency cores, and 16 GiB of RAM, running macOS 27.2.1. The source and binary are the same revisions as the original timing sweep. [Saved input and run setup](statevector_bencmarking.md) · [Profile capture manifest](benchmark-results/random-unitaries-profile-2026-12-21/captures.json)

## Uninstrumented baseline

| State-update threads | Rust median, s | Qiskit Aer median, s | Aer speedup |
| ---: | ---: | ---: | ---: |
| 1 | 56.676 | 31.067 | 1.82× |
| 2 | 33.074 | 17.572 | 1.88× |
| 4 | 20.312 | 10.357 | 1.96× |
| 8 | 13.938 | 6.716 | 2.08× |

These are the original five-trial medians. Timings from instrumented runs are identified separately below. [Original timing samples](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/samples.jsonl)

## Source paths

I read Qiskit 2.2.3 and Aer 0.17.2 at the commits recorded for the installed ARM64 wheels. Qiskit's circuit generator emits dense 4×4 matrices on the selected wire pairs. Aer accepts those matrices directly into its native operation list, fuses across compatible operations, and dispatches two-qubit matrices to the FP32 `Transformer::apply_matrix_n<2>` kernel. The kernel computes the four addresses for each independent amplitude group and uses an OpenMP loop to distribute those groups. [Version verification and source review](benchmark-results/random-unitaries-profile-2026-12-21/AER_SOURCE.md) · [Aer assembly](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/qiskit_aer/backends/aer_compiler.py#L947-L951) · [Dense kernel](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/src/simulators/statevector/transformer.hpp#L142-L164) · [OpenMP loop](https://github.com/Qiskit/qiskit-aer/blob/0.17.2/src/simulators/statevector/indexes.hpp#L307-L339)

Rust's Qiskit adapter accepts arbitrary one-qubit matrices directly. For a two-qubit matrix it transpiles the individual instruction into the Rust basis and checks that the local operator matches. One retained lowering contains 1,054 gates, of which 592 are Rz, 336 are Ry, 69 are CX, and 57 are CZ. The Rust compiler produced 124 dense two-qubit matrix operations from that stream. It grouped five tile-local operations into one sweep and executed the other 119 as standalone sweeps. This yields 120 traversals of the state. A compile-only build from the current Rust source reproduced those exact ordered matrices. Six timed requests captured from the profiled binary and six independent lowerings all produced the same traversal count. The source-level replay also checked every matrix and verified the retained lowering against all 42 original matrices. [Rust source review](benchmark-results/random-unitaries-profile-2026-12-21/RUST_SOURCE.md) · [Current-source plan counts](benchmark-results/random-unitaries-profile-2026-12-21/current-source-plan-check.json) · [Compiled plan validation](benchmark-results/random-unitaries-profile-2026-12-21/rust-plan-validation.json)

Aer’s verbose fusion output confirms that every executed unitary remained two qubits wide. Three pairs of commuting same-wire operations were combined, taking the gate-update count from 42 to 39. At one logical read and write of the 2 GiB state per traversal, this is 156 GiB of logical traffic for Aer versus about 480 GiB for Rust. The calculation models state-level sweeps. The cache counters measure events at a different level. [Aer verbose plan](benchmark-results/random-unitaries-profile-2026-12-21/verbose-aer-8t-r1.result.json) · [Rust matrix plan](benchmark-results/random-unitaries-profile-2026-12-21/rust-compiled-native-plan.json)

Rust reported the native backend and zero BLAS blocks. In the retained lowering, the longest contiguous block compatible with the BLAS wire constraints was 26 elementary gates. The planner required at least 32. [Historical BLAS selection](https://github.com/usercoffee123/quantum_rust/blob/2c95a91/src/blas.rs#L128-L150) · [Plan validation](benchmark-results/random-unitaries-profile-2026-12-21/rust-plan-validation.json)

## CPU hotspots

Eight-thread Time Profiler samples are summed across CPU threads, so sampled CPU seconds exceed wall seconds.

| Measurements at eight threads | Rust | Aer |
| --- | ---: | ---: |
| Profiled public call, wall seconds | 13.152 | 6.716 |
| Sampled CPU seconds | 92.049 | 51.707 |
| Dense gate-update subtree | 98.28% | 96.21% |

Rust's highest-weight leaf accounted for 73.29% of whole-process sample weight. Instruments printed it as `<deduplicated_symbol>`. Resolving its sampled addresses against the profiled binary maps it to the inlined four-row complex multiply in the FP32 dense matrix closure, sampled under `fusion::quads`. The Rust terminal sampler occupied another 1.33% of sample weight, or 1.22 CPU seconds on the calling thread. Its full-register path scans the state twice. Aer's fixed-width matrix arithmetic accounted for 86.07% of its sample weight, with another 5.05% in the enclosing OpenMP amplitude-group loop and 4.62% in OpenMP waiting. The original Aer runs put median terminal-sampling time at 0.102 s. [Rust sample summary](benchmark-results/random-unitaries-profile-2026-12-21/cpu-rust-8t.summary.json) · [Resolved Rust symbol](benchmark-results/random-unitaries-profile-2026-12-21/rust-dense-hot-symbol.txt) · [Rust sampling loop](src/program/measurement.rs#L529-L567) · [Aer sample summary](benchmark-results/random-unitaries-profile-2026-12-21/cpu-aer-8t.summary.json)

At four threads, Rust again spent 98.27% of sampled CPU time under its fused execution path. Aer's FP32 4×4 arithmetic was 92.53% of sampled CPU time, and OpenMP waiting was 1.38%. About 84% of Rust and 83% of Aer sampled CPU time ran on performance cores in this pair. [Rust four-thread profile](benchmark-results/random-unitaries-profile-2026-12-21/cpu-rust-4t.summary.json) · [Aer four-thread profile](benchmark-results/random-unitaries-profile-2026-12-21/cpu-aer-4t.summary.json)

## Thread utilization

Instruments System Trace measures scheduler Running intervals for workers with gate samples. The window spans the first to the last sampled gate kernel. Core occupancy is the sum of worker running time on each core class divided by the window length.

| Engine | Configured threads | Gate window, s | Mean running workers | Mean P / E cores | All workers running |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 4 | 23.501 | 3.829 | 3.354 / 0.476 | 91.07% |
| Aer | 4 | 12.590 | 3.950 | 2.926 / 1.024 | 96.92% |
| Rust | 8 | 11.970 | 7.834 | 3.799 / 4.035 | 92.56% |
| Aer | 8 | 6.707 | 7.891 | 3.657 / 4.233 | 93.93% |

Both engines kept nearly their full worker allocation running, and Rust occupied more performance cores on average at both thread counts. At eight threads Rust workers were blocked for 0.41% and preempted for 1.38% of their configured gate-window time. Aer workers were preempted for 1.10% and had negligible blocked time. [Combined scheduler CSV](benchmark-results/random-unitaries-profile-2026-12-21/scheduler-comparison.csv) · [Rust eight-thread scheduler summary](benchmark-results/random-unitaries-profile-2026-12-21/scheduler-rust-8t.scheduler.json) · [Aer eight-thread scheduler summary](benchmark-results/random-unitaries-profile-2026-12-21/scheduler-aer-8t.scheduler.json)

## Cache and TLB counters

Instruments CPU Counters recorded separate five-second L1D cache, data-address translation, and instruction-address translation captures at eight threads. The table uses target-PID events from the common 1.2–4.8 s interval relative to trace start. Counts are normalized by the listed events over each interval. The guided modes count speculative user-space events. The hardware reports 16 KiB pages, 128-byte cache lines, and 128 KiB / 64 KiB L1 data caches per performance / efficiency core.

| Counter rate | Rust | Aer |
| --- | ---: | ---: |
| L1D load misses per 100 load micro-ops | 1.703 | 1.139 |
| L1D store misses per 100 store micro-ops | 1.019 | 1.722 |
| L1D writebacks per 1,000 cycles | 14.207 | 8.255 |
| L1 data TLB misses per 100 TLB accesses | 0.04498 | 0.01418 |
| L2 TLB misses per 1,000 cycles, data mode | 0.01961 | 0.00643 |
| Data page walks per 1,000 cycles | 0.02027 | 0.00692 |
| L1 instruction TLB misses per 1,000 cycles | 0.00188 | 0.00869 |
| Instruction page walks per 1,000 cycles | 0.00449 | 0.00489 |

Rust had more L1D load misses and writebacks per denominator, while Aer had more L1D store misses per store micro-op. Rust had about 3.17× the L1 data TLB miss rate and 2.93× the data page-walk rate. The latter corresponds to approximately one data page walk per 49,000 Rust cycles and one per 145,000 Aer cycles. Instruction page walks were close on both engines. These event rates quantify frequency. The cache measurements cover L1D. [Rust L1D](benchmark-results/random-unitaries-profile-2026-12-21/l1d-rust-8t.metrics.json) · [Aer L1D](benchmark-results/random-unitaries-profile-2026-12-21/l1d-aer-8t.metrics.json) · [Rust data TLB](benchmark-results/random-unitaries-profile-2026-12-21/dtlb-rust-8t.metrics.json) · [Aer data TLB](benchmark-results/random-unitaries-profile-2026-12-21/dtlb-aer-8t.metrics.json) · [Rust instruction TLB](benchmark-results/random-unitaries-profile-2026-12-21/itlb-rust-8t.metrics.json) · [Aer instruction TLB](benchmark-results/random-unitaries-profile-2026-12-21/itlb-aer-8t.metrics.json)

The separate pipeline-counter mode labeled 64.38% of modeled instruction bandwidth as Useful for Rust and 85.66% for Aer. It attributed 35.27% and 14.13%, respectively, to Instruction Processing Bottleneck. These are duration-weighted guided counter categories. [Rust pipeline counters](benchmark-results/random-unitaries-profile-2026-12-21/pipeline-rust-8t.metrics.json) · [Aer pipeline counters](benchmark-results/random-unitaries-profile-2026-12-21/pipeline-aer-8t.metrics.json) · [Cache and TLB by core class](benchmark-results/random-unitaries-profile-2026-12-21/cache-tlb-comparison.csv) · [Counter window verification](benchmark-results/random-unitaries-profile-2026-12-21/cache-tlb-window-coverage.json)

## Controlled replay in Aer

These are uninstrumented public-call times from three runs per input at eight threads on the same Aer binary. Fusion verbose mode records the emitted operations for the two fusion-enabled rows. The matrix replay presents the 124 Rust matrices in their compiled order and disables Aer fusion. It executes the five Rust tile-local matrices as five separate whole-state sweeps.

| Input | Aer matrix updates | Wall time median (range), s |
| --- | ---: | ---: |
| Original circuit, fusion enabled | 39 | 7.790 (6.993–7.863) |
| Original circuit, fusion disabled | 42 | 8.347 (8.074–9.786) |
| Rust elementary gate stream, Aer fusion enabled | 39 | 7.466 (7.391–8.284) |
| Rust compiled matrix sequence, Aer fusion disabled | 124 | 25.724 (22.591–25.891) |

Aer fused the same 1,054 elementary gates into 39 matrices and ran close to its original-circuit time. Feeding Aer the longer matrix sequence increased its median time 3.30× with the same backend and thread setting. Together with the scheduler and CPU traces, this identifies Rust’s final state-update count as the main source of the timing gap. The serial terminal-sampling path adds a smaller difference at the end of the run. Separate runs saved 32 amplitudes. The Rust original and both Aer replays agreed with the Aer original within `8.26e-7` relative L2 error. [Control times](benchmark-results/random-unitaries-profile-2026-12-21/aer-controls.csv) · [Amplitude checks](benchmark-results/random-unitaries-profile-2026-12-21/control-probe-errors.json) · [Elementary-gate replay QPY](benchmark-results/random-unitaries-profile-2026-12-21/rust-lowered.qpy) · [Compiled-matrix replay QPY](benchmark-results/random-unitaries-profile-2026-12-21/rust-native-matrix-plan.qpy)

## Reproduce the captures

Run from the repository root using the environment and release binary described in the [benchmark setup](statevector_bencmarking.md#run-the-four-circuit-sweep). This used `xcrun xctrace` from Xcode 27.3. The capture harness warms each simulator, starts Instruments before releasing the job, and waits for the run and trace export before starting the next job. It attaches to the native Rust worker or to the Python process hosting Aer. Time Profiler and System Trace capture the full job. CPU Counters records a bounded early execution window. The uninstrumented controls use the same harness without attaching Instruments.

```sh
profile_inputs=benchmark-results/random-unitaries-profile-2026-12-21
profile_replay_dir=$(mktemp -d "$PWD/benchmark-results/random-unitary-replay.XXXXXX")
cp "$profile_inputs"/{capture.py,random-unitaries.qpy,rust-lowered.qpy,rust-native-matrix-plan.qpy} "$profile_replay_dir/"
caffeinate -i .venv-rebuild/bin/python -B "$profile_replay_dir/capture.py" --threads 8
caffeinate -i .venv-rebuild/bin/python -B "$profile_replay_dir/capture.py" \
  --modes verbose matrix-plan no-fusion lowered --engines aer --threads 8 --repetitions 3
caffeinate -i .venv-rebuild/bin/python -B "$profile_replay_dir/capture.py" \
  --modes reference-probe --threads 8
caffeinate -i .venv-rebuild/bin/python -B "$profile_replay_dir/capture.py" \
  --modes matrix-plan-probe lowered-probe --engines aer --threads 8
caffeinate -i .venv-rebuild/bin/python -B "$profile_replay_dir/capture.py" \
  --modes cpu scheduler --threads 4
```

The trace bundles, TOCs, and exports are in the [profile directory](benchmark-results/random-unitaries-profile-2026-12-21/). Open the `.trace` bundles in Instruments for stacks and timelines. [Capture harness](benchmark-results/random-unitaries-profile-2026-12-21/capture.py) · [Scheduler analyzer](benchmark-results/random-unitaries-profile-2026-12-21/summarize_scheduler.py) · [Counter analyzer](benchmark-results/random-unitaries-profile-2026-12-21/summarize_cache_tlb.py)

## Native two-qubit follow-up

The Rust adapter now sends ideal two-qubit unitary instructions as native 4×4 matrices. Rust keeps the supplied operand order and global phase, and fusion combines matrices on the same pair across disjoint gates. The same saved QPY produces 42 native matrix gates and 39 state updates. The updated run uses the native dense kernel and reports zero BLAS blocks. [Native request](benchmark-results/native-two-qubit-2026-12-21/native-request.json) · [Compiled plan](benchmark-results/native-two-qubit-2026-12-21/native-plan.json)

In the restarted eight-thread before/after timing, the old Rust binary took a median **18.748 s** (18.727–22.650 s) and the updated binary took **6.599 s** (6.577–6.659 s). The median speedup was **2.84×**. This comparison used three paired calls in alternating version order on the same saved input with the original FP32, fusion, and 2,048-shot settings. The old binary received the original elementary-gate lowering. [Before/after samples](benchmark-results/native-two-qubit-2026-12-21/before-after-8t.json) · [Replay runner](benchmark-results/native-two-qubit-2026-12-21/replay_before_after.py)

In a separate restarted Rust-versus-Aer sweep, the updated Rust build finished first in all 12 pairs. The sweep used three paired trials at each thread count. The QPY file hash matches the original benchmark byte for byte.

| Threads | Updated Rust median (range), s | Aer median (range), s | Rust speedup |
| ---: | ---: | ---: | ---: |
| 1 | 18.766 (18.757–18.788) | 31.726 (30.238–32.096) | 1.69× |
| 2 | 11.270 (11.198–11.903) | 18.049 (17.028–18.278) | 1.60× |
| 4 | 8.079 (8.078–9.266) | 11.501 (11.449–13.426) | 1.42× |
| 8 | 6.217 (5.469–6.555) | 7.991 (7.930–9.176) | 1.29× |

All 24 timed calls passed the worker, state size, and shot checks. The 32 final-amplitude probes agreed within `4.54e-7` relative L2 error. [Restarted comparison CSV](benchmark-results/native-two-qubit-2026-12-21/paired-restart/results.csv) · [Raw timing samples and counts](benchmark-results/native-two-qubit-2026-12-21/paired-restart/samples.jsonl) · [Amplitude checks](benchmark-results/native-two-qubit-2026-12-21/paired-restart/results.json)

## 16-qubit follow-up

Both engines reduce the same 24 input matrices to 23 two-qubit state updates by merging the two operations on wires 2 and 4 across disjoint gates. At this size, Rust's public call spent about 0.32 ms encoding decimal JSON, 0.21 ms decoding responses, and 0.27 ms converting experiment results in the eight-thread phase split. Its worker profile attributed 40.2% of sampled CPU weight to Rayon, up from 6.7% at four threads. [Phase split](benchmark-results/random-unitaries-16q-2026-12-22/before-api-stages.json) · [Hotspots and cache and TLB counters](benchmark-results/random-unitaries-16q-2026-12-22/PROFILE_16Q.md)

Rust lowers the Qiskit instructions and validates matrix shapes and unitarity in Python. The worker parses the request, compiles adjacent and commuting matrices, runs the FP32 pair kernel, and samples terminal measurements from a compensated cumulative distribution. Aer passes NumPy matrices through its native binding. Its ARM64 matrix loop uses OpenMP across 16,384 independent amplitude groups and returns hexadecimal count keys through the binding. [Rust lowering](tools/qiskit_rust_adapter.py) · [Worker entry point](src/bin/statevector.rs) · [Pair kernel and fusion](src/fusion.rs) · [Terminal sampling](src/program/measurement.rs) · [Aer assembly](https://github.com/Qiskit/qiskit-aer/blob/51c679814c3a292d0d7c59bb39976bd6ff91f60e/qiskit_aer/backends/aer_compiler.py#L949-L951) · [Aer kernel](https://github.com/Qiskit/qiskit-aer/blob/51c679814c3a292d0d7c59bb39976bd6ff91f60e/src/simulators/statevector/transformer.hpp#L142-L164) · [Aer result binding](https://github.com/Qiskit/qiskit-aer/blob/51c679814c3a292d0d7c59bb39976bd6ff91f60e/src/framework/results/pybind_result.hpp#L43-L105)

The backend now sends validated 4×4 matrices as base64-encoded little-endian complex128 when the worker confirms support. It requests hexadecimal count keys for statevector classical registers up to 64 bits, which lets Qiskit use the worker's counts directly. Mid-sized FP32 dense-pair updates use finer work units based on the available Rayon workers, including when high-index wires leave few contiguous blocks. [Capability check](tools/qiskit_rust_runner.py) · [Qiskit backend](tools/qiskit_rust_backend.py) · [Native work partitioning](src/fusion.rs)

The retiming used the original saved QPY, FP32 CPU statevectors, fusion, 2,048 terminal shots, and seed 4367. Each setting ran 11 fresh-process trials per arm with Instruments stopped and rotating arm and thread order. The times are public-call medians with observed ranges in parentheses.

| Threads | Previous Rust (ms) | Patched Rust (ms) | Aer (ms) | Patched Rust wins vs Aer |
|---:|---:|---:|---:|---:|
| 2 | 4.028 (3.912–4.708) | 2.824 (2.765–3.832) | 3.629 (3.552–3.739) | 10 / 11 |
| 4 | 3.392 (3.314–6.443) | 2.423 (2.354–3.140) | 2.669 (2.525–3.624) | 9 / 11 |
| 8 | 3.800 (3.610–5.859) | 2.543 (2.412–2.987) | 2.888 (2.661–4.225) | 10 / 11 |

The patched Rust build produced identical seeded counts in all 33 before-and-after pairs. Its 32 amplitude probes matched the previous Rust build exactly and agreed with Aer to `3.30e-7` relative L2 error at all three thread counts. The eight-thread kernel-only median fell from 1.198 ms to 0.698 ms. The two- and four-thread kernel medians were effectively flat. [Timing and verification summary](benchmark-results/random-unitaries-16q-2026-12-22/timing-summary.json) · [Local raw timing samples](benchmark-results/random-unitaries-16q-2026-12-22/before-after.json) · [Benchmark runner](benchmark-results/random-unitaries-16q-2026-12-22/compare.py) · [Kernel-only benchmark](benchmark-results/random-unitaries-16q-2026-12-22/native-kernel-ab.json)

The release build, 131 Rust tests, and 149 Python tests passed. All ten saved small-circuit fixtures passed the Aer amplitude check, with a maximum relative L2 error of `9.84e-7`. The compatibility checks exercised the archived worker's matrix fallback, fixed-width binary count keys in the native JSON interface, and Qiskit counts and memory beyond 64 classical bits. [Rust test output](benchmark-results/random-unitaries-16q-2026-12-22/rust-tests.log) · [Python test output](benchmark-results/random-unitaries-16q-2026-12-22/python-tests.log) · [Small-circuit probes](benchmark-results/random-unitaries-16q-2026-12-22/fixed-probes.json)
