# 16-qubit random-unitary profile

These traces use the [saved 16-qubit QPY circuit](../circuit-width-sweep-2026-12-21/16q-random-unitaries.qpy) from the original sweep. It has 24 arbitrary two-qubit matrices and full-register terminal measurements. Both engines ran FP32 CPU statevectors with fusion, 2,048 shots, and seed 4367 at 2, 4, and 8 requested state-update threads. The machine is the Apple M4 host from the original benchmark, with four performance and six efficiency cores. Rust used the [archived executable](before-statevector) and [archived Python adapter](before-tools/), and Aer used 0.17.2. Instruments was Xcode 27.3.

The circuit SHA-256 is `6bbdb3603218e8c5c3eb293ee177855169d1c177fd725faa7178b32414b6680b`. The Rust executable SHA-256 is `4eb80bce283c1e5e33b7b137573fbee6b24dd31ae0da767118a5a8e87e6b227f`.

One Instruments session attached to one specific PID at a time. The capture harness repeated warmed public API calls in timestamped windows and checked the simulation mode, thread setting, and counts total. The exported tables were matched to the corresponding PID and window. Time Profiler uses approximately 650 ms of calls per setting and discards 12 ms at each window boundary. CPU Counters uses shorter windows to control trace volume and discards up to 6 ms per boundary. [Capture and analysis driver](profile_16q.py)

## CPU hotspots

Values are percentages of sample weight within the indicated process. The native engine columns describe different runtime components whose labels come from the sampled stack.

| Requested threads | Rust worker samples | Rust fused gate application | Rust Rayon | Rust sampling and results | Aer samples | Aer C++ | Aer OpenMP | Aer two-qubit matrix leaf | Aer measurement sampling leaf |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 712 | 81.6% | 1.4% | 13.2% | 1,251 | 89.1% | 7.4% | 56.7% | 15.5% |
| 4 | 1,045 | 79.7% | 6.7% | 11.5% | 2,494 | 67.6% | 30.2% | 40.1% | 10.9% |
| 8 | 1,934 | 52.3% | 40.2% | 5.3% | 4,991 | 52.9% | 45.6% | 34.8% | 7.4% |

The Rust worker's highest-weight leaf was the FP32 `apply_dense_pair` closure at all three settings. At eight threads, `swtch_pri` accounted for 33.8% of worker weight, mostly assigned to Rayon stacks. Aer spent 25.8% of its eight-thread weight in the OpenMP wait leaf, and 18.9% in `swtch_pri`. [Rust worker stacks](rust-worker-cpu-focus.hotspots.json) · [Aer stacks](aer-parent-cpu-focus.hotspots.json)

The Rust Python process retained 214, 251, and 222 samples at 2, 4, and 8 threads. Python interpreter and native extensions accounted for 92.5%, 85.3%, and 87.4% of their sample weight. At eight threads, separate Python profiling measured about 0.375 ms per call in circuit lowering, including 0.149 ms for matrix validation, and 0.279 ms encoding requests, 0.176 ms decoding responses, and 0.276 ms building Qiskit experiment results. These are profiler measurements of repeated warm calls. Aer runs its native execution on a background Python executor thread, so its caller-thread profile primarily shows submission and waiting. [Rust parent sampled stacks](rust-parent-cpu-focus.hotspots.json) · [Rust Python call profile](rust-python-focus.windows.json) · [Aer Python call profile](aer-python-focus.windows.json)

## L1 data-cache counters

The rates divide summed speculative user-space events by their respective denominators within each trimmed window. They describe the monitored process as a whole. The Rust worker recorded more L1 data-cache load misses per 100 load micro-ops than Aer at every measured thread count. At eight threads, the rate was 2.41 for the worker and 0.98 for Aer.

| Process | Threads | Load misses / 100 load micro-ops | Store misses / 100 store micro-ops | Writebacks / 1,000 cycles |
|---|---:|---:|---:|---:|
| Rust API | 2 | 2.4523 | 3.6929 | 7.5212 |
| Rust API | 4 | 2.4887 | 3.9404 | 8.4325 |
| Rust API | 8 | 2.4850 | 3.9903 | 8.4417 |
| Rust worker | 2 | 2.2075 | 3.3682 | 13.3392 |
| Rust worker | 4 | 2.2304 | 3.7480 | 11.0725 |
| Rust worker | 8 | 2.4117 | 3.0782 | 9.1807 |
| Aer | 2 | 1.6347 | 3.1272 | 9.0090 |
| Aer | 4 | 1.2039 | 2.5764 | 4.9097 |
| Aer | 8 | 0.9792 | 1.7060 | 4.1998 |

## Data TLB counters

The Rust worker had fewer data page walks per 1,000 cycles at two and four threads. Its eight-thread rate was close to Aer at 0.1062 versus 0.1013. The separate Rust Python process had higher rates at all three thread counts.

| Process | Threads | L1 data TLB misses / 100 accesses | L2 TLB misses / 1,000 cycles | Data page walks / 1,000 cycles |
|---|---:|---:|---:|---:|
| Rust API | 2 | 0.6354 | 0.4432 | 0.4458 |
| Rust API | 4 | 0.6519 | 0.3647 | 0.3675 |
| Rust API | 8 | 0.6662 | 0.3684 | 0.3713 |
| Rust worker | 2 | 0.0367 | 0.0707 | 0.0721 |
| Rust worker | 4 | 0.0462 | 0.0645 | 0.0667 |
| Rust worker | 8 | 0.1229 | 0.0985 | 0.1062 |
| Aer | 2 | 0.0970 | 0.1708 | 0.1718 |
| Aer | 4 | 0.0883 | 0.1268 | 0.1279 |
| Aer | 8 | 0.0623 | 0.0991 | 0.1013 |

## Instruction TLB counters

| Process | Threads | L1 instruction TLB misses / 1,000 cycles | L2 TLB misses / 1,000 cycles | Instruction page walks / 1,000 cycles |
|---|---:|---:|---:|---:|
| Rust API | 2 | 0.2898 | 0.9669 | 0.9743 |
| Rust API | 4 | 0.1254 | 0.8429 | 0.8486 |
| Rust API | 8 | 0.1142 | 0.7024 | 0.7076 |
| Rust worker | 2 | 0.0159 | 0.0640 | 0.0651 |
| Rust worker | 4 | 0.0115 | 0.0683 | 0.0695 |
| Rust worker | 8 | 0.0367 | 0.1495 | 0.1537 |
| Aer | 2 | 0.0795 | 0.2571 | 0.2597 |
| Aer | 4 | 0.1640 | 0.2137 | 0.2203 |
| Aer | 8 | 0.0298 | 0.0798 | 0.0810 |

The 27 measured process, metric, and thread combinations all passed coverage checks. Each retained at least 74 counter intervals and had events spanning at least 94.7% of the trimmed window. Per-core and combined counter results are in the capture directory alongside the compressed Instruments exports, target metadata, and trace bundles. [Coverage and counter rates](counter-coverage.csv) · [Instruments export directory](./)

## Eight-thread follow-up after the fix

The follow-up used the release executable SHA-256 `1e4101f7dd01994572a8eb41be3e45a6fe04e1614ccf72bf5c7ee1e57ff10877`. The Python profile shows that JSON encoding and Qiskit result assembly had the largest measured reductions. The native Time Profiler retained 1,978 worker stacks after the fix across 250 calls, compared with 1,934 stacks across 240 calls before it. Rust worker sample weight divided by calls fell from 8.058 to 7.912 ms overall and from 3.242 to 3.004 ms in Rayon stacks. [Candidate fingerprint manifest](candidate-capture.json) · [Candidate worker stacks](rust-worker-cpu-t8-candidate.hotspots.json) · [Candidate Python call profile](rust-python-t8-candidate.windows.json)

| Eight-thread Python cProfile function | Before, ms per call | After, ms per call |
|---|---:|---:|
| Circuit lowering | 0.375 | 0.387 |
| JSON encoding | 0.279 | 0.045 |
| JSON decoding | 0.176 | 0.190 |
| Qiskit experiment assembly | 0.276 | 0.018 |

The candidate worker's L1D load miss rate fell from 2.41 to 1.95 per 100 load micro-ops. Aer measured 0.98 in its earlier trace. The candidate worker's data page-walk rate fell below Aer's rate, while its instruction page-walk and writeback rates rose. Each rate below comes from one trimmed window of repeated calls. [Candidate L1D](rust-worker-l1d-t8-candidate.analysis.json) · [Candidate data TLB](rust-worker-dtlb-t8-candidate.analysis.json) · [Candidate instruction TLB](rust-worker-itlb-t8-candidate.analysis.json)

| Eight-thread rate | Rust worker before | Rust worker after | Aer process |
|---|---:|---:|---:|
| L1D load misses / 100 load micro-ops | 2.4117 | 1.9543 | 0.9792 |
| L1D store misses / 100 store micro-ops | 3.0782 | 1.9389 | 1.7060 |
| L1D writebacks / 1,000 cycles | 9.1807 | 10.5820 | 4.1998 |
| L1 data TLB misses / 100 accesses | 0.1229 | 0.0362 | 0.0623 |
| L2 TLB misses / 1,000 cycles in data pass | 0.0985 | 0.0666 | 0.0991 |
| Data page walks / 1,000 cycles | 0.1062 | 0.0700 | 0.1013 |
| L1 instruction TLB misses / 1,000 cycles | 0.0367 | 0.0332 | 0.0298 |
| L2 TLB misses / 1,000 cycles in instruction pass | 0.1495 | 0.2215 | 0.0798 |
| Instruction page walks / 1,000 cycles | 0.1537 | 0.2242 | 0.0810 |
