# 29-qubit FP64 random-matching replay

Rust took a median **28.659 s** versus **63.350 s** for Aer, a **2.21×**
speedup on this fixture. Rust won all three pairs. All 201 raw complex
amplitude comparisons passed without global-phase alignment. The maximum
absolute probe error in each round was `2.854e-19` or less.

December 11, 2026, on a 16 GiB Apple Silicon Mac. This replays the exact
605-gate, eight-layer random-matching circuit from November 21, with the
same 67 probe indices. One FP64 state occupies 8 GiB. Rust was built from
`9f1f1c1`. Qiskit 2.2.3 and Aer 0.17.2 used CPU statevector simulation.
Both engines used four state-update workers and fusion. Rust also enabled
its production CX optimizer. Aer disabled qubit truncation and both engines
returned probes instead of exporting the whole state.

| Round | Rust wall (s) | Aer wall (s) | Rust gates (s) | Aer native total (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 27.011 | 60.095 | 26.488 | 60.087 |
| 2 | 28.659 | 63.350 | 28.180 | 63.342 |
| 3 | 34.545 | 69.815 | 34.024 | 69.807 |

## Method and memory limits

Each run allocated a fresh state. Only one engine simulated a state at a time.
Order alternated Rust/Aer, Aer/Rust, Rust/Aer. Wall times exclude process
startup, circuit construction, and correctness checks. Rust wall time includes
JSON transport and parsing. Rust's CLI separately times gate execution.
Aer reports its total native run time, which is not a pure gate timer.

The first attempt was stopped before Rust returned a result. At the first
sample with new swap-outs, the system had written 832 MiB to swap. The retry
started after macOS reclaimed memory from that attempt. The estimate based on
free, inactive, speculative, and purgeable pages rose from 6.86 GiB to 9.52 GiB.
Over all measured rounds there were **zero new swap-outs** and 7.88 MiB of
swap-ins. Memory compression was still active, especially during both engines'
third runs, which were also the slowest. Virtual-memory counters are
system-wide, not per-process. The two logs keep the interrupted and measured
attempts separate.

Rust's current plan has 139 execution operations for the original 605 gates.
The November plan had 262 operations, but the old Rust run also swapped
heavily, so comparing historical wall times does not isolate the effect of
the compiler changes.

## Reproduce

Run from the repository root. Use a fresh output directory for the replay.
The monitor records macOS virtual-memory counters and stops the process group
if new swap-outs reach 64 MiB or memory remains critically low for three
samples. A one-second polling interval can observe a larger jump.

```sh
cargo build --release --locked --offline --bin statevector
report=benchmark-results/general-cpu/29q-random-matching-fp64-4t-2026-12-11
replay=$(mktemp -d)
.venv-rebuild/bin/python -B "$report/monitor_memory.py" "$replay/memory.jsonl" \
  .venv-rebuild/bin/python -B tools/benchmark_saved_26q.py "$report/workloads.json" \
  --qubits 29 --threads 4 --fp64-only --rounds 3 --out "$replay"
```

[Workload](workloads.json) · [Completed replay](results.json) ·
[Completed memory trace](memory.jsonl) · [Interrupted memory trace](attempt-1-memory.jsonl)
