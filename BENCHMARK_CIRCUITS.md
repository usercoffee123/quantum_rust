# 28-qubit Rust, Qiskit Aer, and Metal benchmark

Use the [four-thread benchmark runner](benchmark-results/general-cpu/28q-two-minute-4-threads/run.py) to resume the current comparison. It saves timings and validation results in [results.json](benchmark-results/general-cpu/28q-two-minute-4-threads/results.json).

## Circuit matrix

Run each of these eight circuits in FP32 and FP64. Rust and Aer each use four CPU threads. The Metal backend runs all eight FP32 circuits on the GPU with its normal dispatch settings.

| Circuit | Global case | Local case | Generated gates |
|---|---|---|---|
| Rotation | `rotation-global` | `rotation-local` | RX, RY, RZ, H, with two CX gates between successive blocks of 32 generated gates |
| Entangling | `entangling-global` | `entangling-local` | CX, CX, CZ, H, with CX twice as likely as either CZ or H |
| Diagonal | `diagonal-global` | `diagonal-local` | RZ, CZ, S, T |
| Mixed | `mixed-global` | `mixed-local` | RY, CX, RZ, CZ, H |

- Start each circuit with one H gate on each wire, in order from wire 0 to wire 27. The generator uses seed 2718, samples distinct target and control wires, then selects the gate from the family list. Rotation angles are uniform in `[-1, 1]` radians.
- Global cases draw wires from the full register. Local cases draw from wires 0–9 for the first 12 gates of each 16-gate group, then from the full register for the remaining four gates. The extra CX gates in rotation cases use seed 42 and draw from the full register for global or wires 0–9 for local. They keep the workload from collapsing into a fixed-size sequence of independent one-wire operations.
- The runner starts with the previous gate count when one is available, or a 512-generated-gate pilot. It adjusts the length toward 120 seconds on Rust and normally accepts a run between 95 and 145 seconds. After three calibration samples it accepts the next measured run. All backends in a case receive the same ordered gates and probe indices. FP32 and FP64 can use different gate counts.

The [circuit generator](tools/benchmark_general_cpu.py) and the runner's `workload` function define the ordered gate lists. The runner saves exact requests as `{f32,f64}-{family}-{layout}-request.json` beside `results.json` once it selects the workload. Those JSON files include the gate order, wire indices, angles, and all 67 amplitude probes.

Exact requests already saved when this handoff was written:

| Case | Total gates | Request |
|---|---:|---|
| FP32 rotation-global | 1,241 | [Gate list](benchmark-results/general-cpu/28q-two-minute-4-threads/f32-rotation-global-request.json) |
| FP32 rotation-local | 7,973 | [Gate list](benchmark-results/general-cpu/28q-two-minute-4-threads/f32-rotation-local-request.json) |
| FP32 entangling-global | 2,524 | [Gate list](benchmark-results/general-cpu/28q-two-minute-4-threads/f32-entangling-global-request.json) |

## Resume the run

From the repository root, run this in a terminal with Metal GPU access after the current benchmark process exits:

```sh
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 caffeinate -i .venv-rebuild/bin/python \
  benchmark-results/general-cpu/28q-two-minute-4-threads/run.py
```

Keep the existing results directory and binaries. The runner checks the Rust binary, Metal binary, and shader hashes and the Qiskit package versions against the checkpoint. It uses Qiskit 2.2.3 and Aer 0.17.2 from `.venv-rebuild`. It checks all amplitudes on four 10-qubit smoke circuits, then skips any backend timing already saved and reruns any interrupted backend. Only one benchmark process should write to this checkpoint at a time.

## Comparison notes

Use one row per family and layout. Group the timing columns as **FP32 Rust**, **FP32 Aer**, **FP32 Metal**, **FP64 Rust**, and **FP64 Aer**. The reported timing is `wall_seconds`, and each recorded result is one timed run. Rust and Metal use resident worker processes, with Metal pipeline setup outside the timing. Aer constructs the Python circuit before the timer starts. Flag any result with `accuracy.passed: false`. The FP32 rotation-local Metal run completed but missed the amplitude tolerance.
