# Rust and Qiskit Aer benchmarking plan

## Benchmark circuit

The main test is a 28-qubit, two-layer QAOA circuit for weighted Max-Cut. It models 28 radios that must be assigned to two channels. A measurement bit gives the channel of its radio. The objective is the sum of interference weights for radio pairs assigned to different channels.

The graph has 73 weighted edges. It came from a modeled four-row, seven-column layout with 5 m spacing, seeded position jitter, and an 8 m interaction cutoff. Layout seed 28101 fixed the positions and traffic factors. For an included pair at distance `d`, the raw weight was `traffic[a] * traffic[b] * (5/d)**2`. The weights were normalized by the largest raw weight. The runner below uses the exact normalized edge list from the timed circuit.

Start in the all-zero state and apply H to all wires. For each of two layers, apply the weighted ZZ rotations in the listed order, then apply Rx to every wire. Measure qubit `q` into classical bit `q`. In a Qiskit counts string, qubit 0 is the rightmost bit. The native circuit has 28 H gates, 146 RZZ gates, 56 Rx gates, and 28 measurements.

| Layer | Gamma | Beta | ZZ angle for weight `w` | Rx angle |
| ---: | ---: | ---: | --- | ---: |
| 1 | 0.275 | 0.54 | `-gamma * w` | 1.08 |
| 2 | 0.825 | 0.18 | `-gamma * w` | 0.36 |

Links under `benchmark-results/` refer to local run artifacts. The embedded runner contains the full circuit definition for a fresh checkout.

[Saved Qiskit circuit](benchmark-results/28q-maxcut-qaoa.8ibkD63U/radio-maxcut-28q.qpy) · [OpenQASM](benchmark-results/28q-maxcut-qaoa.8ibkD63U/radio-maxcut-28q.qasm) · [Interference graph and positions](benchmark-results/28q-maxcut-qaoa.8ibkD63U/graph.json)

## Reproduce the comparison

The recorded machine was an Apple M4 with four performance cores, six efficiency cores, and 16 GiB of memory. The software was macOS 27.2.1, Qiskit 2.2.3, and Qiskit Aer 0.17.2. Rust commit `9245c15` is the baseline. Commit `05c6a6b` added automatic phase splitting.

Both engines use CPU statevector simulation, FP32, fusion, a 2 GiB statevector, 2,048 terminal shots, and simulator seed 4367. Use 1, 2, 4, and 8 state-update threads. Aer uses one experiment and one shot worker and keeps all 28 qubits. Rust uses `blas_backend="auto"` and the benchmark reports the number of BLAS blocks. Each timed interval covers the public `run().result()` call. Circuit construction, a small warmup, and scoring the returned bitstrings are outside the timer.

Build Rust in release mode and run from the repository root. Save the Python block below as `/tmp/qaoa28_benchmark.py`. Use an environment with the recorded Qiskit and Aer versions, such as the local `.venv-rebuild`.

```sh
git submodule update --init vendor/rust_blas
cargo build --locked --release --bin statevector

PYTHONPATH="$PWD" .venv-rebuild/bin/python /tmp/qaoa28_benchmark.py rust 8
PYTHONPATH="$PWD" .venv-rebuild/bin/python /tmp/qaoa28_benchmark.py aer 8
```

Run one engine at a time. The separate Python invocations set the OpenMP thread limits before importing either backend. Use the same saved circuit, settings, and thread count for each pair. For a new timing series, alternate engine order across five pairs and report medians, ranges, and raw samples. Keep the wall-clock series separate from the Instruments captures.

```python
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter, sleep

WIDTH = 28
SHOTS = 2048
SEED = 4367
PROBES = sorted(random.Random(28).sample(range(1 << WIDTH), 16))

EDGES = (
    (0, 1, 0.3929262796579744),
    (0, 7, 0.2111666337269469),
    (0, 8, 0.1274646431792193),
    (1, 2, 0.917286793558682),
    (1, 8, 0.32658739753653665),
    (2, 3, 0.47655210519847946),
    (2, 8, 0.2323543114600909),
    (2, 9, 0.1614346643893406),
    (2, 10, 0.23951820015907274),
    (3, 4, 0.24595679713448754),
    (3, 9, 0.16954894473553805),
    (3, 10, 0.8236685548278532),
    (3, 11, 0.2496181190743144),
    (4, 5, 0.44146264829077414),
    (4, 10, 0.17789021504016556),
    (4, 11, 0.2492717093044715),
    (4, 12, 0.27515572938081023),
    (5, 6, 1.0),
    (5, 12, 0.7205386490539416),
    (5, 13, 0.504388064212867),
    (6, 12, 0.20728205214945045),
    (6, 13, 0.3337815394555206),
    (7, 8, 0.2688140228625819),
    (7, 14, 0.7343629501202689),
    (7, 15, 0.2754932671165918),
    (8, 9, 0.25358636981269156),
    (8, 14, 0.20565629264511884),
    (8, 15, 0.5267845507537583),
    (8, 16, 0.1757375256504694),
    (9, 10, 0.39202425689439063),
    (9, 15, 0.11512217576577109),
    (9, 16, 0.278392526817735),
    (9, 17, 0.17703891335716437),
    (10, 11, 0.5941589813165049),
    (10, 16, 0.18103577772724863),
    (10, 17, 0.6310844120955694),
    (10, 18, 0.3566894037717662),
    (11, 12, 0.3410594051127307),
    (11, 17, 0.30785766268134884),
    (11, 18, 0.6145476863989312),
    (11, 19, 0.15072150948228033),
    (12, 13, 0.71551131408996),
    (12, 18, 0.2629205006001899),
    (12, 19, 0.5549101491180125),
    (12, 20, 0.21844960285508766),
    (13, 19, 0.21490968210075267),
    (13, 20, 0.4038988320420605),
    (14, 15, 0.5068094071010197),
    (14, 21, 0.6131715138544189),
    (15, 16, 0.195210785043614),
    (15, 21, 0.16182604466867195),
    (15, 22, 0.20112517454783563),
    (16, 17, 0.24779160979798684),
    (16, 22, 0.11892009920505445),
    (16, 23, 0.1270239181457554),
    (17, 18, 0.843981556780211),
    (17, 23, 0.19536349570269937),
    (17, 24, 0.4231260091078007),
    (17, 25, 0.2583001240075857),
    (18, 19, 0.26742497839649476),
    (18, 24, 0.2124872191643545),
    (18, 25, 0.3470982884506299),
    (19, 20, 0.22046950652329472),
    (19, 25, 0.1528692290565787),
    (19, 26, 0.3042139114180118),
    (20, 26, 0.19022468641026546),
    (20, 27, 0.40278815459735123),
    (21, 22, 0.2984155630087427),
    (22, 23, 0.2574388583958848),
    (23, 24, 0.46697355900795845),
    (24, 25, 0.37292737071825344),
    (25, 26, 0.3267774989034366),
    (26, 27, 0.40212697981110607),
)


def build_circuit(with_probes=False):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(WIDTH, WIDTH, name="radio_maxcut_p2")
    circuit.h(range(WIDTH))
    for layer in range(2):
        fraction = (layer + 0.5) / 2
        gamma = 1.10 * fraction
        beta = 0.72 * (1 - fraction)
        for a, b, weight in EDGES:
            circuit.rzz(-gamma * weight, a, b)
        circuit.rx(2 * beta, range(WIDTH))
    if with_probes:
        circuit.save_amplitudes(PROBES, label="final_amplitude_probes")
    circuit.measure(range(WIDTH), range(WIDTH))
    return circuit


def cut_weight(bits):
    assignment = int(bits, 2)
    return math.fsum(weight for a, b, weight in EDGES
                     if ((assignment >> a) ^ (assignment >> b)) & 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("rust", "aer"))
    parser.add_argument("threads", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--write-request", type=Path)
    parser.add_argument("--wait-for", type=Path)
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS=str(args.threads), OMP_THREAD_LIMIT=str(args.threads),
        OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1",
    )

    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    circuit = build_circuit(args.probes)
    rust_options = dict(
        fusion=True, blas_backend="auto", parallel_threshold=0,
        memory_limit_bytes=2 << 30,
    )
    if args.write_request:
        if args.engine != "rust":
            parser.error("--write-request requires the rust engine")
        from tools.qiskit_rust_adapter import to_program

        request = to_program(
            circuit, precision="f32", threads=args.threads, shots=SHOTS,
            seed=SEED, backend_options=rust_options,
        )
        args.write_request.write_text(json.dumps(request) + "\n")
        return

    if args.engine == "rust":
        from tools.qiskit_rust_backend import RustBackend

        backend = RustBackend(
            binary=Path("target/release/statevector").resolve(),
            method="statevector", precision="f32", threads=args.threads,
            zero_threshold=0, **rust_options,
        )
        session = backend
    else:
        backend = AerSimulator(
            method="statevector", device="CPU", precision="single",
            max_parallel_threads=args.threads, max_parallel_experiments=1,
            max_parallel_shots=1, statevector_parallel_threshold=0,
            fusion_enable=True, enable_truncation=False, max_memory_mb=3200,
            zero_threshold=0,
        )
        session = nullcontext(backend)

    warmup = QuantumCircuit(4, 4)
    warmup.h(range(4))
    warmup.measure(range(4), range(4))
    with session:
        assert backend.run(warmup, shots=32, seed_simulator=SEED).result().success
        if args.wait_for:
            print(f"Ready to attach Instruments to PID {os.getpid()}", flush=True)
            while not args.wait_for.exists():
                sleep(0.05)
        start = perf_counter()
        result = backend.run(circuit, shots=SHOTS, seed_simulator=SEED).result()
        wall_seconds = perf_counter() - start
    assert result.success, result.status
    metadata = result.results[0].metadata
    if args.engine == "rust":
        assert metadata["threads"] == args.threads
        assert metadata["state_bytes"] == 2 << 30
        assert metadata["execution_mode"] == "terminal_sampling"
    else:
        assert metadata["parallel_state_update"] == args.threads
        assert metadata["parallel_shots"] == 1 and metadata["measure_sampling"]
        assert metadata["num_qubits"] == WIDTH
    counts = dict(result.get_counts(circuit))
    assert sum(counts.values()) == SHOTS
    scores = {bits: cut_weight(bits) for bits in counts}
    best = max(scores, key=scores.get)
    report = dict(
        engine=args.engine, threads=args.threads, wall_seconds=wall_seconds,
        shots=SHOTS, seed=SEED, metadata=metadata, counts=counts,
        mean_cut=math.fsum(counts[b] * scores[b] for b in counts) / SHOTS,
        best_cut=scores[best], best_bits=best,
    )
    if args.probes:
        report["probe_indices"] = PROBES
        report["probes"] = [
            [float(z.real), float(z.imag)]
            for z in result.data(0)["final_amplitude_probes"]
        ]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
```

### Correctness and timing checks

- Check that both runs report 28 active qubits, the requested state-update thread count, terminal sampling, and counts that total 2,048.
- Run both engines with `--probes` separately from the timing series. Compute relative L2 error over the same 16 complex amplitudes. The measured error was `7.13e-7`. The checks used an FP32 tolerance of `3e-5`.
- Score each engine's shot counts by the same weighted cut objective. A shared seed gives a reproducible run for each backend. The samplers can draw different bitstrings.
- Record the commit, binary hash, circuit hash, package versions, worker settings, and system swap activity with the samples. Both timed backends should use normal fusion on the original circuit. The historical phase-boundary control is a separate experiment.
- Compare the current Rust build with the preceding Rust build on both phase-heavy and ordinary circuits. That comparison isolates the effect of the compiler change.

## Measured results

The initial calibration of the original circuit took **56.03 s** on one Aer CPU thread. The 2,048 samples scored an average cut of **15.316** and a best cut of **18.432** out of a total edge weight of **25.550**. The uniform random expectation is **12.775**. The best Aer sample was `0101010001011111010001010101`, ordered from qubit 27 to qubit 0. [Calibration and counts](benchmark-results/28q-maxcut-qaoa.8ibkD63U/results.json)

These wall-clock times are individual runs in seconds. The original sweep used baseline Rust commit `9245c15`. Automatic batching used `05c6a6b` with the same original circuit and measurements.

| CPU threads | Baseline Rust | Aer in baseline sweep | Automatic batching in Rust | Fresh Aer with automatic-batching sweep |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36.46 | 56.31 | 17.16 | — |
| 2 | 30.39 | 29.39 | 9.84 | — |
| 4 | 21.12 | 18.98 | 6.50 | — |
| 8 | 16.98 | 13.45 | **5.24** | **12.64** |

The fresh eight-thread pair showed a **2.41× speedup** for Rust on this phase-heavy workload. [Baseline sweep](benchmark-results/28q-maxcut-qaoa.8ibkD63U/thread-sweep.mngIXmcJ/results.csv) · [Automatic-batching results](benchmark-results/28q-maxcut-qaoa.8ibkD63U/automatic-phase-batching.S9OAlBvk/results.json)

### Phase-batching diagnosis

The Rust adapter expands each RZZ into CX–Rz–CX, for 522 lowered unitary gates. Each cost layer crosses eight distinct high wires above Rust's low-12-wire tile. A parity lookup table supports four such crossing wires. The baseline compiler tried to fit the whole phase region in one table and fell back to separate updates. Its plan had **377 top-level operations**, including 208 standalone CX gates and 104 standalone Rz gates. Aer retained native RZZ through assembly and fused the circuit into **76 state updates**, including 34 diagonal and 42 dense two-qubit updates.

The diagnostic inserted four one-amplitude saves after cumulative RZZ terms 28, 37, 101, and 110. This made three batches of 28, 9, and 36 ZZ terms per cost layer, preserving gate order and physical wires. The same binary fell from **21.80 s to 7.10 s** in a paired four-thread test and from **16.35 s to 5.32 s** in the eight-thread paired tests. The 16 final probes agreed with the baseline within relative L2 error `5.28e-7`. The production compiler now splits these regions at complete gate boundaries and generates six parity batches and **57 top-level operations** on the original circuit. [Rust source review](benchmark-results/28q-maxcut-qaoa.8ibkD63U/threaded-profile.uMv3KQW0/RUST_SOURCE.md) · [Aer source review](benchmark-results/28q-maxcut-qaoa.8ibkD63U/threaded-profile.uMv3KQW0/aer-source-review.md) · [Diagnostic sweep](benchmark-results/28q-maxcut-qaoa.8ibkD63U/phase-batched-sweep.Rm8toaLn/results.csv) · [Compiler implementation](src/diagonal.rs)

### CPU, cache, TLB, and thread profiles

Use macOS Instruments Time Profiler for CPU stacks, CPU Counters for L1 data-cache and data/instruction TLB modes, and System Trace for Darwin thread-state intervals. Capture CPU stacks at four and eight threads and counters in five-second eight-thread windows. The saved counter summaries omit the first second. Attach Instruments to one running process at a time. The runner's `--wait-for PATH` option pauses after warmup and prints the PID. Start recording with `xcrun xctrace record --template "System Trace" --attach PID` in a second shell, then create the marker file. For a Rust-only native capture, `--write-request PATH` exports the versioned JSONL program for `target/release/statevector`.

At eight threads, roughly **74%** of Rust's sampled CPU time was in CX swaps and Rz kernels. Aer spent about **55%** in dense two-qubit kernels and **38%** in diagonal kernels. These counter rates are speculative user-space events over the sampled windows. The paired wall-clock controls recorded zero system swap-out.

| Eight-thread counter rate | Rust | Aer |
| --- | ---: | ---: |
| L1 data-cache load misses per 100 load micro-ops | 11.35 | 0.82 |
| L1 data-cache store misses per 100 store micro-ops | 15.40 | 1.78 |
| L1 data TLB misses per 100 accesses | 0.234 | 0.038 |
| Data page walks per 1,000 cycles | 0.033 | 0.017 |
| Instruction page walks per 1,000 cycles | 0.0082 | 0.0023 |

System Trace showed **3.94 of 4** Rust workers and **7.68 of 8** Rust workers running on average during the original gate windows. All eight ran together for **86.8%** of the eight-thread gate window. Mean P-core occupancy went from **3.80** to **3.67** and mean E-core occupancy from **0.13** to **4.01**. The original gate window shortened from **19.99 s** to **14.77 s**. The isolated `CX(26,27)` control used one worker for **99.2%** of its gate window because the partitioner supplied one work chunk. Terminal sampling used about **1.23 s** on the main thread. These results locate the serial and narrow parts of the run alongside the larger measured benefit from combining phase updates. [CPU and hardware-counter traces](benchmark-results/28q-maxcut-qaoa.8ibkD63U/threaded-profile.uMv3KQW0/REPORT.md) · [System Trace report and exports](benchmark-results/28q-maxcut-qaoa.8ibkD63U/thread-scheduler.90JqtIZ8/REPORT.md)

### Generalization and coverage

The before/after Rust checks below used FP32, four threads, fusion, the native kernel selection, and medians of five paired requests. All 64 amplitude probes agreed within relative L2 error `9.15e-7`. The small five-term case spent more time building tables than it saved updating the state. Compile and gate times are available separately in the raw data. [Generalization harness and raw results](benchmark-results/phase-batching-generalization.6ZAIFZuM/results.json)

| Circuit | Qubits | Before | After | Before / after |
| --- | ---: | ---: | ---: | ---: |
| Random-graph Ising | 22 | 441.05 ms | 124.43 ms | 3.54× |
| Grid transverse-field Ising | 24 | 901.46 ms | 363.23 ms | 2.48× |
| Ring QAOA | 20 | 44.51 ms | 44.00 ms | 1.01× |
| Brickwork | 20 | 18.80 ms | 18.52 ms | 1.01× |
| Five cross-tile ZZ terms | 17 | 0.61 ms | 0.80 ms | 0.76× |

The earlier exploratory suite ran brickwork, random matching, ring QAOA, and diagonal parity at 8, 16, and 18 qubits. It used FP64, 20 warmed paired requests, and the same 1, 2, 4, and 8 thread sweep. Use that suite for a broader circuit mix and keep its results separate from the FP32 28-qubit comparison. [Exploratory circuits, runner, and results](benchmark-results/8-16-18q-thread-sweep.F4NAdVcd/REPORT.md)

The [four-circuit 28-qubit follow-up](PRACTITIONER_CIRCUIT_BENCHMARK.md) uses the same FP32 terminal-shot protocol on an Ising quench, a variational ansatz, a random two-qubit circuit, and a repetition-code syndrome circuit.
