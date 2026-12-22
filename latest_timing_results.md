# Latest timing results

Benchmark run on December 21, 2026.

Rust and Qiskit Aer were compared on all five circuit families at 4, 8, 16, 24, and 28 qubits, using 1, 2, 4, and 8 state-update threads. The test used the current Rust release binary with native two-qubit matrix support, Qiskit 2.2.3, and Aer 0.17.2 on the same Apple M4 as the [previous benchmark](statevector_bencmarking.md).

## Build and run record

| Field | Recorded value |
| --- | --- |
| Host | Apple M4, 4 performance cores, 6 efficiency cores, 16 GiB RAM |
| OS / architecture | `macOS-27.2.1-arm64-arm-64bit` |
| Python / NumPy | `3.9.6` / `2.0.2` |
| Qiskit / Aer | `2.2.3` / `0.17.2` |
| Rust source HEAD | `2c95a911f4e8d9cd2e61eee6bf3ac081cbb634f8` (working tree included the native two-qubit matrix changes) |
| Rust BLAS source | `bdd76c4e44e5c273b30875d5a08f0847d6121b5e` |
| Rust release executable SHA-256 | `56343342481879385ac390f698032de4845ec0203232bfe735e8248d92e1e654` |
| Start / finish (UTC) | 2026-12-21 19:55:49 / 2026-12-21 20:28:28 |
| Elapsed for the sweep and check runs | 32 min 39.3 s |
| System swap in use at start / finish | 939.56M / 915.56M |

The state stores eight bytes per complex FP32 amplitude. The state sizes are 128 bytes, 2 KiB, 512 KiB, 128 MiB, and 2 GiB for 4, 8, 16, 24, and 28 qubits, respectively.

## Circuit scaling

| Qubits | Grid | QAOA weighted edges | Ising grid edges | Random two-qubit unitaries | Repetition data / check qubits |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 2×2 | 5 | 4 | 6 | 2 / 2 |
| 8 | 2×4 | 14 | 10 | 12 | 4 / 4 |
| 16 | 4×4 | 37 | 24 | 24 | 8 / 8 |
| 24 | 4×6 | 61 | 38 | 36 | 12 / 12 |
| 28 | 4×7 | 73 | 45 | 42 | 14 / 14 |

### Max-Cut QAOA

The weighted graph models interference between 28 radios. At each width, retain edges with both endpoints in the upper-left rectangle listed above. Renumber the retained sites row-major and use the original edge order and normalized weights. Apply H to every wire. For `layer` in `range(2)`, set `fraction = (layer + 0.5) / 2`, `gamma = 1.10 * fraction`, and `beta = 0.72 * (1 - fraction)`. Apply `rzz(-gamma * weight, a, b)` to the retained edges in order, then `rx(2 * beta)` to every wire.

<details>
<summary>Exact ordered QAOA edge weights on the original 4×7 grid</summary>

```python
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
```

</details>

### Ising quench

Number an open grid in row-major order. Apply X where `(row + column) % 2 == 1` to prepare the Néel state. List all horizontal nearest-neighbor edges in row-major order, then all vertical nearest-neighbor edges in row-major order. The Hamiltonian is `H = -0.8 Σ Z_a Z_b - 1.05 Σ X_a`, with two symmetric Trotter steps of duration 0.4.

1. Apply `rx(-1.05 * 0.4)` to every wire.
2. Apply `rzz(-2 * 0.8 * 0.4)` to each edge in order, then `rx(-2 * 1.05 * 0.4)` to every wire.
3. Repeat the ordered RZZ layer, then apply `rx(-2 * 1.05 * 0.2)` to every wire.

### Variational ansatz

Use a ring of `width` wires and `numpy.random.default_rng(2802)`. In each of three layers, draw one array with `rng.uniform(-pi, pi, (width, 2))`. Visit wires in ascending order. Apply Ry using the first angle and, in layers 0 and 1, Rz using the second angle immediately after Ry on each wire. After the rotations in those two layers, apply CX from `q` to `(q + 1) % width` for `q` in `range(layer, width, 2)`. The third layer ends with the Ry rotations.

### Random two-qubit unitaries

Compose `qiskit.circuit.library.quantum_volume(width, depth=3, seed=2803)` as returned by Qiskit 2.2.3. Each layer contains `width / 2` disjoint wire pairs and one Haar-random 4×4 matrix per pair. The QPY inputs record the exact matrices, operand order, and gate order.

### Repetition-code syndrome

Use the first `d = width // 2` wires as data and the last `d` as checks. Apply H to data wire 0 and `cx((target - 1) // 2, target)` for targets 1 through `d - 1`. Inject X on `e = min(5, d - 1)`. In ascending order of data wire `q`, apply `cx(q, d + q)`. In a second pass apply `cx((q + 1) % d, d + q)` in the same order.

The syndrome sets check bits `e` and `(e - 1) % d`. If `s` is the syndrome integer, the allowed outcomes are `(s << d) | (1 << e)` and `(s << d) | (((1 << d) - 1) ^ (1 << e))`, each with ideal probability 1/2. At four qubits the two checks read the same pair.

All five regenerated 28-qubit circuits matched the original saved QPY circuits. Each circuit starts in the all-zero state and ends with one Z measurement per qubit. [Original circuit definitions](statevector_bencmarking.md#circuit-inputs)

## Timing and validation

Both engines use an FP32 CPU statevector, fusion, 2,048 terminal shots, all qubits active, and simulator seed 4367. Each setting has three paired trials with alternating engine order. Every timed sample uses a fresh Python process and an untimed 32-shot warmup. The timer covers the public `run().result()` call, including backend compilation and sampling. Widths are run in ascending order, with thread counts descending within each case and trial. There are 100 circuit × width × thread settings and 600 timed calls.

The runner checks the reported width and worker count, terminal sampling, and shot totals. Repetition-code runs also check the two analytic outcomes. Separate runs at four threads compare up to 32 final complex amplitudes for each of the 25 circuit/width combinations, with a relative L2 tolerance of `3e-5`. All checks passed. The largest relative L2 error was `1.412e-6`, on the 24-qubit Ising circuit. [Probe data and build fingerprints](benchmark-results/circuit-width-sweep-2026-12-21/results.json)

### Backend options

| Setting | Rust | Qiskit Aer |
| --- | --- | --- |
| Method and device | `method="statevector"`, CPU | `method="statevector"`, `device="CPU"` |
| Precision | `precision="f32"` | `precision="single"` |
| Fusion | `fusion=True` | `fusion_enable=True` |
| State-update workers | `threads` from the setting | `max_parallel_threads` from the setting |
| Parallel threshold | `parallel_threshold=0` | `statevector_parallel_threshold=0` |
| Engine-specific parallelism | One circuit job per timed call | `max_parallel_experiments=1`, `max_parallel_shots=1` |
| Memory option | `memory_limit_bytes=2 << 30` | `max_memory_mb=3200` |
| Width and output threshold | All wires measured, `zero_threshold=0` | `enable_truncation=False`, `zero_threshold=0` |
| BLAS selection | `blas_backend="auto"` | Aer’s installed CPU backend |

### Process and trial order

Cases are ordered QAOA, Ising, variational ansatz, random unitaries, and repetition syndrome. For each width the runner completes three trials. It visits cases in that order within a trial and uses 8, 4, 2, then 1 thread within each case. Engine order alternates across successive trials. In trial 1, Rust runs first on QAOA, variational ansatz, and repetition syndrome. Aer runs first on Ising and random unitaries. The journal numbers each timed call in execution order.

Each worker process sets `OMP_NUM_THREADS` and `OMP_THREAD_LIMIT` to the requested worker count, `OMP_DYNAMIC=FALSE`, and `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `BLIS_NUM_THREADS` to 1 before importing the backend. The separate warmup applies H to each wire on a four-qubit circuit and takes 32 shots. `perf_counter()` measures `backend.run(circuit, shots=2048, seed_simulator=4367).result()`. Input loading, process startup, warmup, and post-run validation are outside the timed interval.

### Correctness checks

Every timing must report the requested number of state-update threads, terminal sampling, and 2,048 outcomes in bitstrings of the configured width. The runner checks Rust's `state_bytes = 8 * 2**width`, Aer's reported qubit count, and Aer's `required_memory_mb = 2**(width - 17)` at 24 and 28 qubits. For repetition syndrome, only the two expected words are allowed and their counts must each be within `3*sqrt(2048)` of 1,024.

Each untimed validation pair uses four threads and compares `min(32, 2**width)` complex amplitudes saved before measurement. The indices come from `random.Random(2804)`. The repetition checks put the two nonzero basis indices first and compare against their analytic amplitudes `1/sqrt(2)` and zero at the other probe indices. Relative L2 error is `norm(rust - aer) / norm(aer)`.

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

## Raw trial times and ranges

Each three-value cell follows trial order. Each range gives the minimum and maximum of those values. `Aer / Rust` divides the unrounded Aer median by the unrounded Rust median. Values above 1 favor Rust.

### 4 qubits (milliseconds)

| Circuit | Threads | Rust trials 1, 2, 3 | Rust min–max | Aer trials 1, 2, 3 | Aer min–max | Aer / Rust |
| --- | ---: | --- | --- | --- | --- | ---: |
| Max-Cut QAOA | 1 | 13.466291, 13.473916, 13.527708 | 13.466291–13.527708 | 0.624000, 0.627167, 1.523209 | 0.624000–1.523209 | 0.046547 |
| Max-Cut QAOA | 2 | 13.244000, 13.483709, 13.452000 | 13.244000–13.483709 | 0.677875, 0.611167, 0.643041 | 0.611167–0.677875 | 0.047803 |
| Max-Cut QAOA | 4 | 13.227333, 13.963083, 13.717917 | 13.227333–13.963083 | 0.704334, 0.646042, 0.587959 | 0.587959–0.704334 | 0.047095 |
| Max-Cut QAOA | 8 | 13.208417, 13.353750, 13.613000 | 13.208417–13.613000 | 0.645667, 0.755750, 0.664375 | 0.645667–0.755750 | 0.049752 |
| Ising quench | 1 | 11.164167, 11.171458, 11.170833 | 11.164167–11.171458 | 0.644208, 0.617500, 0.633709 | 0.617500–0.644208 | 0.056729 |
| Ising quench | 2 | 11.235291, 11.294334, 11.281958 | 11.235291–11.294334 | 0.666708, 0.636666, 0.684375 | 0.636666–0.684375 | 0.059095 |
| Ising quench | 4 | 11.243791, 11.664333, 11.582125 | 11.243791–11.664333 | 0.608708, 0.646250, 0.627750 | 0.608708–0.646250 | 0.054200 |
| Ising quench | 8 | 11.355875, 11.260000, 11.624750 | 11.260000–11.624750 | 0.762125, 0.649959, 0.635125 | 0.635125–0.762125 | 0.057235 |
| Variational ansatz | 1 | 0.407084, 0.437375, 0.418834 | 0.407084–0.437375 | 0.627250, 0.626250, 0.598000 | 0.598000–0.627250 | 1.495222 |
| Variational ansatz | 2 | 0.461959, 0.463959, 0.454917 | 0.454917–0.463959 | 0.699208, 0.648166, 0.696583 | 0.648166–0.699208 | 1.507889 |
| Variational ansatz | 4 | 0.441833, 0.458791, 0.449000 | 0.441833–0.458791 | 0.540916, 0.591042, 0.689500 | 0.540916–0.689500 | 1.316352 |
| Variational ansatz | 8 | 0.432042, 0.433458, 0.464625 | 0.432042–0.464625 | 0.697583, 0.687000, 0.744792 | 0.687000–0.744792 | 1.609344 |
| Random unitaries | 1 | 0.731750, 0.675667, 0.724542 | 0.675667–0.731750 | 0.537292, 0.500833, 0.675125 | 0.500833–0.675125 | 0.741561 |
| Random unitaries | 2 | 0.717583, 0.733083, 0.711167 | 0.711167–0.733083 | 0.611375, 0.532958, 0.635708 | 0.532958–0.635708 | 0.851992 |
| Random unitaries | 4 | 0.732666, 0.725833, 0.729500 | 0.725833–0.732666 | 0.774375, 0.616084, 0.498500 | 0.498500–0.774375 | 0.844529 |
| Random unitaries | 8 | 0.722791, 0.719333, 0.755042 | 0.719333–0.755042 | 0.557291, 0.546250, 0.900834 | 0.546250–0.900834 | 0.771026 |
| Repetition syndrome | 1 | 0.317458, 0.321500, 0.318250 | 0.317458–0.321500 | 0.560792, 0.547250, 0.554666 | 0.547250–0.560792 | 1.742863 |
| Repetition syndrome | 2 | 0.359291, 0.352833, 0.351042 | 0.351042–0.359291 | 0.572959, 0.620500, 0.609500 | 0.572959–0.620500 | 1.727446 |
| Repetition syndrome | 4 | 0.353417, 0.332417, 0.361542 | 0.332417–0.361542 | 0.536916, 0.627625, 0.503125 | 0.503125–0.627625 | 1.519214 |
| Repetition syndrome | 8 | 0.354542, 0.352042, 0.343375 | 0.343375–0.354542 | 0.659375, 0.505000, 0.667125 | 0.505000–0.667125 | 1.873001 |

### 8 qubits (milliseconds)

| Circuit | Threads | Rust trials 1, 2, 3 | Rust min–max | Aer trials 1, 2, 3 | Aer min–max | Aer / Rust |
| --- | ---: | --- | --- | --- | --- | ---: |
| Max-Cut QAOA | 1 | 31.612625, 31.364625, 32.630708 | 31.364625–32.630708 | 1.079458, 1.034333, 1.178000 | 1.034333–1.178000 | 0.034146 |
| Max-Cut QAOA | 2 | 32.442250, 31.877417, 32.847291 | 31.877417–32.847291 | 1.050417, 1.057333, 1.112625 | 1.050417–1.112625 | 0.032591 |
| Max-Cut QAOA | 4 | 31.877500, 31.535416, 35.006833 | 31.535416–35.006833 | 1.076917, 1.197375, 1.348458 | 1.076917–1.348458 | 0.037562 |
| Max-Cut QAOA | 8 | 31.624000, 31.620291, 34.351459 | 31.620291–34.351459 | 1.090542, 1.057834, 1.268334 | 1.057834–1.268334 | 0.034485 |
| Ising quench | 1 | 23.687667, 23.901542, 23.987625 | 23.687667–23.987625 | 1.023916, 0.997333, 1.069209 | 0.997333–1.069209 | 0.042839 |
| Ising quench | 2 | 23.740125, 23.982333, 24.727541 | 23.740125–24.727541 | 0.971041, 1.007583, 1.063208 | 0.971041–1.063208 | 0.042014 |
| Ising quench | 4 | 23.895500, 23.595083, 24.365792 | 23.595083–24.365792 | 1.017667, 1.055500, 1.108458 | 1.017667–1.108458 | 0.044171 |
| Ising quench | 8 | 23.932500, 23.786916, 26.871625 | 23.786916–26.871625 | 1.033584, 1.201916, 0.986250 | 0.986250–1.201916 | 0.043187 |
| Variational ansatz | 1 | 0.646500, 0.665500, 0.666208 | 0.646500–0.666208 | 1.022542, 1.030458, 1.111208 | 1.022542–1.111208 | 1.548397 |
| Variational ansatz | 2 | 0.712667, 0.661833, 0.683833 | 0.661833–0.712667 | 1.060875, 0.997000, 1.023875 | 0.997000–1.060875 | 1.497259 |
| Variational ansatz | 4 | 0.715208, 0.696459, 0.677750 | 0.677750–0.715208 | 1.079666, 1.071167, 0.960291 | 0.960291–1.079666 | 1.538019 |
| Variational ansatz | 8 | 0.677750, 0.674958, 0.734166 | 0.674958–0.734166 | 1.226875, 1.003084, 1.101708 | 1.003084–1.226875 | 1.625537 |
| Random unitaries | 1 | 1.057625, 1.104666, 1.124500 | 1.057625–1.124500 | 0.962542, 0.809375, 0.861083 | 0.809375–0.962542 | 0.779496 |
| Random unitaries | 2 | 1.065417, 1.047542, 1.079625 | 1.047542–1.079625 | 0.826625, 0.856875, 0.905791 | 0.826625–0.905791 | 0.804263 |
| Random unitaries | 4 | 1.041791, 1.157083, 1.076042 | 1.041791–1.157083 | 0.793666, 0.820333, 0.761958 | 0.761958–0.820333 | 0.737579 |
| Random unitaries | 8 | 1.050875, 1.051041, 1.057666 | 1.050875–1.057666 | 0.804750, 0.852292, 0.871583 | 0.804750–0.871583 | 0.810903 |
| Repetition syndrome | 1 | 0.483208, 0.434541, 0.396167 | 0.396167–0.483208 | 0.944125, 1.036417, 0.957625 | 0.944125–1.036417 | 2.203762 |
| Repetition syndrome | 2 | 0.417500, 0.456542, 0.430792 | 0.417500–0.456542 | 0.859917, 1.146791, 0.923583 | 0.859917–1.146791 | 2.143919 |
| Repetition syndrome | 4 | 0.432667, 0.458875, 0.395875 | 0.395875–0.458875 | 0.969375, 0.995708, 0.951875 | 0.951875–0.995708 | 2.240464 |
| Repetition syndrome | 8 | 0.439625, 0.460917, 0.418542 | 0.418542–0.460917 | 0.907792, 0.939208, 1.805542 | 0.907792–1.805542 | 2.136384 |

### 16 qubits (milliseconds)

| Circuit | Threads | Rust trials 1, 2, 3 | Rust min–max | Aer trials 1, 2, 3 | Aer min–max | Aer / Rust |
| --- | ---: | --- | --- | --- | --- | ---: |
| Max-Cut QAOA | 1 | 84.781625, 83.475333, 84.102458 | 83.475333–84.781625 | 9.369666, 9.465458, 9.682334 | 9.369666–9.682334 | 0.112547 |
| Max-Cut QAOA | 2 | 82.968292, 82.199875, 83.051209 | 82.199875–83.051209 | 5.769292, 5.843250, 6.267250 | 5.769292–6.267250 | 0.070428 |
| Max-Cut QAOA | 4 | 82.639791, 82.818250, 83.578542 | 82.639791–83.578542 | 4.342375, 4.395208, 4.205625 | 4.205625–4.395208 | 0.052433 |
| Max-Cut QAOA | 8 | 83.197500, 82.701334, 83.086459 | 82.701334–83.197500 | 4.458167, 4.949042, 4.969167 | 4.458167–4.969167 | 0.059565 |
| Ising quench | 1 | 57.085625, 58.128750, 56.723792 | 56.723792–58.128750 | 9.580000, 9.582333, 9.759833 | 9.580000–9.759833 | 0.167859 |
| Ising quench | 2 | 55.946291, 55.566625, 56.754334 | 55.566625–56.754334 | 5.493417, 5.773500, 5.766834 | 5.493417–5.773500 | 0.103078 |
| Ising quench | 4 | 54.920125, 55.165750, 55.797667 | 54.920125–55.797667 | 4.007417, 4.545250, 4.355750 | 4.007417–4.545250 | 0.078958 |
| Ising quench | 8 | 56.189500, 55.888125, 57.366750 | 55.888125–57.366750 | 4.302833, 4.639792, 4.573875 | 4.302833–4.639792 | 0.081401 |
| Variational ansatz | 1 | 3.479250, 3.425125, 3.347167 | 3.347167–3.479250 | 5.404750, 5.402375, 5.597250 | 5.402375–5.597250 | 1.577972 |
| Variational ansatz | 2 | 2.784125, 2.853125, 2.804167 | 2.784125–2.853125 | 3.447417, 3.501125, 3.648834 | 3.447417–3.648834 | 1.248544 |
| Variational ansatz | 4 | 2.554208, 2.807209, 2.627834 | 2.554208–2.807209 | 3.211709, 2.786708, 2.709542 | 2.709542–3.211709 | 1.060458 |
| Variational ansatz | 8 | 3.105084, 2.979500, 2.998667 | 2.979500–3.105084 | 2.810083, 3.231625, 2.782292 | 2.782292–3.231625 | 0.937111 |
| Random unitaries | 1 | 5.391125, 5.175041, 5.215125 | 5.175041–5.391125 | 5.803208, 5.944000, 5.897542 | 5.803208–5.944000 | 1.130853 |
| Random unitaries | 2 | 4.395291, 4.124333, 4.063750 | 4.063750–4.395291 | 3.553500, 3.532917, 3.389667 | 3.389667–3.553500 | 0.856603 |
| Random unitaries | 4 | 3.648333, 3.644375, 3.785375 | 3.644375–3.785375 | 3.436875, 2.556250, 2.671542 | 2.556250–3.436875 | 0.732264 |
| Random unitaries | 8 | 4.176167, 4.212667, 4.035958 | 4.035958–4.212667 | 2.809792, 2.678000, 2.800625 | 2.678000–2.809792 | 0.670621 |
| Repetition syndrome | 1 | 0.995000, 1.098750, 1.012000 | 0.995000–1.098750 | 2.993584, 2.974208, 2.834458 | 2.834458–2.993584 | 2.938941 |
| Repetition syndrome | 2 | 0.914584, 0.943208, 0.892750 | 0.892750–0.943208 | 1.763875, 1.904083, 1.864083 | 1.763875–1.904083 | 2.038176 |
| Repetition syndrome | 4 | 0.869416, 0.863250, 0.914000 | 0.863250–0.914000 | 1.352000, 1.801917, 1.372834 | 1.352000–1.801917 | 1.579030 |
| Repetition syndrome | 8 | 1.047125, 1.054084, 1.085834 | 1.047125–1.085834 | 1.452750, 1.456375, 1.514750 | 1.452750–1.514750 | 1.381650 |

### 24 qubits (seconds)

| Circuit | Threads | Rust trials 1, 2, 3 | Rust min–max | Aer trials 1, 2, 3 | Aer min–max | Aer / Rust |
| --- | ---: | --- | --- | --- | --- | ---: |
| Max-Cut QAOA | 1 | 1.022618959, 1.019757333, 1.024469083 | 1.019757333–1.024469083 | 2.838924042, 2.845036167, 2.841774375 | 2.838924042–2.845036167 | 2.778918 |
| Max-Cut QAOA | 2 | 0.644996333, 0.647099583, 0.645865125 | 0.644996333–0.647099583 | 1.479976708, 1.494156250, 1.490294583 | 1.479976708–1.494156250 | 2.307439 |
| Max-Cut QAOA | 4 | 0.465236834, 0.491041208, 0.465821375 | 0.465236834–0.491041208 | 0.871440792, 0.875792958, 0.865284708 | 0.865284708–0.875792958 | 1.870762 |
| Max-Cut QAOA | 8 | 0.393725250, 0.405324333, 0.397184750 | 0.393725250–0.405324333 | 0.810454250, 0.801087958, 0.799068000 | 0.799068000–0.810454250 | 2.016915 |
| Ising quench | 1 | 1.282129500, 1.288512875, 1.291004916 | 1.282129500–1.291004916 | 2.869913750, 2.856170459, 2.870621583 | 2.856170459–2.870621583 | 2.227307 |
| Ising quench | 2 | 0.739861250, 0.744655584, 0.742679583 | 0.739861250–0.744655584 | 1.470948458, 1.473686208, 1.474503084 | 1.470948458–1.474503084 | 1.984283 |
| Ising quench | 4 | 0.488814083, 0.487434042, 0.488562917 | 0.487434042–0.488814083 | 0.843950209, 0.854997250, 0.849618042 | 0.843950209–0.854997250 | 1.739015 |
| Ising quench | 8 | 0.400355041, 0.391445459, 0.399327542 | 0.391445459–0.400355041 | 0.796086708, 0.801992916, 0.805174584 | 0.796086708–0.805174584 | 2.008359 |
| Variational ansatz | 1 | 0.517065250, 0.517631417, 0.518604042 | 0.517065250–0.518604042 | 1.190876292, 1.192496417, 1.186672125 | 1.186672125–1.192496417 | 2.300626 |
| Variational ansatz | 2 | 0.282234791, 0.280698500, 0.283376458 | 0.280698500–0.283376458 | 0.610909625, 0.612921209, 0.611876500 | 0.610909625–0.612921209 | 2.167970 |
| Variational ansatz | 4 | 0.230232334, 0.235805500, 0.242413625 | 0.230232334–0.242413625 | 0.353928708, 0.359057958, 0.354978375 | 0.353928708–0.359057958 | 1.505386 |
| Variational ansatz | 8 | 0.207733042, 0.207151959, 0.210802542 | 0.207151959–0.210802542 | 0.322304375, 0.323947875, 0.327205167 | 0.322304375–0.327205167 | 1.559443 |
| Random unitaries | 1 | 1.065364708, 1.067881375, 1.062868042 | 1.062868042–1.067881375 | 1.715455625, 1.712712666, 1.710136625 | 1.710136625–1.715455625 | 1.607630 |
| Random unitaries | 2 | 0.583994792, 0.585627041, 0.586742125 | 0.583994792–0.586742125 | 0.877118667, 0.875277500, 0.877007875 | 0.875277500–0.877118667 | 1.497554 |
| Random unitaries | 4 | 0.400434583, 0.418208625, 0.400883833 | 0.400434583–0.418208625 | 0.506386833, 0.511632541, 0.508112959 | 0.506386833–0.511632541 | 1.267482 |
| Random unitaries | 8 | 0.329878208, 0.311617375, 0.316916292 | 0.311617375–0.329878208 | 0.469968459, 0.479307709, 0.461775750 | 0.461775750–0.479307709 | 1.482942 |
| Repetition syndrome | 1 | 0.167598625, 0.169552333, 0.169802250 | 0.167598625–0.169802250 | 0.651864791, 0.653983833, 0.651840167 | 0.651840167–0.653983833 | 3.844623 |
| Repetition syndrome | 2 | 0.124639875, 0.124254375, 0.124509958 | 0.124254375–0.124639875 | 0.348694167, 0.334941416, 0.336439000 | 0.334941416–0.348694167 | 2.702105 |
| Repetition syndrome | 4 | 0.107347042, 0.106663083, 0.111002541 | 0.106663083–0.111002541 | 0.200082667, 0.195521458, 0.195540166 | 0.195521458–0.200082667 | 1.821570 |
| Repetition syndrome | 8 | 0.099056959, 0.101073750, 0.100488583 | 0.099056959–0.101073750 | 0.192431625, 0.192217791, 0.232833333 | 0.192217791–0.232833333 | 1.914960 |

### 28 qubits (seconds)

| Circuit | Threads | Rust trials 1, 2, 3 | Rust min–max | Aer trials 1, 2, 3 | Aer min–max | Aer / Rust |
| --- | ---: | --- | --- | --- | --- | ---: |
| Max-Cut QAOA | 1 | 16.684715084, 16.611798208, 16.726992417 | 16.611798208–16.726992417 | 56.436180958, 55.312168958, 56.671352500 | 55.312168958–56.671352500 | 3.382508 |
| Max-Cut QAOA | 2 | 9.862377375, 10.094138750, 10.341941292 | 9.862377375–10.341941292 | 31.645006333, 33.592524917, 32.902138333 | 31.645006333–33.592524917 | 3.259529 |
| Max-Cut QAOA | 4 | 6.713467459, 6.976019666, 7.026899833 | 6.713467459–7.026899833 | 19.457078166, 20.470625542, 21.198275041 | 19.457078166–21.198275041 | 2.934428 |
| Max-Cut QAOA | 8 | 5.125676834, 5.289908333, 5.195828833 | 5.125676834–5.289908333 | 12.629125583, 12.885768875, 13.491596375 | 12.629125583–13.491596375 | 2.480022 |
| Ising quench | 1 | 22.318428083, 22.369310291, 22.370112666 | 22.318428083–22.370112666 | 55.347827000, 54.344350542, 53.923438375 | 53.923438375–55.347827000 | 2.429416 |
| Ising quench | 2 | 12.301320083, 12.883845542, 12.636989042 | 12.301320083–12.883845542 | 31.638632667, 31.984883208, 32.219649541 | 31.638632667–32.219649541 | 2.531053 |
| Ising quench | 4 | 8.224043917, 8.265219250, 8.596595500 | 8.224043917–8.596595500 | 18.950932875, 19.810584875, 19.882207542 | 18.950932875–19.882207542 | 2.396861 |
| Ising quench | 8 | 6.022302375, 5.835452500, 6.190456375 | 5.835452500–6.190456375 | 12.125507167, 12.439818542, 12.587874917 | 12.125507167–12.587874917 | 2.065625 |
| Variational ansatz | 1 | 9.423785000, 9.342542417, 9.394211083 | 9.342542417–9.423785000 | 23.552598500, 23.509829292, 23.026865791 | 23.026865791–23.552598500 | 2.502587 |
| Variational ansatz | 2 | 5.065900625, 5.123801000, 5.198384041 | 5.065900625–5.198384041 | 12.843187500, 13.549776958, 13.200531959 | 12.843187500–13.549776958 | 2.576316 |
| Variational ansatz | 4 | 3.875727458, 3.945980542, 3.938900750 | 3.875727458–3.945980542 | 7.481532417, 7.273725417, 7.808225500 | 7.273725417–7.808225500 | 1.899396 |
| Variational ansatz | 8 | 3.466377042, 3.510729292, 3.467998333 | 3.466377042–3.510729292 | 4.877106292, 4.911904041, 5.016733042 | 4.877106292–5.016733042 | 1.416351 |
| Random unitaries | 1 | 19.101788250, 18.773181667, 18.798097208 | 18.773181667–19.101788250 | 31.934688417, 31.256636333, 31.577424667 | 31.256636333–31.934688417 | 1.679820 |
| Random unitaries | 2 | 10.943393458, 11.384520875, 11.172381792 | 10.943393458–11.384520875 | 16.691813125, 17.357831458, 17.172568750 | 16.691813125–17.357831458 | 1.537055 |
| Random unitaries | 4 | 7.228457834, 7.205091209, 7.457239875 | 7.205091209–7.457239875 | 10.426727250, 10.455440208, 10.895731500 | 10.426727250–10.895731500 | 1.446428 |
| Random unitaries | 8 | 5.334489625, 5.107702250, 5.453552708 | 5.107702250–5.453552708 | 6.754825125, 6.912106750, 6.973849709 | 6.754825125–6.973849709 | 1.295739 |
| Repetition syndrome | 1 | 2.917966250, 2.958438458, 2.898559667 | 2.898559667–2.958438458 | 11.498634041, 11.560715625, 11.540586292 | 11.498634041–11.560715625 | 3.955010 |
| Repetition syndrome | 2 | 2.251146542, 2.179849042, 2.183400917 | 2.179849042–2.251146542 | 6.207960125, 6.166623875, 6.139747042 | 6.139747042–6.207960125 | 2.824320 |
| Repetition syndrome | 4 | 1.902119792, 1.915610500, 1.898492875 | 1.898492875–1.915610500 | 3.580103583, 3.659309166, 3.676455583 | 3.580103583–3.676455583 | 1.923806 |
| Repetition syndrome | 8 | 1.865214708, 1.801154917, 1.816721333 | 1.801154917–1.865214708 | 2.689536833, 2.794968875, 2.780226708 | 2.689536833–2.794968875 | 1.530354 |

## Circuit inventory and probe results

Depth and gate counts describe the saved input before either engine compiles it. Depth excludes the terminal measurement layer. Each QPY file contains the full circuit, including its final measurements.

| Qubits | Circuit | Depth | Gate counts excluding measurement | Probes | Relative L2 error | Exact QPY input and SHA-256 |
| ---: | --- | ---: | --- | ---: | ---: | --- |
| 4 | Max-Cut QAOA | 12 | RZZ 10, RX 8, H 4 | 16 | 1.32549e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/4q-maxcut-qaoa.qpy) `3469d3ca37d30fec383ecd9cd25f8fb23776b92db213a43a0816cdb265a65442` |
| 4 | Ising quench | 8 | RX 12, RZZ 8, X 2 | 16 | 9.49766e-08 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/4q-ising-quench.qpy) `92a08f90a18fe21e367b9d5cee0de2568b81f243abdf1c5ea11a764dba8f8932` |
| 4 | Variational ansatz | 7 | RY 12, RZ 8, CX 4 | 16 | 2.09887e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/4q-variational-ansatz.qpy) `c5c97f270ba2e05e9f07782d7b0b10aa578018afc1c80f578caa61ce1b0e4af4` |
| 4 | Random unitaries | 3 | UNITARY 6 | 16 | 3.63096e-08 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/4q-random-unitaries.qpy) `35885cc5f5eae5a8fb9817f2921f5c56dc2fb084f92678dd1c96a433577005f3` |
| 4 | Repetition syndrome | 5 | CX 5, H 1, X 1 | 16 | 0 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/4q-repetition-syndrome.qpy) `244ac63efafadad69dac22aa372480cf58560eb227ebf436f5f85b926d90a9e7` |
| 8 | Max-Cut QAOA | 18 | RZZ 28, RX 16, H 8 | 32 | 2.63409e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/8q-maxcut-qaoa.qpy) `28b214c121173bcd4217e7add4d9a789b0c68e7e311f0d076199da3bec62056b` |
| 8 | Ising quench | 11 | RX 24, RZZ 20, X 4 | 32 | 2.84125e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/8q-ising-quench.qpy) `1b4751f99e5d5c5f0497e8c9bf677866cecbf0fb0b8a0078d1ebf3a3fa355317` |
| 8 | Variational ansatz | 7 | RY 24, RZ 16, CX 8 | 32 | 1.91275e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/8q-variational-ansatz.qpy) `9ef0863374c1f08e8f265f346134855e64d6d0961b00bae233674dcde9ec1938` |
| 8 | Random unitaries | 3 | UNITARY 12 | 32 | 2.57372e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/8q-random-unitaries.qpy) `425217f60a0993e49283c171d8ba1ec2cab558a6d3579eeb9e1885e96d360795` |
| 8 | Repetition syndrome | 6 | CX 11, H 1, X 1 | 32 | 0 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/8q-repetition-syndrome.qpy) `c69f091280107149c3938c1ff78209a167c2147413623cd4bb6f983d0ce29f82` |
| 16 | Max-Cut QAOA | 33 | RZZ 74, RX 32, H 16 | 32 | 4.87361e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/16q-maxcut-qaoa.qpy) `e4be982cac2e7588bde2a18c20fb3782c28685655e4c97e8e4ef92cc0a6b9275` |
| 16 | Ising quench | 14 | RX 48, RZZ 48, X 8 | 32 | 9.84417e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/16q-ising-quench.qpy) `4824e9090b9c1efc03cb85f71c4b01b7361ebc21c112652e30c55116b633a2a7` |
| 16 | Variational ansatz | 7 | RY 48, RZ 32, CX 16 | 32 | 4.84676e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/16q-variational-ansatz.qpy) `4320490f4f344d9414e5e0bc09de622c187ebeb424d1445612b123dcbf3e9009` |
| 16 | Random unitaries | 3 | UNITARY 24 | 32 | 3.29549e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/16q-random-unitaries.qpy) `6bbdb3603218e8c5c3eb293ee177855169d1c177fd725faa7178b32414b6680b` |
| 16 | Repetition syndrome | 7 | CX 23, H 1, X 1 | 32 | 0 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/16q-repetition-syndrome.qpy) `97c08b90ba5b80b4d8d11ff370c4c739b5d8ff1c4b2a41afc8ccc4e6ca36cb95` |
| 24 | Max-Cut QAOA | 37 | RZZ 122, RX 48, H 24 | 32 | 6.23377e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/24q-maxcut-qaoa.qpy) `3e6c98beb181bbb4eacf749b1d356c7e5f439bdf27950ba6e1cc7500b51884a7` |
| 24 | Ising quench | 16 | RZZ 76, RX 72, X 12 | 32 | 1.41178e-06 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/24q-ising-quench.qpy) `b71cc70d60d9dbdc59b2472c75ae53279cba55f8d842673add4f8ea318e11c06` |
| 24 | Variational ansatz | 7 | RY 72, RZ 48, CX 24 | 32 | 4.30675e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/24q-variational-ansatz.qpy) `fc2674ec3d5a43565be3a6fed6324fa706faeb6c27a15fe851080013dfc86b63` |
| 24 | Random unitaries | 3 | UNITARY 36 | 32 | 2.4739e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/24q-random-unitaries.qpy) `60dc04b71494d194e0e0a45cebc9a3911982a6451f5660b65e0c5dc175191b17` |
| 24 | Repetition syndrome | 8 | CX 35, H 1, X 1 | 32 | 0 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/24q-repetition-syndrome.qpy) `b36d33ee452ad247792f873ba976f306ec2fc487078b3a9a56afa74bbc38d440` |
| 28 | Max-Cut QAOA | 39 | RZZ 146, RX 56, H 28 | 32 | 7.15814e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/28q-maxcut-qaoa.qpy) `6d50b948bc152101136dcb675632d681afb15b569419722cd093863ee21cec2a` |
| 28 | Ising quench | 17 | RZZ 90, RX 84, X 14 | 32 | 7.14815e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/28q-ising-quench.qpy) `e9a527e6a758d5d57365df7edb147e812bf883a40cdd9b625c2a7463251ad029` |
| 28 | Variational ansatz | 7 | RY 84, RZ 56, CX 28 | 32 | 2.88539e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/28q-variational-ansatz.qpy) `15a804e4f33a9c629649d9c2caf82395bdd8573fb24cf7a4993572aa5546a5f3` |
| 28 | Random unitaries | 3 | UNITARY 42 | 32 | 4.54098e-07 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/28q-random-unitaries.qpy) `8f3c9b9d12a9e9cf105abb128d5b0e1d2bdf4bd68a449ba1d3d82e25298b35f6` |
| 28 | Repetition syndrome | 9 | CX 41, H 1, X 1 | 32 | 0 | [QPY](benchmark-results/circuit-width-sweep-2026-12-21/28q-repetition-syndrome.qpy) `ed4a508144635cff089de2834c8ae3bd66815e4e722ca77997162f4904d372d9` |

## Run artifacts

- [Timing CSV](benchmark-results/circuit-width-sweep-2026-12-21/results.csv) contains the unrounded medians, minima, maxima, and speed ratios in seconds.
- [Raw trial journal](benchmark-results/circuit-width-sweep-2026-12-21/samples.jsonl) contains all 600 wall times, result metadata, and complete measurement histograms. Rust metadata includes native compilation and execution times. Aer metadata includes its internal timing, terminal sampling time, and fusion settings.
- [Run manifest](benchmark-results/circuit-width-sweep-2026-12-21/run.json) records all circuit hashes, build fingerprints, and runtime versions.
- [Validation results](benchmark-results/circuit-width-sweep-2026-12-21/results.json) records the 25 probe index lists, complex amplitudes from both engines, and their errors.
- Rust timed calls by BLAS provider and block count. `native` with 0 blocks on 300 calls.

## Reproduce

Build the current Rust release binary and use the pinned Python 3.9 environment. For a fresh checkout or environment, initialize the Rust BLAS submodule and install the benchmark dependencies first. [Benchmark setup](statevector_bencmarking.md#run-the-four-circuit-sweep)

```sh
git submodule update --init vendor/rust_blas
python3.9 -m venv .venv-rebuild
.venv-rebuild/bin/python -m pip install -r tools/requirements-retry-aer.txt
```

Run from the repository root with a fresh output path.

```sh
cargo build --locked --release --bin statevector
PYTHONWARNINGS=ignore::DeprecationWarning caffeinate -i .venv-rebuild/bin/python -B tools/benchmark_practitioner_circuits.py \
  --qubits 4 8 16 24 28 --threads 1 2 4 8 --repetitions 3 \
  --cases maxcut-qaoa ising-quench variational-ansatz random-unitaries repetition-syndrome \
  --out benchmark-results/circuit-width-replay
```

[Runner](tools/benchmark_practitioner_circuits.py)
