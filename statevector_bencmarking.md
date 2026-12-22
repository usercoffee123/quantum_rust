# CPU statevector benchmarking

This plan covers the five 28-qubit circuits used to compare the Rust statevector simulator with Qiskit Aer. The original benchmark was a weighted Max-Cut QAOA circuit. The follow-up used the other four circuits and recorded five paired trials per setting on December 21, 2026.

## Circuit inputs

Each circuit starts in the all-zero state. At the end, measure qubit `q` into classical bit `q` for all 28 qubits. In Qiskit counts strings, qubit 0 is the rightmost bit. The gate counts and depths describe the circuits before simulator fusion and exclude the 28 measurements.

| Circuit | Runner case | Gate count by type | Depth |
| --- | --- | --- | ---: |
| Weighted Max-Cut QAOA | Original reference | 28 H, 146 RZZ, 56 Rx | 39 |
| Transverse-field Ising quench | `ising-quench` | 14 X, 90 RZZ, 84 Rx | 17 |
| Hardware-efficient variational ansatz | `variational-ansatz` | 84 Ry, 56 Rz, 28 CX | 7 |
| Random two-qubit unitaries | `random-unitaries` | 42 two-qubit unitaries | 3 |
| Repetition-code syndrome | `repetition-syndrome` | 1 H, 1 X, 41 CX | 9 |

### Weighted Max-Cut QAOA

This circuit models 28 radios that must be assigned to two channels. The score is the sum of interference weights for edges whose endpoints have different measured bits. The graph comes from a modeled 4×7 layout with 5 m spacing, seeded jitter and traffic factors, and an 8 m interaction cutoff. The layout seed was 28101. The raw weight for distance `d` was `traffic[a] * traffic[b] * (5/d)**2`. The ordered list below gives the exact 73 weights after normalization by the maximum.

Apply H to every qubit. For each `layer` in `range(2)`, compute `fraction = (layer + 0.5) / 2`, `gamma = 1.10 * fraction`, and `beta = 0.72 * (1 - fraction)`. Apply `rzz(-gamma * weight, a, b)` for each listed edge in order, then apply `rx(2 * beta)` to every qubit. The nominal `(gamma, beta)` values are `(0.275, 0.54)` and `(0.825, 0.18)`.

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

[Original QAOA runner and benchmark](bencjhmarking_plan.md) · [Original QPY](benchmark-results/28q-maxcut-qaoa.8ibkD63U/radio-maxcut-28q.qpy)

### Transverse-field Ising quench

Use an open 4×7 grid with wire `7*r+c` at row `r`, column `c`. Prepare the Néel state by applying X to every wire where `(r+c) % 2 == 1`. Enumerate the 24 horizontal edges first in row-major order, then the 21 vertical edges in row-major order. Use the Hamiltonian `H = -0.8 Σ Z_a Z_b - 1.05 Σ X_a` and two symmetric Trotter steps with step size 0.4. Combine the two adjoining half-field pulses into the middle full-field pulse.

1. Apply `rx(-1.05 * 0.4)` to all wires.
2. Apply `rzz(-2 * 0.8 * 0.4)` on the 45 edges in order, then `rx(-2 * 1.05 * 0.4)` on all wires.
3. Repeat the ordered RZZ layer, then apply `rx(-2 * 1.05 * 0.2)` on all wires.

### Hardware-efficient variational ansatz

Use a 28-qubit ring and NumPy `default_rng(2802)`. For each of three layers, draw one `rng.uniform(-pi, pi, (28, 2))` array. Visit qubits in ascending order and apply `ry(theta)` with the first column. In layers 0 and 1, apply `rz(phi)` with the second column immediately after each qubit's Ry, then apply the CX layer after all the rotations. For layer `l`, the controls are `range(l, 28, 2)` and control `q` targets `(q+1) % 28`. Layer 2 ends after its Ry rotations.

### Random two-qubit unitaries

Use Qiskit 2.2.3's `qiskit.circuit.library.quantum_volume(28, depth=3, seed=2803)`. Each layer contains 14 disjoint pairs with Haar-random two-qubit unitaries. Compose the circuit as returned so the timed input contains 42 `unitary` instructions. The saved QPY preserves the exact matrices, their order, and their operands.

### Repetition-code syndrome

Data qubits are 0–13 and check ancillas are 14–27. Prepare the encoded logical plus state by applying H on data qubit 0, then applying `cx((target-1)//2, target)` for targets 1 through 13 in ascending order. Inject X on data qubit 5. First apply `cx(q, 14+q)` for every data qubit `q` in ascending order. Next apply `cx((q+1) % 14, 14+q)` in the same order. Ancilla `14+q` stores the parity of data qubits `q` and `(q+1) % 14`.

Checks 4 and 5 are set, so the syndrome integer is `0x30`. The two allowed 28-bit outcome integers are `(0x30 << 14) | (1 << 5)` and `(0x30 << 14) | (0x3fff ^ (1 << 5))`. Each has ideal probability 1/2.

## Matched benchmark plan

- **Environment.** Apple M4 with four performance cores, six efficiency cores, and 16 GiB RAM. The recorded system ran macOS 27.2.1, Python 3.9.6, NumPy 2.0.2, Qiskit 2.2.3, and Qiskit Aer 0.17.2. The follow-up Rust release build was based on `2c95a91`, which includes parity-phase batching, with the Rust BLAS submodule at `bdd76c4`.
- **Shared settings.** CPU statevector, FP32, fusion enabled, 2,048 terminal shots, and simulator seed 4367. A 28-qubit FP32 complex state occupies 2 GiB. Each backend receives the same saved QPY circuit. Both engines use a zero threshold of 0. Qubit and gate order are preserved at the input.
- **Rust options.** Use `method="statevector"`, `precision="f32"`, `fusion=True`, `blas_backend="auto"`, `parallel_threshold=0`, `memory_limit_bytes=2 << 30`, and the requested `threads`. Record the selected BLAS backend and block count.
- **Aer options.** Use `method="statevector"`, `device="CPU"`, `precision="single"`, `fusion_enable=True`, `enable_truncation=False`, `statevector_parallel_threshold=0`, and `max_memory_mb=3200`. Set `max_parallel_threads` to the requested thread count and set `max_parallel_experiments` and `max_parallel_shots` to 1.
- **Trial order.** Run 1, 2, 4, and 8 state-update threads on both engines, one invocation at a time. In each round, visit the four cases in the order above, with thread counts descending from 8 to 1 within each case. Reverse the engine order for each case on consecutive rounds. In round 1, Rust goes first for Ising and random unitaries, and Aer goes first for the variational ansatz and repetition code. This gives 4 circuits × 4 thread counts × 2 engines × 5 repeats = 160 timed calls.
- **Timing boundary.** Each invocation has its own Python process. Set `OMP_NUM_THREADS` and `OMP_THREAD_LIMIT` to the requested count, `OMP_DYNAMIC=FALSE`, and `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `BLIS_NUM_THREADS` to 1 before imports in that process. Run an untimed four-qubit H-and-measure circuit for 32 shots. Then use `perf_counter()` around the public `backend.run(circuit, shots=2048, seed_simulator=4367).result()` call. Backend compilation, gate application, sampling, and result construction are timed. Process startup, QPY loading, warmup, and validation are outside the interval. The Rust API lowers RZZ and two-qubit unitary inputs during the measured call.
- **Validation.** Check the full state size and requested state-update thread count from result metadata, terminal sampling, and 2,048 counts over 28-bit words. For the repetition code, require exactly the two analytic outcomes and require each count to be within `3*sqrt(2048)` of 1,024. Separately run each engine at four threads with a save of 32 final amplitudes before measurement, using `random.Random(2804).sample(range(1 << 28), 32)`. For the repetition code, put its two known basis indices first in that probe list. Require relative L2 error `norm(rust-aer)/norm(aer) <= 3e-5` and check the repetition-code amplitudes against the analytic state.
- **Reporting.** Keep the raw timing, trial order, counts, and metadata. For each circuit and thread count, report each engine's median and min–max range, then divide the Aer median by the Rust median. Record the software versions, source revisions, binary and circuit hashes, and swap usage.

## Run the four-circuit sweep

From the repository root on an ARM64 Mac, use the existing `.venv-rebuild` or create it with Python 3.9 and the repository's pinned requirements. The build command uses the source in the current checkout. Use the Rust revision above for the recorded comparison.

```sh
python3 -m venv .venv-rebuild
.venv-rebuild/bin/python -m pip install -r tools/requirements-retry-aer.txt
git submodule update --init vendor/rust_blas
cargo build --locked --release --bin statevector
```

The runner generates and saves all four circuits from their seeds. Pass a fresh output directory.

```sh
.venv-rebuild/bin/python -B tools/benchmark_practitioner_circuits.py \
  --out benchmark-results/practitioner-replay \
  --cases ising-quench variational-ansatz random-unitaries repetition-syndrome \
  --threads 1 2 4 8 --repetitions 5
```

For a quick end-to-end check, run one repetition at eight threads and use a separate output directory.

```sh
.venv-rebuild/bin/python -B tools/benchmark_practitioner_circuits.py \
  --out benchmark-results/practitioner-smoke \
  --cases repetition-syndrome --threads 8 --repetitions 1
```

| Output | Contents |
| --- | --- |
| `<case>.qpy` | Exact circuit submitted to both simulators |
| `run.json` | Input manifest, versions, revisions, and binary and circuit hashes |
| `samples.jsonl` | One record per timed call with raw wall time, trial and sequence, counts, and backend metadata |
| `results.csv` | Medians, ranges, and Aer/Rust ratios |
| `results.json` | Manifest, summary, and raw amplitude probes with relative L2 errors |

[Runner source](tools/benchmark_practitioner_circuits.py)

## Replay the original QAOA reference

The original QAOA sweep used a separate runner and recorded individual timings. Extract the embedded runner from the original plan to regenerate the exact circuit, even with an empty local `benchmark-results/` directory. Run these commands from the repository root after building the same Rust release binary and setting up Python.

```sh
qaoa_replay_dir=$(mktemp -d /tmp/qaoa28-replay.XXXXXX)
.venv-rebuild/bin/python -B - "$qaoa_replay_dir/qaoa28_benchmark.py" <<'PY'
from pathlib import Path
import sys

plan = Path("bencjhmarking_plan.md").read_text()
runner = plan.split("```python\n", 1)[1].split("\n```", 1)[0]
Path(sys.argv[1]).write_text(runner + "\n")
PY

for threads in 1 2 4 8; do
  for engine in rust aer; do
    PYTHONPATH="$PWD" .venv-rebuild/bin/python -B "$qaoa_replay_dir/qaoa28_benchmark.py" \
      "$engine" "$threads" > "$qaoa_replay_dir/$engine-${threads}t.json"
  done
done
```

This writes one timing and weighted cut scores per engine and thread count. For an additional correctness check, run that script for both engines with `4 --probes` in place of the thread argument and compare the 16 saved complex amplitudes with the same `3e-5` relative L2 tolerance. Historical Rust timings include both the `9245c15` baseline and the `05c6a6b` parity-phase batching revision. [Original measurements and profiling details](bencjhmarking_plan.md#measured-results)

## Recorded follow-up results

Each cell gives Rust / Aer median wall time in seconds.

| Circuit | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| Ising quench | 22.12 / 55.07 | 12.64 / 31.43 | 8.39 / 18.93 | 5.90 / 12.17 |
| Variational ansatz | 9.97 / 23.64 | 5.27 / 12.97 | 3.97 / 7.17 | 3.51 / 4.81 |
| Random two-qubit unitaries | 56.68 / 31.07 | 33.07 / 17.57 | 20.31 / 10.36 | 13.94 / 6.72 |
| Repetition-code syndrome | 3.10 / 11.49 | 2.26 / 6.14 | 1.92 / 3.49 | 1.80 / 2.65 |

All 160 timed calls passed the metadata and count checks. The worst probe relative L2 error was `7.62e-7`. Rust reported the native backend and zero BLAS blocks in all timed calls.

[Detailed report and timing ranges](PRACTITIONER_CIRCUIT_BENCHMARK.md) · [Timing CSV](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/results.csv) · [Raw timings and counts](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/samples.jsonl) · [Probe data and build fingerprints](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/results.json)

The [random two-qubit unitary profile](RANDOM_UNITARY_PROFILE.md) follows the same saved circuit through Aer and Rust, with macOS CPU, cache, TLB, and scheduler captures and controlled Aer replays of Rust's gate sequences. The [native two-qubit follow-up](RANDOM_UNITARY_PROFILE.md#native-two-qubit-follow-up) records the restarted comparison after the Rust optimization.

The [full circuit width sweep](CIRCUIT_WIDTH_SWEEP.md) compares all five circuits at 4, 8, 16, 24, and 28 qubits across the same four thread counts.
