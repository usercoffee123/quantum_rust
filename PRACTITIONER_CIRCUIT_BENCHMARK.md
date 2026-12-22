# Four 28-qubit circuits on Rust and Qiskit Aer

This sweep extends the [28-qubit QAOA benchmark](bencjhmarking_plan.md). It compares the public RustBackend and AerSimulator `run().result()` calls at 1, 2, 4, and 8 state-update threads.

## Circuits

Each circuit measures all 28 qubits in the Z basis at the end. Depth and gate counts below describe the input before simulator fusion and exclude measurement.

| Circuit | Construction | Gate mix | Depth |
| --- | --- | --- | ---: |
| Transverse-field Ising quench | Prepare a Néel state on an open 4×7 lattice and evolve it for two symmetric Trotter steps. Use coupling J = 0.8, field h = 1.05, and step size 0.4. | 14 X, 84 Rx, 90 RZZ | 17 |
| Hardware-efficient variational ansatz | Sample one fixed parameter point on a 28-qubit ring. Two Ry/Rz layers each precede a staggered nearest-neighbor CX layer, followed by a final Ry layer. | 84 Ry, 56 Rz, 28 CX | 7 |
| Random two-qubit unitaries | Generate three Quantum Volume-style layers with seeded random pairings and Haar-random two-qubit gates. | 42 two-qubit unitaries | 3 |
| Repetition-code syndrome | Prepare the encoded logical plus state as a 14-qubit GHZ state, flip data qubit 5, and extract all 14 neighboring Z parities on a ring into check ancillas. | 1 H, 1 X, 41 CX | 9 |

The Ising circuit represents Hamiltonian dynamics, and the variational circuit represents fixed-parameter trial-state preparation. The random circuit exercises arbitrary two-qubit matrices and changing connectivity. The repetition circuit exercises Clifford state preparation and one syndrome extraction round. [IBM Ising simulation tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/transverse-field-ising-model) · [Hardware-efficient variational eigensolver](https://research.ibm.com/publications/hardware-efficient-variational-quantum-eigensolver-for-small-molecules-and-quantum-magnets) · [Randomized model circuits](https://arxiv.org/abs/1811.12926) · [Repetition-code experiments](https://research.google/blog/demonstrating-the-fundamentals-of-quantum-error-correction/)

## Method

The machine was an Apple M4 with four performance cores, six efficiency cores, and 16 GiB of RAM, running macOS 27.2.1. The Python environment used Qiskit 2.2.3 and Aer 0.17.2. Rust used the release `statevector` binary from `2c95a91`, which includes `05c6a6b`.

Both engines use FP32 CPU statevector simulation, a 2 GiB statevector, fusion, and 2,048 terminal shots with seed 4367. Aer uses one shot worker and one experiment worker. Each engine receives the same saved QPY circuit. The timer includes each backend's normal compilation, gate execution, sampling, and result construction. The Rust front end lowers input `rzz` and two-qubit `unitary` instructions during the timed call, and Aer accepts them directly. Every timing follows a four-qubit warmup outside the timer. Runs are sequential, with five paired trials at each circuit and thread count and the engine order reversed between consecutive trials.

The runner checks the reported state-update thread count, full 28-qubit state size, terminal sampling, and shot totals for each timed run. It also checks the two expected output strings and their approximately equal frequencies for the repetition code. Separate four-thread runs compare 32 final complex amplitudes and check the repetition-code state against the analytic result.

## Results

Each entry is a median with the minimum and maximum of five timed runs in seconds. Ratios above 1 favor Rust.

| Circuit | Threads | Rust median (range), s | Aer median (range), s | Aer / Rust |
| --- | ---: | ---: | ---: | ---: |
| Ising quench | 1 | 22.118 (22.095–22.144) | 55.074 (53.599–55.130) | 2.49× |
| Ising quench | 2 | 12.636 (12.168–13.115) | 31.429 (29.689–32.162) | 2.49× |
| Ising quench | 4 | 8.393 (7.793–8.415) | 18.927 (17.374–19.178) | 2.26× |
| Ising quench | 8 | 5.904 (5.856–6.085) | 12.174 (11.376–12.567) | 2.06× |
| Variational ansatz | 1 | 9.970 (9.943–9.987) | 23.638 (22.444–23.860) | 2.37× |
| Variational ansatz | 2 | 5.266 (5.139–5.325) | 12.966 (12.036–13.363) | 2.46× |
| Variational ansatz | 4 | 3.966 (3.926–3.998) | 7.173 (7.040–7.503) | 1.81× |
| Variational ansatz | 8 | 3.507 (3.494–3.546) | 4.806 (4.671–4.811) | 1.37× |
| Random unitaries | 1 | 56.676 (56.625–56.724) | 31.067 (30.189–31.908) | 0.55× |
| Random unitaries | 2 | 33.074 (32.434–33.459) | 17.572 (16.497–17.996) | 0.53× |
| Random unitaries | 4 | 20.312 (20.057–20.501) | 10.357 (10.119–10.739) | 0.51× |
| Random unitaries | 8 | 13.938 (13.353–14.354) | 6.716 (6.564–7.019) | 0.48× |
| Repetition syndrome | 1 | 3.095 (3.080–3.100) | 11.486 (11.479–11.495) | 3.71× |
| Repetition syndrome | 2 | 2.258 (2.231–2.274) | 6.136 (5.984–6.162) | 2.72× |
| Repetition syndrome | 4 | 1.920 (1.910–1.922) | 3.488 (3.397–3.527) | 1.82× |
| Repetition syndrome | 8 | 1.799 (1.795–1.804) | 2.649 (2.635–2.684) | 1.47× |

Rust was faster on the Ising quench, the variational ansatz, and the repetition-code syndrome circuit at every tested thread count. At eight threads, those three leads were 2.06×, 1.37×, and 1.47×. Aer was 2.08× faster on the arbitrary two-qubit unitaries at eight threads. Rust's native execution took a median 13.76 seconds of the 13.94-second full call on that workload. Rust reported the native backend and zero BLAS blocks across all 80 Rust timings.

Rust's wall time improved by 1.72× to 4.07× from one to eight threads across the four circuits. Aer's wall time improved by 4.34× to 4.92×. The system reported zero swap-ins and swap-outs.

[Timing CSV](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/results.csv) · [160 timed runs and their metadata](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/samples.jsonl) · [Exact QPY files](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/)

## Correctness

All 160 timed runs passed the thread, state size, and count checks. The repetition-code samples had the two expected data words with only checks 4 and 5 set. The relative L2 errors on the 32 amplitude probes were `7.15e-7` for Ising, `2.89e-7` for the variational ansatz, `7.62e-7` for the random unitaries, and zero for the repetition code. Both engines also matched the analytic repetition-code amplitudes within the `3e-5` tolerance. [Probe data and build fingerprints](benchmark-results/28q-practitioner-thread-sweep-2026-12-21/results.json)

## Reproduce

```sh
git submodule update --init vendor/rust_blas
cargo build --locked --release --bin statevector
.venv-rebuild/bin/python -B tools/benchmark_practitioner_circuits.py \
  --out benchmark-results/practitioner-replay
```

Use a fresh output directory. The runner saves the four exact QPY circuits, a CSV of medians and ranges, JSONL with each timing and its counts and metadata, and JSON with the amplitude comparisons and build fingerprints.
