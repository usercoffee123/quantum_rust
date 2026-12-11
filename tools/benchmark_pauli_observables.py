#!/usr/bin/env python3
"""Compare weighted noisy Pauli expectations against Aer CPU statevector."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import combinations
import math
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from benchmark_saved_26q import THREAD_ENV
from compare_runtimes import ROOT, RustSession, atomic_json
from qiskit_rust_adapter import to_program


def workload(qubits, count, mixed, gamma):
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error

    circuit = QuantumCircuit(qubits)
    for q in range(qubits):
        circuit.ry(0.28 + 0.025 * q, q)
    for q in range(qubits - 1):
        circuit.cx(q, q + 1)
    circuit.x(0)

    masks = [(q,) for q in range(qubits)] + list(combinations(range(qubits), 2))
    terms = []
    for i, qargs in enumerate(masks[:count]):
        label = ["I"] * qubits
        for k, q in enumerate(qargs):
            label[-1 - q] = ("XYZ"[(i + k) % 3] if mixed else "Z")
        terms.append(("".join(label), (1 if i % 3 == 0 else -1) / (i + 1)))
    operator = SparsePauliOp.from_list(terms)
    # Independent two-Kraus oracle, evaluated on Qiskit's ideal prefix state.
    before = Statevector.from_instruction(circuit).data
    stay, jump = before.copy(), np.zeros_like(before)
    stay[1::2] *= math.sqrt(1 - gamma)
    jump[::2] = before[1::2] * math.sqrt(gamma)
    branches = []
    for vector in (stay, jump):
        probability = float(np.vdot(vector, vector).real)
        expectation = Statevector(vector / math.sqrt(probability)).expectation_value(operator).real
        branches.append((probability, float(expectation)))

    program = to_program(circuit, estimates=[dict(label="observable", terms=[
        dict(pauli=label, weight=weight) for label, weight in terms
    ])])
    program["instructions"].append(dict(op="channel", channel=dict(
        kind="amplitude_damping", target=0, gamma=gamma,
    )))
    circuit.save_expectation_value(operator, range(qubits), label="observable")
    noise = NoiseModel()
    noise.add_quantum_error(amplitude_damping_error(gamma, canonical_kraus=False), "x", [0])
    return program, circuit, noise, branches


def validate(estimate, branches, shots, reference):
    mean = estimate["mean"]
    variance = sum(p * (value - reference) ** 2 for p, value in branches)
    if not math.isfinite(mean) or abs(mean - reference) > 6 * math.sqrt(variance / shots) + 1e-10:
        raise ValueError(f"mean {mean} outside six standard errors of {reference}")
    if "samples" in estimate:
        if estimate["samples"] != shots:
            raise ValueError("unexpected sample count")
        low, high = sorted(value for _, value in branches)
        sem = math.sqrt(max(0, (high - mean) * (mean - low)) / (shots - 1))
        if not math.isclose(estimate["standard_error"], sem, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("standard error does not match the two-Kraus trajectory oracle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qubits", type=int, default=14)
    parser.add_argument("--terms", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--shots", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--mixed", action="store_true", help="use X/Y/Z terms as a control")
    parser.add_argument("--skip-aer", action="store_true")
    args = parser.parse_args()
    if (not 3 <= args.qubits <= 20 or args.shots < 2 or args.threads < 1 or args.rounds < 1
            or not 1 <= min(args.terms) <= max(args.terms) <= args.qubits * (args.qubits + 1) // 2):
        parser.error("invalid workload size, shots, threads or trials")
    os.environ.update(THREAD_ENV, OMP_NUM_THREADS=str(args.threads), OMP_THREAD_LIMIT=str(args.threads))
    import qiskit
    import qiskit_aer

    report = dict(config=dict(
        platform=platform.platform(), qubits=args.qubits, shots=args.shots, rounds=args.rounds,
        threads=args.threads, mixed=args.mixed, qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
        rust_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        baseline_sha256=(hashlib.sha256(args.baseline_binary.read_bytes()).hexdigest()
                         if args.baseline_binary else None),
    ), cases={})
    with ExitStack() as stack:
        sessions = {"rust": stack.enter_context(RustSession(args.binary.resolve()))}
        if args.baseline_binary:
            sessions["baseline"] = stack.enter_context(RustSession(args.baseline_binary.resolve()))
        engines = tuple(sessions) if args.skip_aer else (*sessions, "aer")
        for count in dict.fromkeys(args.terms):
            program, circuit, noise, branches = workload(args.qubits, count, args.mixed, 0.3)
            reference = sum(p * value for p, value in branches)
            aer = qiskit_aer.AerSimulator(
                method="statevector", device="CPU", precision="double", enable_truncation=False,
                noise_model=noise, max_parallel_threads=args.threads, max_parallel_experiments=1,
                max_parallel_shots=args.threads,
            )
            samples = {name: [] for name in engines}
            for trial in range(-1, args.rounds):
                matched = {}
                offset = trial % len(engines)
                for engine in engines[offset:] + engines[:offset]:
                    seed = 907 + trial
                    start = perf_counter()
                    if engine == "aer":
                        answer = aer.run(circuit, shots=args.shots, seed_simulator=seed).result()
                        if not answer.success:
                            raise RuntimeError(answer.status)
                        estimate = dict(mean=float(answer.data(0)["observable"]))
                        meta = answer.results[0].metadata
                        used = meta["parallel_shots"], meta["parallel_state_update"]
                        if (meta["method"], meta["device"], meta["num_qubits"]) != (
                            "statevector", "CPU", args.qubits,
                        ) or math.prod(used) > args.threads:
                            raise RuntimeError(f"unexpected Aer settings: {meta}")
                        details = dict(aer_shot_state_workers=used)
                    else:
                        answer, _ = sessions[engine].run(dict(program, shots=args.shots, seed=seed,
                                                              threads=args.threads))
                        estimate = answer["estimates"]["observable"]
                        details = dict(execution_seconds=answer["execution_seconds"],
                                       trajectory=answer["trajectory"])
                        matched[engine] = estimate
                    elapsed = perf_counter() - start
                    validate(estimate, branches, args.shots, reference)
                    if trial >= 0:
                        samples[engine].append(dict(seconds=elapsed, estimate=estimate, seed=seed, **details))
                if "baseline" in matched and any(not math.isclose(
                    matched["rust"][key], matched["baseline"][key], rel_tol=1e-12, abs_tol=1e-12,
                ) for key in ("mean", "standard_error")):
                    raise RuntimeError("seeded Rust results differ from baseline")
            medians = {k: median(1000 * r["seconds"] for r in rows) for k, rows in samples.items()}
            report["cases"][count] = dict(median_ms=medians, expected=reference, samples=samples)
            print(f"{count} terms: {medians}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
