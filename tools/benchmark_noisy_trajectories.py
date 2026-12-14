#!/usr/bin/env python3
"""Compare checkpointing and shot scheduling against CPU Qiskit Aer."""

import argparse
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import platform
from statistics import median
import time

from benchmark_saved_26q import THREAD_ENV
from compare_runtimes import ROOT, RustSession, atomic_json
from qiskit_rust_adapter import attach_gate_noise, to_program


REPEATED = ("repeated-low", "repeated-high")
EXPECTATIONS = ("expectation", "mixed-expectation")
CASES = ("pauli", "damping", "feedback", "expectation", "early-damping", *REPEATED, "mixed-expectation")
MODES = {"rust-replay": (False, "state"), "rust-state": (True, "state"),
         "rust-shots": (True, "shots"), "rust-auto": (True, "auto")}


def workload(name, qubits):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Pauli
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error, pauli_error

    width = {"pauli": qubits, "damping": 1, "feedback": 2, "expectation": 0,
             "early-damping": 1, "repeated-low": 1, "repeated-high": 1,
             "mixed-expectation": 0}[name]
    circuit = QuantumCircuit(qubits, width)
    noise = NoiseModel()
    errors = {}
    if name in REPEATED:
        target = 0 if name == "repeated-low" else qubits - 1
        circuit.h([q for q in range(qubits) if q != target])
        noise.add_quantum_error(pauli_error([("X", 0.125), ("I", 0.875)]), "x", [target])
        errors = {"x": [dict(kind="pauli", operand=0, x=0.125)]}
        for _ in range(6):
            circuit.x(target)
            circuit.measure(target, 0)
            circuit.reset(target)
    elif name in ("pauli", "feedback"):
        circuit.h([0, *range(2, qubits)])
        circuit.cx(0, 1)
        if name == "pauli":
            noise.add_quantum_error(pauli_error([("IX", 0.125), ("II", 0.875)]), "cx", [0, 1])
            errors = {"cx": [dict(kind="pauli", operand=0, x=0.125)]}
            circuit.measure(range(qubits), range(qubits))
        else:
            circuit.measure(0, 0)
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.x(1)
            circuit.reset(0)
            circuit.measure(1, 1)
    else:
        if name == "early-damping":
            circuit.x(0)
        circuit.h(range(1, qubits))
        circuit.x(0)
        noise.add_quantum_error(amplitude_damping_error(0.3, canonical_kraus=False), "x", [0])
        errors = {"x": [dict(kind="amplitude_damping", operand=0, gamma=0.3)]}
        if width:
            circuit.measure(0, 0)

    terms = [dict(pauli="I" * (qubits - 1) + "Z")]
    if name == "mixed-expectation":
        # Every spectator is |+>. Same-flip Y/Z variants vanish while the XZ
        # terms share the trajectory's Z outcome on wire zero.
        terms = [dict(pauli="I" * (qubits - 1) + "Z", weight=0.25)]
        for i in range(1, 4):
            for factor, weight in (("X", 0.25), ("Y", 0.3), ("Z", -0.2)):
                label = "I" * (qubits - i - 1) + factor + "I" * (i - 1) + "Z"
                terms.append(dict(pauli=label, weight=weight))
    estimates = [dict(label="z", terms=terms)] if name in EXPECTATIONS else []
    rust = to_program(circuit, estimates=estimates)
    if errors:
        rust = attach_gate_noise(rust, errors)
    if estimates:
        if name == "mixed-expectation":
            from qiskit.quantum_info import SparsePauliOp

            observable = SparsePauliOp.from_list([(t["pauli"], t["weight"]) for t in terms])
            circuit.save_expectation_value(observable, list(range(qubits)), label="z")
        else:
            circuit.save_expectation_value(Pauli("Z"), [0], label="z")
    return rust, circuit, noise


def close_stat(actual, expected, sem, label):
    if not math.isfinite(actual) or abs(actual - expected) > 6 * sem + 1e-10:
        raise ValueError(f"{label} = {actual}, outside six standard errors of {expected}")


def validate(case, counts, estimate, shots):
    if case in EXPECTATIONS:
        mean = estimate["mean"]
        close_stat(mean, -0.4, math.sqrt(0.84 / shots), "Pauli Z mean")
        if "standard_error" in estimate:
            if estimate["samples"] != shots:
                raise ValueError("wrong number of Pauli estimate samples")
            expected = math.sqrt(max(0., 1 - mean**2) / (shots - 1))
            if not math.isclose(estimate["standard_error"], expected, abs_tol=1e-10):
                raise ValueError("incorrect standard error for the two-outcome Pauli estimate")
        return estimate
    if sum(counts.values()) != shots:
        raise ValueError("benchmark returned the wrong number of shots")
    if case == "feedback" and set(counts) - {"00", "01"}:
        raise ValueError("feedback did not reset the target to zero")
    one = sum(number for bits, number in counts.items() if bits[-1] == "1") / shots
    # With two noisy X gates, a final one means the first X damped and the second did not.
    probability = (0.875 if case in REPEATED else
                   {"damping": 0.7, "early-damping": 0.3 * 0.7}.get(case, 0.5))
    close_stat(one, probability, math.sqrt(probability * (1 - probability) / shots), "bit zero")
    stats = {"bit_zero_one_frequency": one}
    if case == "pauli":
        odd = sum(number for bits, number in counts.items() if bits[-2] != bits[-1]) / shots
        close_stat(odd, 0.125, math.sqrt(0.125 * 0.875 / shots), "Bell odd parity")
        stats["odd_parity_frequency"] = odd
    return stats


def backend(threads, precision, noise=None, *, verify=False):
    from qiskit_aer import AerSimulator

    opts = dict(statevector_parallel_threshold=0) if verify else {}
    return AerSimulator(method="statevector", device="CPU", enable_truncation=False,
                        precision={"f64": "double", "f32": "single"}[precision],
                        max_parallel_threads=threads, max_parallel_experiments=1,
                        max_parallel_shots=1 if verify else threads, noise_model=noise, **opts)


def aer_run(simulator, circuit, shots, seed, name):
    start = time.perf_counter()
    result = simulator.run(circuit, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    entry = result.results[0]
    counts = None if name in EXPECTATIONS else result.get_counts()
    estimate = {"mean": float(result.data(0)["z"])} if name in EXPECTATIONS else None
    elapsed = time.perf_counter() - start
    workers = {k: entry.metadata[k] for k in ("parallel_shots", "parallel_state_update")}
    return counts, estimate, elapsed, workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=16)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--shots", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--skip-aer", action="store_true", help="only compare Rust policies")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (not 4 <= args.qubits <= (24 if args.precision == "f64" else 25) or args.rounds < 1
            or args.shots < 2 or min(args.threads) < 1 or not 1 <= args.seed < 2**32 - args.rounds):
        parser.error("invalid benchmark settings")
    threads = list(dict.fromkeys(args.threads))
    cases = list(dict.fromkeys(args.cases))
    env = dict(THREAD_ENV, OMP_NUM_THREADS=str(max(threads)), OMP_THREAD_LIMIT=str(max(threads)))
    os.environ.update(env)
    import qiskit
    from qiskit import QuantumCircuit
    import qiskit_aer
    from qiskit_aer.backends import controller_wrappers

    if not args.skip_aer:
        for workers in threads:
            probe = QuantumCircuit(args.qubits)
            probe.h(0)
            probe.save_amplitudes([0])
            simulator = backend(workers, args.precision, verify=True)
            checked = simulator.run(probe, shots=1).result()
            actual = checked.results[0].metadata.get("parallel_state_update")
            if not checked.success or actual != workers:
                parser.error(f"Aer did not verify {workers} CPU workers (reported {actual})")

    binary = args.binary.resolve()
    baseline = args.baseline_binary.resolve() if args.baseline_binary is not None else None
    config = dict(platform=platform.platform(), qubits=args.qubits, precision=args.precision,
                  shots=args.shots, rounds=args.rounds, warmup_rounds=1, seed=args.seed,
                  threads=threads, cases=cases, aer=qiskit_aer.__version__, qiskit=qiskit.__version__,
                  aer_extension_sha256=hashlib.sha256(Path(controller_wrappers.__file__).read_bytes()).hexdigest(),
                  thread_environment=env, rust_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest() if baseline else None)
    report = dict(config=config, summary=[], runs=[], complete=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        current = RustSession(binary)
        stack.callback(current.close)
        previous = RustSession(baseline) if baseline is not None else None
        if previous is not None:
            stack.callback(previous.close)
        engines = list(MODES)
        if previous is not None:
            engines.insert(0, "baseline")
        if not args.skip_aer:
            engines.append("aer")
        for case in cases:
            spec, circuit, noise = workload(case, args.qubits)
            for workers in threads:
                simulator = None if args.skip_aer else backend(workers, args.precision, noise)
                samples = {engine: [] for engine in engines}
                for round_index in range(-1, args.rounds):
                    start = (round_index + len(report["summary"])) % len(engines)
                    order = engines[start:] + engines[:start]
                    seed = args.seed + round_index
                    rust_reference = None
                    for engine in order:
                        row = dict(case=case, threads=workers, round=round_index, seed=seed, engine=engine)
                        if engine == "aer":
                            counts, estimate, wall, used = aer_run(simulator, circuit, args.shots, seed, case)
                            row.update(used)
                        else:
                            request = dict(spec, shots=args.shots, seed=seed, threads=workers, precision=args.precision)
                            if engine in MODES:
                                checkpoint, mode = MODES[engine]
                                request.update(trajectory_checkpoint=checkpoint, trajectory_parallelism=mode)
                            data, wall = (previous if engine == "baseline" else current).run(request)
                            counts = data.get("counts")
                            estimate = data.get("estimates", {}).get("z")
                            row.update(execution_seconds=data["execution_seconds"], trajectory=data.get("trajectory"))
                            output = (counts, estimate)
                            if rust_reference is not None and rust_reference != output:
                                raise ValueError(f"seeded Rust results differ for {case}, {workers} threads, seed {seed}")
                            rust_reference = output
                        row.update(wall_seconds=wall, validation=validate(case, counts, estimate, args.shots))
                        if round_index >= 0:
                            samples[engine].append(wall)
                            report["runs"].append(row)
                medians = {engine: median(rows) for engine, rows in samples.items()}
                report["summary"].append(dict(case=case, threads=workers, median_wall_seconds=medians))
                atomic_json(args.out, report)
                ms = ", ".join(f"{name} {1000 * seconds:.2f} ms" for name, seconds in medians.items())
                print(f"{case:<12} {workers}t  {ms}", flush=True)
    report["complete"] = True
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
