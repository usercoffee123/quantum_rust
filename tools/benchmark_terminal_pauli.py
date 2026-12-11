#!/usr/bin/env python3
"""Replay terminal Pauli noise against Rust trajectories and both Aer methods."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from benchmark_noisy_trajectories import validate, workload
from benchmark_saved_26q import THREAD_ENV
from compare_runtimes import ROOT, RustSession, atomic_json


def simulator(threads, precision, noise, method):
    from qiskit_aer import AerSimulator

    return AerSimulator(
        method=method, device="CPU", enable_truncation=False,
        precision={"f64": "double", "f32": "single"}[precision],
        max_parallel_threads=threads, max_parallel_experiments=1,
        max_parallel_shots=threads, noise_model=noise,
    )


def aer_run(engine, circuit, shots, seed, memory):
    start = perf_counter()
    result = engine.run(circuit, shots=shots, seed_simulator=seed, memory=memory).result()
    if not result.success:
        raise RuntimeError(result.status)
    counts = result.get_counts()
    words = result.get_memory() if memory else None
    seconds = perf_counter() - start
    meta = result.results[0].metadata
    return (counts, words), seconds, {
        key: meta[key] for key in ("method", "parallel_shots", "parallel_state_update", "device")
    }


def binary_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=16)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--shots", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (not 4 <= args.qubits <= 24 or min(args.threads) < 1 or args.shots < 2
            or args.rounds < 1 or not 1 <= args.seed < 2**32 - args.rounds):
        parser.error("invalid benchmark settings")

    env = dict(THREAD_ENV, OMP_NUM_THREADS=str(max(args.threads)), OMP_THREAD_LIMIT=str(max(args.threads)))
    os.environ.update(env)
    import qiskit
    import qiskit_aer
    from qiskit_aer.backends import controller_wrappers

    threads = list(dict.fromkeys(args.threads))
    binary = args.binary.resolve()
    baseline = args.baseline_binary.resolve() if args.baseline_binary else None
    report = {
        "config": dict(platform=platform.platform(), qubits=args.qubits, threads=threads,
                       shots=args.shots, rounds=args.rounds, warmup_rounds=1,
                       seed=args.seed, precision=args.precision, memory=args.memory,
                       qiskit=qiskit.__version__, aer=qiskit_aer.__version__, thread_environment=env,
                       rust_sha256=binary_hash(binary), baseline_sha256=binary_hash(baseline) if baseline else None,
                       aer_extension_sha256=binary_hash(Path(controller_wrappers.__file__))),
        "summary": [], "runs": [], "complete": False,
    }
    spec, circuit, noise = workload("pauli", args.qubits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        current = stack.enter_context(RustSession(binary))
        previous = stack.enter_context(RustSession(baseline)) if baseline else None
        for workers in threads:
            aer_engines = {
                "aer_statevector": simulator(workers, args.precision, noise, "statevector"),
                "aer_automatic": simulator(workers, args.precision, noise, "automatic"),
            }
            samples = {name: [] for name in ("rust_trajectory", "rust_shared", *aer_engines)}
            if previous:
                samples["rust_baseline"] = []
            engines = list(samples)
            for round_index in range(-1, args.rounds):
                offset = (round_index + len(report["summary"])) % len(engines)
                seed = args.seed + round_index
                seen = {}
                for name in engines[offset:] + engines[:offset]:
                    if name in aer_engines:
                        output, elapsed, metadata = aer_run(aer_engines[name], circuit, args.shots, seed, args.memory)
                        if metadata["parallel_shots"] * metadata["parallel_state_update"] > workers:
                            raise RuntimeError(f"Aer exceeded its requested thread budget: {metadata}")
                    else:
                        request = dict(spec, threads=workers, shots=args.shots, seed=seed,
                                       memory=args.memory, precision=args.precision)
                        if name == "rust_baseline":
                            result, elapsed = previous.run(request)
                        else:
                            request["terminal_pauli_sampling"] = name == "rust_shared"
                            result, elapsed = current.run(request)
                        expected = "terminal_pauli_sampling" if name == "rust_shared" else "trajectory"
                        if result["execution_mode"] != expected:
                            raise RuntimeError(f"{name} did not use {expected}")
                        metadata = {key: result[key] for key in ("execution_mode", "execution_seconds")}
                        if "trajectory" in result:
                            metadata["trajectory"] = result["trajectory"]
                        output = (result["counts"], result.get("memory"))
                    counts, words = output
                    validation = validate("pauli", counts, None, args.shots)
                    if args.memory and (words is None or Counter(words) != counts):
                        raise RuntimeError(f"{name} shot memory does not match its counts")
                    seen[name] = output
                    if round_index >= 0:
                        samples[name].append(elapsed)
                        report["runs"].append(dict(engine=name, threads=workers, round=round_index,
                                                   seed=seed, seconds=elapsed, metadata=metadata,
                                                   validation=validation))
                if previous and seen["rust_baseline"] != seen["rust_trajectory"]:
                    raise RuntimeError("Rust trajectory output changed from the baseline")
            medians = {name: median(values) for name, values in samples.items()}
            report["summary"].append(dict(threads=workers, median_wall_seconds=medians))
            atomic_json(args.out, report)
            print(f"{workers}t " + ", ".join(f"{name}: {wall * 1000:.3f} ms" for name, wall in medians.items()),
                  flush=True)
    report["complete"] = True
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
