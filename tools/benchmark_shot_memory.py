#!/usr/bin/env python3
"""Compare ordered shot memory against Aer on CPU statevector workloads."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from math import sin, sqrt
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from qiskit_rust_adapter import ROOT, to_program
from rust_jsonl import RustSession


def workload(name, width=16):
    from qiskit import QuantumCircuit

    n = dict(compact=width, streamed=width + 1, feedback=width - 6)[name]
    qc = QuantumCircuit(n, n if name == "streamed" else 2)
    qc.ry(0.9, 0)
    qc.cx(0, n - 1)
    if name == "streamed":
        qc.measure(range(n), range(n))
        keys = "0" * n, "1" + "0" * (n - 2) + "1"
    else:
        qc.measure(0, 0)
        if name == "feedback":
            with qc.if_test((qc.clbits[0], 1)):
                qc.x(n - 1)
        qc.measure(n - 1, 1)
        keys = "00", "01" if name == "feedback" else "11"
    return qc, keys


def verify(result, keys, shots, case):
    counts = result["counts"]
    if set(counts) - set(keys) or sum(counts.values()) != shots:
        raise RuntimeError(f"unexpected {case} counts: {counts}")
    p = sin(0.45) ** 2
    if abs(counts.get(keys[1], 0) - shots * p) > 6 * sqrt(shots * p * (1 - p)):
        raise RuntimeError(f"incorrect marginal in {case}: {counts}")
    if "memory" in result and (
        len(result["memory"]) != shots or Counter(result["memory"]) != counts
    ):
        raise RuntimeError(f"incorrect memory histogram in {case}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cases", nargs="+", choices=("compact", "streamed", "feedback"),
                        default=("compact", "streamed", "feedback"))
    args = parser.parse_args()
    if args.shots < 1 or args.rounds < 1 or args.threads < 1:
        parser.error("shots, rounds and threads must be positive")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), OMP_THREAD_LIMIT=str(args.threads),
                      OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    import qiskit
    import qiskit_aer

    report = dict(platform=platform.platform(), qiskit=qiskit.__version__,
                  aer=qiskit_aer.__version__, shots=args.shots, rounds=args.rounds,
                  threads=args.threads, precision="f64", seed=2197, cases={},
                  binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest())
    if args.baseline_binary:
        report["baseline_sha256"] = hashlib.sha256(args.baseline_binary.read_bytes()).hexdigest()
    backend = qiskit_aer.AerSimulator(method="statevector", device="CPU", precision="double",
                                      enable_truncation=False, max_parallel_threads=args.threads,
                                      max_parallel_experiments=1, max_parallel_shots=args.threads)
    with ExitStack() as stack:
        rust = stack.enter_context(RustSession(args.binary.resolve()))
        baseline = (stack.enter_context(RustSession(args.baseline_binary.resolve()))
                    if args.baseline_binary else None)
        for case in dict.fromkeys(args.cases):
            circuit, keys = workload(case)
            program = to_program(circuit, shots=args.shots, threads=args.threads, seed=report["seed"])
            aer_workers = set()

            def aer(memory):
                result = backend.run(circuit, shots=args.shots, memory=memory,
                                     seed_simulator=report["seed"]).result()
                if not result.success:
                    raise RuntimeError(result.status)
                metadata = result.results[0].metadata
                workers = metadata["parallel_shots"], metadata["parallel_state_update"]
                if ((metadata["method"], metadata["device"]) != ("statevector", "CPU")
                        or workers[0] * workers[1] > args.threads
                        or metadata["num_qubits"] != circuit.num_qubits):
                    raise RuntimeError(f"unexpected Aer settings: {metadata}")
                aer_workers.add(workers)
                data = {"counts": result.get_counts()}
                if memory:
                    data["memory"] = result.get_memory()
                return data

            calls = {
                "rust_counts": lambda: rust.run(program)[0],
                "rust_memory": lambda: rust.run(dict(program, memory=True))[0],
                "aer_counts": lambda: aer(False),
                "aer_memory": lambda: aer(True),
            }
            if baseline:
                calls["baseline_counts"] = lambda: baseline.run(program)[0]
            raw = {name: [] for name in calls}
            expected_memory = None
            for trial in range(-1, args.rounds):
                names = tuple(calls)
                offset = trial % len(names)
                payloads = {}
                for name in names[offset:] + names[:offset]:
                    start = perf_counter()
                    payloads[name] = calls[name]()
                    if trial >= 0:
                        raw[name].append(1000 * (perf_counter() - start))
                    verify(payloads[name], keys, args.shots, case)
                for engine in ("rust", "aer"):
                    if payloads[f"{engine}_counts"]["counts"] != payloads[f"{engine}_memory"]["counts"]:
                        raise RuntimeError(f"{engine} memory changed seeded counts in {case}")
                if baseline and payloads["rust_counts"]["counts"] != payloads["baseline_counts"]["counts"]:
                    raise RuntimeError(f"Rust counts changed relative to baseline in {case}")
                memory = payloads["rust_memory"]["memory"]
                if expected_memory is not None and memory != expected_memory:
                    raise RuntimeError(f"Rust memory order changed in {case}")
                expected_memory = memory
            report["cases"][case] = dict(qubits=circuit.num_qubits, clbits=circuit.num_clbits,
                                          aer_shot_state_workers=sorted(aer_workers), samples_ms=raw,
                                          median_ms={k: median(v) for k, v in raw.items()})
            print(case, report["cases"][case]["median_ms"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
