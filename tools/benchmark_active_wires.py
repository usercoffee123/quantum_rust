"""Compare sparse-wire terminal sampling in Rust and Aer CPU statevector."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from qiskit_rust_adapter import to_program
from qiskit_rust_runner import DEFAULT_BINARY
from rust_jsonl import RustSession


def circuit(width, wires):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(width, len(wires))
    qc.h(wires[0])
    for left, right in zip(wires, wires[1:]):
        qc.cx(left, right)
    qc.rz(0.31, wires[2])
    qc.measure(wires, range(len(wires)))
    return qc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    import qiskit
    import qiskit_aer

    wide = circuit(23, [0, 3, 8, 15, 22])
    compact = circuit(5, list(range(5)))
    shots, seed = 1024, 42
    programs = [to_program(qc, shots=shots, seed=seed) for qc in (wide, compact)]

    def rust(session, program):
        result, _ = session.run(program)
        return {
            "counts": result["counts"],
            "declared_qubits": result["num_qubits"],
            "simulated_qubits": (result["state_bytes"] // 16).bit_length() - 1,
            "state_bytes": result["state_bytes"],
        }

    def aer(backend):
        result = backend.run(wide, shots=shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(result.status)
        metadata = result.results[0].metadata
        if metadata["method"] != "statevector" or metadata["parallel_state_update"] != 1:
            raise RuntimeError(f"unexpected Aer configuration: {metadata}")
        return {"counts": dict(result.get_counts(0)), "simulated_qubits": metadata["num_qubits"]}

    with ExitStack() as stack:
        session = stack.enter_context(RustSession(args.binary.resolve()))
        backends = {
            name: qiskit_aer.AerSimulator(method="statevector", device="CPU",
                                         precision="double", max_parallel_threads=1,
                                         enable_truncation=setting)
            for name, setting in (("aer-truncated", True), ("aer-full", False))
        }
        cases = {
            "rust-declared": lambda: rust(session, programs[0]),
            "rust-manual": lambda: rust(session, programs[1]),
            "aer-truncated": lambda: aer(backends["aer-truncated"]),
            "aer-full": lambda: aer(backends["aer-full"]),
        }
        if args.baseline_binary:
            baseline = stack.enter_context(RustSession(args.baseline_binary.resolve()))
            cases["rust-baseline"] = lambda: rust(baseline, programs[0])
        order = list(cases)
        timings = {name: [] for name in order}
        for trial in range(args.rounds + 1):
            offset = trial % len(order)
            results = {}
            for name in order[offset:] + order[:offset]:
                start = perf_counter()
                results[name] = cases[name]()
                elapsed = perf_counter() - start
                counts = results[name]["counts"]
                if (set(counts) != {"00000", "11111"} or sum(counts.values()) != shots
                        or abs(counts["11111"] / shots - 0.5) >= 0.065):
                    raise RuntimeError(f"unexpected {name} counts: {counts}")
                if trial:
                    timings[name].append(elapsed * 1000)
            if results["rust-declared"]["counts"] != results["rust-manual"]["counts"]:
                raise RuntimeError("seeded counts changed after wire remapping")
            if args.baseline_binary and results["rust-baseline"]["counts"] != results["rust-declared"]["counts"]:
                raise RuntimeError("seeded counts changed from the baseline")
            if (results["aer-truncated"]["simulated_qubits"],
                    results["aer-full"]["simulated_qubits"]) != (5, 23):
                raise RuntimeError(f"Aer did not use the expected state widths: {results}")

    print(json.dumps(dict(qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
                          median_ms={name: median(times) for name, times in timings.items()},
                          samples_ms=timings, results=results), indent=2))


if __name__ == "__main__":
    main()
