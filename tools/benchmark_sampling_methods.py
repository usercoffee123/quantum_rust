"""Compare statevector trajectories, shot branching, and Aer statevector sampling."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from qiskit_rust_adapter import to_program
from qiskit_rust_runner import DEFAULT_BINARY, RustRunner


def feedback_circuit(width):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(width, 2)
    circuit.ry(0.81, 0)
    circuit.cx(0, 1)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(1)
    circuit.reset(0)
    for wire in range(2, width):
        circuit.rx(0.12 + 0.003 * wire, wire)
        circuit.rz(0.07, wire)
    for wire in range(2, width - 1):
        circuit.cx(wire, wire + 1)
    circuit.measure(1, 1)
    return circuit


def rust_call(runner, program):
    def run():
        row = runner.run_program(program)
        return row["counts"], row["memory"], {
            key: row[key] for key in (
                "execution_mode", "state_bytes", "trajectory"
            ) if key in row
        }

    return run


def aer_call(circuit, options):
    from qiskit_aer import AerSimulator

    backend = AerSimulator(
        method="statevector", max_parallel_threads=options["threads"], enable_truncation=False
    )

    def run():
        result = backend.run(
            circuit, shots=options["shots"], memory=True, seed_simulator=options["seed"]
        ).result()
        if not result.success:
            raise RuntimeError(result.status)
        metadata = result.results[0].metadata
        if metadata["method"] != "statevector":
            raise RuntimeError(f"unexpected Aer metadata: {metadata}")
        return dict(result.get_counts()), result.get_memory(), {"execution_mode": metadata["method"]}

    return run


def replay(calls, rounds, shots, validate):
    rows = {name: {"samples_ms": []} for name in calls}
    order = list(calls)
    for trial in range(rounds + 1):
        offset = trial % len(order)
        counts = {}
        memory = {}
        for name in order[offset:] + order[:offset]:
            started = perf_counter()
            counts[name], memory[name], metadata = calls[name]()
            elapsed = (perf_counter() - started) * 1000
            if counts[name] != Counter(memory[name]) or len(memory[name]) != shots:
                raise RuntimeError(f"invalid count histogram or shot memory for {name}")
            if trial:
                rows[name]["samples_ms"].append(elapsed)
                rows[name]["metadata"] = metadata
        validate(counts, memory)
    for row in rows.values():
        row["median_ms"] = median(row["samples_ms"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--branch-qubits", type=int, default=18)
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.shots < 2 or args.rounds < 1 or args.branch_qubits < 4:
        parser.error("use at least two shots, one round, and four feedback wires")
    # One thread on both sides isolates work saved by state sharing.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OMP_THREAD_LIMIT"] = "1"
    opts = {"shots": args.shots, "seed": 42, "threads": 1, "memory": True}
    circuit = feedback_circuit(args.branch_qubits)
    dense = to_program(circuit, **opts)

    def validate(counts, memory):
        if counts["dense"] != counts["branching"] or memory["dense"] != memory["branching"]:
            raise RuntimeError("shot branching changed seeded results")
        for row in counts.values():
            if set(row) - {"00", "01"}:
                raise RuntimeError(f"invalid feedback result: {row}")

    with RustRunner(binary=args.binary.resolve()) as runner:
        results = replay({
            "dense": rust_call(runner, dense),
            "branching": rust_call(runner, dict(dense, shot_branching=True)),
            "aer": aer_call(circuit, opts),
        }, args.rounds, args.shots, validate)
    if results["branching"]["metadata"]["execution_mode"] != "shot_branching":
        raise RuntimeError("feedback fixture did not enter shot branching")
    print(json.dumps({"options": opts, "cases": {f"feedback-{args.branch_qubits}q": results}}, indent=2))


if __name__ == "__main__":
    main()
