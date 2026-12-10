#!/usr/bin/env python3
"""Test a signed GF(2) gate-list rewrite without changing the Rust simulator."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import time

from benchmark_saved_26q import N, PRECISIONS, THREAD_ENV, aer_simulator, run_aer, run_rust
from compare_runtimes import ROOT, RustSession, accuracy, atomic_json


def signed_map(n, gates):
    """Return output-bit masks and an input parity mask for a CX/Z block."""
    rows = [1 << wire for wire in range(n)]
    phase = 0
    for gate in gates:
        target = gate["target"]
        if gate["gate"] == "cx":
            rows[target] ^= rows[gate["control"]]
        elif gate["gate"] == "z":
            phase ^= rows[target]
        else:
            raise ValueError("expected CX/Z")
    return rows, phase


def rewrite(n, gates):
    result = []
    for signed, iterable in groupby(gates, lambda gate: gate["gate"] in ("cx", "z")):
        block = list(iterable)
        if not signed or len(block) < 2:
            result.extend(block)
            continue
        original, phase = signed_map(n, block)
        rows = original.copy()
        elimination = []

        def add(control, target):
            rows[target] ^= rows[control]
            elimination.append(dict(gate="cx", control=control, target=target))

        for column in range(n):
            mask = 1 << column
            if not rows[column] & mask:
                # Prior columns are already identity. A row addition supplies
                # a pivot without disturbing any of them.
                pivot = next(row for row in range(column + 1, n) if rows[row] & mask)
                add(pivot, column)
            for row in range(n):
                if row != column and rows[row] & mask:
                    add(column, row)

        replacement = [dict(gate="z", target=wire) for wire in range(n) if phase & (1 << wire)]
        replacement.extend(reversed(elimination))
        if len(replacement) < len(block):
            if signed_map(n, replacement) != (original, phase):
                raise RuntimeError("rewritten CX/Z block is not equivalent")
            result.extend(replacement)
        else:
            result.extend(block)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workloads", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--cases", nargs="+", default=["cx_stride_phase_512", "cx_stride"])
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("use at least one round")
    if args.out.exists():
        parser.error("output file already exists")
    os.environ.update(THREAD_ENV)
    import numpy as np
    import qiskit
    import qiskit_aer
    import compare_qiskit as ref

    ref.np, ref.QuantumCircuit = np, qiskit.QuantumCircuit
    workloads = json.loads(args.workloads.read_text())
    binary = args.binary.resolve()
    results = dict(
        qubits=N, threads=1, rounds=args.rounds, qiskit=qiskit.__version__,
        aer=qiskit_aer.__version__, rust_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        workload_sha256=hashlib.sha256(args.workloads.read_bytes()).hexdigest(),
        complete=False, cases={},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rust = RustSession(binary)
    try:
        for case_index, name in enumerate(args.cases):
            gates = workloads[name]["gates"]
            probes = workloads[name]["probe_indices"]
            if not workloads[name]["fusion"]:
                raise ValueError("this rewrite is only intended for optimized circuits")
            qc = ref.circuit(N, gates)
            qc.save_amplitudes(probes)
            row = results["cases"][name] = dict(input_gates=len(gates), trials=[])
            # Capture Aer op counts separately. Do not time verbose fusion as
            # part of the comparison.
            meta, _, _ = run_aer(aer_simulator(qiskit_aer, "f64", True, fusion_verbose=True), qc)
            ops = meta["fusion"]["output_ops"]
            row["aer_fusion_ops"] = dict(Counter(op["name"] for op in ops))
            row["aer_fusion_wires"] = [op["qubits"] for op in ops if op["name"] == "unitary"]
            for p in PRECISIONS:
                aer = aer_simulator(qiskit_aer, p, True)
                for trial in range(args.rounds):
                    engines = ["baseline", "rewrite", "aer"]
                    offset = (trial + case_index) % len(engines)
                    runs = {}
                    for engine in engines[offset:] + engines[:offset]:
                        print(f"{name} {p} round {trial + 1}: starting {engine}", flush=True)
                        rewrite_seconds = 0.0
                        if engine == "aer":
                            meta, elapsed, amplitudes = run_aer(aer, qc)
                        else:
                            if engine == "rewrite":
                                start = time.perf_counter()
                                source = rewrite(N, gates)
                                rewrite_seconds = time.perf_counter() - start
                                row["rewritten_gates"] = len(source)
                            else:
                                source = gates
                            meta, elapsed, amplitudes = run_rust(rust, source, probes, p, True)
                        runs[engine] = dict(seconds=elapsed + rewrite_seconds, rewrite_seconds=rewrite_seconds,
                                            metadata=meta, probes=amplitudes)
                        print(f"{name} {p} round {trial + 1}: {engine} {elapsed + rewrite_seconds:.3f}s", flush=True)
                    expected = ref.complex_array(runs["aer"]["probes"])
                    checks = {
                        e: accuracy(ref.complex_array(runs[e]["probes"]), expected, p)
                        for e in ("baseline", "rewrite")
                    }
                    row["trials"].append(dict(precision=p, round=trial + 1, runs=runs, checks=checks))
                    atomic_json(args.out, results)
                    if not all(check["passed"] for check in checks.values()):
                        raise RuntimeError(f"amplitude comparison failed for {name} {p}")
        results["complete"] = True
        atomic_json(args.out, results)
    finally:
        rust.close()


if __name__ == "__main__":
    main()
