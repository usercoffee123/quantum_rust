#!/usr/bin/env python3
"""Measure how terminal readout width affects noisy statevector trajectories."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import platform
from statistics import median

from compare_runtimes import ROOT, RustSession, atomic_json


def request(qubits, width, shots, seed, threads, precision):
    gates = [dict(gate="h", target=q) for q in range(qubits) if q != 1]
    gates.append(dict(gate="cx", control=0, target=1))
    instructions = [dict(op="gate", gate=gate) for gate in gates]
    instructions.append(dict(op="channel", channel=dict(kind="pauli", target=0, x=0.125)))
    instructions.extend(dict(op="measure", qubit=q, bit=q) for q in range(width))
    return dict(schema_version=1, num_qubits=qubits, num_clbits=width, instructions=instructions,
                shots=shots, seed=seed, threads=threads, precision=precision)


def check_counts(output, width, shots):
    counts = output["counts"]
    if output["execution_mode"] != "trajectory" or sum(counts.values()) != shots:
        raise ValueError("benchmark did not return the requested noisy shots")
    q0 = sum(n for word, n in counts.items() if word[-1] == "1") / shots
    parity = None if width < 2 else sum(n for word, n in counts.items() if word[-1] != word[-2]) / shots
    for name, observed, expected in [("q0", q0, 0.5), ("Bell parity", parity, 0.125)]:
        if observed is not None and abs(observed - expected) > 5 * (expected * (1 - expected) / shots) ** 0.5:
            raise ValueError(f"unexpected {name} frequency {observed:.4f}, expected {expected}")
    return dict(q0_frequency=q0, odd_parity_frequency=parity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=16)
    parser.add_argument("--widths", type=int, nargs="+", help="default: one bit and all bits")
    parser.add_argument("--shots", type=int, default=192)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=("f64", "f32"), default="f64")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    widths = sorted(set(args.widths or [1, args.qubits]))
    if (not 2 <= args.qubits <= (25 if args.precision == "f32" else 24)
            or not 1 <= widths[0] <= widths[-1] <= args.qubits
            or min(args.shots, args.threads, args.repetitions) < 1 or args.seed < 0):
        parser.error("invalid register, readout widths or run options")
    binaries = {"current": args.binary.resolve()}
    if args.baseline_binary:
        binaries["baseline"] = args.baseline_binary.resolve()
    report = dict(platform=platform.platform(), qubits=args.qubits, widths=widths,
                  shots=args.shots, seed=args.seed, threads=args.threads, precision=args.precision,
                  binaries={name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                            for name, path in binaries.items()}, runs=[], summary=[])
    with ExitStack() as stack:
        engines = {name: RustSession(path) for name, path in binaries.items()}
        for engine in engines.values():
            stack.callback(engine.close)
        order = [(engine, width) for width in widths for engine in engines]
        for round_index in range(args.repetitions):
            for name, width in (order if round_index % 2 == 0 else reversed(order)):
                seed = args.seed + round_index
                row, wall = engines[name].run(request(args.qubits, width, args.shots, seed,
                                                      args.threads, args.precision))
                stats = check_counts(row, width, args.shots)
                report["runs"].append(dict(engine=name, width=width, round=round_index, seed=seed,
                                           wall_seconds=wall, execution_seconds=row["execution_seconds"],
                                           compilation_seconds=row["compilation_seconds"], **stats))
    for width in widths:
        timings = {}
        for name in binaries:
            rows = [row for row in report["runs"] if row["width"] == width and row["engine"] == name]
            timings[name] = {f"median_{key}": median(row[key] for row in rows)
                             for key in ("wall_seconds", "execution_seconds")}
        row = dict(width=width, timings=timings)
        if "baseline" in timings:
            row["baseline_over_current"] = (timings["baseline"]["median_execution_seconds"]
                                            / timings["current"]["median_execution_seconds"])
        report["summary"].append(row)
        print(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
