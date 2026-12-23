#!/usr/bin/env python3
"""Calibrate five 25-qubit circuits on Aer, then run matched Rust comparisons."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from math import isfinite, pi
from pathlib import Path
import platform

from benchmark_practitioner_circuits import (
    ERROR_QUBIT, QAOA, QAOA_NAME, ROOT, SEED, SHOTS, fingerprint, qaoa_edges, read_command,
    worker,
)


WIDTH = 25
BASE_DEPTHS = {QAOA: 2, "ising-quench": 2, "variational-ansatz": 3,
               "random-unitaries": 3, "repetition-syndrome": 1}


def make_circuit(case, depth):
    from numpy.random import default_rng
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import quantum_volume

    width = WIDTH
    circuit = QuantumCircuit(width, width, name=QAOA_NAME if case == QAOA else case)
    if case == QAOA:
        # Retain the first 25 sites of the original radio graph and its edge order.
        edges = [(a, b, weight) for a, b, weight in qaoa_edges(28) if max(a, b) < width]
        circuit.h(range(width))
        for layer in range(depth):
            fraction = (layer + 0.5) / depth
            for a, b, weight in edges:
                circuit.rzz(-1.10 * fraction * weight, a, b)
            circuit.rx(1.44 * (1 - fraction), range(width))
    elif case == "ising-quench":
        side = 5
        circuit.x([wire for wire in range(width) if (wire // side + wire % side) % 2])
        horizontal = [(wire, wire + 1) for wire in range(width) if wire % side < side - 1]
        vertical = [(wire, wire + side) for wire in range(width - side)]
        circuit.rx(-1.05 * 0.4, range(width))
        for step in range(depth):
            for a, b in horizontal + vertical:
                circuit.rzz(-2 * 0.8 * 0.4, a, b)
            field_step = 0.2 if step == depth - 1 else 0.4
            circuit.rx(-2 * 1.05 * field_step, range(width))
    elif case == "variational-ansatz":
        rng = default_rng(2802)
        for layer in range(depth):
            entangle = layer < depth - 1
            for qubit, (theta, phi) in enumerate(rng.uniform(-pi, pi, (width, 2))):
                circuit.ry(theta, qubit)
                if entangle:
                    circuit.rz(phi, qubit)
            if entangle:
                for qubit in range(layer % 2, width, 2):
                    circuit.cx(qubit, (qubit + 1) % width)
    elif case == "random-unitaries":
        circuit.compose(quantum_volume(width, depth=depth, seed=2803), inplace=True)
    elif case == "repetition-syndrome":
        data = width // 2
        checks = [(wire, data + wire) for wire in range(data)]
        checks += [((wire + 1) % data, data + wire) for wire in range(data)]
        # The odd wire measures a redundant parity across data wires 0 and 6.
        checks += [(0, width - 1), (6, width - 1)]
        circuit.h(0)
        for target in range(1, data):
            circuit.cx((target - 1) // 2, target)
        circuit.x(ERROR_QUBIT)
        for round_index in range(depth):
            for control, check in checks:
                circuit.cx(control, check)
            if round_index < depth - 1:
                # Coherent check phase, ancilla uncomputation, and a logical X.
                # The two complement codewords have the same syndrome and phase.
                for check in range(data, width):
                    circuit.rz(0.23 + 0.01 * (check - data) + 0.001 * (round_index % 17), check)
                for control, check in reversed(checks):
                    circuit.cx(control, check)
                circuit.x(range(data))
    else:
        raise ValueError(f"unknown circuit family {case}")
    return circuit


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def fixture(directory, case, depth):
    from qiskit import qpy

    path = directory / f"{case}-{depth}.qpy"
    info_path = path.with_suffix(".json")
    if info_path.exists():
        info = json.loads(info_path.read_text())
        if info["sha256"] != fingerprint(path):
            raise RuntimeError(f"saved circuit changed: {path}")
        return path, info

    circuit = make_circuit(case, depth)
    info = dict(case=case, depth_parameter=depth, unitary_depth=circuit.depth(),
                operations=dict(circuit.count_ops()))
    circuit.measure(range(WIDTH), range(WIDTH))
    pending = path.with_suffix(".qpy.tmp")
    with pending.open("wb") as stream:
        qpy.dump(circuit, stream)
    pending.replace(path)
    info.update(sha256=fingerprint(path), fixture=path.name)
    write_json(info_path, info)
    return path, info


def measure(directory, case, depth, engine, args, *, probes=False):
    path, info = fixture(directory, case, depth)
    phase = "comparison" if probes else "pilot"
    output = path.with_suffix(f".{engine}.{phase}.json")
    if output.exists():
        sample = json.loads(output.read_text())
        if sample["fixture_sha256"] != info["sha256"]:
            raise RuntimeError(f"fixture fingerprint changed: {output}")
        return sample

    print(f"{phase:10s} {case:22s} {depth:5d} {engine:4s} starting", flush=True)
    sample = worker(engine, args.threads, path, args.binary, probes)
    sample.update(depth_parameter=depth, fixture_sha256=info["sha256"],
                  finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(output, sample)
    print(f"{phase:10s} {case:22s} {depth:5d} {engine:4s} {sample['wall_seconds']:8.2f} s",
          flush=True)
    return sample


def estimate_depth(target, low, high):
    before, after = low["wall_seconds"], high["wall_seconds"]
    first, last = low["depth_parameter"], high["depth_parameter"]
    if first == last or after <= before:
        return max(1, round(last * target / after))
    return max(1, round(last + (target - after) * (last - first) / (after - before)))


def check_probes(rust, aer):
    import numpy as np

    if rust["probe_indices"] != aer["probe_indices"]:
        raise RuntimeError("engines returned different probe indices")
    actual = np.asarray(rust["probes"]).view(np.complex128).ravel()
    expected = np.asarray(aer["probes"]).view(np.complex128).ravel()
    norm = np.linalg.norm(expected)
    if not np.isfinite(norm) or norm == 0:
        raise RuntimeError("Aer returned empty or invalid amplitude probes")
    error = float(np.linalg.norm(actual - expected) / norm)
    inner = np.vdot(actual, expected)
    phase = inner / abs(inner) if inner else 1
    aligned_error = float(np.linalg.norm(actual * phase - expected) / norm)
    if not isfinite(error) or not isfinite(aligned_error):
        raise RuntimeError("Rust returned invalid amplitude probes")
    syndrome_error = None
    if rust["case"] == "repetition-syndrome":
        analytic = 1 / np.sqrt(2)
        syndrome_error = float(max(np.linalg.norm(np.abs(vector[:2]) - analytic)
                                   + np.linalg.norm(vector[2:]) for vector in (expected, actual)))
    return dict(relative_l2=error, phase_aligned_relative_l2=aligned_error,
                syndrome_magnitude_error=syndrome_error)


def compare(directory, case, short, args):
    initial = short["aer"]
    first_depth = initial["depth_parameter"]
    # Measure a modest first increase before extrapolating to a longer pilot.
    first_pilot = max(first_depth + 2, min(32, round(first_depth * 8 / initial["wall_seconds"])))
    if args.target_seconds < 15:
        first_pilot = first_depth + 1
    fast = measure(directory, case, first_pilot, "aer", args)
    pilot_target = min(args.pilot_seconds, args.target_seconds / 3)
    long_pilot = estimate_depth(pilot_target, initial, fast)
    if long_pilot > first_pilot:
        calibrated = measure(directory, case, long_pilot, "aer", args)
    else:
        calibrated = fast
    depth = estimate_depth(args.target_seconds, initial, calibrated)
    aer = measure(directory, case, depth, "aer", args, probes=True)
    for _ in range(2):
        if abs(aer["wall_seconds"] / args.target_seconds - 1) <= 0.10:
            break
        revised = estimate_depth(args.target_seconds, initial, aer)
        if revised == depth:
            break
        depth = revised
        aer = measure(directory, case, depth, "aer", args, probes=True)

    rust = measure(directory, case, depth, "rust", args, probes=True)
    _, info = fixture(directory, case, depth)
    checks = check_probes(rust, aer)
    print(f"matched    {case:22s} {'':5s} {aer['wall_seconds'] / rust['wall_seconds']:.3f}x Aer/Rust, "
          f"probe L2 {checks['relative_l2']:.3g}", flush=True)
    return dict(circuit=info, aer=aer, rust=rust, checks=checks,
                aer_over_rust=aer["wall_seconds"] / rust["wall_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--target-seconds", type=float, default=300)
    parser.add_argument("--pilot-seconds", type=float, default=35)
    parser.add_argument("--cases", nargs="+", choices=tuple(BASE_DEPTHS), default=tuple(BASE_DEPTHS))
    args = parser.parse_args()
    if any(not isfinite(value) or value <= 0 for value in (args.target_seconds, args.pilot_seconds)):
        parser.error("target and pilot durations must be finite and positive")

    import qiskit
    import qiskit_aer

    args.binary = args.binary.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    directory = args.out.resolve()
    manifest = dict(commit=read_command("git", "rev-parse", "HEAD"),
                    rust_binary_sha256=fingerprint(args.binary), generator_sha256=fingerprint(Path(__file__)),
                    platform=platform.platform(), processor=read_command("sysctl", "-n", "machdep.cpu.brand_string"),
                    qiskit=qiskit.__version__, aer=qiskit_aer.__version__, qubits=WIDTH, threads=args.threads,
                    precision="fp32", shots=SHOTS, seed=SEED, target_seconds=args.target_seconds,
                    pilot_seconds=args.pilot_seconds, cases=list(dict.fromkeys(args.cases)))
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_path = directory / "run.json"
        if run_path.exists() and json.loads(run_path.read_text()) != manifest:
            raise RuntimeError("benchmark inputs or binaries changed; select a new output directory")
        write_json(run_path, manifest)
        short = {}
        for case in manifest["cases"]:
            short[case] = {engine: measure(directory, case, BASE_DEPTHS[case], engine, args)
                           for engine in ("aer", "rust")}

        results = {}
        for case in manifest["cases"]:
            results[case] = compare(directory, case, short[case], args)
            write_json(directory / "results.json", dict(run=manifest, shallow=short, comparisons=results))


if __name__ == "__main__":
    main()
