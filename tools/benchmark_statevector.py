#!/usr/bin/env python3
"""Compare RustBackend and Aer CPU on the same 4–30 qubit circuits."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter

from compare_runtimes import accuracy, atomic_json, engine_order, run_worker, summary
from qiskit_rust_options import BLAS_BACKENDS


ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (4, 8, 16, 24, 30)
FAMILIES = ("brickwork", "random_matching", "qaoa_ring")
SEEDS = (101, 202, 303)
MIB = 1 << 20


def gate_list(width, family, depth, seed):
    angles = random.Random(seed)
    pairs = random.Random(seed + 1)
    gates = []
    if family in ("qaoa_ring", "analytic_ring"):
        gates.extend(dict(gate="h", target=q) for q in range(width))
    if family == "analytic_ring":
        gates.extend(dict(gate="cz", control=q, target=(q + 1) % width) for q in range(width))
        return gates
    for layer in range(depth):
        if family == "qaoa_ring":
            phase, mix = (angles.uniform(-math.pi, math.pi) for _ in range(2))
            for control in range(width):
                target = (control + 1) % width
                cx = dict(gate="cx", control=control, target=target)
                gates.extend((cx, dict(gate="rz", target=target, theta=phase), cx))
            gates.extend(dict(gate="rx", target=q, theta=mix) for q in range(width))
        else:
            for target in range(width):
                for gate in ("ry", "rz"):
                    gates.append(dict(gate=gate, target=target, theta=angles.uniform(-math.pi, math.pi)))
            wires = [(q + layer % 2) % width for q in range(width)]
            if family == "random_matching":
                pairs.shuffle(wires)
            gates.extend(dict(gate="cx", control=a, target=b) for a, b in zip(wires[::2], wires[1::2]))
    return gates


def cases(args):
    for width in dict.fromkeys(args.qubits):
        precisions = args.precisions or (["f32"] if width == 30 else ["f32", "f64"])
        capacity = width == 30
        depths = (4,) if args.quick or capacity else (4, 12)
        seeds = SEEDS[:1] if args.quick or capacity else SEEDS
        workers = 1 if width < 16 else 4
        if args.quick or capacity:
            warmups, repetitions = 1, 3
        else:
            warmups, repetitions = 2, 7 if width >= 16 else 30
        for precision in dict.fromkeys(precisions):
            if capacity:
                yield make_case(width, precision, workers, "analytic_ring", 0, SEEDS[0], 0, 0)
            for family in dict.fromkeys(args.families):
                for depth in depths:
                    for seed in seeds:
                        yield make_case(width, precision, workers, family, depth, seed, warmups, repetitions)


def make_case(width, precision, workers, family, depth, seed, warmups, repetitions):
    return dict(id=f"{width}q-{precision}-{family}-{depth}d-{seed}", qubits=width,
                precision=precision, workers=workers, family=family, depth=depth, seed=seed,
                warmups=warmups, repetitions=repetitions,
                gates=gate_list(width, family, depth, seed))


def state_bytes(case):
    return (8 if case["precision"] == "f32" else 16) << case["qubits"]


def memory_check(case):
    import psutil

    memory = psutil.virtual_memory()
    largest_state = state_bytes(case)
    if case["qubits"] <= 24:
        largest_state = 16 << case["qubits"]
    # Run one simulation at a time and keep only probe results at large widths.
    needed = largest_state + (2048 if case["qubits"] == 30 else 512) * MIB
    if memory.available < needed:
        return f"requires {needed / 1024**3:.2f} GiB available, sees {memory.available / 1024**3:.2f} GiB"
    return None


def worker(job_path, result_path):
    job = json.loads(job_path.read_text())
    case, width = job["case"], job["case"]["qubits"]
    workers, precision = case["workers"], case["precision"]
    os.environ.update(OMP_NUM_THREADS=str(workers), OMP_THREAD_LIMIT=str(workers),
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    import numpy as np
    import psutil
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    from qiskit_rust_backend import RustBackend

    circuit = QuantumCircuit(width)
    for gate in case["gates"]:
        operands = [gate["target"]]
        if "control" in gate:
            operands.insert(0, gate["control"])
        if "theta" in gate:
            operands.insert(0, gate["theta"])
        getattr(circuit, gate["gate"])(*operands)

    def aer_backend(mode):
        bytes_per_amplitude = 8 if mode == "f32" else 16
        return AerSimulator(method="statevector", device="CPU", fusion_enable=True,
                            precision="single" if mode == "f32" else "double",
                            max_parallel_threads=workers, max_parallel_experiments=1, max_parallel_shots=1,
                            statevector_parallel_threshold=0, enable_truncation=False,
                            max_memory_mb=max(256, (bytes_per_amplitude << width) // MIB), zero_threshold=0)

    def execute(backend, query):
        if width == 30 and (reason := memory_check(case)):
            raise MemoryError(reason)
        start = perf_counter()
        result = backend.run(query, shots=1, seed_simulator=case["seed"]).result()
        if not result.success:
            raise RuntimeError(result.results[0].status)
        values = np.asarray(result.data(0)["values"], dtype=np.complex128)
        elapsed = perf_counter() - start
        metadata = result.results[0].metadata
        if isinstance(backend, AerSimulator):
            if (metadata["parallel_state_update"], metadata["num_qubits"], metadata["method"],
                metadata["device"], metadata["fusion"]["enabled"]) != (
                workers, width, "statevector", "CPU", True
            ):
                raise RuntimeError(f"unexpected Aer execution settings {metadata}")
        elif (metadata["threads"], metadata["state_bytes"], metadata["selected_method"],
              metadata["precision"]) != (
            workers, state_bytes(case), "statevector", precision
        ):
            raise RuntimeError(f"unexpected Rust execution settings {metadata}")
        return values, elapsed, metadata

    def query(indices=None):
        qc = circuit.copy()
        if indices is None:
            qc.save_statevector(label="values")
        else:
            qc.save_amplitudes(indices, label="values")
        return qc

    rng = random.Random(431 + width)
    size = 1 << width
    full = width <= 16
    indices = list(range(size)) if full else sorted(rng.sample(range(size), 256))
    timed_slots = sorted(rng.sample(range(len(indices)), 16))
    validation_query = query(None if full else indices)
    timed_query = query([indices[i] for i in timed_slots])
    aer = aer_backend(precision)
    row = dict(id=case["id"], qubits=width, family=case["family"], depth=case["depth"],
               seed=case["seed"], precision=precision, workers=workers)
    swap_before = psutil.swap_memory()
    try:
        if case["family"] == "analytic_ring":
            expected = np.array([(1 - 2 * (sum(
                (i >> q & 1) * (i >> ((q + 1) % width) & 1) for q in range(width)
            ) % 2)) / math.sqrt(size) for i in indices])
            scope = "analytic FP64 probes"
        elif full:
            expected = Statevector.from_instruction(circuit).data
            scope = "independent FP64 full state"
        elif width <= 24:
            expected, _, _ = execute(aer_backend("f64"), validation_query)
            scope = "Aer FP64 probes"
        else:
            expected = None
            scope = "cross-engine probe agreement"

        with RustBackend(binary=job["binary"], method="statevector", precision=precision,
                         blas_backend=job["rust_backend"], threads=workers, fusion=True,
                         memory_limit_bytes=state_bytes(case), zero_threshold=0) as rust:
            backends = {"rust": rust, "aer": aer}
            validation = {name: execute(backend, validation_query)[0] for name, backend in backends.items()}
            gold = validation["aer"] if expected is None else expected
            checks = {name: accuracy(values, gold, precision, float(np.vdot(values, values).real) if full else None)
                      for name, values in validation.items()}
            row.update(validation_scope=scope, checks=checks)
            if not all(check["passed"] for check in checks.values()):
                row["status"] = "accuracy failed"
            elif not case["repetitions"]:
                row["status"] = "validated"
            else:
                samples, pairs, metadata, trial_order = {"rust": [], "aer": []}, [], {}, []
                expected_probes = gold[timed_slots]
                for trial in range(case["warmups"] + case["repetitions"]):
                    order = engine_order(list(backends), trial, case["id"])
                    measured = trial >= case["warmups"]
                    trial_order.append(dict(order=order, measured=measured))
                    durations = {}
                    for name in order:
                        actual, durations[name], metadata[name] = execute(backends[name], timed_query)
                        if not accuracy(actual, expected_probes, precision)["passed"]:
                            raise RuntimeError(f"{name} timed amplitude probes failed validation")
                    if measured:
                        for name, seconds in durations.items():
                            samples[name].append(seconds)
                        pairs.append(durations["aer"] / durations["rust"])
                row.update(status="passed", timings={n: summary(v) for n, v in samples.items()},
                           aer_over_rust=dict(median=median(pairs), minimum=min(pairs), maximum=max(pairs),
                                              samples=pairs), metadata=metadata, trial_order=trial_order,
                           timed_indices=[indices[i] for i in timed_slots], validation_indices=None if full else indices)
    except MemoryError as exc:
        row.update(status="skipped", reason=str(exc))

    swap_after = psutil.swap_memory()
    row["system_swap_out_bytes"] = max(0, swap_after.sout - swap_before.sout)
    if sys.platform in ("darwin", "linux"):
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        row["process_peak_rss_bytes"] = {
            "python_and_aer": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
            "rust_worker": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
        }
    if width == 30 and row.get("timings") and (row["system_swap_out_bytes"] or swap_after.used > swap_before.used):
        row.update(status="swapped", reason="system swap grew during the case")
        row.pop("aer_over_rust", None)
    atomic_json(result_path, row)


def write_report(directory, report):
    atomic_json(directory / "results.json", report)
    lines = ["# RustBackend vs Qiskit Aer CPU", "",
             "Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.", "",
             "| Case | Workers | Rust (ms) | Aer (ms) | Aer/Rust | Outcome |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for row in report["results"]:
        medians = {name: f"{1000 * stats['median_seconds']:.3f}" for name, stats in row.get("timings", {}).items()}
        ratio = row.get("aer_over_rust")
        speedup = f"{ratio['median']:.2f}×" if ratio else "—"
        status = row["status"] + (f" ({row['reason']})" if row.get("reason") else "")
        lines.append(f"| {row['id']} | {row['workers']} | {medians.get('rust', '—')} | "
                     f"{medians.get('aer', '—')} | {speedup} | {status.replace('|', '/')} |")
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    parser.add_argument("--precisions", choices=("f32", "f64"), nargs="+")
    parser.add_argument("--families", choices=FAMILIES, nargs="+", default=FAMILIES)
    parser.add_argument("--rust-backend", choices=BLAS_BACKENDS, default="auto")
    parser.add_argument("--quick", action="store_true", help="Use one seed, depth four, and three timed pairs")
    parser.add_argument("--dry-run", action="store_true", help="Show the matrix and live memory admission")
    parser.add_argument("--binary", type=Path, help="Use an existing release statevector binary")
    parser.add_argument("--output", type=Path, help="New or empty results directory")
    parser.add_argument("--timeout", type=float, default=600, help="Maximum seconds per isolated case")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be a positive finite duration")
    planned = list(cases(args))
    if args.dry_run:
        for case in planned:
            reason = memory_check(case)
            print(case["id"], f"{case['workers']} workers", f"skip: {reason}" if reason else "admitted")
        return 0

    date = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    directory = (args.output or ROOT / "benchmark-results" / f"statevector-{date}").resolve()
    if directory.exists() and any(directory.iterdir()):
        parser.error("output directory must be empty")
    if args.binary is None:
        from compare_qiskit import binary as build_binary
        binary = build_binary().resolve()
    else:
        binary = args.binary.resolve()
    case_dir = directory / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    config = dict(platform=platform.platform(), cpu=platform.processor(), python=sys.version,
                  qiskit=version("qiskit"), aer=version("qiskit-aer"), rust_backend=args.rust_backend,
                  binary_sha256=sha256(binary.read_bytes()).hexdigest(), binary=str(binary),
                  harness_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    report = dict(configuration=config, complete=False, results=[])
    write_report(directory, report)
    for case in planned:
        job = case_dir / f"{case['id']}.json"
        outcome = job.with_suffix(".result.json")
        atomic_json(job, dict(case=case, binary=str(binary), rust_backend=args.rust_backend))
        row = {key: case[key] for key in ("id", "qubits", "precision", "workers", "family", "depth", "seed")}
        reason = memory_check(case)
        if reason:
            row.update(status="skipped", reason=reason)
        else:
            try:
                with job.with_suffix(".log").open("w") as log:
                    status = run_worker([sys.executable, __file__, "--worker", str(job), str(outcome)],
                                        log, args.timeout)
                if status == 0 and outcome.is_file():
                    row = json.loads(outcome.read_text())
                else:
                    row.update(status="error", reason=f"worker exited {status}, see {job.with_suffix('.log').name}")
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason=f"exceeded {args.timeout:g} seconds")
        atomic_json(outcome, row)
        report["results"].append(row)
        write_report(directory, report)
        print(case["id"], row["status"], row.get("reason", ""), flush=True)
    report["complete"] = True
    write_report(directory, report)
    print(directory / "REPORT.md")
    return int(any(r["status"] in ("error", "timeout", "accuracy failed") for r in report["results"]))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(main())
