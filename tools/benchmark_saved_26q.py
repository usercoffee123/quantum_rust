#!/usr/bin/env python3
"""Replay saved CPU circuits against Aer, optionally with a second Rust binary."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import time

from compare_runtimes import ROOT, RustSession, accuracy, atomic_json

N = 26
PRECISIONS = ("f64", "f32")
THREAD_ENV = dict.fromkeys((
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS",
), "1")
STANDARD_WORKLOADS = ROOT / "benchmark-results/general-cpu/26q-single-thread-rust-aer/workloads.json"


def long_workloads():
    """Recreate the two saved long entries from their original seeds."""
    from benchmark_aer import entangled_gates

    gates = entangled_gates(N, 0, 42, "scrambled_bell")
    half = N // 2
    support = [x | (x << half) for x in range(1 << half)]
    rng = random.Random(42)
    for step in range(512):
        control = step % N
        target = (control + half) % N
        gates.append(dict(gate="cx", control=control, target=target))
        support = [x ^ (((x >> control) & 1) << target) for x in support]
        if step % 16 == 15:
            gates.append(dict(gate="z", target=rng.randrange(N)))
    occupied = set(support)
    probes = rng.sample(sorted(occupied), 33)
    empty = set()
    while len(empty) < 34:
        probe = rng.randrange(1 << N)
        if probe not in occupied:
            empty.add(probe)
    return {
        "cx_stride_phase_512": dict(gates=gates, probe_indices=sorted(set(probes) | empty), fusion=True),
        "random_matching_136_layers": dict(
            gates=entangled_gates(N, 136, 42, "random_matching"),
            probe_indices=sorted({0, 1, (1 << N) - 1, *random.Random(42).sample(range(1 << N), 64)}),
            fusion=True,
        ),
    }


def load_workloads(paths, pattern):
    workloads = {}
    if paths:
        for path in paths:
            for name, case in json.loads(path.read_text()).items():
                if name in workloads and workloads[name] != case:
                    raise ValueError(f"conflicting saved workloads for {name}")
                workloads.setdefault(name, case)
    else:
        standard = json.loads(STANDARD_WORKLOADS.read_text())
        workloads.update((name, case) for name, case in standard.items() if case["fusion"])
        workloads.update(long_workloads())
        workloads.update((name, case) for name, case in standard.items() if not case["fusion"])
    return {name: case for name, case in workloads.items() if pattern.search(name)}


def aer_simulator(aer, precision, fusion, *, threads=1, **options):
    if threads > 1:
        options.setdefault("statevector_parallel_threshold", 0)
    return aer.AerSimulator(
        method="statevector", device="CPU", precision={"f64": "double", "f32": "single"}[precision],
        max_parallel_threads=threads, max_parallel_experiments=1, max_parallel_shots=1,
        enable_truncation=False, zero_threshold=0, fusion_enable=fusion, **options,
    )


def run_aer(simulator, circuit, *, n=N, threads=1):
    start = time.perf_counter()
    value = simulator.run(circuit, shots=1, seed_simulator=42).result()
    elapsed = time.perf_counter() - start
    if not value.success:
        raise RuntimeError(value.status)
    meta = value.results[0].metadata
    if (meta["method"], meta["device"], meta["parallel_state_update"], meta["num_qubits"]) != (
        "statevector", "CPU", threads, n,
    ):
        raise RuntimeError(f"unexpected Aer configuration: {meta}")
    amplitudes = [[float(a.real), float(a.imag)] for a in value.data(0)["amplitudes"]]
    return meta, elapsed, amplitudes


def run_rust(rust, gates, probes, precision, fusion, *, n=N, threads=1):
    meta, elapsed = rust.run(dict(
        num_qubits=n, precision=precision, threads=threads, gates=gates, fusion=fusion,
        optimize=fusion, include_state=False, include_norm=False, probe_indices=probes,
        memory_limit_bytes=(16 if precision == "f64" else 8) << n,
    ))
    if (meta["threads"], meta["num_qubits"], meta["precision"]) != (threads, n, precision):
        raise RuntimeError("unexpected Rust configuration")
    amplitudes = meta.pop("probes")
    return meta, elapsed, amplitudes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workloads", type=Path, nargs="*", help="override the standard saved suite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--baseline-binary", type=Path, help="also run a baseline Rust binary")
    parser.add_argument("--cases", type=re.compile, default=re.compile(""), help="case-name regex")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--qubits", type=int, default=N, help="register width when overriding workloads")
    parser.add_argument("--threads", type=int, default=1, help="matched CPU state-update workers")
    parser.add_argument("--fp64-only", action="store_true", help="skip FP32 measurements")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.qubits <= 30 or args.threads < 1:
        parser.error("use 1–30 qubits and at least one thread")
    if args.qubits != N and not args.workloads:
        parser.error("provide a workloads file when changing the default register width")
    workloads = load_workloads(args.workloads, args.cases)
    if not workloads or args.rounds < 1:
        parser.error("select at least one workload and round")
    # This stdlib-only helper sets single-thread defaults when imported.
    # Override them before importing NumPy or Aer, including for explicit input files.
    import compare_qiskit as ref

    thread_env = dict(THREAD_ENV, OMP_NUM_THREADS=str(args.threads), OMP_THREAD_LIMIT=str(args.threads))
    os.environ.update(thread_env)
    import numpy as np
    import qiskit
    import qiskit_aer
    ref.np, ref.QuantumCircuit = np, qiskit.QuantumCircuit
    binary = args.binary.resolve()
    baseline = args.baseline_binary.resolve() if args.baseline_binary else None
    precisions = ("f64",) if args.fp64_only else PRECISIONS
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "results.json"
    config = dict(
        qubits=args.qubits, platform=platform.platform(), threads=args.threads, rounds=args.rounds,
        qiskit=qiskit.__version__, aer=qiskit_aer.__version__, numpy=np.__version__,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        rust_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        workload_sha256=hashlib.sha256(json.dumps(list(workloads.items())).encode()).hexdigest(),
        thread_environment=thread_env,
    )
    if args.threads > 1:
        from qiskit_aer.backends import controller_wrappers

        # Verify that the native backend honored the thread option before a large run.
        smoke_qubits = min(args.qubits, max(3, args.threads.bit_length() + 1))
        smoke = qiskit.QuantumCircuit(smoke_qubits)
        smoke.h(0)
        smoke.save_amplitudes([0])
        try:
            run_aer(aer_simulator(qiskit_aer, "f64", False, threads=args.threads),
                    smoke, n=smoke_qubits, threads=args.threads)
        except RuntimeError as exc:
            parser.error(f"the installed Aer backend did not verify {args.threads} workers: {exc}")
        config["aer_extension_sha256"] = hashlib.sha256(
            Path(controller_wrappers.__file__).read_bytes()
        ).hexdigest()
    if baseline:
        config["baseline_rust_sha256"] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    if args.fp64_only:
        config["precisions"] = list(precisions)
    if checkpoint.exists():
        if not args.resume:
            parser.error("output exists; use --resume to continue")
        results = json.loads(checkpoint.read_text())
        if results["config"] != config:
            parser.error("run configuration changed since last checkpoint")
    else:
        results = dict(config=config, complete=False, cases={})
    atomic_json(args.out / "workloads.json", workloads)
    backends = ("Rust", "Aer", "Baseline") if baseline else ("Rust", "Aer")
    engines = [f"{engine}-{p}" for p in precisions for engine in backends]
    sizing = dict(n=args.qubits, threads=args.threads)
    with ExitStack() as sessions:
        rust = RustSession(binary)
        sessions.callback(rust.close)
        if baseline:
            baseline_rust = RustSession(baseline)
            sessions.callback(baseline_rust.close)
        for index, (name, case) in enumerate(workloads.items()):
            gates, probes, fusion = (case[k] for k in ("gates", "probe_indices", "fusion"))
            qc = ref.circuit(args.qubits, gates)
            qc.save_amplitudes(probes)
            row = results["cases"].setdefault(name, dict(gates=len(gates), fusion=fusion, trials=[]))
            simulators = {
                p: aer_simulator(qiskit_aer, p, fusion, threads=args.threads) for p in precisions
            }
            for trial in range(args.rounds):
                if trial == len(row["trials"]):
                    row["trials"].append(dict(runs={}, checks={}))
                sample = row["trials"][trial]
                offset = (index + trial) % len(engines)
                for key in engines[offset:] + engines[:offset]:
                    if key in sample["runs"]:
                        continue
                    print(f"{name} round {trial + 1}: starting {key}", flush=True)
                    engine, p = key.split("-")
                    if engine != "Aer":
                        session = rust if engine == "Rust" else baseline_rust
                        meta, elapsed, amplitudes = run_rust(session, gates, probes, p, fusion, **sizing)
                    else:
                        meta, elapsed, amplitudes = run_aer(simulators[p], qc, **sizing)
                    sample["runs"][key] = dict(seconds=elapsed, metadata=meta, probes=amplitudes)
                    atomic_json(checkpoint, results)
                    print(f"{name} round {trial + 1}: {key} {elapsed:.3f}s", flush=True)
                reference = ref.complex_array(sample["runs"]["Aer-f64"]["probes"])
                sample["checks"] = {
                    key: accuracy(ref.complex_array(run["probes"]), reference, key.split("-")[1])
                    for key, run in sample["runs"].items() if key != "Aer-f64"
                }
                atomic_json(checkpoint, results)
                if not all(check["passed"] for check in sample["checks"].values()):
                    raise RuntimeError(f"amplitude comparison failed for {name} round {trial + 1}")
        results["complete"] = True
        atomic_json(checkpoint, results)


if __name__ == "__main__":
    main()
