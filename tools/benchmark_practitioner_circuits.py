#!/usr/bin/env python3
"""Compare RustBackend and Qiskit Aer on application and sampling circuits."""

import argparse
from ast import literal_eval
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import pi, sqrt
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 28
SHOTS = 2048
SEED = 4367
THREADS = (1, 2, 4, 8)
CASES = ("ising-quench", "variational-ansatz", "random-unitaries", "repetition-syndrome")
QAOA = "maxcut-qaoa"
QAOA_NAME = "radio_maxcut_p2"
GRIDS = {4: (2, 2), 8: (2, 4), 16: (4, 4), 24: (4, 6), 28: (4, 7)}
ERROR_QUBIT = 5


def qaoa_edges(width):
    plan = (ROOT / "statevector_bencmarking.md").read_text()
    original = literal_eval(plan.split("\nEDGES = ", 1)[1].split("\n```", 1)[0])
    rows, columns = GRIDS[width]
    sites = {7 * r + c: columns * r + c for r in range(rows) for c in range(columns)}
    return [(sites[a], sites[b], weight) for a, b, weight in original if a in sites and b in sites]


def circuit_body(case, width=WIDTH):
    from numpy.random import default_rng
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import quantum_volume

    circuit = QuantumCircuit(width, width, name=QAOA_NAME if case == QAOA else case)
    if case == QAOA:
        circuit.h(range(width))
        edges = qaoa_edges(width)
        for layer in range(2):
            fraction = (layer + 0.5) / 2
            gamma = 1.10 * fraction
            beta = 0.72 * (1 - fraction)
            for a, b, weight in edges:
                circuit.rzz(-gamma * weight, a, b)
            circuit.rx(2 * beta, range(width))
    elif case == "ising-quench":
        rows, columns = GRIDS[width]
        circuit.x([r * columns + c for r in range(rows) for c in range(columns) if (r + c) % 2])
        edges = [(r * columns + c, r * columns + c + 1)
                 for r in range(rows) for c in range(columns - 1)]
        edges += [(r * columns + c, (r + 1) * columns + c)
                  for r in range(rows - 1) for c in range(columns)]
        # H = -0.8 sum(ZZ) - 1.05 sum(X), symmetric Trotter step dt = 0.4.
        circuit.rx(-1.05 * 0.4, range(width))
        for field_duration in (0.4, 0.2):
            for a, b in edges:
                circuit.rzz(-2 * 0.8 * 0.4, a, b)
            circuit.rx(-2 * 1.05 * field_duration, range(width))
    elif case == "variational-ansatz":
        rng = default_rng(2802)
        for layer in range(3):
            for qubit, (theta, phi) in enumerate(rng.uniform(-pi, pi, (width, 2))):
                circuit.ry(theta, qubit)
                if layer < 2:
                    circuit.rz(phi, qubit)
            if layer < 2:
                for qubit in range(layer, width, 2):
                    circuit.cx(qubit, (qubit + 1) % width)
    elif case == "random-unitaries":
        circuit.compose(quantum_volume(width, depth=3, seed=2803), inplace=True)
    elif case == "repetition-syndrome":
        data = width // 2
        circuit.h(0)
        for target in range(1, data):
            circuit.cx((target - 1) // 2, target)
        circuit.x(min(ERROR_QUBIT, data - 1))
        for qubit in range(data):
            circuit.cx(qubit, data + qubit)
        for qubit in range(data):
            circuit.cx((qubit + 1) % data, data + qubit)
    return circuit


def syndrome_words(width=WIDTH):
    data = width // 2
    flipped = min(ERROR_QUBIT, data - 1)
    syndrome = (1 << flipped) | (1 << ((flipped - 1) % data))
    flipped_zero = 1 << flipped
    flipped_one = flipped_zero ^ ((1 << data) - 1)
    return [(syndrome << data) | flipped for flipped in (flipped_zero, flipped_one)]


def run_sample(engine, threads, circuit_path, binary, with_probes):
    from qiskit import QuantumCircuit, qpy
    from qiskit_aer import AerSimulator

    with circuit_path.open("rb") as source:
        circuit, = qpy.load(source)
    width = circuit.num_qubits
    case = QAOA if circuit.name == QAOA_NAME else circuit.name
    if with_probes:
        population = range(1 << width)
        indices = Random(2804).sample(population, min(32, len(population)))
        if case == "repetition-syndrome":
            words = syndrome_words(width)
            if set(words).intersection(indices[2:]):
                indices = words + [index for index in indices if index not in words][:len(indices) - 2]
            else:
                indices[:2] = words
        circuit.remove_final_measurements()
        circuit.save_amplitudes(indices, label="probes")
        circuit.measure_all(add_bits=True)

    if engine == "rust":
        from qiskit_rust_backend import RustBackend

        backend = RustBackend(
            binary=binary, method="statevector", precision="f32", threads=threads,
            fusion=True, blas_backend="auto", parallel_threshold=0,
            memory_limit_bytes=2 << 30, zero_threshold=0,
        )
        session = backend
    else:
        backend = AerSimulator(
            method="statevector", device="CPU", precision="single", fusion_enable=True,
            max_parallel_threads=threads, max_parallel_experiments=1, max_parallel_shots=1,
            statevector_parallel_threshold=0, enable_truncation=False, max_memory_mb=3200,
            zero_threshold=0,
        )
        session = nullcontext(backend)

    warmup = QuantumCircuit(4, 4)
    warmup.h(range(4))
    warmup.measure(range(4), range(4))
    with session:
        if not backend.run(warmup, shots=32, seed_simulator=SEED).result().success:
            raise RuntimeError(f"{engine} warmup failed")
        start = perf_counter()
        result = backend.run(circuit, shots=SHOTS, seed_simulator=SEED).result()
        seconds = perf_counter() - start
    if not result.success:
        raise RuntimeError(result.status)
    metadata = result.results[0].metadata
    expected = (
        dict(threads=threads, state_bytes=8 << width, execution_mode="terminal_sampling",
             selected_method="statevector", precision="f32")
        if engine == "rust" else
        dict(parallel_state_update=threads, parallel_shots=1, measure_sampling=True,
             num_qubits=width, method="statevector", device="CPU")
    )
    if engine == "aer" and width >= 17:
        expected["required_memory_mb"] = 1 << (width - 17)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"{engine} expected {key}={value!r}, got {metadata.get(key)!r}")
    counts = dict(result.get_counts(0))
    if sum(counts.values()) != SHOTS or any(len(word) != width for word in counts):
        raise RuntimeError(f"{engine} returned invalid counts for {circuit.name}")
    if case == "repetition-syndrome":
        words = {format(word, f"0{width}b") for word in syndrome_words(width)}
        if counts.keys() != words or any(abs(count - SHOTS / 2) > 3 * sqrt(SHOTS)
                                        for count in counts.values()):
            raise RuntimeError(f"{engine} returned invalid repetition-code syndromes: {counts}")
    sample = dict(case=case, qubits=width, engine=engine, threads=threads, wall_seconds=seconds,
                  metadata=metadata, counts=counts)
    if with_probes:
        sample["probe_indices"] = indices
        sample["probes"] = [[float(z.real), float(z.imag)] for z in result.data(0)["probes"]]
    return sample


def read_command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def worker(engine, threads, path, binary, with_probes=False):
    # Set native runtime limits before the child imports Qiskit or NumPy.
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
               OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")
    command = [sys.executable, "-B", __file__, "_worker", engine, str(threads), str(path),
               str(binary), str(int(with_probes))]
    return json.loads(subprocess.check_output(command, cwd=ROOT, env=env, text=True))


def verify_probes(path, binary, threads):
    from numpy import array, isfinite
    from numpy.linalg import norm

    samples = [worker(engine, threads, path, binary, True) for engine in ("rust", "aer")]
    rust, aer = [array([complex(*z) for z in sample["probes"]]) for sample in samples]
    denominator = norm(aer)
    error = float(norm(rust - aer) / denominator) if denominator else float("inf")
    if not isfinite(error) or error > 3e-5:
        raise RuntimeError(f"{path.stem} probe relative L2 error {error:.3g} exceeded 3e-5")
    if samples[0]["case"] == "repetition-syndrome":
        expected = array([1 / sqrt(2)] * 2 + [0] * (len(rust) - 2))
        if max(norm(rust - expected), norm(aer - expected)) > 3e-5:
            raise RuntimeError("repetition-code amplitudes disagree with the analytic state")
    return dict(relative_l2=error, samples=samples)


def summarize(samples, cases, thread_counts, widths=(WIDTH,)):
    rows = []
    times_by_setting = {}
    for sample in samples:
        key = sample["qubits"], sample["case"], sample["threads"], sample["engine"]
        times_by_setting.setdefault(key, []).append(sample["wall_seconds"])
    for width in widths:
        for case in cases:
            for threads in thread_counts:
                row = dict(case=case, qubits=width, threads=threads)
                for engine in ("rust", "aer"):
                    times = times_by_setting[width, case, threads, engine]
                    row.update({f"{engine}_median_s": median(times),
                                f"{engine}_min_s": min(times), f"{engine}_max_s": max(times)})
                row["aer_over_rust"] = row["aer_median_s"] / row["rust_median_s"]
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--threads", type=int, nargs="+", choices=THREADS, default=THREADS)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, QAOA), default=CASES)
    parser.add_argument("--qubits", nargs="+", type=int, choices=tuple(GRIDS))
    args = parser.parse_args()
    if args.repetitions < 1 or not args.binary.is_file():
        parser.error("a built Rust binary and at least one repetition are required")

    import numpy
    import qiskit
    import qiskit_aer
    from qiskit import qpy

    out, binary = args.out.resolve(), args.binary.resolve()
    out.mkdir(parents=True)
    cases, threads = tuple(dict.fromkeys(args.cases)), sorted(set(args.threads))
    widths = sorted(set(args.qubits or (WIDTH,)))
    circuits = {}
    paths = {}
    for width in widths:
        for case in cases:
            circuit = circuit_body(case, width)
            depth = circuit.depth()
            circuit.measure(range(width), range(width))
            key = f"{width}q-{case}" if args.qubits else case
            path = out / f"{key}.qpy"
            with path.open("wb") as destination:
                qpy.dump(circuit, destination)
            paths[width, case] = path
            circuits[key] = dict(case=case, qubits=width, sha256=fingerprint(path),
                                  unitary_depth=depth, operations=dict(circuit.count_ops()))
    info = dict(commit=read_command("git", "rev-parse", "HEAD"),
                working_tree_modified=bool(read_command("git", "status", "--porcelain", "--untracked-files=no")),
                rust_blas_commit=read_command("git", "-C", "vendor/rust_blas", "rev-parse", "HEAD"),
                binary_sha256=fingerprint(binary), started_utc=datetime.now(timezone.utc).isoformat(),
                platform=platform.platform(), cpu=read_command("sysctl", "-n", "machdep.cpu.brand_string"),
                logical_cores=os.cpu_count(), swap_before=read_command("sysctl", "-n", "vm.swapusage"),
                qiskit=qiskit.__version__, aer=qiskit_aer.__version__, numpy=numpy.__version__,
                python=platform.python_version(), repetitions=args.repetitions,
                qubits=widths if args.qubits else WIDTH,
                shots=SHOTS, seed=SEED, threads=threads, circuits=circuits)
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")

    samples = []
    with (out / "samples.jsonl").open("w", buffering=1) as journal:
        for width in widths:
            for trial in range(args.repetitions):
                for index, case in enumerate(cases):
                    pair = ("rust", "aer") if (index + trial) % 2 == 0 else ("aer", "rust")
                    for threads_count in reversed(threads):
                        for engine in pair:
                            sample = worker(engine, threads_count, paths[width, case], binary)
                            sample.update(trial=trial + 1, sequence=len(samples) + 1)
                            samples.append(sample)
                            journal.write(json.dumps(sample, allow_nan=False) + "\n")
                            print(f"{len(samples):3d}  {width:2d}q {case:20s} {threads_count}t {engine:4s} "
                                  f"trial {trial + 1}: {sample['wall_seconds']:.6f} s", flush=True)

    rows = summarize(samples, cases, threads, widths)
    with (out / "results.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    probe_threads = 4 if 4 in threads else max(threads)
    checks = {}
    for path in paths.values():
        checks[path.stem] = verify_probes(path, binary, probe_threads)
        print(f"{path.stem:24s} probe relative L2 error {checks[path.stem]['relative_l2']:.3g}", flush=True)
    info.update(swap_after=read_command("sysctl", "-n", "vm.swapusage"),
                finished_utc=datetime.now(timezone.utc).isoformat(),
                results=rows, probe_threads=probe_threads, probe_checks=checks)
    (out / "results.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        _, _, engine_name, thread_arg, circuit_arg, binary_arg, probe_arg = sys.argv
        print(json.dumps(run_sample(engine_name, int(thread_arg), Path(circuit_arg),
                                    Path(binary_arg), probe_arg == "1"), allow_nan=False))
    else:
        main()
