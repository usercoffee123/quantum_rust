"""Matched 26-qubit CPU benchmarks with incremental results."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
root = out.parents[2]
threads, n, depth = 1, 26, 64
thread_environment = dict.fromkeys(
    ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS"), str(threads))
os.environ.update(thread_environment)
sys.path.insert(0, str(root / "tools"))
from benchmark_general_cpu import FAMILIES, request
from compare_runtimes import RustSession, accuracy, atomic_json, gate_list, validation_probes
import compare_qiskit
import numpy as np
import qiskit
import qiskit_aer

compare_qiskit.QuantumCircuit = qiskit.QuantumCircuit
binary = root / "target/release/statevector"
config = dict(target="high", depth=depth, layers=8, seed=42)
base_probes = sorted({0, 1, (1 << n) - 1, *random.Random(42).sample(range(1 << n), 64)})
cases = {}
for family in FAMILIES:
    for layout in ("global", "local", "low-control"):
        cases[f"{family}-{layout}"] = (request(n, "f64", family, layout, depth, threads)["gates"], base_probes, True)
for family in ("mixed", "diagonal", "scrambled_bell", "random_matching", "cx_stride"):
    case = dict(num_qubits=n, family=family)
    name = family + "-high-target" if family in ("mixed", "diagonal") else family
    gates = gate_list(case, config)
    cases[name] = (gates, validation_probes(case, config, gates), True)
for name in ("z", "s", "t", "rz"):
    for label, wire in (("low", 0), ("middle", n // 2), ("high", n - 1)):
        gates = [dict(gate="h", target=q) for q in range(n)]
        gates += [dict(gate=name, target=wire, **({"theta": .219 + i * .011} if name == "rz" else {}))
                  for i in range(depth)]
        cases[f"micro-{name}-{label}"] = (gates, base_probes, False)

def git(*args):
    return subprocess.check_output(("git", *args), cwd=root)

workloads = {name: dict(gates=gates, probe_indices=probes, fusion=fusion)
             for name, (gates, probes, fusion) in cases.items()}
workload_sha256 = hashlib.sha256(json.dumps(workloads, sort_keys=True).encode()).hexdigest()
results = dict(platform=platform.platform(), git_head=git("rev-parse", "HEAD").decode().strip(),
               rust_source_diff_sha256=hashlib.sha256(git("diff", "HEAD", "--", "Cargo.toml", "Cargo.lock", "src")).hexdigest(),
               workload_sha256=workload_sha256, thread_environment=thread_environment,
               qubits=n, threads=threads, qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
               rust_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), complete=False, cases={},
               depth=depth, bell_scrambling_layers=config["layers"], repetitions=1)
engines = [("Rust", "f64"), ("Aer", "f64"), ("Rust", "f32"), ("Aer", "f32")]
if __name__ == "__main__":
    checkpoint = out / "results.json"
    if "--resume" in sys.argv and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        assert all(saved[k] == v for k, v in results.items() if k not in ("cases", "complete"))
        results = saved
    elif checkpoint.exists():
        raise SystemExit("results.json already exists. Use --resume to continue.")
    atomic_json(out / "workloads.json", workloads)
    rust = RustSession(binary)
    try:
        for index, (name, (gates, probes, fusion)) in enumerate(cases.items()):
            row = results["cases"].setdefault(name, dict(gates=len(gates), fusion=fusion, runs={}))
            qc = compare_qiskit.circuit(n, gates)
            qc.save_amplitudes(probes)
            for engine, precision in engines[index % 4:] + engines[:index % 4]:
                key = f"{engine}-{precision}" + ("-1t" if engine == "Rust" else "")
                if key in row["runs"]:
                    continue
                print(f"{name}: starting {key}", flush=True)
                if engine == "Rust":
                    payload = dict(num_qubits=n, precision=precision, threads=threads, gates=gates, fusion=fusion,
                                   optimize=fusion, include_state=False, include_norm=False, probe_indices=probes,
                                   memory_limit_bytes=(16 if precision == "f64" else 8) << n)
                    value, elapsed = rust.run(payload)
                    assert value["threads"] == threads and value["precision"] == precision
                    samples = value.pop("probes")
                    metadata = value
                else:
                    simulator = qiskit_aer.AerSimulator(method="statevector", device="CPU",
                        precision="double" if precision == "f64" else "single", max_parallel_threads=threads,
                        max_parallel_experiments=1, max_parallel_shots=1, enable_truncation=False,
                        zero_threshold=0, fusion_enable=fusion)
                    start = time.perf_counter()
                    result = simulator.run(qc, shots=1, seed_simulator=42).result()
                    elapsed = time.perf_counter() - start
                    assert result.success, result.status
                    metadata = result.results[0].metadata
                    assert metadata["num_qubits"] == n
                    assert metadata["parallel_state_update"] == threads
                    samples = [[float(a.real), float(a.imag)] for a in result.data(0)["amplitudes"]]
                row["runs"][key] = dict(seconds=elapsed, probes=samples, metadata=metadata)
                atomic_json(out / "results.json", results)
                print(f"{name}: {key} {elapsed:.3f}s", flush=True)
            def amplitudes(key):
                x = np.asarray(row["runs"][key]["probes"])
                return x[:, 0] + 1j * x[:, 1]
            for engine, precision in engines[1:]:
                key = f"{engine}-{precision}" + ("-1t" if engine == "Rust" else "")
                row["runs"][key]["vs_rust_f64_1t"] = accuracy(amplitudes(key), amplitudes("Rust-f64-1t"), precision)
            atomic_json(out / "results.json", results)
        results["complete"] = True
        results["matched_threads_complete"] = True
        atomic_json(out / "results.json", results)
    finally:
        rust.close()
