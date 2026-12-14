#!/usr/bin/env python3
"""Check and time public RustBackend and Aer CPU workflows."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

from qiskit_rust_runner import DEFAULT_BINARY


CASES = ("sampling", "saved_state", "parameter_sweep", "calibrated_feedback")
SEED = 42


def run_pair(calls, rounds, check):
    samples = {name: [] for name in calls}
    for trial in range(rounds + 1):
        outputs = {}
        order = list(calls)
        if trial % 2:
            order.reverse()
        for name in order:
            start = perf_counter_ns()
            outputs[name] = calls[name]()
            if trial:
                samples[name].append((perf_counter_ns() - start) / 1e6)
        check(outputs["rust"], outputs["aer"])
    return {
        "samples_ms": samples,
        "median_ms": {name: median(values) for name, values in samples.items()},
    }


def compare_counts(left, right, shots):
    if len(left) != len(right):
        raise ValueError("incorrect number of experiments")
    for a, b in zip(left, right):
        if sum(a.values()) != shots or sum(b.values()) != shots:
            raise ValueError("incorrect shot count")
        for word in a.keys() | b.keys():
            x, y = a.get(word, 0) / shots, b.get(word, 0) / shots
            p = (x + y) / 2
            if abs(x - y) > 6 * math.sqrt(2 * p * (1 - p) / shots) + 3 / shots:
                raise ValueError(f"{word} frequency differs between engines: {x:.4f} vs {y:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--bindings", type=int, default=32)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.shots, args.bindings) < 1:
        parser.error("rounds, shots, and bindings must be positive")

    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    from qiskit import QuantumCircuit, __version__ as qiskit_version, transpile
    from qiskit.circuit import Parameter
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer import AerSimulator, __version__ as aer_version
    from qiskit_aer.noise import NoiseModel
    from qiskit_rust_backend import RustBackend

    aer = AerSimulator(method="statevector", max_parallel_threads=1,
                       max_parallel_experiments=1, max_parallel_shots=1)
    report = {
        "platform": platform.platform(),
        "qiskit": qiskit_version,
        "aer": aer_version,
        "shots": args.shots,
        "bindings": args.bindings,
        "rounds": args.rounds,
        "workers": 1,
        "cases": {},
    }

    with RustBackend(num_qubits=12, binary=args.binary) as rust:
        engines = {"rust": rust, "aer": aer}

        def record_counts(name, circuit, *, parameter_binds=None, other_options=None):
            calls = {}
            for engine, backend in engines.items():
                options = dict((other_options or {}).get(engine, {}))
                if parameter_binds is not None:
                    options["parameter_binds"] = parameter_binds

                def run(backend=backend, options=options):
                    result = backend.run(circuit, shots=args.shots, seed_simulator=SEED,
                                         **options).result()
                    return [result.get_counts(i) for i in range(len(result.results))]

                calls[engine] = run
            report["cases"][name] = run_pair(
                calls, args.rounds, lambda a, b: compare_counts(a, b, args.shots)
            )

        if "sampling" in args.cases:
            circuit = QuantumCircuit(12, 12)
            circuit.h(0)
            for i in range(11):
                circuit.cx(i, i + 1)
            circuit.measure(range(12), range(12))
            record_counts("sampling", circuit)

        if "saved_state" in args.cases:
            circuit = QuantumCircuit(12)
            for i in range(12):
                circuit.ry(0.41 + i * 0.025, i)
                circuit.rz(0.23, i)
            for i in range(11):
                circuit.cx(i, i + 1)
            circuit.save_statevector()
            calls = {
                name: lambda engine=engine: np.asarray(engine.run(circuit, shots=1).result()
                                                       .get_statevector())
                for name, engine in engines.items()
            }
            report["cases"]["saved_state"] = run_pair(
                calls, args.rounds, lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12)
            )

        if "parameter_sweep" in args.cases:
            angle = Parameter("angle")
            circuit = QuantumCircuit(10, 5)
            for layer in range(4):
                for i in range(10):
                    circuit.ry((i + 1) * 0.04 + angle, i)
                    circuit.rz(layer * 0.17, i)
                for i in range(layer % 2, 9, 2):
                    circuit.cx(i, i + 1)
            circuit.measure(range(0, 10, 2), range(5))
            record_counts("parameter_sweep", circuit,
                          parameter_binds=[{angle: np.linspace(0., 1.6, args.bindings).tolist()}],
                          other_options={"aer": {"runtime_parameter_bind_enable": True}})

        if "calibrated_feedback" in args.cases:
            device = GenericBackendV2(3, basis_gates=["x", "sx", "rz", "cx"],
                                      control_flow=True, seed=393)
            noise = NoiseModel.from_backend(device)
            circuit = QuantumCircuit(3, 3)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.delay(1500, 1, "dt")
            circuit.measure(0, 0)
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.x(2)
            circuit.measure([1, 2], [1, 2])
            circuit = transpile(circuit, device, optimization_level=0, seed_transpiler=SEED)
            record_counts("calibrated_feedback", circuit,
                          other_options={name: {"noise_model": noise} for name in engines})

    output = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
