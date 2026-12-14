#!/usr/bin/env python3
"""Measure Rust process reuse on small bound Qiskit circuits."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from math import pi
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

if __package__:
    from . import qiskit_rust_adapter as adapter
    from .qiskit_rust_runner import DEFAULT_BINARY, RustRunner
else:
    import qiskit_rust_adapter as adapter
    from qiskit_rust_runner import DEFAULT_BINARY, RustRunner


def trials(calls, count, *check_pairs):
    order = tuple(calls)
    samples = {name: [] for name in order}
    # Warm every code path once. Only the persistent worker is reused between calls.
    for call in calls.values():
        call()
    for trial in range(count):
        offset = trial % len(order)
        outputs = {}
        for name in order[offset:] + order[:offset]:
            start = perf_counter_ns()
            outputs[name] = calls[name]()
            samples[name].append((perf_counter_ns() - start) / 1e6)
        for left, right in check_pairs:
            if outputs[left] != outputs[right]:
                raise RuntimeError(f'{left} and {right} produced different seeded counts')
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=DEFAULT_BINARY)
    parser.add_argument('--requests', type=int, default=31)
    parser.add_argument('--sweeps', type=int, default=15)
    parser.add_argument('--circuits', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--aer', action='store_true', help='include the Aer CPU statevector batch')
    parser.add_argument('--backend', action='store_true', help='include the Qiskit RustBackend job path')
    args = parser.parse_args()
    if min(args.requests, args.sweeps) < 1 or args.circuits < 2:
        parser.error('use positive trial counts and at least two circuits per sweep')

    if args.aer:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OMP_THREAD_LIMIT"] = "1"
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    binary = args.binary.resolve()
    options = dict(shots=64, seed=714, threads=1)
    angle = Parameter('angle')
    circuit = QuantumCircuit(2, 2)
    circuit.ry(angle, 0)
    circuit.cx(0, 1)
    circuit.measure(range(2), range(2))
    bell = adapter.to_program(circuit.assign_parameters([pi / 2]), **options)
    parameters = [i * pi / (args.circuits - 1) for i in range(args.circuits)]

    def bind(template):
        return tuple(template.assign_parameters({angle: value}) for value in parameters)

    sweep = bind(circuit)
    programs = [adapter.to_program(qc, **options) for qc in sweep]

    with ExitStack() as stack:
        runner = stack.enter_context(RustRunner(binary=binary))
        samples = trials({
            'cold_program': lambda: adapter.run_program(bell, binary=binary)['counts'],
            'warm_program': lambda: runner.run_program(bell)['counts'],
        }, args.requests, ('cold_program', 'warm_program'))
        calls = {
            'cold_sweep': lambda: [adapter.simulate(qc, binary=binary, **options)['counts']
                                   for qc in sweep],
            'warm_sweep': lambda: [result['counts'] for result in runner.run_many(sweep, **options)],
            'bind_sweep': lambda: bind(circuit),
            'lower_sweep': lambda: [adapter.to_program(qc, **options) for qc in sweep],
            'prelowered_batch': lambda: [result['counts'] for result in runner.run_programs(programs)],
        }
        if args.aer:
            from qiskit_aer import AerSimulator

            backend = AerSimulator(method="statevector", max_parallel_threads=1)

            def aer_sweep(circuits=sweep):
                result = backend.run(
                    circuits, shots=options["shots"], seed_simulator=options["seed"]
                ).result()
                if not result.success:
                    raise RuntimeError(result.status)
                counts = result.get_counts()
                if any(sum(row.values()) != options["shots"] or set(row) - {"00", "11"} for row in counts):
                    raise RuntimeError("Aer returned an invalid Bell distribution")
                return counts

            calls["aer_sweep"] = aer_sweep
            calls["aer_sweep_with_binding"] = lambda: aer_sweep(bind(circuit))
        check_pairs = [('warm_sweep', 'prelowered_batch')]
        if args.backend:
            if __package__:
                from .qiskit_rust_backend import RustBackend
            else:
                from qiskit_rust_backend import RustBackend
            from qiskit import transpile

            rust_backend = stack.enter_context(RustBackend(num_qubits=2, binary=binary))
            template = transpile(circuit, rust_backend, optimization_level=0)
            bound_for_backend = bind(template)

            def backend_sweep(circuits):
                return rust_backend.run(
                    circuits, shots=options["shots"], seed_simulator=options["seed"]
                ).result().get_counts()

            calls["backend_sweep"] = lambda: backend_sweep(bound_for_backend)
            calls["backend_sweep_with_binding"] = lambda: backend_sweep(bind(template))
            check_pairs.extend([
                ("warm_sweep", "backend_sweep"),
                ("backend_sweep", "backend_sweep_with_binding"),
            ])
        samples.update(trials(calls, args.sweeps, *check_pairs))

    report = {
        'platform': platform.platform(), 'python': platform.python_version(), 'qiskit': qiskit.__version__,
        'binary': str(binary), 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'circuit': 'Two qubits, Ry(theta) on q0, CX(q0,q1), measure both',
        'options': options, 'program_trials': args.requests, 'sweep_trials': args.sweeps,
        'circuits_per_sweep': args.circuits, 'warmups_per_path': 1, 'order': 'rotated',
        'seeded_counts_match': True, 'samples_ms': samples,
        'backend_transpiled_once': args.backend,
        'median_ms': {name: median(values) for name, values in samples.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['median_ms'], indent=2))


if __name__ == '__main__':
    main()
