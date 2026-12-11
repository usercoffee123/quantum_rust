#!/usr/bin/env python3
"""Measure Rust process reuse on small bound Qiskit circuits."""

import argparse
import hashlib
import json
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


def trials(calls, count, check_keys):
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
        left, right = check_keys
        if outputs[left] != outputs[right]:
            raise RuntimeError('Cold and persistent requests produced different seeded counts')
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=DEFAULT_BINARY)
    parser.add_argument('--requests', type=int, default=31)
    parser.add_argument('--sweeps', type=int, default=15)
    parser.add_argument('--circuits', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.requests, args.sweeps) < 1 or args.circuits < 2:
        parser.error('use positive trial counts and at least two circuits per sweep')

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
    sweep = tuple(circuit.assign_parameters([i * pi / (args.circuits - 1)])
                  for i in range(args.circuits))

    with RustRunner(binary=binary) as runner:
        samples = trials({
            'cold_program': lambda: adapter.run_program(bell, binary=binary)['counts'],
            'warm_program': lambda: runner.run_program(bell)['counts'],
        }, args.requests, ('cold_program', 'warm_program'))
        samples.update(trials({
            'cold_sweep': lambda: [adapter.simulate(qc, binary=binary, **options)['counts']
                                   for qc in sweep],
            'warm_sweep': lambda: [result['counts'] for result in runner.run_many(sweep, **options)],
            'lower_sweep': lambda: [adapter.to_program(qc, **options) for qc in sweep],
        }, args.sweeps, ('cold_sweep', 'warm_sweep')))

    report = {
        'platform': platform.platform(), 'python': platform.python_version(), 'qiskit': qiskit.__version__,
        'binary': str(binary), 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'circuit': 'Two qubits, Ry(theta) on q0, CX(q0,q1), measure both',
        'options': options, 'program_trials': args.requests, 'sweep_trials': args.sweeps,
        'circuits_per_sweep': args.circuits, 'warmups_per_path': 1, 'order': 'rotated',
        'seeded_counts_match': True, 'samples_ms': samples,
        'median_ms': {name: median(values) for name, values in samples.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['median_ms'], indent=2))


if __name__ == '__main__':
    main()
