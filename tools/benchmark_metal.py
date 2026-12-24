#!/usr/bin/env python3
"""Compare FP32 statevector requests on native Rust, QBLAS SIMD and Metal."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys

from benchmark_aer import entangled_gates
from benchmark_sizes import memory_snapshot, skip_reason
from benchmark_statevector import CIRCUIT_ALIASES, CIRCUIT_TITLES, THREE_MINUTE_LAYERS, generated_circuit, ratios
from compare_qiskit import binary
from compare_runtimes import RustSession, accuracy, atomic_json, engine_order, summary
from practitioner_workloads import FAMILIES, gate_list, validation_probes
from rust_jsonl import RustRequestError, RustWorkerError


ROOT = Path(__file__).resolve().parents[1]


def build_metal():
    artifact = ROOT / 'target/metal/statevector'
    artifact.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'tools/metal_statevector.mm'
    subprocess.run(['xcrun', 'clang++', '-O3', '-std=c++17', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                    '-framework', 'Foundation', '-framework', 'Metal', str(source), '-o', str(artifact)], check=True)
    return artifact


def admit_state(parser, qubits):
    state_bytes = 8 << qubits
    memory = memory_snapshot()
    # Engines run in series. Leave space for a second state-sized allocation
    # and additional working memory before testing a large shared buffer.
    if reason := skip_reason(2 * state_bytes, 8 << 30, memory, 1 << 30, .5):
        parser.error(reason)
    return state_bytes, memory


def check_device(parser, gpu, request, state_bytes):
    warm, _ = gpu.run(dict(request, num_qubits=0, gates=[], probe_indices=[0]))
    limits = warm['device_memory']
    if state_bytes > min(limits['max_buffer_bytes'], limits['recommended_working_set_bytes']):
        parser.error('the FP32 state exceeds the Metal buffer limit or recommended working set')
    return limits


def replay(parser, path):
    try:
        request = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        parser.error(f'could not read Metal request {path}. {exc}')
    qubits = request.get('num_qubits') if isinstance(request, dict) else None
    if type(qubits) is not int or not 0 <= qubits <= 29:
        parser.error('a Metal replay request needs an integer num_qubits from 0 through 29')
    state_bytes, _ = admit_state(parser, qubits)
    try:
        with RustSession(build_metal(), ROOT / 'tools/metal_statevector.metal') as gpu:
            check_device(parser, gpu, request, state_bytes)
            result, _ = gpu.run(request)
    except (RustRequestError, RustWorkerError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def write_report(directory, results):
    name = CIRCUIT_TITLES.get(results['family'], 'Random matching')
    lines = [
        f'# {name} on {results["device"]}', '',
        f'{results["qubits"]} qubits, {results["layers"]} layers, FP32, '
        f'{results["threads"]} CPU threads, {results["repetitions"]} timed trials per engine.', '',
    ]
    if results['status'] == 'passed':
        lines += [
            '| Backend | Median request (s) |', '| --- | ---: |',
        ]
        for key, title in [('rust', 'Native Rust'), ('qblas_simd', 'QBLAS SIMD'), ('metal', 'Metal')]:
            lines.append(f'| {title} | {results["timings"][key]["median_seconds"]:.6f} |')
        speedup = results['cpu_over_metal']['qblas_simd']['median']
        lines += ['', f'QBLAS SIMD / Metal paired speed ratio is **{speedup:.2f}×**. '
                      'A ratio above 1× favors Metal.']
    else:
        lines.append('System swap-outs increased. Raw samples are in `results.json`.')
    markdown = '\n'.join(lines) + '\n'
    (directory / 'REPORT.md').write_text(markdown)
    print(f'\n{markdown}\nReport  {directory / "REPORT.md"}')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    launcher = argv[:1] == ['metal']
    parser = argparse.ArgumentParser(
        prog='./compare metal' if launcher else None,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Run on macOS with Xcode and a Metal GPU.
  ./compare metal
  ./compare metal --circuit su4 --qubits 28
  ./compare metal --qubits 12 --trials 3
  ./compare metal --replay PATH/metal-request.json

The launcher saves REPORT.md, results.json, and replay requests in
benchmark-results/metal-<timestamp>/.""",
    )
    parser.add_argument('--qubits', type=int, default=26 if launcher else 27, help='Register size, 6 through 29')
    parser.add_argument('--circuit', '--family', dest='family', metavar='NAME',
                        type=lambda name: CIRCUIT_ALIASES.get(name, name),
                        choices=('random_matching', *FAMILIES),
                        default='maxcut_qaoa' if launcher else 'random_matching',
                        help='Choose maxcut, ising, vqe, su4, or random_matching')
    parser.add_argument('--layers', type=int, help='Default: eight for random matching, calibrated depth otherwise')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--trials', '--repetitions', dest='repetitions', type=int, default=3,
                        help='Timed trials per engine (default: 3)')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--output', type=Path, metavar='DIR', help='New or empty results directory')
    parser.add_argument('--replay', type=Path, metavar='FILE', help='Execute a saved Metal request and print its JSON result')
    args = parser.parse_args(argv[1:] if launcher else argv)
    if sys.platform != 'darwin':
        parser.error('Metal requires macOS. Run ./compare three-minute for the CPU comparison.')
    if shutil.which('xcrun') is None:
        parser.error('Metal requires Xcode and xcrun on PATH.')
    if args.replay is not None:
        return replay(parser, args.replay)
    layers = args.layers if args.layers is not None else THREE_MINUTE_LAYERS.get(args.family, (8,))[0]
    if not 6 <= args.qubits <= 29 or min(layers, args.threads, args.repetitions) < 1 or args.warmup < 0:
        parser.error('use 6–29 qubits, positive layers, threads and repetitions, and nonnegative warmups')
    date = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    output = (args.output or ROOT / 'benchmark-results' / f'metal-{date}').resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('--output requires a new or empty directory')
    for name in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    artifact = build_metal()
    source = ROOT / 'tools/metal_statevector.mm'
    shader = ROOT / 'tools/metal_statevector.metal'
    cpu = binary()
    n = args.qubits
    state_bytes, memory = admit_state(parser, n)
    practitioner = args.family in FAMILIES
    seed = 101 if practitioner else 42
    if practitioner:
        from qiskit_rust_adapter import to_program

        gates = gate_list(n, args.family, layers, seed)
        circuit = generated_circuit(dict(qubits=n, gates=gates))
        program = to_program(circuit)
        if program['global_phase'] or any(step['op'] != 'gate' for step in program['instructions']):
            raise ValueError('the fixture requires operations outside the Metal benchmark protocol')
        cpu_gates = [step['gate'] for step in program['instructions']]
    else:
        gates = cpu_gates = entangled_gates(n, layers, seed, args.family)
    size = 1 << n
    full = n <= 14
    if full:
        probes = list(range(size))
    elif practitioner:
        probes = validation_probes(n, args.family, seed, 256)
    else:
        probes = sorted({0, 1, size - 1, *random.Random(seed).sample(range(size), 64)})
    request = dict(num_qubits=n, precision='f32', gates=cpu_gates, threads=args.threads,
                   include_state=False, include_norm=False, optimize=False, fusion=True,
                   memory_limit_bytes=state_bytes, probe_indices=probes)
    requests = dict(rust=request, qblas_simd=dict(request, kernel_backend='qblas_simd'),
                    metal=dict(request, gates=gates))
    atomic_json(output / 'request.json', request)
    if practitioner:
        atomic_json(output / 'metal-request.json', requests['metal'])
    independent = None
    if practitioner and full:
        from qiskit.quantum_info import Statevector

        independent = Statevector.from_instruction(circuit).data
    results = dict(complete=False, family=args.family, qubits=n, state_bytes=state_bytes,
                   gates=len(gates), layers=layers, seed=seed,
                   threads=args.threads, warmup=args.warmup, repetitions=args.repetitions,
                   validation_scope='independent FP64 full state' if independent is not None else (
                       'full' if full else 'probes'),
                   memory_before=memory, samples={name: [] for name in requests}, trials=[],
                   sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (source, shader)},
                   cpu_binary_sha256=hashlib.sha256(cpu.read_bytes()).hexdigest(),
                   metal_binary_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    title = CIRCUIT_TITLES.get(args.family, 'Random matching')
    print(f'{title} | {n} qubits | {layers} layers | FP32 | {args.repetitions} timed trials', flush=True)
    print(f'Results directory  {output}', flush=True)
    with ExitStack() as stack:
        host = stack.enter_context(RustSession(cpu))
        gpu = stack.enter_context(RustSession(artifact, shader))
        sessions = dict(rust=host, qblas_simd=host, metal=gpu)
        for name in ('rust', 'qblas_simd'):
            host.run(dict(requests[name], num_qubits=0, gates=[], probe_indices=[0]))
        results['metal_memory'] = check_device(parser, gpu, requests['metal'], state_bytes)
        for trial in range(args.repetitions + args.warmup):
            row = dict(order=engine_order(sessions, trial, seed), measured=trial >= args.warmup, seconds={})
            values = {}
            for name in row['order']:
                print(f'RUN {name}, trial {trial + 1}, {len(gates)} gates', flush=True)
                value, elapsed = sessions[name].run(requests[name])
                assert math.isfinite(elapsed) and elapsed > 0
                row['seconds'][name] = elapsed
                if row['measured']:
                    results['samples'][name].append(elapsed)
                values[name] = value
                print(f'{name} {elapsed:.3f} s', flush=True)
            arrays = {name: np.asarray(value['probes']) for name, value in values.items()}
            states = {name: pairs[:, 0] + 1j * pairs[:, 1] for name, pairs in arrays.items()}
            reference = independent if independent is not None else states['rust']
            checks = {name: accuracy(state, reference, 'f32', float(np.vdot(state, state).real) if full else None)
                      for name, state in states.items()}
            row['accuracy'] = checks['metal']
            row['checks'] = checks
            if not np.any(reference):
                raise RuntimeError('all reference amplitudes are zero')
            row['gpu_seconds'] = values['metal']['gpu_seconds']
            results['device'] = values['metal']['device']
            results['metal_operations'] = values['metal']['operations']
            results['metal_structured_blocks'] = values['metal']['structured_blocks']
            results['metal_diagonal_batches'] = values['metal']['diagonal_batches']
            results['rust_compilation'] = values['rust']['compilation']['stats']
            results['qblas_kernel_backend'] = values['qblas_simd']['kernel_backend']
            results['qblas_wide_blocks'] = values['qblas_simd']['qblas_wide_blocks']
            results['trials'].append(row)
            atomic_json(output / 'results.json', results)
            if not all(check['passed'] for check in checks.values()):
                raise RuntimeError(f'statevector amplitudes differ: {checks}')
    results['timings'] = {name: summary(values) for name, values in results['samples'].items()}
    after = memory_snapshot()
    swapped = after.get('Swapouts', 0) > memory.get('Swapouts', 0)
    results.update(complete=True, status='swapped' if swapped else 'passed', memory_after=after)
    if not swapped:
        results['speedup'] = median(results['samples']['rust']) / median(results['samples']['metal'])
        results['cpu_over_metal'] = {
            name: ratios([trial['seconds'][name] / trial['seconds']['metal'] for trial in results['trials']
                          if trial['measured']]) for name in ('rust', 'qblas_simd')
        }
    atomic_json(output / 'results.json', results)
    write_report(output, results)
    return int(swapped)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nMetal comparison stopped.', file=sys.stderr)
        raise SystemExit(130)
