#!/usr/bin/env python3
"""Extract recorded trial times, precision/worker checks, and errors from saved replays."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def summarize_run(directory):
    path = directory / 'results.json'
    result = json.loads(path.read_text())
    assert result['complete']
    config = result['config']
    rows = []
    for name, case in result['cases'].items():
        for precision in config.get('precisions', ('f64', 'f32')):
            rust_walls, aer_walls, rust_exec, aer_workers, rust_ops, errors = [], [], [], [], [], []
            for trial in case['trials']:
                rust = trial['runs'][f'Rust-{precision}']
                aer = trial['runs'][f'Aer-{precision}']
                rust_walls.append(rust['seconds'])
                aer_walls.append(aer['seconds'])
                rust_exec.append(rust['metadata']['seconds'][0])
                rust_ops.append(rust['metadata']['compilation']['stats']['execution_operations'])
                aer_workers.append(aer['metadata']['parallel_state_update'])
                assert aer_workers[-1] == config['threads']
                assert rust['metadata']['threads'] == config['threads']
                assert rust['metadata']['precision'] == precision
                check = trial['checks'][f'Rust-{precision}']
                assert check['passed']
                errors.append(check)
            rust_peak = max(error['max_absolute_error'] for error in errors)
            rust_relative = max(error['relative_l2_error'] for error in errors)
            rust_median, aer_median = map(statistics.median, (rust_walls, aer_walls))
            rows.append(dict(case=name, gates=case['gates'], precision=precision, probe_count=len(rust['probes']),
                             rust_execution_operations=rust_ops, aer_workers=aer_workers,
                             rust_request_seconds=rust_walls, aer_request_seconds=aer_walls,
                             rust_gate_seconds=rust_exec, rust_median_seconds=rust_median,
                             aer_median_seconds=aer_median, aer_over_rust=aer_median / rust_median,
                             max_probe_error=rust_peak, max_relative_l2_error=rust_relative))
            print(f"| {config['qubits']} | {name} | {config['threads']} | {precision} | "
                  f"{rust_median * 1000:.2f} | {aer_median * 1000:.2f} | {aer_median / rust_median:.2f}× | "
                  f"{rust_peak:.2g} |")
    return dict(config=config, raw_results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=rows)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('runs', nargs='+', type=Path)
args = parser.parse_args()
results = {directory.name: summarize_run(directory) for directory in args.runs}
args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
