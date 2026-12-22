"""Compare the archived and current native FP32 gate kernels on the saved circuit."""

import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from qiskit import qpy


PROFILE = Path(__file__).resolve().parent
ROOT = PROFILE.parents[1]
FIXTURE = ROOT / 'benchmark-results/circuit-width-sweep-2026-12-21/16q-random-unitaries.qpy'
BINARIES = {
    'before': PROFILE / 'before-statevector',
    'candidate': ROOT / 'target/release/statevector',
}
PROBES = [0, 1, 511, 4095, 4096, 8192, 16384, 32768, 32769, 65535]
WARMUPS = 10
EXECUTIONS = 41
ROUNDS = 3


def main():
    sys.path.insert(0, str(ROOT / 'tools'))
    from qiskit_rust_adapter import to_program

    with FIXTURE.open('rb') as source:
        circuit, = qpy.load(source)
    program = to_program(circuit, shots=2048)
    gates = [operation['gate'] for operation in program['instructions'] if operation['op'] == 'gate']
    assert len(gates) == 24 and all(gate['gate'] == 'unitary2' for gate in gates)
    request = dict(num_qubits=16, gates=gates, precision='f32', fusion=True, parallel_threshold=0,
                   blas_backend='native', include_state=False, include_norm=False,
                   probe_indices=PROBES, benchmark=dict(repetitions=EXECUTIONS, warmup=WARMUPS))
    rows = []
    for threads in (2, 4, 8):
        input_line = json.dumps(dict(request, threads=threads)) + '\n'
        round_medians = {arm: [] for arm in BINARIES}
        probes = set()
        for trial in range(ROUNDS):
            arms = ('before', 'candidate') if trial % 2 == 0 else ('candidate', 'before')
            for arm in arms:
                response = json.loads(subprocess.check_output([str(BINARIES[arm])], input=input_line, text=True))
                assert response['compilation']['stats']['execution_operations'] == 23
                probes.add(tuple(map(tuple, response['probes'])))
                round_medians[arm].append(median(response['seconds']))
        assert len(probes) == 1
        before, candidate = map(median, (round_medians['before'], round_medians['candidate']))
        rows.append(dict(threads=threads, round_median_seconds=round_medians,
                         before_median_seconds=before, candidate_median_seconds=candidate,
                         speedup=before / candidate))
    print(json.dumps(dict(fixture=str(FIXTURE.relative_to(ROOT)), warmups=WARMUPS,
                          executions=EXECUTIONS, rounds=ROUNDS, compiled_operations=23,
                          probe_indices=PROBES, probes_exact=True, results=rows), indent=2))


if __name__ == '__main__':
    main()
