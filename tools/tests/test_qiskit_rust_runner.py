"""Exercise the persistent public runner against the release CLI."""

import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qiskit_rust_adapter as adapter
from qiskit_rust_runner import DEFAULT_BINARY, RustRequestError, RustRunner, RustWorkerError


@unittest.skipUnless(DEFAULT_BINARY.exists(), "requires a release statevector binary")
class NativeRunnerTests(unittest.TestCase):
    def test_versioned_request_rejection_does_not_discard_other_results(self):
        program = {
            "schema_version": 1, "num_qubits": 2, "num_clbits": 2, "shots": 64, "seed": 17,
            "instructions": [
                {"op": "gate", "gate": {"gate": "h", "target": 0}},
                {"op": "gate", "gate": {"gate": "cx", "control": 0, "target": 1}},
                {"op": "measure", "qubit": 0, "bit": 0},
                {"op": "measure", "qubit": 1, "bit": 1},
            ],
        }
        expected = adapter.run_program(program)["counts"]
        runner = RustRunner()
        with runner:
            self.assertEqual(runner.run_program(program)["counts"], expected)
            with self.assertRaisesRegex(RustRequestError, "unsupported program schema_version"):
                runner.run_program(dict(program, schema_version=2))
            self.assertEqual(runner.run_program(program)["counts"], expected)
        with self.assertRaisesRegex(RustWorkerError, "with block"):
            runner.run_program(program)


@unittest.skipUnless(DEFAULT_BINARY.exists() and importlib.util.find_spec("qiskit") is not None,
                     "requires Qiskit and a release statevector binary")
class QiskitRunnerTests(unittest.TestCase):
    def test_namespace_import_from_repository_root(self):
        subprocess.run([sys.executable, "-B", "-c", """
from qiskit import QuantumCircuit
from tools.qiskit_rust_runner import RustRunner
circuit = QuantumCircuit(1, 1)
circuit.x(0)
circuit.measure(0, 0)
with RustRunner() as runner:
    assert runner.simulate(circuit, shots=8)['counts'] == {'1': 8}
"""], cwd=DEFAULT_BINARY.parents[2], check=True, timeout=10)

    def test_bound_sweep_is_lazy_and_results_match_one_shot(self):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from qiskit.circuit import Parameter

        angle = Parameter("theta")
        qubits = QuantumRegister(1, "q")
        unused, measured = ClassicalRegister(1, "unused"), ClassicalRegister(1, "measured")
        qc = QuantumCircuit(qubits, unused, measured)
        qc.ry(angle, qubits[0])
        qc.measure(qubits[0], measured[0])
        circuits = [qc.assign_parameters([value]) for value in (math.pi, math.pi / 2, 0)]
        options = {"shots": 64, "seed": 15}
        expected = [adapter.simulate(circuit, **options)["counts"] for circuit in circuits]
        advanced = []

        def sweep():
            for circuit in (circuits[0], qc, *circuits[1:]):
                advanced.append(circuit)
                yield circuit

        with RustRunner() as runner:
            results = runner.run_many(sweep(), **options)
            self.assertEqual(advanced, [])
            self.assertEqual(next(results)["counts"], expected[0])
            self.assertEqual(len(advanced), 1)
            with self.assertRaisesRegex(ValueError, "bind all circuit parameters"):
                next(results)
            self.assertEqual([result["counts"] for result in results], expected[1:])
        self.assertEqual(expected[0], {"1 0": 64})
        self.assertEqual(expected[-1], {"0 0": 64})


if __name__ == "__main__":
    unittest.main()
