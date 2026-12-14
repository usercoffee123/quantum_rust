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
    def test_native_batch_preserves_order_and_recovers_from_item_errors(self):
        request = {
            "schema_version": 1, "num_qubits": 1, "num_clbits": 1, "shots": 64,
            "instructions": [{"op": "gate", "gate": {"gate": "h", "target": 0}},
                             {"op": "measure", "qubit": 0, "bit": 0}],
        }
        with RustRunner() as runner:
            before = runner.run_program(dict(request, seed=3))
            after = runner.run_program(dict(request, seed=5))
            first, error, last = runner.run_programs(
                [dict(request, seed=3), dict(request, schema_version=0), dict(request, seed=5)]
            )
            self.assertEqual(first["counts"], before["counts"])
            self.assertEqual(last["counts"], after["counts"])
            self.assertIsInstance(error, RustRequestError)
            self.assertEqual(runner.run_programs([]), [])
            self.assertEqual(runner.run_program(dict(request, seed=3))["counts"], before["counts"])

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
    def test_mps_samples_nonlocal_entanglement_on_wide_register(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(70, 2)
        circuit.h(69)
        circuit.cx(69, 0)
        circuit.measure(69, 0)
        circuit.measure(0, 1)
        with RustRunner() as runner:
            options = dict(method="matrix_product_state", shots=128, seed=42, memory=True)
            result = runner.simulate(circuit, **options)
            self.assertEqual(runner.simulate(circuit, **options)["memory"], result["memory"])
        self.assertEqual(result["execution_mode"], "matrix_product_state")
        self.assertEqual(result["num_qubits"], 70)
        self.assertEqual(set(result["counts"]), {"00", "11"})
        self.assertLess(abs(result["counts"]["11"] - 64), 24)
        self.assertEqual(result["max_bond_dimension"], 2)
        self.assertLess(result["state_bytes"], 32 << 10)

    def test_mps_dynamic_feedback_and_state_budget(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(4, 2)
        circuit.ry(0.81, 0)
        circuit.cx(0, 3)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(3)
        circuit.reset(0)
        circuit.measure(3, 1)
        with RustRunner() as runner:
            options = dict(method="matrix_product_state", shots=128, seed=42)
            result = runner.simulate(circuit, **options)
            with self.assertRaisesRegex(RustRequestError, "MPS state exceeds memory limit"):
                runner.simulate(circuit, backend_options={"memory_limit_bytes": 1}, **options)
        self.assertEqual(result["execution_mode"], "matrix_product_state")
        self.assertEqual(set(result["counts"]), {"00", "01"})

    def test_opt_in_shot_branching_preserves_seeded_feedback(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(12, 2)
        circuit.ry(0.81, 0)
        circuit.cx(0, 1)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(1)
        circuit.reset(0)
        circuit.ry(0.37, 2)
        circuit.measure(1, 1)
        with RustRunner() as runner:
            options = dict(shots=96, seed=42, memory=True)
            ordinary = runner.simulate(circuit, **options)
            shared = runner.simulate(circuit, backend_options={"shot_branching": True}, **options)
        self.assertEqual(shared["execution_mode"], "shot_branching")
        self.assertEqual(shared["counts"], ordinary["counts"])
        self.assertEqual(shared["memory"], ordinary["memory"])

    @unittest.skipUnless(importlib.util.find_spec("qiskit_aer") is not None, "requires Aer")
    def test_positioned_pauli_save_preserves_wire_order_and_position(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer import AerSimulator

        circuit = QuantumCircuit(3)
        circuit.h(2)
        observable = SparsePauliOp.from_list([("IX", 0.75), ("ZI", -0.25)])
        circuit.save_expectation_value(observable, [2, 0], label="before")
        circuit.z(2)
        circuit.save_expectation_value(observable, [2, 0], label="after")
        aer = AerSimulator(method="statevector").run(circuit, shots=32).result()
        with RustRunner() as runner:
            result = runner.simulate(circuit, shots=32)
        for label in ("before", "after"):
            self.assertAlmostEqual(result["estimates"][label]["mean"], aer.data(0)[label])
            self.assertEqual(result["estimates"][label]["standard_error"], 0)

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
