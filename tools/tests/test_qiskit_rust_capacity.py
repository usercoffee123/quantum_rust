"""Qiskit target capacities and execution of compacted or automatic circuits."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_runner import DEFAULT_BINARY


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


@unittest.skipUnless(HAS_QISKIT, "requires Qiskit")
class RustBackendCapacityTests(unittest.TestCase):
    def test_dense_target_updates_with_precision_and_memory(self):
        from qiskit_rust_backend import RustBackend

        backend = RustBackend(method="statevector")
        self.assertEqual(backend.num_qubits, 24)
        self.assertEqual(backend.max_statevector_qubits, 24)
        original = backend.target
        backend.set_options(precision="single")
        self.assertEqual(backend.target.num_qubits, 25)
        backend.set_options(precision="double", max_memory_mb=64)
        self.assertEqual(backend.target.num_qubits, 22)
        self.assertIsNot(backend.target, original)

    def test_density_and_stabilizer_use_method_specific_storage(self):
        from qiskit_rust_backend import RustBackend

        self.assertEqual(RustBackend(method="density_matrix").target.num_qubits, 12)
        self.assertEqual(RustBackend(method="density_matrix", max_memory_mb=64).target.num_qubits, 11)
        tableau = RustBackend(method="stabilizer", backend_options={"memory_limit_bytes": 129 * 24})
        self.assertEqual(tableau.target.num_qubits, 64)
        self.assertEqual(tableau.max_statevector_qubits, 7)
        self.assertIsNone(RustBackend(method="matrix_product_state").target.num_qubits)

    def test_explicit_width_describes_the_physical_layout(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        backend = RustBackend(127, method="automatic")
        self.assertEqual(backend.num_qubits, 127)
        self.assertEqual(backend.max_statevector_qubits, 24)
        with self.assertRaisesRegex(ValueError, "backend width of 127 qubits"):
            backend.run(QuantumCircuit(128))

    @unittest.skipUnless(DEFAULT_BINARY.exists(), "requires the release worker")
    def test_dense_budget_does_not_reject_sparse_layout_before_compaction(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        backend = RustBackend(method="statevector", backend_options={"memory_limit_bytes": 64})
        self.assertEqual(backend.target.num_qubits, 2)
        circuit = QuantumCircuit(25, 2)
        circuit.x(24)
        circuit.measure([0, 24], [0, 1])
        result = backend.run(circuit, shots=4).result()
        self.assertEqual(result.get_counts(), {"10": 4})
        self.assertEqual(result.results[0].metadata["state_bytes"], 64)

    @unittest.skipUnless(DEFAULT_BINARY.exists(), "requires the release worker")
    def test_unbounded_automatic_target_with_transpilation_and_primitives(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(2)
        circuit.x(1)
        measured = circuit.copy()
        measured.measure_all()
        with RustBackend() as backend:
            self.assertEqual(backend.options.method, "automatic")
            self.assertIsNone(backend.target.num_qubits)
            compiled = transpile(measured, backend, optimization_level=0)
            self.assertEqual(compiled.num_qubits, 2)
            result = BackendSamplerV2(backend=backend).run([compiled], shots=4).result()
            self.assertEqual(result[0].data.meas.get_counts(), {"10": 4})
            result = BackendEstimatorV2(backend=backend).run(
                [(circuit, SparsePauliOp("ZI"))], precision=0.5,
            ).result()
            self.assertEqual(float(result[0].data.evs), -1.0)
