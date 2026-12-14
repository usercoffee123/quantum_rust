"""Compare exact mixed-state execution and Qiskit save results against Aer."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_runner import DEFAULT_BINARY


@unittest.skipUnless(importlib.util.find_spec("qiskit_aer") and DEFAULT_BINARY.is_file(),
                     "requires Aer and a release simulator")
class DensityMatrixTests(unittest.TestCase):
    def test_exact_noisy_saves_and_permuted_qubit_order(self):
        import numpy as np
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, amplitude_damping_error, thermal_relaxation_error
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(3)
        circuit.h(1)
        circuit.ry(0.23, 2)
        circuit.cx(1, 0)
        circuit.save_density_matrix([2, 0], label="reduced")
        circuit.rx(0.7, 2)
        circuit.save_density_matrix(label="full")
        model = NoiseModel()
        model.add_quantum_error(
            amplitude_damping_error(0.36).tensor(thermal_relaxation_error(3, 4, 1)),
            "cx", [1, 0],
        )
        expected = AerSimulator(method="density_matrix", noise_model=model,
                                max_parallel_threads=1).run(circuit).result()
        with RustBackend(num_qubits=3) as backend:
            compiled = transpile(circuit, backend, optimization_level=0)
            for method, threads in (("density_matrix", 1), ("density_matrix", 2), ("automatic", 1)):
                actual = backend.run(
                    compiled, method=method, noise_model=model, threads=threads,
                    backend_options={"parallel_threshold": 1},
                ).result()
                self.assertEqual(actual.results[0].metadata["execution_mode"], "density_matrix")
                for label in ("reduced", "full"):
                    np.testing.assert_allclose(
                        actual.data()[label].data, expected.data()[label].data, atol=2e-14,
                    )
