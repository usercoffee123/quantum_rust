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
    def test_ideal_reduced_save_uses_statevector_with_a_small_budget(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit_aer.library import SaveDensityMatrix
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(12)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.append(SaveDensityMatrix(1), [0])
        with RustBackend(memory_limit_bytes=1 << 20) as backend:
            result = backend.run(circuit).result()
        self.assertTrue(result.success, result.results[0].status)
        self.assertEqual(result.results[0].metadata["selected_method"], "statevector")
        np.testing.assert_allclose(result.data()["density_matrix"].data, np.eye(2) / 2, atol=1e-14)

    def test_mixed_pure_state_and_density_saves_survive_parameter_binding(self):
        import numpy as np
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import Parameter
        from qiskit.quantum_info import Statevector, partial_trace
        from qiskit_aer.library import SaveDensityMatrix, SaveStatevector
        from qiskit_rust_backend import RustBackend

        angle = Parameter("angle")
        circuit = QuantumCircuit(3)
        circuit.ry(angle, 0)
        circuit.cx(0, 1)
        circuit.sx(2)
        saved = circuit.copy()
        saved.append(SaveStatevector(3), [0, 1, 2])
        saved.append(SaveDensityMatrix(2, label="reduced"), [2, 0])
        angles = [np.pi / 2, 0.65]
        reverse = QuantumCircuit(2)
        reverse.swap(0, 1)
        for method in ("automatic", "statevector"):
            with RustBackend(method=method, num_qubits=3) as backend:
                compiled = transpile(saved, backend, optimization_level=0)
                result = backend.run(compiled, parameter_binds=[{angle: angles}]).result()
            self.assertTrue(result.success, result.status)
            for i, value in enumerate(angles):
                self.assertEqual(result.results[i].metadata["selected_method"], "statevector")
                self.assertTrue(result.results[i].metadata["prepared_parameter_bind"])
                state = Statevector(circuit.assign_parameters({angle: value}))
                reduced = partial_trace(state, [1]).evolve(reverse)
                np.testing.assert_allclose(result.get_statevector(i).data, state.data, atol=1e-14)
                np.testing.assert_allclose(result.data(i)["reduced"].data, reduced.data, atol=1e-14)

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
