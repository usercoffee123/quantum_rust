"""Exercise the native estimator through Qiskit V2 PUBs."""

from pathlib import Path
import sys
import unittest

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_backend import RustBackend
from qiskit_rust_primitives import RustEstimatorV2


class NativeEstimatorTests(unittest.TestCase):
    def test_weighted_observables_broadcast_over_symbolic_sweep(self):
        theta = Parameter("theta")
        circuit = QuantumCircuit(2, metadata={"fixture": "symbolic"})
        circuit.h(0)
        circuit.rzz(theta, 0, 1)
        circuit.rx(theta / 2, 1)
        obs = [[SparsePauliOp(["IX", "ZI"], [0.6, -0.4])], [SparsePauliOp("XZ")]]
        values = [[0.12], [-0.87], [1.34]]
        fixed = circuit.assign_parameters({theta: 0.4})
        with RustBackend(num_qubits=3) as backend:
            remapped = transpile(fixed, backend, initial_layout=[2, 0], optimization_level=0)
            pubs = [(circuit, obs, values), (remapped, obs[0][0].apply_layout(remapped.layout))]
            actual = RustEstimatorV2(backend=backend).run(pubs).result()
        expected = StatevectorEstimator().run(pubs).result()
        self.assertEqual(actual[0].data.evs.shape, (2, 3))
        self.assertEqual(actual[1].data.evs.shape, ())
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got.data.evs, want.data.evs, atol=1e-12)
            np.testing.assert_array_equal(got.data.stds, np.zeros(got.data.shape))
        self.assertEqual(actual[0].metadata["circuit_metadata"], circuit.metadata)

    def test_scalar_precision_is_seeded_and_measurements_are_rejected(self):
        circuit = QuantumCircuit(1)
        estimator = RustEstimatorV2(seed=21)
        pub = [(circuit, "Z")]
        first = estimator.run(pub, precision=0.1).result()[0]
        second = estimator.run(pub, precision=0.1).result()[0]
        self.assertEqual(first.data.evs, second.data.evs)
        self.assertEqual(first.data.stds, 0.1)
        circuit.measure_all()
        with self.assertRaisesRegex(ValueError, "ideal circuit"):
            estimator.run([(circuit, "Z")])


if __name__ == "__main__":
    unittest.main()
