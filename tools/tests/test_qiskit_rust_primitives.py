"""Exercise the Rust primitives through Qiskit V2 PUBs."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit import Clbit, Parameter
from qiskit.primitives import BackendSamplerV2, StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_backend import RustBackend
from qiskit_rust_primitives import RustEstimatorV2, RustSamplerV2


class NativeSamplerTests(unittest.TestCase):
    def test_broadcast_and_wide_aliased_registers(self):
        from tools import RustSamplerV2 as ExportedSampler

        theta = Parameter("theta")
        bits = [Clbit() for _ in range(67)]
        circuit = QuantumCircuit(2, metadata={"fixture": "views"})
        circuit.add_bits(bits)
        circuit.add_register(ClassicalRegister(name="reordered", bits=[bits[66], bits[0]]))
        circuit.add_register(ClassicalRegister(name="overlap", bits=[bits[4], bits[66]]))
        circuit.rx(theta, 0)
        circuit.x(1)
        circuit.measure([0, 1], [0, 66])

        with RustBackend() as backend:
            sampler = ExportedSampler(backend=backend, default_shots=5, seed=53)
            result = sampler.run([(circuit, [[0.], [np.pi]]), (circuit, [np.pi], 3)]).result()

        self.assertEqual(result[0].data.shape, (2,))
        self.assertEqual(result[0].data.reordered.get_counts(0), {"01": 5})
        self.assertEqual(result[0].data.reordered.get_counts(1), {"11": 5})
        self.assertEqual(result[0].data.overlap.get_counts(), {"10": 10})
        self.assertEqual(result[1].data.reordered.get_counts(), {"11": 3})
        self.assertEqual(result[0].metadata["circuit_metadata"], circuit.metadata)

    @unittest.skipUnless(find_spec("qiskit_aer"), "requires Aer")
    def test_noisy_feedback_matches_aer_and_backend_sampler(self):
        from qiskit_aer.noise import NoiseModel, pauli_error
        from qiskit_aer.primitives import SamplerV2 as AerSampler

        trigger = ClassicalRegister(1, "trigger")
        readout = ClassicalRegister(1, "readout")
        circuit = QuantumCircuit(2)
        circuit.add_register(trigger, readout)
        circuit.x(0)
        circuit.measure(0, trigger[0])
        with circuit.if_test((trigger, 0)):
            circuit.x(1)
        circuit.measure(1, readout[0])

        noise = NoiseModel()
        noise.add_quantum_error(pauli_error([("X", 1.)]), "x", [0])
        with RustBackend(noise_model=noise) as backend:
            got = RustSamplerV2(backend=backend, seed=5).run([circuit], shots=7).result()[0]
            generic = BackendSamplerV2(backend=backend).run([circuit], shots=7).result()[0]
        aer = AerSampler(seed=5, options={"backend_options": {"noise_model": noise}})
        want = aer.run([circuit], shots=7).result()[0]
        for name, counts in [("trigger", {"0": 7}), ("readout", {"1": 7})]:
            for result in (got, generic, want):
                self.assertEqual(result.data[name].get_counts(), counts)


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
