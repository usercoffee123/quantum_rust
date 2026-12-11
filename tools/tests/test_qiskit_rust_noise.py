"""Compare supported Aer noise imports with actual CPU statevector execution."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qiskit_rust_adapter as adapter
from qiskit_rust_noise import AerPauliNoise, UnsupportedNoiseModel


HAS_AER = importlib.util.find_spec("qiskit_aer") is not None
HAVE_RUST = (adapter.ROOT / "target/release/statevector").exists()
NATIVE = {*adapter.BASIS, "unitary"}


@unittest.skipUnless(HAS_AER, "requires Qiskit Aer")
class ImporterTests(unittest.TestCase):
    def test_single_factor_products_on_ordered_operands(self):
        from qiskit.circuit.library import PauliGate, XGate, YGate
        from qiskit_aer.noise import NoiseModel, QuantumError

        noise = NoiseModel()
        error = QuantumError([
            ([(XGate(), [0]), (YGate(), [1])], 0.5),
            ([(PauliGate("IX"), [1, 0])], 0.5),
        ])
        noise.add_all_qubit_quantum_error(error, "cx")
        importer = AerPauliNoise(noise, 3, NATIVE)
        self.assertEqual(importer.channel("cx", [2, 0], native=True), {
            "kind": "pauli_pair", "targets": [2, 0], "terms": [
                {"pauli": "YX", "probability": 0.5}, {"pauli": "XI", "probability": 0.5},
            ],
        })

    def test_depolarizing_and_single_qubit_errors_are_normalized(self):
        from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error

        model = NoiseModel()
        model.add_all_qubit_quantum_error(depolarizing_error(0.24, 2), "cz")
        model.add_all_qubit_quantum_error(pauli_error([("I", 0.875), ("X", 0.125)]), "x")
        importer = AerPauliNoise(model, 3, NATIVE)
        terms = importer.channel("cz", [1, 2], native=True)["terms"]
        self.assertEqual(len(terms), 16)
        self.assertAlmostEqual(sum(term["probability"] for term in terms), 1.0)
        self.assertAlmostEqual(next(t["probability"] for t in terms if t["pauli"] == "II"), 0.775)
        self.assertEqual(importer.channel("x", [1], native=True), {"kind": "pauli", "target": 1, "x": 0.125})

    def test_unsupported_errors_are_not_silently_dropped(self):
        from qiskit_aer.noise import LocalNoisePass, NoiseModel, ReadoutError
        from qiskit_aer.noise import amplitude_damping_error, pauli_error

        with self.assertRaisesRegex(TypeError, "must be a Qiskit Aer NoiseModel"):
            AerPauliNoise({}, 2, NATIVE)
        model = NoiseModel()
        model.add_all_qubit_quantum_error(amplitude_damping_error(0.2), "x")
        with self.assertRaisesRegex(UnsupportedNoiseModel, "unsupported instruction 'kraus'"):
            AerPauliNoise(model, 2, NATIVE)
        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "id")
        with self.assertRaisesRegex(UnsupportedNoiseModel, "unsupported Aer quantum error operation 'id'"):
            AerPauliNoise(model, 2, NATIVE)
        model = NoiseModel()
        matrix = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        model.add_readout_error(ReadoutError(matrix), [0, 1])
        with self.assertRaisesRegex(UnsupportedNoiseModel, "2-by-2"):
            AerPauliNoise(model, 2, NATIVE)
        model = NoiseModel()
        model._custom_noise_passes.append(LocalNoisePass(lambda instruction, wires: None))
        self.assertFalse(model.to_dict(serializable=True)["errors"])
        with self.assertRaisesRegex(UnsupportedNoiseModel, "custom noise passes"):
            AerPauliNoise(model, 2, NATIVE)


@unittest.skipUnless(HAS_AER and HAVE_RUST, "requires Aer and a release statevector binary")
class AerIntegrationTests(unittest.TestCase):
    @staticmethod
    def expected(circuit, noise_model, shots):
        from qiskit_aer import AerSimulator

        return AerSimulator(method="statevector", max_parallel_threads=1, noise_model=noise_model).run(
            circuit, shots=shots, seed_simulator=117,
        ).result().get_counts()

    def test_correlated_noise_agrees_with_aer_and_preserves_shot_memory(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, pauli_error

        circuit = QuantumCircuit(2, 2)
        circuit.cx(0, 1)
        circuit.measure([0, 1], [0, 1])
        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("II", 0.75), ("XX", 0.25)]), "cx")
        actual = adapter.simulate(circuit, shots=4096, seed=117, noise_model=model, memory=True)
        expected = self.expected(circuit, model, 4096)
        self.assertEqual(set(actual["counts"]), {"00", "11"})
        self.assertEqual(set(actual["memory"]), {"00", "11"})
        self.assertEqual(actual["memory"].count("11"), actual["counts"]["11"])
        self.assertLess(abs(actual["counts"]["11"] - expected["11"]) / 4096, 0.025)

    def test_local_ordered_override_in_nested_branch(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, pauli_error

        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("XX", 1.0)]), "cx")
        model.add_quantum_error(pauli_error([("IX", 1.0)]), "cx", [2, 0])
        for wires, word in [([2, 0], "1110"), ([0, 2], "1111")]:
            with self.subTest(wires=wires):
                circuit = QuantumCircuit(3, 4)
                circuit.x(1)
                circuit.measure(1, 3)
                with circuit.if_test((circuit.clbits[3], 1)):
                    circuit.cx(*wires)
                circuit.measure(range(3), range(3))
                self.assertEqual(self.expected(circuit, model, 8), {word: 8})
                self.assertEqual(adapter.simulate(circuit, shots=8, noise_model=model)["counts"], {word: 8})

    def test_independent_readout_and_local_override(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, ReadoutError

        circuit = QuantumCircuit(3, 3)
        circuit.measure(range(3), range(3))
        model = NoiseModel()
        model.add_all_qubit_readout_error(ReadoutError([[0, 1], [1, 0]]))
        model.add_readout_error(ReadoutError([[1, 0], [1, 0]]), [2])
        self.assertEqual(self.expected(circuit, model, 8), {"011": 8})
        self.assertEqual(adapter.simulate(circuit, shots=8, noise_model=model)["counts"], {"011": 8})

    def test_decomposed_gate_with_matching_name_is_not_reinterpreted(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, pauli_error

        custom_x = QuantumCircuit(1, name="x")
        custom_x.h(0)
        circuit = QuantumCircuit(1, 1)
        circuit.append(custom_x.to_gate(), [0])
        circuit.measure(0, 0)
        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "x")
        with self.assertRaisesRegex(ValueError, "requires a native Rust gate"):
            adapter.to_program(circuit, shots=8, noise_model=model)

    def test_aer_uses_a_native_gates_label_as_its_noise_key(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import XGate
        from qiskit_aer.noise import NoiseModel, pauli_error

        circuit = QuantumCircuit(2, 2)
        circuit.append(XGate(label="h"), [0])
        circuit.x(1)
        circuit.measure(range(2), range(2))
        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "h")
        self.assertEqual(self.expected(circuit, model, 8), {"10": 8})
        self.assertEqual(adapter.simulate(circuit, shots=8, noise_model=model)["counts"], {"10": 8})
