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

    def test_converts_only_used_kraus_errors_once(self):
        from unittest.mock import patch
        from qiskit_aer.noise import NoiseModel, amplitude_damping_error
        from qiskit_rust_noise import kraus_operators

        model = NoiseModel()
        model.add_quantum_error(amplitude_damping_error(0.3), "x", [0])
        model.add_quantum_error(amplitude_damping_error(0.6), "x", [1])
        with patch("qiskit_rust_noise.kraus_operators", wraps=kraus_operators) as convert:
            importer = AerPauliNoise(model, 2, NATIVE)
            self.assertEqual(convert.call_count, 0)
            first = importer.channel("x", [1], native=True)
            self.assertEqual(first, importer.channel("x", [1], native=True))
            self.assertEqual(convert.call_count, 1)

    def test_reuses_identical_kraus_content_and_observes_circuit_mutations(self):
        from collections import OrderedDict
        from unittest.mock import patch
        from qiskit_aer.noise import QuantumError, amplitude_damping_error
        from qiskit_rust_noise import kraus_operators

        original = amplitude_damping_error(0.3)
        equivalent = amplitude_damping_error(0.3)
        changed = amplitude_damping_error(0.6)
        calls = []
        convert = QuantumError.to_quantumchannel

        def counted(error):
            calls.append(error)
            return convert(error)

        with patch("qiskit_rust_noise._KRAUS_CACHE", OrderedDict()), patch.object(
            QuantumError, "to_quantumchannel", counted,
        ):
            first = kraus_operators(original, 1)
            self.assertEqual(first, kraus_operators(equivalent, 1))
            self.assertEqual(len(calls), 1)

            # Callers can mutate a returned program and the source noise circuit.
            first[0][0][0][0] = 99.0
            self.assertNotEqual(first, kraus_operators(equivalent, 1))
            source = original.circuits[0]
            source.data[0] = source.data[0].replace(
                operation=changed.circuits[0].data[0].operation,
            )
            updated = kraus_operators(original, 1)
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(updated, kraus_operators(equivalent, 1))
            self.assertEqual(updated, kraus_operators(changed, 1))
            self.assertEqual(len(calls), 2)

    def test_unsupported_errors_are_not_silently_dropped(self):
        from qiskit_aer.noise import LocalNoisePass, NoiseModel
        from qiskit_aer.noise import pauli_error

        with self.assertRaisesRegex(TypeError, "must be a Qiskit Aer NoiseModel"):
            AerPauliNoise({}, 2, NATIVE)
        model = NoiseModel()
        model.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "unsupported_gate")
        with self.assertRaisesRegex(UnsupportedNoiseModel, "unsupported Aer quantum error operation"):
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

    def test_calibrated_delay_and_feedback(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit_aer.noise import NoiseModel
        from qiskit_rust_backend import RustBackend

        backend = GenericBackendV2(3, basis_gates=["x", "cx", "rz"], seed=8)
        model = NoiseModel.from_backend(backend)
        circuit = QuantumCircuit(3, 2)
        circuit.x(0)
        circuit.delay(60_000, 0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(1)
        circuit.measure(1, 1)
        shots = 6000
        expected = self.expected(circuit, model, shots)
        actual = adapter.simulate(circuit, shots=shots, seed=117, noise_model=model)
        with RustBackend(num_qubits=3, noise_model=model, seed_simulator=117) as backend:
            compiled = transpile(circuit, backend, optimization_level=0)
            self.assertEqual(compiled.count_ops()["delay"], 1)
            self.assertEqual(backend.run(compiled, shots=shots).result().get_counts(), actual["counts"])
        self.assertGreater(expected["00"], shots * 0.04)
        self.assertGreater(expected["11"], shots * 0.5)
        for key in set(expected) | set(actual["counts"]):
            self.assertLess(abs(expected.get(key, 0) - actual["counts"].get(key, 0)) / shots, 0.025)

    def test_correlated_readout_preserves_noise_model_qubit_order(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, ReadoutError

        circuit = QuantumCircuit(2, 2)
        circuit.measure([0, 1], [0, 1])
        model = NoiseModel()
        model.add_readout_error(ReadoutError([
            [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0],
        ]), [1, 0])
        actual = adapter.simulate(circuit, shots=8, noise_model=model, memory=True)
        self.assertEqual(actual["counts"], {"10": 8})
        self.assertEqual(actual["memory"], ["10"] * 8)

    def test_calibrated_gate_noise_survives_standard_gate_decomposition(self):
        from qiskit import QuantumCircuit
        from qiskit_aer.noise import NoiseModel, amplitude_damping_error

        circuit = QuantumCircuit(1, 1)
        circuit.sx(0)
        circuit.measure(0, 0)
        model = NoiseModel()
        model.add_all_qubit_quantum_error(amplitude_damping_error(1.0), "sx")
        self.assertEqual(self.expected(circuit, model, 32), {"0": 32})
        self.assertEqual(adapter.simulate(circuit, shots=32, noise_model=model)["counts"], {"0": 32})

    def test_transpilation_uses_the_configured_noisy_basis(self):
        from math import pi

        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, pauli_error
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.sx(0)
        circuit.rx(-pi / 2, 0)
        circuit.measure(0, 0)
        model = NoiseModel(basis_gates=["sx", "rx"])
        error = pauli_error([("X", 1.)])
        model.add_all_qubit_quantum_error(error, "sx")
        aer = AerSimulator(noise_model=model, max_parallel_threads=1)

        with RustBackend(num_qubits=1) as backend:
            ideal_target = backend.target
            self.assertNotIn("sx", ideal_target.operation_names)
            backend.set_options(noise_model=model)
            noisy_target = backend.target
            self.assertIn("sx", noisy_target.operation_names)
            self.assertNotIn("h", noisy_target.operation_names)
            expected = backend.run(circuit, shots=8).result().get_counts()
            self.assertEqual(expected, {"1": 8})
            for level in (None, 0, 1, 2, 3):
                with self.subTest(optimization_level=level):
                    compiled = transpile(circuit, backend, optimization_level=level)
                    aer_compiled = transpile(circuit, aer, optimization_level=level)
                    self.assertEqual(compiled.count_ops(), {"sx": 1, "rx": 1, "measure": 1})
                    self.assertEqual(backend.run(compiled, shots=8).result().get_counts(), expected)
                    self.assertEqual(aer.run(aer_compiled, shots=8).result().get_counts(), expected)

            # The target follows basis changes even when the same model is retained.
            model.add_all_qubit_quantum_error(error, "sxdg")
            model.add_basis_gates(["ccx"])
            self.assertIn("sxdg", backend.target.operation_names)
            self.assertNotIn("ccx", backend.target.operation_names)
            backend.set_options(noise_model=None)
            self.assertIs(backend.target, ideal_target)

    def test_noisy_stabilizer_target_preserves_clifford_gates(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer.noise import NoiseModel, pauli_error
        from qiskit_rust_backend import RustBackend

        model = NoiseModel(basis_gates=["sx", "sxdg", "rx", "t", "ccx"])
        model.add_all_qubit_quantum_error(pauli_error([("X", 1.)]), "sx")
        circuit = QuantumCircuit(1, 1)
        circuit.sx(0)
        circuit.sxdg(0)
        circuit.measure(0, 0)

        with RustBackend(num_qubits=1, method="stabilizer", noise_model=model) as backend:
            self.assertFalse({"rx", "t", "ccx"} & backend.target.operation_names)
            compiled = transpile(circuit, backend, optimization_level=0)
            self.assertEqual(compiled.count_ops(), {"sx": 1, "sxdg": 1, "measure": 1})
            self.assertEqual(backend.run(compiled, shots=8).result().get_counts(), {"1": 8})
