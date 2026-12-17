"""Checks for leading full-register Qiskit initialization."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qiskit_rust_adapter as adapter


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None
HAVE_RUST = (adapter.ROOT / "target/release/statevector").exists()


@unittest.skipUnless(HAS_QISKIT, "requires Qiskit")
class InitializeLoweringTests(unittest.TestCase):
    def test_integer_and_binary_label_are_compact_and_permuted(self):
        from qiskit import QuantumCircuit

        for source in (1, "001"):
            with self.subTest(source=source):
                circuit = QuantumCircuit(3)
                circuit.barrier()
                circuit.id(0)
                circuit.initialize(source, [2, 0, 1])
                circuit.z(2)
                program = adapter.to_program(circuit)
                self.assertEqual(program["initial_state"], {"kind": "basis", "index": 4})
                self.assertEqual(program["instructions"], [{"op": "gate", "gate": {"gate": "z", "target": 2}}])

    def test_partial_late_repeated_and_conditional_initialize_are_instructions(self):
        from qiskit import QuantumCircuit

        partial = QuantumCircuit(3)
        partial.initialize("01", [2, 0])
        late = QuantumCircuit(2)
        late.h(0)
        late.initialize("01")
        repeated = QuantumCircuit(2)
        repeated.initialize("01")
        repeated.initialize("10")
        nested = QuantumCircuit(2, 1)
        with nested.if_test((nested.clbits[0], 0)):
            nested.initialize("01", [0, 1])
        cases = ((partial, 0, [2, 0], 1), (late, 1, [0, 1], 1), (repeated, 0, [0, 1], 2))
        for circuit, position, targets, index in cases:
            with self.subTest(circuit=circuit):
                self.assertEqual(adapter.to_program(circuit, shots=1)["instructions"][position],
                                 {"op": "initialize", "targets": targets,
                                  "state": {"kind": "basis", "index": index}})
        branch = adapter.to_program(nested, shots=1)["instructions"][0]["then_instructions"]
        self.assertEqual(branch[0]["op"], "initialize")

        leading = QuantumCircuit(2)
        leading.initialize(0)
        with self.assertRaisesRegex(adapter.UnsupportedInstruction, "conflicts with explicit initial_state"):
            adapter.to_program(leading, initial_state={"kind": "zero"})

    def test_reject_basis_overflow(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(2)
        circuit.initialize(4)
        with self.assertRaisesRegex(adapter.UnsupportedInstruction, "basis index must fit"):
            adapter.to_program(circuit)


@unittest.skipUnless(HAS_QISKIT and HAVE_RUST, "requires Qiskit and a release statevector binary")
class InitializeExecutionTests(unittest.TestCase):
    def test_pauli_eigenstate_labels_on_permuted_wires(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        for label, wires in (("r+-l", [3, 1, 0, 2]), ("-r", [2, 0])):
            with self.subTest(label=label, wires=wires):
                circuit = QuantumCircuit(4, global_phase=0.29)
                circuit.initialize(label, wires)
                answer = adapter.simulate(
                    circuit, shots=1 if len(wires) < circuit.num_qubits else None,
                    results=[{"label": "s", "query": {"kind": "statevector"}}],
                )
                pairs = np.asarray(answer["results"]["s"])
                np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1],
                                           Statevector.from_instruction(circuit).data,
                                           atol=1e-12, rtol=0)

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_partial_initialize_resets_an_entangled_subsystem(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.initialize([0, 1j], [0])
        circuit.measure([0, 1], [0, 1])
        shots = 1024
        rust = adapter.simulate(circuit, shots=shots, seed=42)["counts"]
        aer = AerSimulator(method="statevector").run(circuit, shots=shots, seed_simulator=42).result()
        for counts in (rust, aer.get_counts()):
            self.assertEqual(set(counts), {"01", "11"})
            self.assertLess(abs(counts["11"] / shots - 0.5), 0.065)

    def test_normalized_complex_state_matches_qiskit_without_phase_alignment(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        amplitudes = np.array([2j, 1, -3 + 4j, -1j, 2 - 2j, 0, 5, 3j])
        circuit = QuantumCircuit(3, global_phase=0.39)
        circuit.initialize(amplitudes, [2, 0, 1], normalize=True)
        circuit.ry(0.83, 2)
        circuit.cx(1, 0)
        answer = adapter.simulate(circuit, results=[{"label": "s", "query": {"kind": "statevector"}}])
        pairs = np.asarray(answer["results"]["s"])
        np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1],
                                   Statevector.from_instruction(circuit).data, atol=1e-12, rtol=0)

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_permuted_basis_counts_match_aer_and_noise_does_not_touch_preparation(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        circuit = QuantumCircuit(3, 3)
        circuit.initialize(1, [2, 0, 1])
        circuit.measure(range(3), range(3))
        expected = AerSimulator(method="statevector").run(
            circuit, shots=64, memory=True, seed_simulator=23
        ).result()
        answer = adapter.simulate(
            circuit, shots=64, memory=True, seed=23,
            gate_errors={"x": [{"kind": "pauli", "operand": 0, "x": 1.0}]},
        )
        self.assertEqual(answer["execution_mode"], "terminal_sampling")
        self.assertEqual(answer["counts"], expected.get_counts())
        self.assertEqual(answer["memory"], expected.get_memory())
