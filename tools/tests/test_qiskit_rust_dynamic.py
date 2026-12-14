"""Run Qiskit classical expressions, loops, and wide feedback through RustBackend."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_runner import DEFAULT_BINARY


@unittest.skipUnless(importlib.util.find_spec("qiskit_aer") and DEFAULT_BINARY.is_file(),
                     "requires Aer and a release simulator")
class DynamicCircuitTests(unittest.TestCase):
    def test_static_index_and_dynamic_control_flow_match_aer(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit.classical import expr
        from qiskit_aer import AerSimulator
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(3, 3)
        with circuit.for_loop(range(2)) as index:
            circuit.rx(index * math.pi, 0)
        circuit.measure(0, 0)
        with circuit.if_test(expr.logic_and(circuit.clbits[0], expr.logic_not(circuit.clbits[1]))):
            circuit.x(1)
        circuit.measure(1, 1)
        with circuit.while_loop(expr.logic_and(circuit.clbits[1], True)):
            circuit.x(1)
            circuit.measure(1, 1)
            circuit.x(2)
        circuit.measure(2, 2)

        aer = AerSimulator(max_parallel_threads=1)
        expected = aer.run(circuit, shots=16, memory=True).result()
        with RustBackend(num_qubits=3) as backend:
            compiled = transpile(circuit, backend)
            actual = backend.run(compiled, shots=16, memory=True,
                                 backend_options={"shot_branching": True}).result()
        self.assertEqual(actual.get_counts(), {"101": 16})
        self.assertEqual(actual.get_memory(), expected.get_memory())

    def test_high_register_equality_reaches_native_wide_feedback(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(2, 71)
        circuit.x(0)
        circuit.measure(0, 69)
        with circuit.if_test((circuit.cregs[0], 1 << 69)):
            circuit.x(1)
        circuit.measure(1, 70)
        with RustBackend(num_qubits=2) as backend:
            result = backend.run(circuit, method="stabilizer", shots=7, memory=True).result()
        self.assertEqual(result.get_counts(), {"11" + "0" * 69: 7})
        self.assertEqual(result.get_memory(), ["11" + "0" * 69] * 7)

    def test_switch_groups_default_and_expressions_match_aer(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit.classical import expr
        from qiskit_aer import AerSimulator
        from qiskit_rust_backend import RustBackend

        circuits, references = [], []
        for value in range(4):
            circuit = QuantumCircuit(4, 4)
            for bit in range(2):
                if value & (1 << bit):
                    circuit.x(bit)
            circuit.measure([0, 1], [0, 1])
            with circuit.switch(circuit.cregs[0]) as case:
                with case(0, 2):
                    circuit.x(2)
                with case(1):
                    circuit.x(3)
                with case(case.DEFAULT):
                    circuit.x([2, 3])
            reference = circuit.copy()
            # The pinned Aer handles this expression through if_test.
            with reference.if_test(expr.bit_xor(*reference.clbits[:2])):
                reference.x(2)
            reference.measure([2, 3], [2, 3])
            with circuit.switch(expr.bit_xor(*circuit.clbits[:2])) as case:
                with case(True):
                    circuit.x(2)
            circuit.measure([2, 3], [2, 3])
            circuits.append(circuit)
            references.append(reference)

        aer = AerSimulator(max_parallel_threads=1)
        expected = aer.run(references, shots=4).result().get_counts()
        with RustBackend() as backend:
            compiled = transpile(circuits, backend, optimization_level=0)
            actual = backend.run(compiled, shots=4).result().get_counts()
        self.assertEqual(actual, expected)
        self.assertEqual(actual, [{word: 4} for word in ("0100", "1101", "0010", "1111")])

    def test_switch_wide_register_and_many_cases(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        wide = QuantumCircuit(2, 71)
        wide.x(0)
        wide.measure(0, 69)
        with wide.switch(wide.cregs[0]) as case:
            with case(1 << 69):
                wide.x(1)
        wide.measure(1, 70)

        many = QuantumCircuit(7, 7)
        many.x([0, 1, 2, 5])
        many.measure(range(6), range(6))
        with many.switch(many.cregs[0]) as case:
            for label in range(40):
                with case(label):
                    if label == 39:
                        many.x(6)
                    else:
                        many.z(6)
        many.measure(6, 6)
        with RustBackend() as backend:
            result = backend.run([wide, many], shots=3).result()
        self.assertEqual(result.get_counts(), [{"11" + "0" * 69: 3}, {"1100111": 3}])

    def test_explicitly_bounded_while_can_report_nontermination(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        with circuit.while_loop(expr.logic_not(circuit.clbits[0])):
            circuit.x(0)
        circuit.measure(0, 0)
        with RustBackend(num_qubits=1) as backend:
            result = backend.run(circuit, shots=1, backend_options={"max_loop_iterations": 3}).result()
        self.assertFalse(result.success)
        self.assertIn("max_loop_iterations", result.results[0].status)
