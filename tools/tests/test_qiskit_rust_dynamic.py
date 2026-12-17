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

    def test_wide_alias_comparison_index_and_boolean_cast(self):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from qiskit.circuit.classical import expr, types
        from qiskit_rust_backend import RustBackend

        circuits, expected_counts = [], []
        for high_bit in (False, True):
            wide = ClassicalRegister(70, "wide")
            alias = ClassicalRegister(bits=list(wide)[:69], name="alias")
            flags = ClassicalRegister(3, "flags")
            circuit = QuantumCircuit(QuantumRegister(4, "q"), wide, alias, flags)
            circuit.x(0)
            circuit.measure(0, wide[68])
            if high_bit:
                circuit.measure(0, wide[69])
            circuit.reset(0)
            with circuit.if_test(expr.logic_and(expr.equal(wide, alias), expr.index(wide, 68))):
                circuit.x(1)
            with circuit.if_test(expr.logic_and(expr.not_equal(0, wide), expr.cast(wide, types.Bool()))):
                circuit.x(2)
            with circuit.if_test(expr.index(wide, 69)):
                circuit.x(3)
            circuit.measure([1, 2, 3], flags)
            circuits.append(circuit)
            word = ((1 << 68) | (1 << 71)
                    | ((1 << 69) | (1 << 72) if high_bit else 1 << 70))
            expected_counts.append({hex(word): 5})

        with RustBackend() as backend:
            for method, options in (
                ("statevector", {}), ("statevector", {"shot_branching": True}),
                ("stabilizer", {}), ("matrix_product_state", {}), ("automatic", {}),
            ):
                with self.subTest(method=method, options=options):
                    result = backend.run(circuits, method=method,
                                         shots=5, backend_options=options).result()
                    self.assertTrue(result.success, result.to_dict())
                    self.assertEqual([result.data(i)["counts"] for i in range(2)], expected_counts)

    def test_wide_literal_requires_an_exact_integer(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr
        from qiskit_rust_adapter import UnsupportedInstruction, to_program

        circuit = QuantumCircuit(1, 71)
        test = expr.equal(circuit.cregs[0], (1 << 69) + 3)
        if isinstance(test.right.value, int):
            self.skipTest("this Qiskit version retains exact large integer literals")
        with circuit.if_test(test):
            circuit.x(0)
        with self.assertRaisesRegex(UnsupportedInstruction, r"instruction 0.*exact integer"):
            to_program(circuit)

    def test_wide_index_reports_out_of_range(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 70)
        with circuit.if_test(expr.index(circuit.cregs[0], 70)):
            circuit.x(0)
        circuit.measure(0, 0)
        with RustBackend() as backend:
            result = backend.run(circuit, shots=1).result()
        self.assertFalse(result.success)
        self.assertIn("classical bit index outside value", result.results[0].status)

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

    def test_nested_loop_switch_and_reset_feedback_match_aer(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit.classical import expr
        from qiskit_aer import AerSimulator
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(2, 2)
        with circuit.for_loop(range(2)):
            with circuit.switch(circuit.clbits[0]) as case:
                with case(0):
                    circuit.x(0)
                    circuit.measure(0, 0)
                with case(1):
                    with circuit.while_loop(expr.equal(circuit.clbits[0], True)):
                        circuit.reset(0)
                        circuit.measure(0, 0)
                        circuit.x(1)
        circuit.measure(1, 1)

        expected = AerSimulator(max_parallel_threads=1).run(circuit, shots=6, memory=True).result()
        self.assertEqual(expected.get_counts(), {"10": 6})
        for method in ("statevector", "stabilizer", "matrix_product_state", "automatic"):
            with self.subTest(method=method), RustBackend(method=method) as backend:
                compiled = transpile(circuit, backend, optimization_level=0)
                result = backend.run(compiled, shots=6, memory=True,
                                     backend_options={"max_loop_iterations": 1}).result()
                self.assertTrue(result.success, result.to_dict())
                self.assertEqual(result.get_memory(), expected.get_memory())
