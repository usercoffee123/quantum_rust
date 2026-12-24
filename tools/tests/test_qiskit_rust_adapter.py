"""Integration checks against Qiskit Statevector and Aer, when installed."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qiskit_rust_adapter as adapter


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None
HAVE_RUST = (adapter.ROOT / "target/release/statevector").exists()


@unittest.skipUnless(HAS_QISKIT, "requires Qiskit")
class UnitaryLoweringTests(unittest.TestCase):
    def test_rzz_lowers_without_transpilation_and_preserves_bind_index(self):
        from unittest.mock import patch

        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        angle = Parameter("angle")
        circuit = QuantumCircuit(3, global_phase=0.37)
        circuit.h(1)
        circuit.rzz(2 * angle, 2, 0)
        circuit.rzz(-0.81, 0, 2)
        expressions = {}
        with patch("qiskit.transpile", side_effect=AssertionError("RZZ does not need transpilation")):
            program = adapter.to_program(circuit, _angle_expressions=expressions)

        self.assertEqual(program["global_phase"], 0.37)
        self.assertEqual(expressions, {2: 2 * angle})
        self.assertEqual([item["gate"] for item in program["instructions"]], [
            {"gate": "h", "target": 1},
            {"gate": "cx", "control": 2, "target": 0},
            {"gate": "rz", "target": 0, "theta": 0.0},
            {"gate": "cx", "control": 2, "target": 0},
            {"gate": "cx", "control": 0, "target": 2},
            {"gate": "rz", "target": 2, "theta": -0.81},
            {"gate": "cx", "control": 0, "target": 2},
        ])

    @unittest.skipUnless(HAS_AER, "requires Aer noise instructions")
    def test_rzz_keeps_labeled_noise_after_its_basis_gates(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import RZZGate
        from qiskit_aer.noise import NoiseModel, pauli_error

        circuit = QuantumCircuit(3)
        circuit.append(RZZGate(0.24, label="cz"), [2, 0])
        noise = NoiseModel()
        noise.add_quantum_error(pauli_error([("XI", 1.0)]), "cz", [2, 0])
        program = adapter.to_program(circuit, noise_model=noise)

        self.assertEqual([item["op"] for item in program["instructions"]],
                         ["gate", "gate", "gate", "channel"])
        self.assertEqual(program["instructions"][-1]["channel"], {
            "kind": "pauli_pair", "targets": [2, 0],
            "terms": [{"pauli": "XI", "probability": 1.0}],
        })

    def test_unchecked_unitary_validation_reports_instruction_position(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UnitaryGate

        malformed = (
            (np.eye(3), 2, "finite and match its qubit operands"),
            (np.diag([1, np.nan]), 1, "finite and match its qubit operands"),
            (np.diag([1, 2]), 1, "matrix must be unitary"),
            (np.diag([1, 1, 1, 2]), 2, "matrix must be unitary"),
        )
        for matrix, width, reason in malformed:
            with self.subTest(matrix=matrix, width=width):
                gate = UnitaryGate(matrix, check_input=False, num_qubits=width)
                circuit = QuantumCircuit(width)
                circuit.x(0)
                circuit.append(gate, range(width))
                with self.assertRaisesRegex(adapter.UnsupportedInstruction,
                                            f"instruction 1 .*unitary.*{reason}"):
                    adapter.to_program(circuit)

    def test_noiseless_unitary_validation_and_strided_matrix_serialization(self):
        from unittest.mock import patch

        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UnitaryGate

        matrix = np.diag([1, 1j, -1, -1j])[:, ::-1]
        self.assertFalse(matrix.flags.c_contiguous)
        pairs = np.asarray(adapter._Lower.matrix_pairs(matrix))
        np.testing.assert_array_equal(pairs[..., 0] + 1j * pairs[..., 1], matrix)

        def lower_with_error(error):
            scaled = matrix.copy()
            scaled[:, 0] *= np.sqrt(1 + error)
            circuit = QuantumCircuit(2)
            circuit.append(UnitaryGate(scaled, check_input=False, num_qubits=2), [1, 0])
            return adapter.to_program(circuit)

        with patch("qiskit.circuit.library.standard_gates.get_standard_gate_name_mapping",
                   side_effect=AssertionError("noiseless lowering does not use the noise gate mapping")):
            self.assertEqual(lower_with_error(0.5e-6)["instructions"][0]["gate"]["targets"], [1, 0])
            with self.assertRaisesRegex(adapter.UnsupportedInstruction, "matrix must be unitary"):
                lower_with_error(1.5e-6)

    def test_reject_synthesis_that_changes_a_unitary(self):
        from unittest.mock import patch

        from qiskit import QuantumCircuit
        from qiskit.quantum_info import random_unitary

        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.unitary(random_unitary(8, seed=21), [1, 0, 2])
        with patch("qiskit.transpile", return_value=QuantumCircuit(3)):
            with self.assertRaisesRegex(adapter.UnsupportedInstruction,
                                        "instruction 1 .*unitary.*transpilation did not preserve"):
                adapter.to_program(circuit)

    def test_native_two_qubit_matrix_preserves_order_in_statevector_results(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Pauli, Statevector, random_unitary

        circuit = QuantumCircuit(4)
        circuit.ry(0.47, 3)
        circuit.h(0)
        circuit.unitary(random_unitary(4, seed=21), [3, 0])
        circuit.unitary(random_unitary(4, seed=22), [1, 3])
        program = adapter.to_program(circuit)
        native = [item["gate"] for item in program["instructions"] if item["gate"]["gate"] == "unitary2"]
        self.assertEqual([gate["targets"] for gate in native], [[3, 0], [1, 3]])
        statevector = Statevector.from_instruction(circuit)
        expected = statevector.data
        for kind, state in (("statevector", expected), ("density_matrix", np.outer(expected, expected.conj()))):
            with self.subTest(kind=kind):
                result = adapter.simulate(circuit, results=[{
                    "label": "value", "query": {"kind": kind},
                }])
                pairs = np.asarray(result["results"]["value"])
                np.testing.assert_allclose(pairs[..., 0] + 1j * pairs[..., 1], state, atol=1e-11, rtol=0)
        labels = ("YIXZ", "ZIYX")
        result = adapter.simulate(circuit, shots=4,
                                  estimates=[{"label": label, "terms": [{"pauli": label}]} for label in labels])
        for label in labels:
            self.assertAlmostEqual(result["estimates"][label]["mean"],
                                   statevector.expectation_value(Pauli(label)), places=11)

    def test_direct_executor_options_match_the_mapping_form(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(1)
        options = {"fusion": False, "result_limit_bytes": 2048}
        self.assertEqual(adapter.to_program(circuit, **options),
                         adapter.to_program(circuit, backend_options=options))
        with self.assertRaisesRegex(TypeError, "unknown Rust executor options: bogus"):
            adapter.to_program(circuit, bogus=False)

    def test_legacy_blas_values_are_accepted_for_native_execution(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(1)
        for value in ("auto", "native"):
            self.assertEqual(adapter.to_program(circuit, blas_backend=value)["blas_backend"], value)
        with self.assertRaisesRegex(ValueError, "blas_backend accepts only the legacy values"):
            adapter.to_program(circuit, backend_options={"blas_backend": "rust_blas"})


@unittest.skipUnless(HAS_QISKIT and HAVE_RUST, "requires Qiskit and a release statevector binary")
class QiskitRustAdapterTests(unittest.TestCase):
    def test_each_standard_gate_matches_qiskit_on_permuted_operands(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit import Gate
        from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
        from qiskit.quantum_info import Statevector

        for name, gate in get_standard_gate_name_mapping().items():
            if not isinstance(gate, Gate):
                continue
            with self.subTest(gate=name):
                circuit = QuantumCircuit(gate.num_qubits + 1, global_phase=0.23)
                for wire in range(circuit.num_qubits):
                    circuit.ry(0.47 + 0.13 * wire, wire)
                    circuit.rz(-0.21 - 0.06 * wire, wire)
                if gate.num_qubits:
                    circuit.cx(0, circuit.num_qubits - 1)
                circuit.append(gate, range(gate.num_qubits, 0, -1))
                if circuit.parameters:
                    circuit.assign_parameters(
                        {parameter: 0.17 + 0.11 * i for i, parameter in enumerate(circuit.parameters)},
                        inplace=True,
                    )
                answer = adapter.simulate(
                    circuit,
                    results=[{"label": "s", "query": {"kind": "statevector"}}],
                )
                pairs = np.asarray(answer["results"]["s"])
                np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1],
                                           Statevector.from_instruction(circuit).data,
                                           atol=1e-11, rtol=0)

    def test_arbitrary_unitaries_keep_phase_and_permuted_subsystem(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector, random_unitary

        for wires in ([], [3], [3, 0], [3, 0, 2], [3, 0, 2, 1]):
            with self.subTest(wires=wires):
                circuit = QuantumCircuit(4, global_phase=-0.37)
                circuit.h([0, 2])
                circuit.cx(0, 1)
                circuit.ry(-0.3, 3)
                matrix = random_unitary(1 << len(wires), seed=51).data if wires else np.ones((1, 1))
                matrix = np.exp(0.41j) * matrix
                circuit.unitary(matrix, wires)
                circuit.ry(0.23, 2)
                answer = adapter.simulate(
                    circuit,
                    results=[{"label": "s", "query": {"kind": "statevector"}}],
                )
                pairs = np.asarray(answer["results"]["s"])
                np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1],
                                           Statevector.from_instruction(circuit).data,
                                           atol=1e-11, rtol=0)

    def test_permuted_isometry_preserves_input_superposition(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import Isometry
        from qiskit.quantum_info import Statevector, random_unitary

        isometry = random_unitary(4, seed=52).data[:, :2]
        circuit = QuantumCircuit(3, global_phase=0.19)
        circuit.h(2)
        circuit.append(Isometry(isometry, 0, 0), [2, 0])
        answer = adapter.simulate(circuit,
                                  results=[{"label": "s", "query": {"kind": "statevector"}}])
        pairs = np.asarray(answer["results"]["s"])
        expected = np.zeros(8, dtype=complex)
        expected[[0, 4, 1, 5]] = np.exp(0.19j) * isometry.sum(axis=1) / np.sqrt(2)
        np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1], expected, atol=1e-11, rtol=0)
        np.testing.assert_allclose(expected, Statevector.from_instruction(circuit).data, atol=1e-11, rtol=0)

    def test_permuted_unitary_pauli_expectation(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Pauli, Statevector, random_unitary

        circuit = QuantumCircuit(5, global_phase=0.23)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.unitary(random_unitary(8, seed=17), [4, 0, 2])
        pauli = "YIXIX"
        expected = Statevector.from_instruction(circuit).expectation_value(Pauli(pauli))
        estimates = [{"label": "observable", "terms": [{"pauli": pauli}]}]
        answer = adapter.simulate(circuit, shots=4, estimates=estimates)
        self.assertAlmostEqual(answer["estimates"]["observable"]["mean"], expected, places=11)

    def test_sx_and_sxdg_sampling_preserves_counts(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(2, 2)
        circuit.sx(0)
        circuit.sx(0)
        circuit.sx(1)
        circuit.sxdg(1)
        circuit.measure([0, 1], [0, 1])
        answer = adapter.simulate(circuit, shots=8)
        self.assertEqual(answer["counts"], {"01": 8})

    @unittest.skipUnless(HAS_AER, "requires Aer save instructions")
    def test_mid_circuit_complex_saves_do_not_see_later_gate_phases(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import U2Gate
        from qiskit.quantum_info import Statevector, random_unitary

        prefix = QuantumCircuit(3, global_phase=0.57)
        prefix.ry(0.34, 2)
        prefix.h(0)
        circuit = prefix.copy()
        circuit.save_statevector("before")
        circuit.sx(1)
        circuit.p(0.46, 2)
        circuit.append(U2Gate(0.21, -0.31), [0])
        circuit.unitary(random_unitary(4, seed=31), [2, 0])
        circuit.save_amplitudes([4, 1, 5], label="after")
        circuit.u(0.31, 0.27, -0.41, 1)
        answer = adapter.simulate(
            circuit,
            results=[{"label": "final", "query": {"kind": "statevector"}}],
        )
        reference = circuit.copy_empty_like()
        for item in circuit.data:
            if item.operation.name in ("save_statevector", "save_amplitudes"):
                label = item.operation.label
                expected = Statevector.from_instruction(reference).data
                if label == "after":
                    expected = expected[[4, 1, 5]]
                pairs = np.asarray(answer["snapshots"][label])
                np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1], expected, atol=1e-11, rtol=0)
            else:
                reference.append(item.operation, item.qubits)
        pairs = np.asarray(answer["results"]["final"])
        np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1], Statevector.from_instruction(reference).data,
                                   atol=1e-11, rtol=0)

    def test_remaining_common_two_qubit_gates_match_qiskit_statevector(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import XXMinusYYGate, XXPlusYYGate
        from qiskit.quantum_info import Statevector

        circuit = QuantumCircuit(2)
        circuit.h([0, 1])
        circuit.iswap(0, 1)
        circuit.dcx(0, 1)
        circuit.ecr(1, 0)
        circuit.rxx(0.31, 0, 1)
        circuit.ryy(0.27, 0, 1)
        circuit.rzz(0.23, 0, 1)
        circuit.append(XXPlusYYGate(0.19, 0.11), [0, 1])
        circuit.append(XXMinusYYGate(0.17, 0.13), [0, 1])

        answer = adapter.simulate(
            circuit,
            results=[{"label": "final", "query": {"kind": "statevector"}}],
        )
        actual = np.array(answer["results"]["final"])
        actual = actual[:, 0] + 1j * actual[:, 1]
        expected = Statevector.from_instruction(circuit).data
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)

    def test_u_family_and_common_controlled_gates_match_qiskit_statevector(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import U2Gate, U3Gate
        from qiskit.quantum_info import Statevector

        circuit = QuantumCircuit(3)
        circuit.append(U2Gate(0.21, -0.37), [0])
        circuit.append(U3Gate(0.29, 0.41, -0.53), [1])
        circuit.cu(0.31, -0.27, 0.43, 0.19, 0, 2)
        circuit.cy(0, 1)
        circuit.cz(1, 2)
        circuit.ch(2, 0)
        circuit.cp(0.33, 0, 1)
        circuit.crx(0.37, 1, 2)
        circuit.cry(-0.41, 2, 0)
        circuit.crz(0.47, 0, 1)
        circuit.swap(1, 2)

        answer = adapter.simulate(
            circuit,
            results=[{"label": "final", "query": {"kind": "statevector"}}],
        )
        actual = np.array(answer["results"]["final"])
        actual = actual[:, 0] + 1j * actual[:, 1]
        expected = Statevector.from_instruction(circuit).data
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)

    def test_phase_sx_and_sxdg_match_qiskit_statevector(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.p(0.37, 0)
        circuit.sx(0)
        circuit.sxdg(1)
        circuit.cx(0, 1)

        answer = adapter.simulate(
            circuit,
            results=[{"label": "final", "query": {"kind": "statevector"}}],
        )
        actual = np.array(answer["results"]["final"])
        actual = actual[:, 0] + 1j * actual[:, 1]
        expected = Statevector.from_instruction(circuit).data
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)

    def test_bound_circuit_raw_state_reversed_wires_and_global_phase(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.quantum_info import Statevector, random_unitary

        angle = Parameter("theta")
        qc = QuantumCircuit(3)
        qc.global_phase = 0.37
        qc.ry(angle, 2)
        qc.h(0)
        qc.swap(0, 2)
        qc.ccx(2, 0, 1)
        qc.unitary(random_unitary(4, seed=12), [2, 0])
        qc.ry(-0.42, 1)
        with self.assertRaisesRegex(ValueError, "bind all circuit parameters"):
            adapter.to_program(qc)
        qc = qc.assign_parameters({angle: 0.991})
        answer = adapter.simulate(qc, threads=4,
                                  results=[{"label": "final", "query": {"kind": "statevector"}}])
        actual = np.array(answer["results"]["final"])
        expected = Statevector.from_instruction(qc).data
        np.testing.assert_allclose(actual[:, 0] + 1j * actual[:, 1], expected, atol=1e-11, rtol=0)

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_terminal_classical_register_mapping_matches_aer(self):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from qiskit_aer import AerSimulator

        q = QuantumRegister(3, "q")
        a, b = ClassicalRegister(2, "a"), ClassicalRegister(1, "b")
        qc = QuantumCircuit(q, a, b)
        qc.x(q[0])
        qc.x(q[1])
        qc.measure(q[2], a[0])
        qc.measure(q[0], a[1])
        qc.measure(q[1], b[0])
        options = dict(shots=64, seed=12)
        expected = AerSimulator().run(qc, shots=64, seed_simulator=12, memory=True).result()
        measured = adapter.simulate(qc, memory=True, **options)
        self.assertEqual(measured["execution_mode"], "terminal_sampling")
        self.assertEqual(measured["counts"], expected.get_counts())
        self.assertEqual(measured["counts"], {"1 10": 64})
        self.assertEqual(measured["memory"], expected.get_memory())
        self.assertNotIn("memory", adapter.simulate(qc, **options))

    def test_measured_bit_reset_else_and_then(self):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.measure(0, 0)
        qc.reset(0)
        with qc.if_test((qc.clbits[0], 1)) as otherwise:
            qc.x(1)
        with otherwise:
            qc.x(0)
        qc.measure(1, 1)
        result = adapter.simulate(qc, shots=2048, seed=99, threads=4,
                                  backend_options={"trajectory_checkpoint": False,
                                                   "trajectory_parallelism": "shots"})
        self.assertEqual(result["execution_mode"], "trajectory")
        self.assertEqual(result["trajectory"], {"checkpoint": False, "shot_workers": 4, "state_buffers": 4})
        self.assertEqual(set(result["counts"]), {"00", "11"})
        self.assertEqual(sum(result["counts"].values()), 2048)
        self.assertLess(abs(result["counts"]["11"] / 2048 - 0.5), 0.05)

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_nested_register_condition_preserves_bit_order_and_branch_writes(self):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        from qiskit.circuit import Clbit
        from qiskit_aer import AerSimulator

        q = QuantumRegister(3, "q")
        bits = [Clbit() for _ in range(4)]
        qc = QuantumCircuit(q, bits)
        reg = ClassicalRegister(bits=[bits[3], bits[0]], name="reversed")
        qc.add_register(reg)
        qc.x(0)
        qc.measure(0, bits[3])
        with qc.if_test((reg, 1)) as otherwise:
            qc.x(1)
            qc.measure(1, bits[2])
            with qc.if_test((bits[2], 1)):
                qc.x(2)
                qc.measure(2, bits[1])
        with otherwise:
            qc.reset(0)
            qc.measure(0, bits[3])
        expected = AerSimulator().run(qc, shots=64).result().data(0)["counts"]
        program = adapter.to_program(qc, shots=64)
        branch = program["instructions"][-1]
        self.assertEqual((branch["mask"], branch["value"]), (0b1001, 0b1000))
        actual = adapter.simulate(qc, shots=64, seed=12)
        self.assertEqual(actual["execution_mode"], "trajectory")
        self.assertEqual(actual["counts"], {"1110": 64})
        # Aer get_counts() groups register bits and omits loose bits in this circuit.
        self.assertEqual({hex(int(word, 2)): count for word, count in actual["counts"].items()},
                         expected)

    def test_gate_noise_inside_a_taken_branch_and_legacy_branch(self):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(1, 1)
        with qc.if_test((qc.clbits[0], 0)):
            qc.x(0)
        qc.measure(0, 0)
        rules = {"x": [{"kind": "pauli", "operand": 0, "x": 1.0}]}
        self.assertEqual(adapter.simulate(qc, shots=16)["counts"], {"1": 16})
        self.assertEqual(adapter.simulate(qc, shots=16, gate_errors=rules)["counts"], {"0": 16})

        legacy = adapter.to_program(qc, shots=16)
        legacy["instructions"][0] = {"op": "if", "bit": 0, "value": False,
                                     "then_gates": [{"gate": "x", "target": 0}]}
        with_noise = adapter.attach_gate_noise(legacy, rules)
        self.assertEqual(legacy["instructions"][0]["op"], "if")
        self.assertEqual(adapter.run_program(with_noise)["counts"], {"0": 16})

    def test_break_inside_for_loop(self):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(1, 1)
        qc.h(0)
        with qc.for_loop(range(3)):
            qc.break_loop()
            qc.x(0)
        qc.measure(0, 0)
        program = adapter.to_program(qc, shots=32)
        self.assertEqual(program["instructions"][1]["iterations"][0]["instructions"][0], {"op": "break"})
        self.assertEqual(sum(adapter.run_program(program)["counts"].values()), 32)

    def test_qasm2_cli_defaults_to_shots_for_measurements(self):
        source = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[0];
measure q -> c;
"""
        with tempfile.TemporaryDirectory() as out:
            circuit = Path(out) / "example.qasm"
            circuit.write_text(source)
            command = [sys.executable, "-B", str(adapter.ROOT / "tools/qiskit_rust_adapter.py"),
                       str(circuit)]
            for flags, shots in ((["--shots", "64", "--seed", "71"], 64), (["--memory"], 1024)):
                result = subprocess.run(command + flags, capture_output=True, text=True, check=True)
                output = json.loads(result.stdout)
                self.assertEqual(output["counts"], {"01": shots})
                if "--memory" in flags:
                    self.assertEqual(output["memory"], ["01"] * shots)

            circuit.write_text(source.replace("measure q -> c;", ""))
            result = subprocess.run(command + ["--statevector"], capture_output=True, text=True, check=True)
            output = json.loads(result.stdout)
            self.assertNotIn("shots", output)
            self.assertEqual(output["results"]["final"][1], [1., 0.])

    def test_qasm2_register_condition(self):
        from qiskit import qasm2

        circuit = qasm2.loads('''OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[0];
measure q[0] -> c[1];
if(c==2) x q[1];
measure q[1] -> c[0];
''')
        self.assertEqual(adapter.simulate(circuit, shots=32)["counts"], {"11": 32})

    def test_noise_rules_require_executable_gate_names_and_operands(self):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(2)
        qc.swap(0, 1)
        program = adapter.to_program(qc)
        self.assertIn("cx", [step["gate"]["gate"] for step in program["instructions"]])
        with self.assertRaisesRegex(ValueError, "lowered Rust gates"):
            adapter.attach_gate_noise(program, {"swap": [{"kind": "pauli", "operand": 0}]})
        with self.assertRaisesRegex(ValueError, "operand outside gate"):
            adapter.attach_gate_noise(program, {"cx": [{"kind": "pauli", "operand": 2}]})

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_gate_and_readout_noise_track_aer_distributions(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, ReadoutError, amplitude_damping_error

        qc = QuantumCircuit(1, 1)
        qc.x(0)
        qc.measure(0, 0)
        noise = NoiseModel()
        noise.add_quantum_error(amplitude_damping_error(0.3), "x", [0])
        noise.add_readout_error(ReadoutError([[0.9, 0.1], [0.2, 0.8]]), [0])
        expected = AerSimulator(noise_model=noise, max_parallel_threads=1).run(
            qc, shots=15000, seed_simulator=5
        ).result().get_counts()
        actual = adapter.simulate(
            qc, shots=15000, seed=5,
            gate_errors={"x": [{"kind": "amplitude_damping", "operand": 0, "gamma": 0.3}]},
            readout_errors=[{"qubit": 0, "p_1_given_0": 0.1, "p_0_given_1": 0.2}],
        )
        self.assertEqual(actual["execution_mode"], "trajectory")
        self.assertLess(abs(actual["counts"]["1"] - expected["1"]) / 15000, 0.022)
        self.assertLess(abs(actual["counts"]["1"] / 15000 - 0.59), 0.02)

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_aer_noise_preserves_native_gate_labels(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import XGate
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, pauli_error

        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "x")
        aer = AerSimulator(method="statevector", noise_model=noise, max_parallel_threads=1)
        for label, expected in ((None, "0"), ("preparation", "1")):
            with self.subTest(label=label):
                circuit = QuantumCircuit(1, 1)
                circuit.append(XGate(label=label), [0])
                circuit.measure(0, 0)
                result = adapter.simulate(circuit, shots=8, noise_model=noise)
                self.assertEqual(result["counts"], {expected: 8})
                self.assertEqual(result["counts"], aer.run(circuit, shots=8).result().get_counts())

        with self.assertRaisesRegex(ValueError, "either gate_errors or an Aer noise_model"):
            adapter.simulate(circuit, shots=8, noise_model=noise,
                             gate_errors={"x": [{"kind": "pauli", "operand": 0, "x": 1.0}]})

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_initialize_with_imported_pair_noise_and_shared_shot_memory(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, pauli_error

        circuit = QuantumCircuit(3, 3)
        circuit.initialize(4, [2, 0, 1])
        circuit.cx(2, 0)
        circuit.measure(range(3), range(3))
        noise = NoiseModel()
        noise.add_quantum_error(pauli_error([("XX", 1.0)]), "cx", [2, 0])
        aer = AerSimulator(method="statevector", noise_model=noise, max_parallel_threads=1)
        expected = aer.run(circuit, shots=8, memory=True).result()
        actual = adapter.simulate(circuit, shots=8, memory=True, noise_model=noise,
                                  backend_options={"terminal_pauli_sampling": True})
        self.assertEqual(actual["execution_mode"], "terminal_pauli_sampling")
        self.assertEqual(actual["counts"], {"111": 8})
        self.assertEqual(actual["memory"], expected.get_memory())

    @unittest.skipUnless(HAS_AER, "requires Aer")
    def test_noisy_pauli_estimate_tracks_aer_without_measurements(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Pauli
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, amplitude_damping_error

        shots = 12000
        qc = QuantumCircuit(1)
        qc.x(0)
        aer_circuit = qc.copy()
        aer_circuit.save_expectation_value(Pauli("Z"), [0], label="z")
        model = NoiseModel()
        model.add_quantum_error(amplitude_damping_error(0.3), "x", [0])
        aer = AerSimulator(method="statevector", noise_model=model, max_parallel_threads=1)
        expected = aer.run(aer_circuit, shots=shots, seed_simulator=14).result().data(0)["z"]
        output = adapter.simulate(
            qc, shots=shots, seed=14, estimates=[{"label": "z", "terms": [{"pauli": "Z"}]}],
            gate_errors={"x": [{"kind": "amplitude_damping", "operand": 0, "gamma": 0.3}]},
        )
        estimate = output["estimates"]["z"]
        self.assertNotIn("counts", output)
        self.assertEqual(estimate["samples"], shots)
        self.assertAlmostEqual(estimate["standard_error"],
                               ((1 - estimate["mean"] ** 2) / (shots - 1)) ** 0.5, places=12)
        self.assertLess(abs(estimate["mean"] - expected), 0.04)
        self.assertLess(abs(estimate["mean"] - (-0.4)), 5 * estimate["standard_error"])


if __name__ == "__main__":
    unittest.main()
