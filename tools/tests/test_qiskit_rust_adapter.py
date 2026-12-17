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


@unittest.skipUnless(HAS_QISKIT and HAVE_RUST, "requires Qiskit and a release statevector binary")
class QiskitRustAdapterTests(unittest.TestCase):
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

    def test_reject_unsupported_control_flow_by_position(self):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(1, 1)
        qc.h(0)
        with qc.for_loop(range(1)):
            qc.break_loop()
        with self.assertRaisesRegex(adapter.UnsupportedInstruction, "instruction 1 .*for_loop.*break_loop"):
            adapter.to_program(qc, shots=1)

    def test_qasm2_cli_returns_seeded_counts(self):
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
            result = subprocess.run(
                [sys.executable, "-B", str(adapter.ROOT / "tools/qiskit_rust_adapter.py"),
                 str(circuit), "--shots", "64", "--seed", "71"],
                capture_output=True, text=True, check=True,
            )
        self.assertEqual(json.loads(result.stdout)["counts"], {"01": 64})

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
