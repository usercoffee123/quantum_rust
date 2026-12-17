"""Parity checks for Aer-facing RustBackend operations."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_adapter import UnsupportedInstruction, to_program
from qiskit_rust_backend import RustBackend
from qiskit_rust_runner import RustRequestError, RustRunner
from qiskit_rust_saves import pack_statevector_saves


class AerFacingTests(unittest.TestCase):
    def test_dictionary_saves_match_aer_keys_ordering_and_zero_threshold(self):
        circuit = QuantumCircuit(3)
        circuit.global_phase = math.pi / 2 + 0.001
        circuit.x(2)
        circuit.ry(0.1, 0)
        circuit.save_statevector_dict(label="amplitudes")
        circuit.save_probabilities_dict([2, 0], label="marginal")

        with RustBackend() as backend:
            circuit = transpile(circuit, backend, optimization_level=0)
            for threshold in (0.01, 0.0):
                expected = AerSimulator(max_parallel_threads=1, zero_threshold=threshold).run(
                    circuit, shots=1,
                ).result()
                actual = backend.run(circuit, shots=1, zero_threshold=threshold).result()
                for label in ("amplitudes", "marginal"):
                    a, e = actual.data()[label], expected.data()[label]
                    self.assertEqual(a.keys(), e.keys())
                    np.testing.assert_allclose(list(a.values()), list(e.values()), atol=1e-14)
                self.assertEqual(actual.results[0].metadata["result_types"],
                                 expected.results[0].metadata["result_types"])

    def test_saves_keep_position_order_and_qiskit_result_types(self):
        circuit = QuantumCircuit(3, 3)
        circuit.global_phase = 0.25
        circuit.h(0)
        circuit.ry(0.23, 2)
        circuit.save_statevector()
        circuit.cx(0, 1)
        circuit.x(2)
        circuit.save_amplitudes([4, 3, 1, 7], label="probes")
        circuit.save_probabilities([2, 0], label="swapped")
        circuit.measure_all(add_bits=False)

        expected = AerSimulator(max_parallel_threads=1).run(circuit, shots=12).result()
        with RustBackend(num_qubits=3) as backend:
            actual = backend.run(transpile(circuit, backend), shots=12).result()
        self.assertTrue(actual.success, actual.status)
        np.testing.assert_allclose(actual.get_statevector().data, expected.get_statevector().data)
        np.testing.assert_allclose(actual.data()["probes"], expected.data()["probes"])
        np.testing.assert_allclose(actual.data()["swapped"], expected.data()["swapped"])
        self.assertEqual(sum(actual.get_counts().values()), 12)
        self.assertEqual(actual.results[0].metadata["result_types"], {
            "statevector": "save_statevector", "probes": "save_amplitudes",
            "swapped": "save_probabilities",
        })

    def test_selected_amplitude_probabilities_match_aer(self):
        circuit = QuantumCircuit(3, 3)
        circuit.h(0)
        circuit.ry(0.23, 2)
        circuit.cx(0, 1)
        probes = [7, 0, 3, 3, 4, 2]
        circuit.save_amplitudes_squared(probes, label="before")
        circuit.x(2)
        circuit.save_amplitudes_squared(probes, label="after")
        circuit.measure_all(add_bits=False)

        for method in ("statevector", "density_matrix", "automatic"):
            with self.subTest(method=method), RustBackend(method=method) as backend:
                expected = AerSimulator(method=method, max_parallel_threads=1).run(
                    circuit, shots=5, zero_threshold=0.5,
                ).result()
                actual = backend.run(
                    transpile(circuit, backend, optimization_level=0), shots=5, zero_threshold=0.5,
                ).result()
                self.assertTrue(actual.success, actual.status)
                for label in ("before", "after"):
                    values = actual.data()[label]
                    self.assertIsInstance(values, np.ndarray)
                    self.assertEqual(values.dtype, np.float64)
                    np.testing.assert_allclose(values, expected.data()[label], atol=1e-14)
                for key in ("result_types", "result_subtypes"):
                    self.assertEqual(actual.results[0].metadata[key], expected.results[0].metadata[key])

    def test_duplicate_snapshot_label_fails_only_its_experiment(self):
        valid = QuantumCircuit(2)
        valid.h(0)
        valid.save_amplitudes_squared([1], label="shared")
        invalid = valid.copy()
        invalid.save_probabilities(label="shared")
        with RustBackend() as backend:
            result = backend.run([invalid, valid], shots=1).result()
        self.assertFalse(result.success)
        self.assertFalse(result.results[0].success)
        self.assertIn("labels must be nonempty and unique", result.results[0].status)
        self.assertTrue(result.results[1].success)
        np.testing.assert_allclose(result.data(1)["shared"], [0.5])

    def test_selected_amplitude_probabilities_from_noisy_density_matrix(self):
        from qiskit_aer.noise import NoiseModel, amplitude_damping_error

        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(amplitude_damping_error(0.125), "x")
        circuit = QuantumCircuit(2)
        circuit.x(1)
        circuit.save_amplitudes_squared([3, 2, 0, 2])
        expected = AerSimulator(method="density_matrix", max_parallel_threads=1,
                                noise_model=noise).run(circuit, shots=6).result()
        with RustBackend(method="density_matrix", noise_model=noise) as backend:
            actual = backend.run(circuit, shots=6).result()
        self.assertTrue(actual.success, actual.status)
        np.testing.assert_allclose(actual.data()["amplitudes_squared"],
                                   expected.data()["amplitudes_squared"], atol=1e-14)

    def test_ideal_and_collapsed_state_saves(self):
        ideal = QuantumCircuit(1)
        ideal.x(0)
        ideal.save_statevector()
        dynamic = QuantumCircuit(1, 1)
        dynamic.x(0)
        dynamic.measure(0, 0)
        dynamic.save_statevector()
        with RustBackend(num_qubits=1) as backend:
            results = backend.run([ideal, dynamic], shots=1).result()
        self.assertTrue(results.success, results.status)
        for i in range(2):
            np.testing.assert_allclose(results.get_statevector(i).data, [0, 1])
        self.assertEqual(results.get_counts(1), {"1": 1})

    def test_packed_statevectors_preserve_precision_phase_and_budget(self):
        circuit = QuantumCircuit(8)
        circuit.global_phase = 0.37
        for qubit in range(circuit.num_qubits):
            circuit.ry(0.23 + qubit * 0.025, qubit)
            circuit.rz(-0.19, qubit)
        circuit.cx(0, 7)
        circuit.save_statevector()

        with RustRunner() as runner, RustBackend(num_qubits=8) as backend:
            for precision in ("f16", "f32", "f64"):
                with self.subTest(precision=precision):
                    plain = runner.run_program(to_program(circuit, precision=precision))
                    pairs = np.asarray(plain["snapshots"]["statevector"], dtype=np.float64)
                    actual = backend.run(circuit, precision=precision, shots=1).result()
                    state = actual.get_statevector()
                    self.assertEqual(state.dims(), (2,) * 8)
                    self.assertTrue(state.data.flags.writeable)
                    np.testing.assert_array_equal(state.data, pairs.view(np.complex128).ravel())

            limited = to_program(circuit, backend_options={"result_limit_bytes": 5600})
            with self.assertRaisesRegex(RustRequestError, "result_limit_bytes"):
                runner.run_program(limited)
            pack_statevector_saves(limited)
            packed = runner.run_program(limited)["snapshots"]["statevector"]
            self.assertEqual(packed["encoding"], "complex_f64_le_base64")
            self.assertEqual(len(packed["data"]), 5464)
            limited["result_limit_bytes"] = 5500
            with self.assertRaisesRegex(RustRequestError, "result_limit_bytes"):
                runner.run_program(limited)

    def test_binary_snapshots_keep_batch_order_and_use_raw_result_budget(self):
        circuit = QuantumCircuit(12)
        circuit.x(0)
        circuit.save_statevector(label="z_first")
        circuit.x(11)
        circuit.save_statevector(label="a_second")
        fixed = QuantumCircuit(1, 1)
        fixed.x(0)
        fixed.measure(0, 0)

        with RustBackend(num_qubits=12) as backend:
            result = backend.run([circuit, fixed], shots=1, backend_options={
                "result_limit_bytes": 132_000,
            }).result()
            rejected = backend.run(circuit, shots=1, backend_options={
                "result_limit_bytes": 130_000,
            }).result()
            self.assertFalse(rejected.success)
            self.assertIn("result_limit_bytes", rejected.results[0].status)
            self.assertEqual(backend.run(fixed, shots=1).result().get_counts(), {"1": 1})

        self.assertTrue(result.success)
        self.assertEqual(result.get_counts(1), {"1": 1})
        for label, index in [("z_first", 1), ("a_second", 2049)]:
            state = result.data(0)[label].data
            self.assertTrue(state.flags.writeable)
            np.testing.assert_array_equal(np.flatnonzero(state), [index])
            self.assertEqual(state[index], 1)

    def test_pershot_save_is_rejected(self):
        circuit = QuantumCircuit(1)
        circuit.save_statevector(pershot=True)
        with self.assertRaisesRegex(UnsupportedInstruction, "result subtype"):
            RustBackend(num_qubits=1).run(circuit)

    def test_parameter_binds_reuses_native_plan_and_preserves_batch_order(self):
        angle, phase = Parameter("angle"), Parameter("phase")
        circuit = QuantumCircuit(2, 2, name="bound")
        circuit.global_phase = 0.5 * phase
        circuit.ry(0.5 * angle + 0.25, 0)
        circuit.cx(0, 1)
        circuit.rz(phase + 0.2, 1)
        circuit.save_statevector()
        circuit.measure(range(2), range(2))
        fixed = QuantumCircuit(1, 1, name="fixed")
        fixed.x(0)
        fixed.measure(0, 0)
        inputs = [circuit, fixed, circuit]
        binds = [
            {angle: [-0.5, 2 * math.pi - 0.5], phase: [0.2, 0.7]}, {},
            {angle: [-0.5], phase: [0.3]},
        ]

        with RustBackend(num_qubits=2, precision="double", max_parallel_threads=1) as backend:
            prepared = backend.run(inputs, parameter_binds=binds, shots=8,
                                   seed_simulator=42, memory=True).result()
            separate = backend.run(inputs, parameter_binds=binds, shots=8, seed_simulator=42,
                                   runtime_parameter_bind_enable=False, memory=True).result()
        aer = AerSimulator(max_parallel_threads=1).run(
            inputs, parameter_binds=binds, shots=8, seed_simulator=42, memory=True
        ).result()
        references = [
            circuit.assign_parameters({angle: binds[group][angle][row],
                                       phase: binds[group][phase][row]})
            for group, row in ((0, 0), (0, 1), (2, 0))
        ]
        # Aer 0.17.2 omits symbolic global phases when directly binding a
        # batch. Independently bound circuits retain the intended phase.
        exact = AerSimulator(max_parallel_threads=1).run(references, shots=1).result()
        self.assertTrue(prepared.success, [experiment.status for experiment in prepared.results])
        self.assertEqual(prepared.get_counts(), aer.get_counts())
        self.assertEqual(prepared.get_counts(), separate.get_counts())
        self.assertEqual([experiment.seed_simulator for experiment in prepared.results],
                         [experiment.seed_simulator for experiment in aer.results])
        self.assertEqual([experiment.header["name"] for experiment in prepared.results],
                         ["bound", "bound", "fixed", "bound"])
        for reference, position in enumerate((0, 1, 3)):
            self.assertTrue(prepared.results[position].metadata["prepared_parameter_bind"])
            np.testing.assert_allclose(prepared.get_statevector(position).data,
                                       exact.get_statevector(reference).data, atol=1e-12)
            self.assertEqual(prepared.get_memory(position), separate.get_memory(position))
        self.assertNotIn("prepared_parameter_bind", prepared.results[2].metadata)

    def test_parameter_binds_validates_shape_and_lowers_phase_gate(self):
        angle = Parameter("angle")
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.p(angle, 0)
        circuit.h(0)
        circuit.measure(0, 0)

        with RustBackend(num_qubits=1) as backend:
            with self.assertRaisesRegex(ValueError, "all circuit parameters"):
                backend.run(circuit, parameter_binds=[{}])
            with self.assertRaisesRegex(ValueError, "finite"):
                backend.run(circuit, parameter_binds=[{angle: [float("inf")]}])
            with self.assertRaisesRegex(ValueError, "one dictionary"):
                backend.run(circuit, parameter_binds=[{}, {}])
            result = backend.run(circuit, parameter_binds=[{angle: [0.0, math.pi]}],
                                 precision="single", max_parallel_threads=1,
                                 device="CPU", fusion_enable=False, shots=4).result()
        self.assertEqual(result.get_counts(), [{"0": 4}, {"1": 4}])
        self.assertTrue(all(experiment.metadata["prepared_parameter_bind"]
                            for experiment in result.results))

    def test_symbolic_decomposition_preserves_saves_and_global_phase(self):
        from qiskit.quantum_info import SparsePauliOp, Statevector

        angle = Parameter("angle")
        circuit = QuantumCircuit(3, 2)
        circuit.global_phase = 0.2 + 0.7 * angle
        circuit.h(2)
        circuit.ry(0.31, 0)
        circuit.rzz(2 * angle, 2, 0)
        circuit.p(angle / 3, 2)
        state_circuit = circuit.copy()
        circuit.save_statevector(label="first")
        circuit.save_expectation_value(SparsePauliOp("XIZ"), [0, 1, 2], label="energy")
        circuit.rx(angle, 1)
        circuit.rzz(-angle, 0, 1)
        circuit.save_statevector(label="second")
        circuit.measure([2, 0], [0, 1])
        values = [0.12, -0.63, 1.04]

        with RustBackend(num_qubits=3) as backend:
            options = dict(parameter_binds=[{angle: values}], shots=11,
                           memory=True, seed_simulator=51)
            prepared = backend.run(circuit, **options).result()
            separate = backend.run(circuit, runtime_parameter_bind_enable=False, **options).result()
        self.assertTrue(prepared.success, [experiment.status for experiment in prepared.results])
        for i, value in enumerate(values):
            reference = Statevector.from_instruction(state_circuit.assign_parameters({angle: value}))
            self.assertTrue(prepared.results[i].metadata["prepared_parameter_bind"])
            np.testing.assert_allclose(prepared.data(i)["first"].data, reference.data, atol=1e-12)
            np.testing.assert_allclose(prepared.data(i)["second"].data,
                                       separate.data(i)["second"].data, atol=1e-12)
            self.assertAlmostEqual(prepared.data(i)["energy"],
                                   reference.expectation_value(SparsePauliOp("XIZ")).real)
            self.assertEqual(prepared.get_memory(i), separate.get_memory(i))
