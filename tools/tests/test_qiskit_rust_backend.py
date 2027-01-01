"""BackendV2 transpilation, results, and backend primitive integration."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_runner import DEFAULT_BINARY

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


@unittest.skipUnless(HAS_QISKIT and DEFAULT_BINARY.exists(), "requires Qiskit and release binary")
class RustBackendTests(unittest.TestCase):
    def test_async_and_failed_requests_leave_the_shared_worker_and_defaults_intact(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        with RustBackend(shots=5, seed_simulator=123, fusion=True) as backend:
            shared = backend._runner
            job = backend.run_async(circuit, shots=7, fusion=False)
            with self.assertRaisesRegex(ValueError, "shots"):
                backend.run(circuit, shots=0)
            self.assertEqual(backend.run(circuit).result().get_counts(), {"1": 5})
            self.assertEqual(job.result().get_counts(), {"1": 7})
            self.assertIs(shared, backend._runner)
            self.assertTrue(backend.options.backend_options["fusion"])

    def test_two_qubit_matrix_transport_preserves_operand_order_and_counts(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(3, 3)
        matrix = np.eye(4, dtype=complex)[:, [1, 3, 0, 2]]
        matrix[:, 0] *= 1j
        circuit.unitary(matrix, [2, 0])
        circuit.measure(range(3), range(3))
        with RustBackend(method="statevector", seed_simulator=4367) as backend:
            result = backend.run(circuit, shots=17, memory=True).result()
            self.assertTrue(backend._runner.supports_packed_unitary2())
            self.assertEqual(result.data()["counts"], {"0x4": 17})
            self.assertEqual(result.get_counts(), {"100": 17})
            self.assertEqual(result.get_memory(), ["100"] * 17)

    def test_transpile_and_batch_report_standard_job_counts_and_memory(self):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
        from qiskit.circuit import Parameter
        from qiskit.providers import BackendV2, JobStatus, JobV1
        from qiskit.result import Result
        from qiskit_rust_backend import RustBackend

        q = QuantumRegister(2, "q")
        a, b = ClassicalRegister(1, "a"), ClassicalRegister(1, "b")
        circuit = QuantumCircuit(q, a, b)
        theta = Parameter("theta")
        circuit.rx(theta, 0)
        circuit.swap(0, 1)
        circuit.measure(0, a)
        circuit.measure(1, b)
        backend = RustBackend(3, seed_simulator=42)
        self.assertIsInstance(backend, BackendV2)
        self.assertIn("if_else", backend.target.operation_names)
        self.assertTrue(backend.target.instruction_supported("rx", (2,), parameters=[0.42]))
        compiled = transpile(circuit, backend, optimization_level=0)
        self.assertTrue(set(compiled.count_ops()) <= backend.target.operation_names)
        first = compiled.assign_parameters([0])
        second = compiled.assign_parameters([3.141592653589793])
        with backend:
            job = backend.run([first, second], shots=17, memory=True)
            self.assertIsInstance(job, JobV1)
            self.assertIs(job.backend(), backend)
            self.assertEqual(job.status(), JobStatus.DONE)
            result = job.result()
            self.assertIsInstance(result, Result)
            self.assertEqual(result.job_id, job.job_id())
            self.assertEqual(result.get_counts(), [{"0 0": 17}, {"1 0": 17}])
            self.assertEqual(result.get_memory(second), ["1 0"] * 17)
            self.assertEqual(result.data(1)["memory"], ["0x2"] * 17)
            self.assertEqual(backend.run(first, shots=5).result().get_counts(), {"0 0": 5})
        self.assertEqual(backend.options.shots, 1024)

    def test_transpiles_ideal_delays(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit_rust_backend import RustBackend

        with RustBackend(num_qubits=1) as backend:
            for duration, unit in ((1, "dt"), (1e-6, "s")):
                with self.subTest(unit=unit):
                    circuit = QuantumCircuit(1, 1)
                    circuit.x(0)
                    circuit.delay(duration, 0, unit=unit)
                    circuit.measure(0, 0)
                    compiled = transpile(circuit, backend, optimization_level=0)
                    delay = next(item.operation for item in compiled.data if item.operation.name == "delay")
                    self.assertEqual((delay.duration, delay.unit), (duration, unit))
                    self.assertEqual(backend.run(compiled, shots=8).result().get_counts(), {"1": 8})

    def test_dynamic_transpilation_and_partial_batch_failure(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.exceptions import QiskitError
        from qiskit.providers import JobStatus
        from qiskit_rust_backend import RustBackend

        feedback = QuantumCircuit(2, 2)
        feedback.x(0)
        feedback.measure(0, 0)
        with feedback.if_test((feedback.clbits[0], True)):
            feedback.x(1)
        feedback.measure(1, 1)
        small = QuantumCircuit(1, 1)
        small.x(0)
        small.measure(0, 0)
        with RustBackend(2) as backend:
            feedback = transpile(feedback, backend, optimization_level=0)
            self.assertEqual(backend.run(feedback, shots=8).result().get_counts(), {"11": 8})
            job = backend.run(
                [small, feedback, small], shots=7, backend_options={"memory_limit_bytes": 32},
            )
            self.assertEqual(job.status(), JobStatus.ERROR)
            self.assertFalse(job.cancel())
            result = job.result(timeout=0)
            self.assertFalse(result.success)
            self.assertEqual(result.job_id, job.job_id())
            self.assertEqual(result.get_counts(0), {"1": 7})
            self.assertEqual(result.get_counts(2), {"1": 7})
            with self.assertRaisesRegex(QiskitError, "memory limit"):
                result.get_counts(1)
            rejected = result.results[1]
            self.assertEqual(rejected.metadata["requested_method"], "statevector")
            self.assertEqual(rejected.metadata["error"], {
                "stage": "execution", "message": rejected.status,
            })
            following = backend.run(small, shots=8)
            self.assertEqual(following.status(), JobStatus.DONE)
            self.assertNotEqual(following.job_id(), job.job_id())
            self.assertEqual(following.result().get_counts(), {"1": 8})

    def test_experiment_seeds_and_method_metadata_for_batch_and_single_runs(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with RustBackend(precision="single") as backend:
            batch = backend.run([circuit, circuit], method="statevector", seed_simulator=5,
                                shots=8, memory=True).result()
            replay = backend.run(circuit, method="statevector", seed_simulator=2118,
                                 shots=8, memory=True).result()

        self.assertEqual([experiment.seed_simulator for experiment in batch.results], [5, 2118])
        self.assertEqual(batch.get_memory(1), replay.get_memory())
        for experiment in batch.results:
            self.assertEqual(experiment.shots, 8)
            metadata = experiment.metadata
            self.assertEqual(metadata["requested_method"], "statevector")
            self.assertEqual(metadata["selected_method"], "statevector")
            self.assertEqual(metadata["precision"], "f32")
            self.assertGreater(metadata["state_bytes"], 0)
            self.assertGreaterEqual(metadata["compilation_seconds"], 0)
            self.assertGreaterEqual(metadata["execution_seconds"], 0)

    def test_option_errors_name_the_fields_and_aliases_preserve_configured_budget(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        with self.assertRaisesRegex(AttributeError, "invalid_top_level"):
            RustBackend(invalid_top_level=True)
        with self.assertRaisesRegex(ValueError, "invalid_nested"):
            RustBackend(backend_options={"invalid_nested": True})

        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        with RustBackend(method="statevector", backend_options={"memory_limit_bytes": 1}) as backend:
            with self.assertRaisesRegex(ValueError, "invalid_nested"):
                backend.set_options(backend_options={"invalid_nested": True})
            with self.assertRaisesRegex(ValueError, "invalid_top_level"):
                backend.run(circuit, invalid_top_level=True)
            with self.assertRaisesRegex(ValueError, "invalid_nested"):
                backend.run(circuit, backend_options={"invalid_nested": True})
            with self.assertRaisesRegex(ValueError, "meas_level=2"):
                backend.run(circuit, meas_level=1)
            backend.set_options(fusion_enable=False)
            self.assertEqual(backend.options.backend_options, {
                "memory_limit_bytes": 1, "fusion": False,
            })
            self.assertFalse(backend.run(circuit, shots=3).result().success)
            result = backend.run(circuit, shots=3, max_memory_mb=0, meas_level=2).result()
            self.assertEqual(result.get_counts(), {"1": 3})
            self.assertEqual(backend.options.backend_options["memory_limit_bytes"], 1)

    def test_direct_executor_options_merge_with_legacy_backend_options(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        nested = {"workspace_limit_bytes": 1024}
        with RustBackend(method="statevector", memory_limit_bytes=1, backend_options=nested) as backend:
            backend.set_options(fusion=False)
            self.assertEqual(backend.options.backend_options, {
                "workspace_limit_bytes": 1024, "memory_limit_bytes": 1, "fusion": False,
            })
            allowed = backend.run(circuit, shots=3, memory_limit_bytes=64).result()
            self.assertEqual(allowed.get_counts(), {"1": 3})
            self.assertFalse(backend.run(circuit, shots=3).result().success)
            with self.assertRaisesRegex(ValueError, "conflicting values for fusion"):
                backend.set_options(fusion=True, fusion_enable=False)
            with self.assertRaisesRegex(ValueError, "conflicting values for memory_limit_bytes"):
                backend.run(circuit, memory_limit_bytes=64, backend_options={"memory_limit_bytes": 1})
        self.assertEqual(nested, {"workspace_limit_bytes": 1024})

    def test_memory_limited_parameter_sweep_compacts_idle_wires(self):
        from math import pi

        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit_rust_backend import RustBackend

        angle = Parameter("angle")
        circuit = QuantumCircuit(12, 2)
        circuit.ry(angle, 0)
        circuit.cx(0, 11)
        circuit.measure([0, 11], [0, 1])
        with RustBackend(shots=16, seed_simulator=42, memory_limit_bytes=64) as backend:
            result = backend.run(circuit, parameter_binds=[{angle: [0.0, pi]}]).result()
        self.assertTrue(result.success, result.status)
        self.assertEqual(result.get_counts(), [{"00": 16}, {"11": 16}])
        for row in result.results:
            self.assertEqual(row.metadata["state_bytes"], 64)
            self.assertTrue(row.metadata["prepared_parameter_bind"])

    @unittest.skipUnless(HAS_AER, "requires Aer for the reference sampler")
    def test_measurement_reuse_and_nonconsecutive_classical_writes_match_aer(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_rust_backend import RustBackend

        for mid_circuit in (False, True):
            circuit = QuantumCircuit(3, 6)
            circuit.x([0, 2])
            circuit.measure(0, 5)
            if mid_circuit:
                circuit.x(0)
            circuit.measure(0, 0)
            circuit.measure(0, 3)
            circuit.measure(1, 5)
            circuit.measure(2, 4)
            label = "010000" if mid_circuit else "011001"
            shots = 7
            with self.subTest(mid_circuit=mid_circuit):
                aer = AerSimulator(method="statevector", max_parallel_threads=1)
                expected = aer.run(circuit, shots=shots, memory=True).result()
                actual = RustBackend().run(circuit, shots=shots, memory=True).result()
                self.assertEqual(actual.get_counts(), {label: shots})
                self.assertEqual(actual.get_memory(), [label] * shots)
                self.assertEqual(actual.data(0), expected.data(0))

    def test_repeated_measurements_share_a_collapsed_value_per_shot(self):
        from qiskit import QuantumCircuit
        from qiskit_rust_backend import RustBackend

        terminal = QuantumCircuit(1, 5)
        terminal.h(0)
        terminal.measure(0, 0)
        mid = terminal.copy()
        mid.x(0)
        for circuit in (terminal, mid):
            circuit.measure(0, 3)
            circuit.measure(0, 4)

        results = RustBackend().run([terminal, mid], shots=32, memory=True, seed_simulator=42).result()
        for i, expected in enumerate(({"00000", "11001"}, {"00001", "11000"})):
            memory = results.get_memory(i)
            self.assertEqual(set(memory), expected)
            self.assertEqual(Counter(memory), results.get_counts(i))

    @unittest.skipUnless(HAS_AER, "requires Aer for the reference primitives")
    def test_backend_primitives_broadcast_with_bit_and_observable_layouts(self):
        import numpy as np
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
        from qiskit.circuit import Parameter
        from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer import AerSimulator
        from qiskit_rust_backend import RustBackend

        q = QuantumRegister(2, "q")
        a, b = ClassicalRegister(1, "a"), ClassicalRegister(1, "b")
        measured = QuantumCircuit(q, a, b)
        theta = Parameter("theta")
        measured.ry(theta, 0)
        measured.cx(0, 1)
        measured.x(1)
        ideal = measured.copy()
        measured.measure(q[0], b)
        measured.measure(q[1], a)
        bindings = [[0], [np.pi]]
        with RustBackend(4) as backend:
            aer = AerSimulator(method="statevector", max_parallel_threads=1)
            measured, ideal = transpile(
                [measured, ideal], backend, initial_layout=[3, 1], optimization_level=0,
            )
            observables = [[SparsePauliOp(pauli).apply_layout(ideal.layout)]
                           for pauli in ("IZ", "ZZ")]
            samples = []
            estimates = []
            for engine in (backend, aer):
                sample = BackendSamplerV2(backend=engine, options={"seed_simulator": 42}).run(
                    [(measured, bindings)], shots=17,
                ).result()[0]
                samples.append([sample.data.a.get_counts(i) for i in range(2)])
                self.assertEqual([sample.data.b.get_counts(i) for i in range(2)], [{"0": 17}, {"1": 17}])
                estimate = BackendEstimatorV2(backend=engine, options={"seed_simulator": 42}).run(
                    [(ideal, observables, bindings)], precision=0.125,
                ).result()[0]
                estimates.append(estimate.data.evs)
                np.testing.assert_array_equal(estimate.data.stds, np.zeros((2, 2)))
        self.assertEqual(samples, [[{"1": 17}, {"0": 17}]] * 2)
        for values in estimates:
            np.testing.assert_array_equal(values, [[1, -1], [-1, -1]])
