"""BackendV2 transpilation, results, and backend primitive integration."""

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

    def test_dynamic_transpilation_and_partial_batch_failure(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.exceptions import QiskitError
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
            result = backend.run(
                [small, feedback, small], shots=7, backend_options={"memory_limit_bytes": 32},
            ).result()
            self.assertFalse(result.success)
            self.assertEqual(result.get_counts(0), {"1": 7})
            self.assertEqual(result.get_counts(2), {"1": 7})
            with self.assertRaisesRegex(QiskitError, "memory limit"):
                result.get_counts(1)
            self.assertEqual(backend.run(small, shots=8).result().get_counts(), {"1": 8})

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
