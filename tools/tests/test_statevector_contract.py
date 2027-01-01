"""End-to-end checks for the general statevector execution paths."""

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qiskit_rust_runner import DEFAULT_BINARY

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


@unittest.skipUnless(HAS_QISKIT and DEFAULT_BINARY.is_file(), "requires Qiskit and a release worker")
class StatevectorContractTests(unittest.TestCase):
    def test_cli_probes_and_binary_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            circuit = root / "example.qasm"
            circuit.write_text('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; x q[0];')
            binary = root / "output.bin"
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "qiskit_rust_adapter.py"),
                       str(circuit), "--qasm-version", "3", "--precision", "f32"]
            estimate = json.loads(subprocess.check_output([*command, "--estimate-memory", "--amplitudes", "0", "1"]))
            self.assertEqual((estimate["dense_state_bytes"], estimate["final_query_budget_bytes"]), (32, 261))
            selected = json.loads(subprocess.check_output([*command, "--amplitudes", "3", "1", "0"]))
            self.assertEqual(selected["results"]["final"], [[0, 0], [1, 0], [0, 0]])
            exported = json.loads(subprocess.check_output([*command, "--statevector-output", str(binary)]))
            self.assertEqual(exported["results"]["final"]["byte_length"], 64)
            self.assertEqual(struct.unpack("<8d", binary.read_bytes()), (0, 0, 1, 0, 0, 0, 0, 0))
            repeat = subprocess.run([*command, "--statevector-output", str(binary)], capture_output=True, text=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertIn("requires a new file", repeat.stderr)

    def test_local_stores_and_nested_loop_exit(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr, types
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 2)
        counter = circuit.add_var("counter", expr.lift(0, types.Uint(8)))
        with circuit.for_loop(range(6)):
            circuit.store(counter, expr.add(counter, 1))
            with circuit.if_test(expr.equal(counter, 2)):
                circuit.continue_loop()
            circuit.x(0)
            with circuit.if_test(expr.equal(counter, 4)):
                circuit.break_loop()
        circuit.store(expr.index(circuit.cregs[0], 1), expr.equal(counter, 4))
        circuit.measure(0, 0)
        for branching in (False, True):
            result = RustBackend(shots=4, shot_branching=branching).run(circuit, memory=True).result()
            self.assertEqual(result.get_counts(), {"11": 4})
            self.assertEqual(result.get_memory(), ["11"] * 4)

    @unittest.skipUnless(HAS_AER, "requires Aer save instructions")
    def test_conditional_per_shot_saves_and_async_completion(self):
        from qiskit import QuantumCircuit
        import qiskit_aer  # noqa: F401 - Registers the save_statevector method.
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.save_statevector(label="branch", conditional=True, pershot=True)
        with RustBackend(shots=4) as backend:
            job = backend.run_async(circuit, timeout=15)
            result = job.result(timeout=20)
            self.assertEqual(result.job_id, job.job_id())
            self.assertEqual(result.get_counts(), {"1": 4})
            self.assertEqual([list(state.data) for state in result.data()["branch"]["0x1"]], [[0, 1]] * 4)
            self.assertEqual(backend.run(circuit).result().get_counts(), {"1": 4})

    @unittest.skipUnless(HAS_AER, "requires Aer save instructions")
    def test_sampled_averages_match_measurement_histogram(self):
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Pauli
        import qiskit_aer  # noqa: F401 - Registers the save methods.
        from qiskit_rust_backend import RustBackend

        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.save_probabilities(label="probs")
        circuit.save_density_matrix(label="mixed")
        circuit.save_expectation_value(Pauli("Z"), [0], label="by_word", conditional=True)
        circuit.save_amplitudes([0, 1], label="last", conditional=True)
        result = RustBackend(shots=128, seed_simulator=42, result_limit_bytes=4096).run(circuit).result()
        histogram = result.get_counts()
        probabilities = np.array([histogram["0"], histogram["1"]]) / 128
        np.testing.assert_allclose(result.data()["probs"], probabilities, atol=1e-14)
        np.testing.assert_allclose(result.data()["mixed"].data, np.diag(probabilities), atol=1e-14)
        self.assertEqual(result.data()["by_word"], {"0x0": 1.0, "0x1": -1.0})
        np.testing.assert_array_equal(result.data()["last"]["0x1"], [0, 1])

    def test_background_cancel_and_timeout_interrupt_only_the_job_worker(self):
        from concurrent.futures import CancelledError
        from qiskit.providers import JobStatus, JobTimeoutError
        from qiskit_rust_jobs import RustAsyncJob

        for timeout in (None, 0.1):
            with self.subTest(timeout=timeout):
                started = Event()
                stopped = Event()

                class Worker:
                    interrupt = stopped.set

                def execute(job):
                    with job.worker(Worker()):
                        started.set()
                        if not stopped.wait(3):
                            raise RuntimeError("worker was not interrupted")

                job = RustAsyncJob(None, "test", execute, timeout)
                self.assertTrue(started.wait(2))
                if timeout is None:
                    self.assertTrue(job.cancel())
                    with self.assertRaises(CancelledError):
                        job.result(timeout=3)
                    self.assertEqual(job.status(), JobStatus.CANCELLED)
                else:
                    with self.assertRaises(JobTimeoutError):
                        job.result(timeout=3)
                    self.assertEqual(job.status(), JobStatus.ERROR)
                self.assertTrue(stopped.wait(2))
