"""Exercise shared-worker isolation and classical register views through Qiskit."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import Event
import unittest
from unittest.mock import patch

from tools.qiskit_rust_runner import DEFAULT_BINARY


@unittest.skipUnless(find_spec("qiskit") is not None, "requires Qiskit")
class BackendRegisterTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_BINARY.is_file(), "requires the release Rust worker")
    def test_sampler_honors_reordered_overlapping_registers(self):
        from qiskit import ClassicalRegister, QuantumCircuit
        from qiskit.circuit import Clbit
        from qiskit.primitives import BackendSamplerV2

        from tools.qiskit_rust_backend import RustBackend

        a, b, c = Clbit(), Clbit(), Clbit()
        circuit = QuantumCircuit(3)
        circuit.add_bits([a, b, c])
        circuit.add_register(ClassicalRegister(name="reordered", bits=[c, a]))
        circuit.add_register(ClassicalRegister(name="overlap", bits=[b, c]))
        circuit.x(2)
        circuit.measure(range(3), range(3))

        backend = RustBackend(3)
        with backend:
            result = backend.run(circuit, shots=4, memory=True).result()
            sampled = BackendSamplerV2(backend=backend).run([circuit], shots=4).result()[0]
        self.assertEqual(result.get_memory(), ["100"] * 4)
        self.assertEqual(sampled.data.reordered.get_counts(), {"01": 4})
        self.assertEqual(sampled.data.overlap.get_counts(), {"10": 4})

    def test_context_managed_worker_serializes_overlapping_batches(self):
        from qiskit import QuantumCircuit

        from tools import qiskit_rust_backend

        first_entered, second_started, second_entered = Event(), Event(), Event()
        overlap = []

        class Worker:
            def __init__(self, **options):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def run_programs(self, programs):
                program, = programs
                has_x = program["instructions"][0]["op"] == "gate"
                if has_x:
                    first_entered.set()
                    if not second_started.wait(timeout=5):
                        raise AssertionError("the concurrent caller did not start")
                    overlap.append(second_entered.wait(timeout=0.25))
                else:
                    second_entered.set()
                return [{"counts": {"1" if has_x else "0": program["shots"]}}]

        first = QuantumCircuit(1, 1)
        first.x(0)
        first.measure(0, 0)
        second = QuantumCircuit(1, 1)
        second.measure(0, 0)
        backend = qiskit_rust_backend.RustBackend(1)

        def run_second():
            second_started.set()
            return backend.run(second, shots=4).result().get_counts()

        with patch.object(qiskit_rust_backend, "RustRunner", Worker):
            with backend, ThreadPoolExecutor(max_workers=2) as pool:
                one = pool.submit(lambda: backend.run(first, shots=4).result().get_counts())
                self.assertTrue(first_entered.wait(timeout=5))
                zero = pool.submit(run_second)
                self.assertEqual(one.result(timeout=5), {"1": 4})
                self.assertEqual(zero.result(timeout=5), {"0": 4})
        self.assertEqual(overlap, [False])
