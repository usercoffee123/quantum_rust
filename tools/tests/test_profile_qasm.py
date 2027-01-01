from contextlib import redirect_stdout
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_qasm as profile


class ProfileTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("qiskit_qasm3_import"), "requires OpenQASM 3")
    def test_examples_expand_to_expected_gate_counts(self):
        for n in (8, 16, 22, 24, 26, 28):
            for name, count in (("qaoa", 9 * n), ("rotations", 10 * n - 2)):
                path = profile.suite.ROOT / "examples/qasm" / f"{n:02}-{name}.qasm"
                circuit = profile.suite.load_qasm_circuit(path.read_text())
                self.assertEqual((circuit.num_qubits, circuit.size()), (n, count))

    def test_quota_and_host_admission(self):
        stats = dict(host_cpu_pct=10, quota=6.8, used_cores=5, throttled=0)
        self.assertIn("quota", profile.busy(stats, 2))
        self.assertIsNone(profile.busy(stats, 1))
        self.assertIn("host", profile.busy(dict(stats, host_cpu_pct=90)))
        self.assertIsNone(profile.busy(dict(stats, quota=None, used_cores=None), 2))

    @unittest.skipUnless(importlib.util.find_spec("psutil"), "requires psutil")
    def test_busy_case_is_skipped(self):
        with patch.object(profile.time, "sleep"), patch.object(profile, "sample", return_value={"throttled": 1}):
            row = {}
            self.assertIn("throttled", profile.Monitor(0).before({"workers": 2}, row))
            self.assertEqual(row["load"]["before"]["throttled"], 1)

    def test_throttling_keeps_diagnostics_but_hides_timings(self):
        monitor = profile.Monitor(0)
        monitor.baseline = {}
        monitor.start = None
        row = dict(status="passed", source_name="<test>.qasm", precision="f64", workers=2,
                   qubits=8, timings={"rust": {"median_seconds": 0.1}}, aer_over_kernel={"rust": {}})
        with patch.object(profile, "sample", return_value={"throttled": 2}):
            monitor.after(row)
        self.assertEqual(row["status"], "contended")
        self.assertNotIn("aer_over_kernel", row)
        self.assertIn("timings", row)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            monitor.checkpoint(directory, dict(configuration=dict(cpu="CPU", qiskit="2", aer="0"),
                                               results=[row]))
            self.assertIn("&lt;test&gt;", (directory / "comparison.html").read_text())
            with (directory / "comparison.csv").open() as stream:
                record = next(csv.DictReader(stream))
                self.assertEqual(record["rust_ms"], "")
                self.assertEqual(record["throttled_periods"], "2")

    @unittest.skipUnless(importlib.util.find_spec("qiskit"), "requires Qiskit")
    def test_thread_counts_expand_once_per_seed_and_case(self):
        with patch.object(profile.suite, "load_qasm_circuit") as load, \
                patch.object(profile.suite, "memory_check", return_value=None) as admit, \
                redirect_stdout(io.StringIO()):
            load.return_value.num_qubits = 8
            status = profile.main(["--dry-run", "--sizes", "8", "--threads", "4", "1", "4",
                                   "--seeds", "9", "10"])
        self.assertEqual(status, 0)
        self.assertEqual(load.call_count, 2)
        cases = [call.args[0] for call in admit.call_args_list]
        self.assertEqual([case["workers"] for case in cases], [1, 4] * 4)
        self.assertEqual(len({case["id"] for case in cases}), 8)
        self.assertEqual(len(list(profile.groups({"results": cases}))), 4)

    def test_skipped_baseline_cannot_be_replaced_by_a_faster_run(self):
        base = dict(status="skipped", source_name="sample.qasm", precision="f32", workers=1, qubits=8)
        timings = {name: dict(median_seconds=0.1, samples_seconds=[0.1]) for name in profile.ENGINES}
        run = dict(base, status="passed", workers=4, timings=timings)
        record = profile.csv_record(base, run)
        self.assertEqual(record["baseline_threads"], 1)
        self.assertEqual(record["rust_ms"], 100)
        self.assertIsNone(record["rust_speedup"])
        self.assertEqual(profile.csv_record(run, run)["rust_speedup"], 1)

    def test_phase_remainder_uses_matching_trials(self):
        row = dict(status="passed", timings={"rust": {"samples_seconds": [1, 2, 4]}},
                   native_compilation_timings={"rust": {"samples_seconds": [0.1, 0.1, 0.1]}},
                   native_execution_timings={"rust": {"samples_seconds": [0.8, 0.1, 3.8]}})
        self.assertAlmostEqual(profile.phases(row, "rust")["other"], 100)
        self.assertEqual(profile.phases(row, "qblas_simd"), {})

    def test_busier_parent_limits_cpu_even_when_child_has_lower_quota(self):
        before = {"job": (4, 0, 0), "parent": (8, 0, 2)}
        after = {"job": (4, 1_000_000, 0), "parent": (8, 7_000_000, 2)}
        stats = profile.cpu_usage(before, after, 1)
        self.assertEqual(stats, dict(quota=8, used_cores=7, throttled=0))
        self.assertIn("quota", profile.busy(dict(stats, host_cpu_pct=10), 2))
        after["job"] = (4, 1_000_000, 3)
        self.assertEqual(profile.cpu_usage(before, after, 1)["throttled"], 3)
        self.assertEqual(profile.cpu_usage({}, {}, 1), dict(quota=None, used_cores=None, throttled=None))
