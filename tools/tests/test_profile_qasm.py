import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_qasm as profile


class ProfileTests(unittest.TestCase):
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
