"""Fixture reproducibility and admission checks for the large circuit suite."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_statevector as suite
import practitioner_workloads as workloads


HAVE_QASM = importlib.util.find_spec("qiskit_qasm3_import") is not None
RELEASE_BINARY = suite.ROOT / "target/release/statevector"


class PractitionerWorkloadTests(unittest.TestCase):
    def test_layer_sweeps_append_exact_gates_at_odd_and_even_widths(self):
        for width in (5, 24, 25):
            for family in (name for name in workloads.FAMILIES if name != "random_su4"):
                with self.subTest(width=width, family=family):
                    short = workloads.gate_list(width, family, 2, 77)
                    long = workloads.gate_list(width, family, 4, 77)
                    self.assertGreater(len(long), len(short))
                    self.assertEqual(long[:len(short)], short)
                    self.assertEqual(json.loads(json.dumps(long, allow_nan=False)), long)
                    for gate in long:
                        pair = [gate[key] for key in ("control", "target") if key in gate]
                        wires = gate.get("targets", pair)
                        self.assertEqual(len(wires), len(set(wires)))
                        self.assertTrue(all(0 <= wire < width for wire in wires))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy for SU(4) fixtures")
    def test_random_su4_layers_keep_disjoint_ordered_pairs_and_unitaries(self):
        import numpy as np

        width, layers, seed = 7, 3, 77
        gates = workloads.gate_list(width, "random_su4", layers, seed)
        self.assertEqual(gates, workloads.gate_list(width, "random_su4", layers, seed))
        self.assertEqual(gates[:width // 2], workloads.gate_list(width, "random_su4", 1, seed))
        self.assertNotEqual(gates, workloads.gate_list(width, "random_su4", layers, seed + 1))
        self.assertEqual(len(gates), layers * (width // 2))
        self.assertTrue(any(a > b for a, b in (gate["targets"] for gate in gates)))
        for start in range(0, len(gates), width // 2):
            layer = gates[start:start + width // 2]
            wires = [wire for gate in layer for wire in gate["targets"]]
            self.assertEqual(len(set(wires)), width - 1)
            self.assertTrue(all(0 <= wire < width for wire in wires))
            for gate in layer:
                entries = np.asarray(gate["matrix"])
                matrix = entries[..., 0] + 1j * entries[..., 1]
                np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-12, rtol=0)
                np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-12, rtol=0)

    def test_probes_cover_complements_and_ising_neel_anchors(self):
        width, count = 9, 32
        probes = workloads.validation_probes(width, "maxcut_qaoa", 17, count)
        self.assertEqual(len(probes), count)
        self.assertEqual(probes, sorted(set(probes)))
        self.assertEqual(probes, workloads.validation_probes(width, "maxcut_qaoa", 17, count))
        mask = (1 << width) - 1
        self.assertEqual(set(probes), {mask ^ probe for probe in probes})
        self.assertTrue({0, mask} <= set(probes))

        ising = workloads.validation_probes(width, "ising_quench", 17, count)
        self.assertEqual(len(ising), count)
        self.assertEqual(ising, sorted(set(ising)))
        self.assertTrue(all(0 <= probe <= mask for probe in ising))
        neel = sum(1 << wire for wire in (1, 3, 5, 7))
        self.assertTrue({neel, *(neel ^ (1 << wire) for wire in range(width))} <= set(ising))

    def test_fixture_hash_depends_on_circuit_and_ignores_runtime_options(self):
        first = suite.case_spec(25, "f32", 2, "maxcut_qaoa", 3, 101, 1, 3)
        second = dict(first, precision="f64", workers=4)
        deeper = dict(first, depth=4)
        for case in (first, second, deeper):
            suite.materialize(case)
        self.assertEqual(first["circuit_sha256"], second["circuit_sha256"])
        self.assertNotEqual(first["circuit_sha256"], deeper["circuit_sha256"])
        self.assertEqual(sum(gate["gate"] == "rzz" for gate in first["gates"]), 3 * (25 + 25 // 2))


class PractitionerSuiteTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "requires the shell launcher")
    def test_metal_launcher_rejects_linux_before_starting_python(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uname = root / "uname"
            uname.write_text("#!/bin/sh\nprintf '%s\\n' Linux\n")
            uname.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}",
                       QISKIT_BENCH_PYTHON=str(root / "missing-python"))
            result = subprocess.run([str(suite.ROOT / "compare"), "metal"],
                                    env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Metal requires macOS", result.stderr)
        self.assertIn("./compare three-minute", result.stderr)

    def test_macos_swap_counter_uses_swapouts_in_native_page_sizes(self):
        stats = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                 "Pageouts: 22618.\n"
                 "Swapouts: 356.\n")
        with mock.patch.object(suite.sys, "platform", "darwin"), \
                mock.patch.object(suite.subprocess, "check_output", return_value=stats):
            self.assertEqual(suite.macos_swap_out_bytes(), 356 * 16384)

    def test_nested_linux_cgroup_uses_tightest_remaining_limit(self):
        files = {
            "/proc/self/cgroup": "0::/runner/job\n",
            "/sys/fs/cgroup/memory.max": "max\n",
            "/sys/fs/cgroup/runner/memory.max": "1000\n",
            "/sys/fs/cgroup/runner/memory.current": "800\n",
            "/sys/fs/cgroup/runner/job/memory.max": "500\n",
            "/sys/fs/cgroup/runner/job/memory.current": "100\n",
        }

        def read(path):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]

        with mock.patch.object(suite.sys, "platform", "linux"), \
                mock.patch.object(Path, "read_text", autospec=True, side_effect=read):
            self.assertEqual(suite.cgroup_available(), 200)

    def test_dry_run_plans_the_width_layer_cross_product_without_building(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dry"
            stdout = io.StringIO()
            with mock.patch.object(suite, "memory_check", return_value=None) as admission, \
                 mock.patch.object(suite, "materialize", side_effect=AssertionError("must not build a tape")), \
                 mock.patch.object(suite, "run_worker", side_effect=AssertionError("must not start a worker")), \
                 redirect_stdout(stdout):
                status = suite.main(["--practitioner", "--qubits", "24", "26", "--layers", "2", "4",
                                     "--dry-run", "--output", str(output)])
            self.assertEqual(status, 0)
            self.assertFalse(output.exists())
        cases = [call.args[0] for call in admission.call_args_list]
        expected = {(width, layers, family) for width in (24, 26) for layers in (2, 4)
                    for family in workloads.FAMILIES}
        self.assertEqual(len(cases), len(expected))
        self.assertEqual({(case["qubits"], case["depth"], case["family"]) for case in cases}, expected)
        self.assertTrue(all("gates" not in case and case["precision"] == "f32" for case in cases))

    def test_trial_statistics_ignore_warmups_and_pair_by_trial(self):
        case = suite.case_spec(8, "f32", 1, "qasm3", None, 123, 1, 3)
        times = {"rust": iter([999, 2, 1, 4]), "aer": iter([999, 4, 8, 4])}

        def execute(samples, query):
            seconds = next(samples)
            return query, seconds, {"execution_seconds": seconds / 2}

        with mock.patch.object(suite, "accuracy", return_value={"passed": True}) as check:
            result = suite.run_trials(case, times, execute, "query", "expected")
        self.assertEqual(check.call_count, 8)
        self.assertEqual(result["timings"]["rust"]["samples_seconds"], [2, 1, 4])
        self.assertEqual(result["aer_over_rust"]["samples"], [2, 8, 1])
        self.assertEqual(result["native_execution_timings"]["rust"]["samples_seconds"], [1, 0.5, 2])
        self.assertEqual(result["native_compilation_timings"], {})
        self.assertEqual([trial["measured"] for trial in result["trial_order"]], [False, True, True, True])

    def test_failed_probe_aborts_before_measuring_more_trials(self):
        case = suite.case_spec(8, "f32", 1, "qasm3", None, 123, 1, 3)
        execute = mock.Mock(return_value=([0], 1, {}))
        with mock.patch.object(suite, "accuracy", return_value={"passed": False}), \
                self.assertRaisesRegex(RuntimeError, "timed amplitude probes failed"):
            suite.run_trials(case, {"rust": None, "aer": None}, execute, None, [1])
        execute.assert_called_once()

    def test_memory_cap_also_applies_to_the_30_qubit_validation_case(self):
        with mock.patch.object(suite, "memory_check", return_value=None) as admit, redirect_stdout(io.StringIO()):
            suite.main(["--quick", "--qubits", "30", "--threads", "1", "2", "--max-state-gib", "1",
                        "--dry-run"])
        cases = [call.args[0] for call in admit.call_args_list]
        self.assertEqual([case["workers"] for case in cases if case["family"] == "analytic_ring"], [1, 2])
        self.assertTrue(all(case["max_state_bytes"] == 1 << 30 for case in cases))

    def test_thread_sweep_preserves_the_workload_and_separates_replay_files(self):
        with mock.patch.object(suite, "memory_check", return_value=None) as admit, redirect_stdout(io.StringIO()):
            suite.main(["practitioner", "--threads", "2", "1", "2", "--circuits", "ising", "--dry-run"])
        cases = [call.args[0] for call in admit.call_args_list]
        self.assertEqual([case["workers"] for case in cases], [1, 2])
        self.assertNotEqual(cases[0]["id"], cases[1]["id"])
        for case in cases:
            suite.materialize(case)
        self.assertEqual(cases[0]["circuit_sha256"], cases[1]["circuit_sha256"])

    def test_practitioner_command_presets_and_overrides(self):
        scenarios = [
            (["practitioner"], (24,), (2,), workloads.FAMILIES, 4, 3),
            (["practitioner", "--preset", "smoke"], (12,), (1, 3), workloads.FAMILIES, 2, 3),
            (["practitioner", "--preset", "sweep"], (24, 26, 28), (4, 12), workloads.FAMILIES, 4, 12),
            (["--practitioner"], (24, 26, 28), (4, 12), workloads.FAMILIES, 4, 12),
            (["practitioner", "--qubits", "16", "--layers", "5", "--circuits", "maxcut", "random_su4",
              "--threads", "1", "--trials", "4", "--preset", "smoke"],
             (16,), (5,), ("maxcut_qaoa", "random_su4"), 1, 6),
        ]
        for options, widths, layers, families, workers, trials in scenarios:
            with self.subTest(options=options):
                stdout = io.StringIO()
                with mock.patch.object(suite, "memory_check", return_value=None) as admission, redirect_stdout(stdout):
                    self.assertEqual(suite.main([*options, "--dry-run"]), 0)
                cases = [call.args[0] for call in admission.call_args_list]
                expected = {(width, layer, family, workers, trials) for width in widths
                            for layer in layers for family in families}
                self.assertEqual(len(cases), len(expected))
                self.assertEqual({(case["qubits"], case["depth"], case["family"],
                                   case["workers"], case["repetitions"]) for case in cases}, expected)
                if options[0] == "practitioner":
                    self.assertIn(f"MaxCut QAOA | {widths[0]} qubits | {layers[0]} layer", stdout.getvalue())
                    self.assertIn(f"| {trials} trials | ready", stdout.getvalue())

    def test_three_minute_preset_reproduces_the_four_calibrated_cases(self):
        with mock.patch.object(suite, "memory_check", return_value=None) as admission, redirect_stdout(io.StringIO()):
            self.assertEqual(suite.main(["three-minute", "--dry-run"]), 0)
        cases = [call.args[0] for call in admission.call_args_list]
        self.assertEqual([case["id"] for case in cases], [
            "26q-f32-maxcut_qaoa-4d-101",
            "26q-f32-ising_quench-4d-101",
            "26q-f32-hardware_vqe-9d-101",
            "26q-f32-random_su4-7d-101",
        ])
        self.assertTrue(all((case["workers"], case["warmups"], case["repetitions"]) == (4, 1, 12) for case in cases))

    @unittest.skipUnless(HAVE_QASM, "requires Qiskit's OpenQASM 3 importer")
    def test_qasm_preview_uses_file_width_and_rejects_dynamic_circuits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.qasm"
            path.write_text('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0];')
            command = ["practitioner", "--qasm", str(path), "--dry-run"]
            stdout = io.StringIO()
            with mock.patch.object(suite, "memory_check", return_value=None) as admission, redirect_stdout(stdout):
                self.assertEqual(suite.main(command), 0)
            self.assertEqual(admission.call_count, 1)
            self.assertEqual(admission.call_args.args[0]["qubits"], 2)
            self.assertIn("example.qasm | 2 qubits", stdout.getvalue())

            path.write_text('OPENQASM 3.0; include "stdgates.inc"; qubit q; bit c; c = measure q; x q;')
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                suite.main(command)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("require unitary circuits", stderr.getvalue())

    @unittest.skipUnless(HAVE_QASM and RELEASE_BINARY.is_file() and importlib.util.find_spec("qiskit_aer"),
                         "requires the OpenQASM 3 importer, Aer, and a release simulator")
    def test_qasm_sparse_circuit_saves_replayable_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, output = root / "sparse.qasm", root / "results"
            path.write_text("""OPENQASM 3.0;
include "stdgates.inc";
gate flip a, b { x a; x b; }
qubit[17] q;
bit[17] c;
flip q[16], q[1];
c = measure q;
""")
            with redirect_stdout(io.StringIO()):
                suite.main(["practitioner", "--qasm", str(path), "--threads", "1",
                            "--binary", str(RELEASE_BINARY), "--output", str(output)])
            report = json.loads((output / "results.json").read_text())
            row, = report["results"]
            self.assertIn(row["status"], ("passed", "swapped"), row)
            self.assertIn((1 << 16) + 2, row["timed_indices"])
            self.assertTrue(all(check["passed"] for check in row["checks"].values()))
            self.assertIn("sparse.qasm | 17", (output / "REPORT.md").read_text())

            job = output / "cases" / f"{row['id']}.json"
            replay_path = root / "replay.json"
            path.unlink()
            subprocess.run([sys.executable, suite.__file__, "--worker", str(job), str(replay_path)],
                           capture_output=True, check=True)
            replay = json.loads(replay_path.read_text())
            self.assertIn(replay["status"], ("passed", "swapped"), replay)
            self.assertEqual(replay["circuit_sha256"], row["circuit_sha256"])
            self.assertEqual(replay["timed_indices"], row["timed_indices"])

    def test_memory_skip_never_builds_tapes_and_is_written_to_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, binary = root / "results", root / "worker"
            binary.touch()
            memory = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=16 << 30))
            with mock.patch.dict(sys.modules, {"psutil": memory}), \
                 mock.patch.object(suite, "version", return_value="mock"), \
                 mock.patch.object(suite, "materialize", side_effect=AssertionError("must not build a tape")), \
                 mock.patch.object(suite, "run_worker", side_effect=AssertionError("must not start a worker")), \
                 redirect_stdout(io.StringIO()):
                status = suite.main(["--practitioner", "--qubits", "28", "--layers", "2", "--strict",
                                     "--max-state-gib", "1", "--binary", str(binary), "--output", str(output)])
            self.assertEqual(status, 1)
            report = json.loads((output / "results.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["results"]), len(workloads.FAMILIES))
            self.assertTrue(all(row["status"] == "skipped" and "state cap" in row["reason"]
                                for row in report["results"]))
            outcomes = list((output / "cases").iterdir())
            self.assertEqual(len(outcomes), len(workloads.FAMILIES))
            self.assertTrue(all(path.name.endswith(".result.json") for path in outcomes))


if __name__ == "__main__":
    unittest.main()
