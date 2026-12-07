"""Verify the completed one-thread run and generate its timing report and CSV."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parent
data = json.loads((out / "results.json").read_text())
workloads = json.loads((out / "workloads.json").read_text())
assert data["complete"] and data["matched_threads_complete"]
assert data["qubits"] == 26 and data["threads"] == data["repetitions"] == 1
assert list(data["cases"]) == list(workloads) and len(workloads) == 29
assert hashlib.sha256(json.dumps(workloads, sort_keys=True).encode()).hexdigest() == data["workload_sha256"]

rows, checks = [], []
for name, case in data["cases"].items():
    workload = workloads[name]
    assert case["gates"] == len(workload["gates"])
    assert case["fusion"] == workload["fusion"] == (not name.startswith("micro-"))
    runs = case["runs"]
    assert set(runs) == {"Rust-f64-1t", "Rust-f32-1t", "Aer-f64", "Aer-f32"}
    row = dict(circuit=name, gates=case["gates"], fusion=case["fusion"])
    for precision in ("f64", "f32"):
        rust = runs[f"Rust-{precision}-1t"]
        aer = runs[f"Aer-{precision}"]
        assert rust["metadata"]["threads"] == aer["metadata"]["parallel_state_update"] == 1
        assert rust["metadata"]["precision"] == precision
        assert aer["metadata"]["required_memory_mb"] == (1024 if precision == "f64" else 512)
        assert aer["metadata"]["method"] == "statevector" and aer["metadata"]["device"] == "CPU"
        for value in (rust, aer):
            assert value["metadata"]["num_qubits"] == 26
            assert math.isfinite(value["seconds"]) and value["seconds"] > 0
            assert len(value["probes"]) == len(workload["probe_indices"])
            assert all(len(probe) == 2 and all(map(math.isfinite, probe)) for probe in value["probes"])
        checks.append((name, f"Aer-{precision}", aer["vs_rust_f64_1t"]))
        if precision == "f32":
            checks.append((name, "Rust-f32-1t", rust["vs_rust_f64_1t"]))
        row.update({f"rust_{precision}_s": rust["seconds"], f"aer_{precision}_s": aer["seconds"],
                    f"speedup_{precision}": aer["seconds"] / rust["seconds"]})
    rows.append(row)

failures = [(name, engine) for name, engine, check in checks if not check["passed"]]
wins = sum(row[f"speedup_{p}"] > 1 for row in rows for p in ("f64", "f32"))
lines = ["# 26-qubit single-thread Rust vs Qiskit Aer", "",
         f"Rust was faster in **{wins}/{2 * len(rows)}** matched comparisons across all 29 circuits.",
         "", "| Precision | Rust faster | Median speedup | Range | Total Rust | Total Aer |",
         "|---|---:|---:|---:|---:|---:|"]
for precision in ("f64", "f32"):
    speedup = f"speedup_{precision}"
    ratios = [row[speedup] for row in rows]
    rust_total = sum(row[f"rust_{precision}_s"] for row in rows)
    aer_total = sum(row[f"aer_{precision}_s"] for row in rows)
    lines.append(f"| FP{precision[1:]} | {sum(r > 1 for r in ratios)}/29 | {median(ratios):.2f}× | "
                 f"{min(ratios):.2f}–{max(ratios):.2f}× | {rust_total:.2f} s | {aer_total:.2f} s |")
lines += [
    "", "Speedup is Aer wall time divided by Rust wall time. Values above 1 favor Rust. Totals sum the 29 per-circuit times.",
    "", "## Method", "",
    f"Qiskit {data['qiskit']}, Qiskit Aer {data['aer']}, and the current Rust checkout built in release mode without experimental features "
    f"on {data['platform']}. The checkout had local Rust changes, and the raw results record the base commit, "
    "Rust source diff hash, and release binary hash.",
    "", "The benchmark ran the exact 29 workloads from the earlier 26-qubit suite, including 17 circuits and 12 phase microbenchmarks. "
    "Both backends ran the same ordered gates and amplitude probes at matching precision. Fusion was off for the 12 microbenchmarks "
    "and on elsewhere. Each of the 116 measurements starts with a fresh state. Backend order rotates across circuits. "
    "Circuit construction and Rust process startup are outside the timer. Rust request processing and Aer job handling are included. "
    "These are single measurements, not repeated-trial averages.",
    "", "Rust reported one thread and Aer reported one state-update worker in every measurement.",
    "", f"{len(checks) - len(failures)}/{len(checks)} comparisons passed sampled-amplitude checks against Rust FP64 using the repository's "
    "precision-specific tolerances. The checks do not cover the full state vector."
]
if failures:
    lines += ["", "Failed checks — " + ", ".join(f"{name} ({engine})" for name, engine in failures) + "."]
lines += ["", "## Where Aer was faster", ""]
for precision in ("f64", "f32"):
    losses = [row["circuit"] for row in rows if row[f"speedup_{precision}"] < 1]
    lines.append(f"- **FP{precision[1:]}** — " + (", ".join(f"`{name}`" for name in losses) or "None") + ".")
slowest, precision = min(((row, p) for row in rows for p in ("f64", "f32")),
                         key=lambda item: item[0][f"speedup_{item[1]}"])
if slowest[f"speedup_{precision}"] < 1:
    lines += ["", f"Aer's largest lead was on FP{precision[1:]} `{slowest['circuit']}`, "
              f"at {slowest[f'aer_{precision}_s']:.2f} s versus Rust's {slowest[f'rust_{precision}_s']:.2f} s."]
lines += ["", "## Full timings", "",
          "| Circuit | Gates | Rust FP64 (s) | Aer FP64 (s) | FP64 speedup | Rust FP32 (s) | Aer FP32 (s) | FP32 speedup |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['circuit']} | {r['gates']} | {r['rust_f64_s']:.3f} | {r['aer_f64_s']:.3f} | "
                 f"{r['speedup_f64']:.2f}× | {r['rust_f32_s']:.3f} | {r['aer_f32_s']:.3f} | {r['speedup_f32']:.2f}× |")
lines += ["", "## Reproduce", "", "From the repository root:", "", "```sh",
          "cargo build --release --bin statevector --offline",
          ".venv-rebuild/bin/python benchmark-results/general-cpu/26q-single-thread-rust-aer/run.py --resume",
          ".venv-rebuild/bin/python benchmark-results/general-cpu/26q-single-thread-rust-aer/report.py",
          "```", "", "The runner checks the build and workload metadata before resuming. To run from scratch, use a fresh output directory at the same folder depth.",
          "", "[CSV](results.csv) · [Raw results](results.json) · [Exact workloads](workloads.json) · [Runner](run.py) · [Run log](run.log)"]
(out / "REPORT.md").write_text("\n".join(lines) + "\n")
with (out / "results.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("\n".join(lines[:20]))
