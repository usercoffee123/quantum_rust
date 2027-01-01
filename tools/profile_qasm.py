"""Profile OpenQASM 3 files on native Rust, QBLAS SIMD and Qiskit Aer CPU."""
import argparse
import csv
from html import escape
from pathlib import Path
from statistics import median
import time

import benchmark_statevector as suite


def cpu_snapshot(root=Path("/sys/fs/cgroup")):
    """Read Linux cgroup v2 counters when visible, otherwise use host telemetry."""
    try:
        limit, period = (root / "cpu.max").read_text().split()
        stats = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
        return (None if limit == "max" else int(limit) / int(period),
                int(stats["usage_usec"]), int(stats.get("nr_throttled", 0)))
    except (OSError, KeyError, ValueError):
        return None, None, None


def sample(start):
    import psutil
    then, (_, usage, throttled) = start
    now = time.monotonic()
    quota, current, count = cpu_snapshot()
    headroom = suite.cgroup_available()
    free = psutil.virtual_memory().available
    return dict(host_cpu_pct=psutil.cpu_percent(), quota=quota,
                used_cores=None if usage is None or current is None else
                round((current - usage) / (now - then) / 1e6, 3),
                throttled=None if count is None or throttled is None else count - throttled,
                available_mib=min(free, headroom if headroom is not None else free) // suite.MIB)


def busy(stats, threads=0):
    if stats["throttled"]:
        return "CPU quota throttled"
    if stats["host_cpu_pct"] >= 80:
        return "host CPU at least 80% busy"
    if threads and stats["quota"] is not None and stats["used_cores"] is not None:
        if stats["quota"] - stats["used_cores"] < threads:
            return f"under {threads} CPU cores free in quota"
    return None


ENGINES = ("rust", "qblas_simd", "aer")
LABELS = ("Rust", "Rust SIMD", "Aer")


def groups(report):
    """Compare only identical inputs and precisions, including when a baseline was skipped."""
    by_case = {}
    for row in report["results"]:
        key = (row["source_name"], row["precision"], row.get("seed"))
        by_case.setdefault(key, []).append(row)
    for rows in by_case.values():
        yield sorted(rows, key=lambda r: r["workers"])


def speedups(baseline, row):
    if baseline["status"] != "passed" or row["status"] != "passed":
        return {}
    return {k: baseline["timings"][k]["median_seconds"] / row["timings"][k]["median_seconds"]
            for k in ENGINES}


def phases(row, engine):
    """Use paired samples to account for the remainder of each request."""
    if row["status"] != "passed":
        return {}
    plan = row.get("native_compilation_timings", {}).get(engine, {}).get("samples_seconds")
    run = row.get("native_execution_timings", {}).get(engine, {}).get("samples_seconds")
    total = row["timings"][engine]["samples_seconds"]
    if not plan or not run or len(plan) != len(total) or len(run) != len(total):
        return {}
    other = [t - p - r for t, p, r in zip(total, plan, run)]
    return {name: 1000 * median(values) for name, values in
            (("compile", plan), ("execute", run), ("other", other))}


def write_chart(directory, report):
    config = report["configuration"]
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenQASM 3 · CPU scaling</title>
<style>
body{max-width:940px;margin:3rem auto;padding:0 1rem;background:#f5f7fa;color:#17283f;
font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 .6rem}h2{font-size:1.15rem;overflow-wrap:anywhere}
article{background:white;border:1px solid #d5deeb;border-radius:12px;padding:1rem;margin:1rem 0;break-inside:avoid}
p,small,summary{color:#455875}section{display:grid;grid-template-columns:6rem 1fr 7rem 4rem;align-items:center;margin:.3rem 0}
i{display:block;height:14px;border-radius:3px}b,span{text-align:right}
h3{margin:.75rem 0 .25rem;border-top:1px solid #d5deeb;padding-top:.45rem;font-size:1rem}
summary{cursor:pointer}table{width:100%;text-align:right;font-size:.9rem}th:first-child{text-align:left}
</style><main><h1>OpenQASM 3 · CPU scaling</h1>
<p>Median request time in milliseconds. Shorter bars are faster. All thread counts for a circuit share a scale.
The right column compares each engine with its own lowest requested thread count. Above 1× is faster.
QASM import and shared transpilation are excluded.</p>''',
             f'<small>{escape(config["cpu"])} · Qiskit {escape(config["qiskit"])} · '
             f'Aer {escape(config["aer"])}</small>']
    for rows in groups(report):
        base = rows[0]
        parts.append(f'<article><h2>{escape(base["source_name"])} · {base["qubits"]} qubits · '
                     f'{base["precision"].upper()}</h2>')
        valid = [r for r in rows if r["status"] == "passed"]
        if valid:
            first = valid[0]
            trials = len(first["timings"]["rust"]["samples_seconds"])
            longest = max(t["median_seconds"] for r in valid for t in r["timings"].values())
            parts.append(f'<p>{trials} trials · {first["gate_count"]} gates · '
                         f'{escape(first["validation_scope"])} · baseline {base["workers"]}T</p>')
        for row in rows:
            parts.append(f'<h3>{row["workers"]}T</h3>')
            if row["status"] != "passed":
                parts.append(f'<p>{escape(suite.outcome_label(row))}</p>')
                continue
            scale = speedups(base, row)
            details = []
            for key, title, color in zip(ENGINES, LABELS, ("#007669", "#365bb7", "#b65120")):
                duration = row["timings"][key]["median_seconds"]
                if key == "qblas_simd" and row["metadata"][key]["kernel_backend"] == "scalar":
                    title = "Rust scalar"
                factor = f"{scale[key]:.2f}×" if scale else "—"
                parts.append(f'<section>{title}<i style="width:{100 * duration / longest:.3f}%;'
                             f'background:{color}"></i><b>{1000 * duration:.3f} ms</b><span>{factor}</span></section>')
                if key != "aer" and (values := phases(row, key)):
                    cells = "".join(f"<td>{value:.4f}</td>" for value in values.values())
                    details.append(f"<tr><th>{title}</th>{cells}</tr>")
            if details:
                parts.extend(['<details><summary>Rust request breakdown (ms)</summary><table>'
                              '<tr><th>Backend</th><th>Compile</th><th>Execute</th><th>Other</th></tr>',
                              *details, '</table><small>Other includes allocation, transport and Python work. '
                              'Phase medians may not sum to the request median.</small></details>'])
        parts.append('</article>')
    (directory / "comparison.html").write_text("\n".join(parts) + "</main></html>", encoding="utf-8")


class Monitor:
    def __init__(self, wait):
        self.wait = wait

    def before(self, case, row):
        import psutil
        deadline = time.monotonic() + self.wait
        while True:
            psutil.cpu_percent()
            start = time.monotonic(), cpu_snapshot()
            time.sleep(1)
            self.baseline = sample(start)
            row["load"] = dict(before=self.baseline)
            reason = busy(self.baseline, case["workers"])
            if not reason:
                self.start = time.monotonic(), cpu_snapshot()
                return None
            if time.monotonic() >= deadline:
                return reason
            print(f"    Waiting for capacity ({reason})", flush=True)

    def after(self, row):
        during = sample(self.start)
        row["load"] = dict(before=self.baseline, during=during)
        reason = busy(during)
        if reason and row["status"] == "passed":
            row.update(status="contended", reason=reason)
            row.pop("aer_over_kernel", None)
            row.pop("aer_over_rust", None)

    def checkpoint(self, directory, report):
        if len(report["results"]) == 1:
            print(f"Chart  {directory / 'comparison.html'}", flush=True)
        write_chart(directory, report)
        with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file", "qubits", "precision", "threads", "trials", "gates", "depth",
                             "state_MiB", "rust_ms", "simd_ms", "aer_ms", "paired_aer_over_rust",
                             "paired_aer_over_simd", "kernel", "pre_used_cores", "quota_cores",
                             "during_host_cpu_pct", "throttled_periods", "validation", "status", "reason",
                             "baseline_threads", *[f"{k}_speedup" for k in ENGINES],
                             *[f"{k}_{phase}_ms" for k in ENGINES[:2] for phase in ("compile", "execute", "other")]])
            for base, row in ((rows[0], row) for rows in groups(report) for row in rows):
                scale = speedups(base, row)
                valid = row["status"] == "passed"
                timings = row.get("timings", {}) if valid else {}
                ratios = row.get("aer_over_kernel", {}) if valid else {}
                load = row.get("load", {})
                pre, during = load.get("before", {}), load.get("during", {})
                writer.writerow([
                    row["source_name"], row["qubits"], row["precision"], row["workers"],
                    len(timings.get("rust", {}).get("samples_seconds", [])),
                    row.get("gate_count"), row.get("circuit_depth"), suite.state_bytes(row) / suite.MIB,
                    *[round(timings[k]["median_seconds"] * 1000, 6) if k in timings else None
                      for k in ("rust", "qblas_simd", "aer")],
                    *[ratios.get(k, {}).get("median") for k in ("rust", "qblas_simd")],
                    row.get("metadata", {}).get("qblas_simd", {}).get("kernel_backend"),
                    pre.get("used_cores"), pre.get("quota"), during.get("host_cpu_pct"),
                    during.get("throttled"), row.get("validation_scope"), row["status"], row.get("reason"),
                    base["workers"], *[scale.get(k) for k in ENGINES],
                    *[values.get(phase) for values in (phases(row, k) for k in ENGINES[:2])
                      for phase in ("compile", "execute", "other")]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="./compare qasm")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--sizes", nargs="+", type=int, choices=(8, 16, 22, 24, 26, 28),
                        help="Bundled widths (default 8 16 22)")
    inputs.add_argument("--all-sizes", action="store_true", help="Run all bundled circuits through 28 qubits")
    inputs.add_argument("--qasm", nargs="+", type=Path, help="Files or directories")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4],
                        help="Matched CPU thread counts (default 1 2 4)")
    parser.add_argument("--trials", type=int, default=6, help="Rounded up to a multiple of three")
    parser.add_argument("--precisions", nargs="+", choices=("f32", "f64"), default=["f64"])
    parser.add_argument("--wait", type=int, default=10, help="Seconds to wait for CPU capacity per case")
    parser.add_argument("--max-state-gib", type=float, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--binary", type=Path, help="Use an existing release worker instead of building")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and memory without timing")
    args = parser.parse_args(argv)
    if args.wait < 0:
        parser.error("--wait must be nonnegative")
    if min(args.threads) < 1:
        parser.error("thread counts must be positive")
    sizes = None if args.all_sizes else (args.sizes or [8, 16, 22])
    files = []
    if not args.qasm:
        for path in sorted((suite.ROOT / "examples/qasm").glob("*.qasm")):
            if sizes is None or int(path.name.split("-")[0]) in sizes:
                files.append(path)
    for path in args.qasm or []:
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in (".qasm", ".qasm3")
                       and p.is_file()) if path.is_dir() else [path]
        if not found:
            parser.error(f"no QASM files in {path}")
        files.extend(found)
    if len(set(p.name for p in files)) != len(files):
        parser.error("use distinct filenames so report rows identify each input")
    options = ["practitioner", "--threads", str(args.threads[0]), "--trials", str(args.trials),
               "--precisions", *args.precisions, "--max-state-gib", str(args.max_state_gib),
               "--strict", "--qasm", *[str(p.resolve()) for p in files]]
    if args.output:
        options.extend(["--output", str(args.output)])
    if args.binary:
        options.extend(["--binary", str(args.binary)])
    if args.dry_run:
        options.append("--dry-run")
    return suite.main(options, monitor=Monitor(args.wait), qasm_threads=sorted(set(args.threads)))


if __name__ == "__main__":
    raise SystemExit(main())
