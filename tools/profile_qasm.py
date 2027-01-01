"""Profile OpenQASM 3 files on native Rust, QBLAS SIMD and Qiskit Aer CPU."""
import argparse
import csv
from html import escape
from pathlib import Path
from statistics import median
import time

import benchmark_statevector as suite


def cpu_snapshot():
    """Capture each visible cgroup v2 quota and its own counters together."""
    groups = {}
    for directory in suite.cgroup_directories():
        try:
            limit, period = (directory / "cpu.max").read_text().split()
            stats = dict(line.split() for line in (directory / "cpu.stat").read_text().splitlines())
            quota = None if limit == "max" else int(limit) / int(period)
            groups[directory] = (quota, int(stats["usage_usec"]), int(stats.get("nr_throttled", 0)))
        except (OSError, KeyError, ValueError, ZeroDivisionError):
            continue
    return groups


def cpu_usage(before, after, elapsed):
    """Use the least remaining capacity, including work in sibling groups."""
    quota = used = throttled = None
    least_free = float("inf")
    for group, (limit, current, count) in after.items():
        if group not in before:
            continue
        _, initial, prior_count = before[group]
        cores = (current - initial) / elapsed / 1e6
        free = float("inf") if limit is None else limit - cores
        if used is None or free < least_free:
            quota, used, least_free = limit, round(cores, 3), free
        # A parent can report the same throttling event as its child.
        throttled = max(throttled or 0, count - prior_count)
    return dict(quota=quota, used_cores=used, throttled=throttled)


def sample(start):
    import psutil

    then, before = start
    usage = cpu_usage(before, cpu_snapshot(), time.monotonic() - then)
    return dict(usage, host_cpu_pct=psutil.cpu_percent(), available_mib=suite.available_memory() // suite.MIB)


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
SIZES = (8, 16, 22, 24, 26, 28)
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
    total = row.get("timings", {}).get(engine, {}).get("samples_seconds", [])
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
        seed = f' · seed {base["seed"]}' if "seed" in base else ""
        parts.append(f'<article><h2>{escape(base["source_name"])} · {base["qubits"]} qubits · '
                     f'{base["precision"].upper()}{seed}</h2>')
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
        last_reason = None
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
            if reason != last_reason:
                print(f"    Waiting for capacity ({reason})", flush=True)
                last_reason = reason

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
        write_csv(directory, report)


def csv_record(base, row):
    valid = row["status"] == "passed"
    timings = row.get("timings", {}) if valid else {}
    ratios = row.get("aer_over_kernel", {}) if valid else {}
    load = row.get("load", {})
    pre, during = load.get("before", {}), load.get("during", {})
    record = dict(file=row["source_name"], qubits=row["qubits"], precision=row["precision"],
                  seed=row.get("seed"), threads=row["workers"],
                  trials=len(timings.get("rust", {}).get("samples_seconds", [])),
                  gates=row.get("gate_count"), depth=row.get("circuit_depth"),
                  state_MiB=suite.state_bytes(row) / suite.MIB)
    for engine, name in zip(ENGINES, ("rust_ms", "simd_ms", "aer_ms")):
        record[name] = round(timings[engine]["median_seconds"] * 1000, 6) if engine in timings else None
    record.update(paired_aer_over_rust=ratios.get("rust", {}).get("median"),
                  paired_aer_over_simd=ratios.get("qblas_simd", {}).get("median"),
                  kernel=row.get("metadata", {}).get("qblas_simd", {}).get("kernel_backend"),
                  pre_used_cores=pre.get("used_cores"), quota_cores=pre.get("quota"),
                  during_host_cpu_pct=during.get("host_cpu_pct"), throttled_periods=during.get("throttled"),
                  validation=row.get("validation_scope"), status=row["status"], reason=row.get("reason"),
                  baseline_threads=base["workers"])
    scale = speedups(base, row)
    for engine in ENGINES:
        record[f"{engine}_speedup"] = scale.get(engine)
    for engine in ("rust", "qblas_simd"):
        values = phases(row, engine)
        for phase in ("compile", "execute", "other"):
            record[f"{engine}_{phase}_ms"] = values.get(phase)
    return record


def write_csv(directory, report):
    records = [csv_record(rows[0], row) for rows in groups(report) for row in rows]
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def input_files(parser, args):
    if not args.qasm:
        sizes = SIZES if args.all_sizes else sorted(set(args.sizes or SIZES[:3]))
        return [suite.ROOT / "examples/qasm" / f"{n:02}-{family}.qasm"
                for n in sizes for family in ("qaoa", "rotations")]

    files = []
    for path in args.qasm:
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.suffix.lower() in (".qasm", ".qasm3") and p.is_file())
            if not found:
                parser.error(f"no QASM files in {path}")
            files.extend(found)
        else:
            files.append(path)
    if len(set(p.name for p in files)) != len(files):
        parser.error("use distinct filenames so report rows identify each input")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="./compare qasm",
                                     epilog="Defaults are 1, 2 and 4 threads, 6 trials, FP64 and 4 GiB per state.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--sizes", nargs="+", type=int, choices=SIZES,
                        help="Bundled widths (default 8 16 22)")
    inputs.add_argument("--all-sizes", action="store_true", help="Run all bundled circuits through 28 qubits")
    inputs.add_argument("--qasm", nargs="+", type=Path, help="Files or directories")
    suite.add_run_arguments(parser)
    parser.add_argument("--wait", type=int, default=10, help="Seconds to wait for CPU capacity per case")
    parser.set_defaults(workers=[1, 2, 4], repetitions=6, precisions=["f64"], max_state_gib=4,
                        timeout=1800, practitioner=True, preset=None, strict=True,
                        kernel_backends=("native", "qblas_simd"))
    args = parser.parse_args(argv)
    if args.wait < 0:
        parser.error("--wait must be nonnegative")
    args.qasm = input_files(parser, args)
    return suite.run_comparison(parser, args, monitor=Monitor(args.wait))


if __name__ == "__main__":
    raise SystemExit(main())
