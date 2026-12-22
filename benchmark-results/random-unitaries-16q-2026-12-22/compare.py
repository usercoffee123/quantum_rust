"""Compare before and after Rust with Aer on the saved 16-qubit unitary circuit."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import os
from statistics import median
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = HERE.parent / "circuit-width-sweep-2026-12-21/16q-random-unitaries.qpy"
BASELINE = HERE / "before-statevector"
CANDIDATE = ROOT / "target/release/statevector"
ARMS = ("before", "after", "aer")
THREADS = (2, 4, 8)


def sample(arm, threads, probes=False):
    tools = HERE / "before-tools" if arm == "before" else ROOT / "tools"
    binary = BASELINE if arm == "before" else CANDIDATE
    engine = "aer" if arm == "aer" else "rust"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
               OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1",
               PYTHONWARNINGS="ignore::DeprecationWarning")
    args = [sys.executable, "-B", str(tools / "benchmark_practitioner_circuits.py"), "_worker",
            engine, str(threads), str(FIXTURE), str(binary), str(int(probes))]
    result = json.loads(subprocess.check_output(args, cwd=ROOT, env=env))
    return dict(result, arm=arm)


def summarize(samples):
    by_setting = defaultdict(list)
    for sample in samples:
        by_setting[sample["threads"], sample["arm"]].append(sample)
    rows = []
    for (threads, arm), group in sorted(by_setting.items()):
        wall = [entry["wall_seconds"] for entry in group]
        native = [entry["metadata"]["time_taken" if arm == "aer" else "execution_seconds"]
                  for entry in group]
        row = dict(threads=threads, arm=arm, wall_median=median(wall), wall_min=min(wall),
                   wall_max=max(wall), native_median=median(native))
        rows.append(row)
        print(f"{threads}t {arm:6s} {1000*row['wall_median']:.3f} ms public, "
              f"{1000*row['native_median']:.3f} ms native", flush=True)
    return rows


def verify():
    import numpy as np

    rows = []
    for threads in THREADS:
        before, after, aer = (sample(arm, threads, probes=True) for arm in ARMS)
        assert before["probe_indices"] == after["probe_indices"] == aer["probe_indices"]
        ref = np.asarray(aer["probes"])
        error = float(np.linalg.norm(np.asarray(after["probes"]) - ref) / np.linalg.norm(ref))
        assert error <= 3e-5, error
        identical = before["counts"] == after["counts"] and before["probes"] == after["probes"]
        rows.append(dict(threads=threads, relative_l2=error, identical_rust_results=identical))
        print(f"{threads}t relative L2 {error:.3g}; identical Rust results: {identical}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1 or args.output.exists():
        parser.error("use a positive trial count and a new output path")
    samples = []
    for trial in range(args.trials):
        thread_offset = trial % len(THREADS)
        for index, threads in enumerate(THREADS[thread_offset:] + THREADS[:thread_offset]):
            offset = (trial + index) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                samples.append(dict(sample(arm, threads), trial=trial + 1))
    report = dict(trials=args.trials, summaries=summarize(samples), verification=verify(),
                  fixture_sha256=sha256(FIXTURE.read_bytes()).hexdigest(),
                  baseline_sha256=sha256(BASELINE.read_bytes()).hexdigest(),
                  candidate_sha256=sha256(CANDIDATE.read_bytes()).hexdigest(), samples=samples)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
