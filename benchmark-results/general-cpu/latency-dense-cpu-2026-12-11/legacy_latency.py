#!/usr/bin/env python3
"""Compare persistent CLI request latency before and after pool deferral."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "tools"))
from compare_runtimes import RustSession, atomic_json, engine_order, summary

GATES = [
    {"gate": "h", "target": 0},
    {"gate": "cx", "control": 0, "target": 11},
    {"gate": "ry", "target": 0, "theta": 0.31},
    {"gate": "rz", "target": 11, "theta": 0.17},
]
BASE_REQUEST = dict(
    num_qubits=12, gates=GATES, precision="f64", fusion=True,
    include_state=False, include_norm=False, probe_indices=[0, 1, 2048, 2049],
)
CASES = {
    "one_worker_default_threshold": {"threads": 1},
    "four_workers_default_threshold": {"threads": 4},
    "four_workers_forced_parallel": {"threads": 4, "parallel_threshold": 0},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("patched", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args()
    binaries = {"baseline": args.baseline, "patched": args.patched}
    profiles = {}
    with ExitStack() as stack:
        sessions = {}
        for name, binary in binaries.items():
            session = RustSession(binary.resolve())
            stack.callback(session.close)
            sessions[name] = session
        expected = sessions["baseline"].run(dict(BASE_REQUEST, threads=1))[0]["probes"]
        requests = {case: dict(BASE_REQUEST, **settings) for case, settings in CASES.items()}
        samples = {case: {name: {"request": [], "execution": []} for name in sessions} for case in CASES}
        cells = [(case, name) for case in CASES for name in sessions]
        for trial in range(args.rounds + 20):
            for case, name in engine_order(cells, trial, 42):
                request = requests[case]
                data, elapsed = sessions[name].run(request)
                assert data["probes"] == expected
                assert data["threads"] == request["threads"]
                assert data["parallel_threshold"] == request.get("parallel_threshold", 65536)
                if trial >= 20:
                    samples[case][name]["request"].append(elapsed)
                    samples[case][name]["execution"].append(data["seconds"][0])
        for case, request in requests.items():
            profiles[case] = {"request": request, "probes_match": True,
                              "timings": {name: {metric: summary(times) for metric, times in measurements.items()}
                                          for name, measurements in samples[case].items()}}
            for metric in ("request", "execution"):
                medians = [statistics.median(samples[case][name][metric]) * 1e6 for name in sessions]
                print(f"{case} {metric}: {medians[0]:.2f} -> {medians[1]:.2f} us")
    atomic_json(args.output, {"platform": platform.platform(), "rounds": args.rounds, "warmups": 20,
                             "probes": expected, "profiles": profiles,
                             "binaries_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                 for name, path in binaries.items()}})


if __name__ == "__main__":
    main()
