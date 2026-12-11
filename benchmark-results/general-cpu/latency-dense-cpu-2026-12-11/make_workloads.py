#!/usr/bin/env python3
"""Generate bounded, seeded dense CPU workloads from the existing benchmark families."""
import argparse
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path.cwd() / "tools"))
from benchmark_general_cpu import request
from compare_runtimes import atomic_json, gate_list, validation_probes
import benchmark_saved_26q as replay

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("qubits", type=int)
parser.add_argument("output", type=Path)
parser.add_argument("--long-only", action="store_true")
args = parser.parse_args()
n = args.qubits
replay.N = n
extended = replay.long_workloads()
if args.long_only:
    workloads = {"random_matching_136_layers": extended["random_matching_136_layers"]}
else:
    seed = 42
    rng = random.Random(seed)
    probes = sorted({0, 1, (1 << n) - 1, *rng.sample(range(1 << n), 64)})
    workloads = {"cx_stride_phase_512": extended["cx_stride_phase_512"]}
    for layout in ("local", "global"):
        gates = request(n, "f64", "mixed", layout, 64, 1)["gates"]
        workloads[f"mixed-{layout}"] = dict(gates=gates, probe_indices=probes, fusion=True)
    case = dict(num_qubits=n, family="random_matching")
    config = dict(target="high", depth=64, layers=8, seed=seed)
    gates = gate_list(case, config)
    workloads["random_matching_8_layers"] = dict(
        gates=gates, probe_indices=validation_probes(case, config, gates), fusion=True,
    )
atomic_json(args.output, workloads)
