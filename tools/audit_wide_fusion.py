#!/usr/bin/env python3
"""Find dependency-safe 3–4 wire blocks in the saved CPU benchmarks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from benchmark_saved_26q import N, load_workloads
from compare_runtimes import atomic_json


MIXING = {"h", "rx", "ry", "u"}


def bit_count(mask):
    return bin(mask).count("1")


def support(gate):
    return (1 << gate["target"]) | (1 << gate["control"] if "control" in gate else 0)


def candidate_sets(anchor, edges):
    """Grow an anchored connected wire set with two-wire interactions."""
    seen, frontier = {anchor}, [anchor]
    while frontier:
        wires = frontier.pop()
        width = bit_count(wires)
        if width >= 3:
            yield wires
        if width < 4:
            for edge in edges:
                expanded = wires | edge
                if wires & edge and expanded not in seen:
                    seen.add(expanded)
                    frontier.append(expanded)


def connected(wires, edges):
    touched = wires & -wires
    while True:
        expanded = touched
        for edge in edges:
            if edge & expanded:
                expanded |= edge
        if expanded == touched:
            return touched == wires
        touched = expanded


def best_blocks(gates, *, window, minimum, max_wire, enabled):
    masks = [support(gate) for gate in gates]
    mixing = [mask if gate["gate"] in MIXING else 0 for gate, mask in zip(gates, masks)]
    is_edge = [gate.get("control") is not None for gate in gates]
    adjacent = dict.fromkeys(minimum, 0)
    dependency = dict.fromkeys(minimum, 0)
    chosen = []
    used = set()
    for start, anchor in enumerate(masks):
        if start in used:
            continue
        remaining = [i for i in range(start, min(start + window, len(gates))) if i not in used]
        edges = sorted({masks[i] for i in remaining if is_edge[i]})
        best = None
        for wires in candidate_sets(anchor, edges):
            width = bit_count(wires)
            selected, interactions = [], set()
            mix = run = 0
            in_run = True
            for i in remaining:
                mask = masks[i]
                if not mask & wires:
                    in_run = False
                    continue
                if mask & ~wires:
                    # Cannot hoist a later gate across this partially overlapping gate.
                    break
                selected.append(i)
                mix |= mixing[i]
                if is_edge[i]:
                    interactions.add(mask)
                qualified = mix == wires and connected(wires, interactions)
                if in_run:
                    run += 1
                    if qualified:
                        adjacent[width] = max(adjacent[width], run)
            if mix != wires or not connected(wires, interactions):
                continue
            dependency[width] = max(dependency[width], len(selected))
            if enabled and wires.bit_length() <= max_wire + 1 and len(selected) >= minimum[width]:
                # Prefer more gates per dense dimension, then deterministic ties.
                score = (len(selected) * (16 >> width), len(selected), -wires)
                if best is None or score > best[0]:
                    best = (score, wires, selected)
        if best is not None:
            _, wires, selected = best
            used.update(selected)
            chosen.append({"wires": [q for q in range(wires.bit_length()) if wires >> q & 1],
                           "indices": selected})
    return adjacent, dependency, chosen


def audit(workloads, *, n, window=64, minimum=None, max_wire=15):
    minimum = {3: 8, 4: 12} if minimum is None else minimum
    summary, recipes = [], {}
    for name, case in workloads.items():
        gates = case["gates"]
        # Measure opportunity on unchanged source order, independent of greedy choices.
        adjacent, dependency, _ = best_blocks(gates, window=window, minimum=minimum,
                                              max_wire=max_wire, enabled=False)
        selected = []
        if case["fusion"] and any(dependency[w] >= minimum[w] for w in minimum):
            _, _, selected = best_blocks(gates, window=window, minimum=minimum,
                                         max_wire=max_wire, enabled=True)
        if selected:
            recipes[name] = dict(case, blocks=selected)
        summary.append(dict(name=name, source_gates=len(gates), fusion=case["fusion"],
                            longest_adjacent=adjacent, longest_dependency_local=dependency,
                            selected_blocks=dict(Counter(len(b["wires"]) for b in selected)),
                            selected_gates=sum(len(b["indices"]) for b in selected)))
    return dict(num_qubits=n, window=window, minimum_gates=minimum, max_wire=max_wire,
                workload_sha256=hashlib.sha256(json.dumps(list(workloads.items())).encode()).hexdigest(),
                summary=summary, recipes=recipes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workloads", type=Path, nargs="*", help="override the saved 26-qubit suite")
    parser.add_argument("--cases", type=re.compile, default=re.compile(""))
    parser.add_argument("--qubits", type=int, default=N)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--min-three", type=int, default=8)
    parser.add_argument("--min-four", type=int, default=12)
    parser.add_argument("--max-wire", type=int, default=15)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if (args.qubits != N and not args.workloads or not 3 <= args.qubits <= 30 or args.window < 4
            or min(args.min_three, args.min_four) < 1 or not 2 <= args.max_wire <= 15):
        parser.error("invalid audit settings (wide-layout wire limit must be at most 15)")
    workloads = load_workloads(args.workloads, args.cases)
    if not workloads:
        parser.error("no matching workloads")
    if any(support(gate) >= 1 << args.qubits for case in workloads.values() for gate in case["gates"]):
        parser.error("gate wire outside the register")
    report = audit(workloads, n=args.qubits, window=args.window,
                   minimum={3: args.min_three, 4: args.min_four}, max_wire=args.max_wire)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    for row in report["summary"]:
        print(f"{row['name']:<28} adjacent {list(row['longest_adjacent'].values())}  "
              f"dependency {list(row['longest_dependency_local'].values())}  "
              f"selected {row['selected_blocks']}")


if __name__ == "__main__":
    main()
