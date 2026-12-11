#!/usr/bin/env python3
"""Measure child-process CPU time and context switches for legacy CLI bursts."""
import argparse
from pathlib import Path
import resource

from legacy_latency import BASE_REQUEST, RustSession, atomic_json, engine_order

COUNTERS = ('ru_utime', 'ru_stime', 'ru_nvcsw', 'ru_nivcsw')


def profile(binary, request, repetitions):
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    with RustSession(binary.resolve()) as session:
        for _ in range(repetitions):
            session.run(request)
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {field: getattr(end, field) - getattr(start, field) for field in COUNTERS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('patched', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repetitions', type=int, default=5000)
    parser.add_argument('--rounds', type=int, default=4)
    args = parser.parse_args()
    request = dict(BASE_REQUEST, threads=4)
    binaries = {'baseline': args.baseline, 'patched': args.patched}
    rows = {name: [] for name in binaries}
    for i in range(args.rounds):
        for name in engine_order(binaries, i, 42):
            rows[name].append(profile(binaries[name], request, args.repetitions))
    atomic_json(args.output, dict(counters=rows, request=request, rounds=args.rounds,
                                  repetitions=args.repetitions))


if __name__ == '__main__':
    main()
