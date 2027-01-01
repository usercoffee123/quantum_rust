#!/usr/bin/env python3
"""Compare RustBackend and Aer CPU on the same 4–30 qubit circuits."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import re
from statistics import median, pvariance
import subprocess
import sys
from time import perf_counter

from compare_runtimes import accuracy, atomic_json, engine_order, run_worker, summary
from practitioner_workloads import FAMILIES as PRACTITIONER_FAMILIES
from practitioner_workloads import gate_list as practitioner_gates
from practitioner_workloads import validation_probes


ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (4, 8, 16, 24, 30)
FAMILIES = ("brickwork", "random_matching", "qaoa_ring")
PRACTITIONER_WIDTHS = (24, 26, 28)
PRACTITIONER_CASES = (*PRACTITIONER_FAMILIES, "qasm3")
PRACTITIONER_PRESETS = {
    "smoke": dict(qubits=(12,), layers=(1, 3), workers=2, repetitions=3),
    "quick": dict(qubits=(24,), layers=(2,), workers=4, repetitions=3),
    "sweep": dict(qubits=PRACTITIONER_WIDTHS, layers=(4, 12), workers=4, repetitions=12),
    "three-minute": dict(qubits=(26,), workers=4, repetitions=12),
}
THREE_MINUTE_LAYERS = {
    "maxcut_qaoa": (4,),
    "ising_quench": (4,),
    "hardware_vqe": (9,),
    "random_su4": (7,),
}
CIRCUIT_ALIASES = dict(maxcut="maxcut_qaoa", ising="ising_quench", vqe="hardware_vqe", su4="random_su4")
CIRCUIT_TITLES = {
    "maxcut_qaoa": "MaxCut QAOA",
    "ising_quench": "Ising quench",
    "hardware_vqe": "Hardware-efficient VQE",
    "random_su4": "Random SU(4)",
}
KERNEL_BACKENDS = ("native", "qblas_scalar", "qblas_simd")
KERNEL_LABELS = {"native": "rust", "qblas_scalar": "qblas_scalar", "qblas_simd": "qblas_simd"}
KERNEL_TITLES = {"native": "Rust", "qblas_scalar": "QBLAS scalar", "qblas_simd": "QBLAS SIMD"}
SEEDS = (101, 202, 303)
MIB = 1 << 20


def gate_list(width, family, depth, seed):
    if family in PRACTITIONER_FAMILIES:
        return practitioner_gates(width, family, depth, seed)
    angles = random.Random(seed)
    pairs = random.Random(seed + 1)
    gates = []
    if family in ("qaoa_ring", "analytic_ring", "dense_local"):
        gates.extend(dict(gate="h", target=q) for q in range(width))
    if family == "analytic_ring":
        gates.extend(dict(gate="cz", control=q, target=(q + 1) % width) for q in range(width))
        return gates
    for layer in range(depth):
        if family == "dense_local":
            # Mix all amplitudes on four low targets. The initial Hadamards
            # populate the spectator wires so wider states exercise every tile.
            for target in range(4):
                for gate in ("ry", "rz", "rx"):
                    gates.append(dict(gate=gate, target=target, theta=angles.uniform(-math.pi, math.pi)))
            gates.extend(dict(gate="cx", control=q, target=(q + 1) % 4) for q in range(4))
        elif family == "qaoa_ring":
            phase, mix = (angles.uniform(-math.pi, math.pi) for _ in range(2))
            for control in range(width):
                target = (control + 1) % width
                cx = dict(gate="cx", control=control, target=target)
                gates.extend((cx, dict(gate="rz", target=target, theta=phase), cx))
            gates.extend(dict(gate="rx", target=q, theta=mix) for q in range(width))
        else:
            for target in range(width):
                for gate in ("ry", "rz"):
                    gates.append(dict(gate=gate, target=target, theta=angles.uniform(-math.pi, math.pi)))
            wires = [(q + layer % 2) % width for q in range(width)]
            if family == "random_matching":
                pairs.shuffle(wires)
            gates.extend(dict(gate="cx", control=a, target=b) for a, b in zip(wires[::2], wires[1::2]))
    return gates


def balanced_trials(repetitions, kernel_backends):
    engines = len(set(kernel_backends)) + 1
    if engines > 2:
        # Give each backend the same number of each placement among timed trials.
        return ((repetitions + engines - 1) // engines) * engines
    return repetitions


def cases(args):
    families = dict.fromkeys(args.families)
    calibrated = THREE_MINUTE_LAYERS if args.preset == "three-minute" and args.layers is None else {}
    for width in dict.fromkeys(args.qubits):
        precisions = args.precisions or (["f32"] if args.practitioner or width == 30 else ["f32", "f64"])
        capacity = width == 30 and not args.practitioner
        depths = args.layers or ((4,) if args.quick or capacity else (4, 12))
        seeds = args.seeds or (SEEDS[:1] if args.practitioner or args.quick or capacity else SEEDS)
        workers = args.workers if args.workers is not None else (1 if width < 16 else 4)
        if args.quick or capacity:
            warmups, repetitions = 1, 3
        elif args.practitioner:
            warmups, repetitions = 1, 12
        else:
            warmups, repetitions = 2, 7 if width >= 16 else 30
        if args.repetitions is not None:
            repetitions = args.repetitions
        repetitions = balanced_trials(repetitions, args.kernel_backends)
        for precision in dict.fromkeys(precisions):
            if capacity:
                yield case_spec(width, precision, workers, "analytic_ring", 0, SEEDS[0], 0, 0)
            for family in families:
                for depth in dict.fromkeys(calibrated.get(family, depths)):
                    for seed in dict.fromkeys(seeds):
                        case = case_spec(width, precision, workers, family, depth, seed, warmups, repetitions)
                        if args.max_state_gib is not None:
                            case["max_state_bytes"] = int(args.max_state_gib * (1 << 30))
                        yield case


def case_spec(width, precision, workers, family, depth, seed, warmups, repetitions):
    return dict(id=f"{width}q-{precision}-{family}-{depth}d-{seed}", qubits=width,
                precision=precision, workers=workers, family=family, depth=depth, seed=seed,
                warmups=warmups, repetitions=repetitions)


def load_qasm_circuit(source):
    from qiskit import qasm3
    from qiskit.circuit import Barrier, Gate

    circuit = qasm3.loads(source)
    if not 1 <= circuit.num_qubits <= 32:
        raise ValueError("OpenQASM benchmark circuits must have 1 through 32 qubits")
    if circuit.parameters:
        raise ValueError("OpenQASM benchmark circuits must have bound gate parameters")
    circuit.remove_final_measurements()
    for instruction in circuit.data:
        if not isinstance(instruction.operation, (Gate, Barrier)):
            raise ValueError(f"statevector benchmarks require unitary circuits; found {instruction.operation.name!r}")
    return circuit


def qasm_cases(args, sources):
    repetitions = balanced_trials(args.repetitions, args.kernel_backends)
    for number, (name, source, width) in enumerate(sources, 1):
        for precision in dict.fromkeys(args.precisions or ("f32",)):
            for seed in dict.fromkeys(args.seeds or SEEDS[:1]):
                case = case_spec(width, precision, args.workers, "qasm3", None, seed, 1, repetitions)
                case.update(id=f"{width}q-{precision}-qasm3-{number}-{seed}", source_name=name, qasm_source=source)
                if args.max_state_gib is not None:
                    case["max_state_bytes"] = int(args.max_state_gib * (1 << 30))
                yield case


def thread_sweep(planned, counts):
    """Keep the original job intact and give each worker count its own replay file."""
    for case in planned:
        for workers in counts:
            yield dict(case, workers=workers, id=f"{case['id']}-{workers}t")


def materialize(case):
    if case["family"] != "qasm3":
        case["gates"] = gate_list(case["qubits"], case["family"], case["depth"], case["seed"])
    if case["family"] in PRACTITIONER_CASES:
        case["circuit_sha256"] = circuit_digest(case)


def circuit_digest(case):
    source = case["qasm_source"] if case["family"] == "qasm3" else case["gates"]
    fixture = json.dumps([case["qubits"], source], separators=(",", ":"), allow_nan=False)
    return sha256(fixture.encode()).hexdigest()


def state_bytes(case):
    return (8 if case["precision"] == "f32" else 16) << case["qubits"]


def cgroup_directories(legacy=False):
    """Walk the current Linux cgroup up to its visible mount root."""
    if sys.platform != "linux":
        return
    root = Path("/sys/fs/cgroup/memory" if legacy else "/sys/fs/cgroup")
    directory = root
    try:
        for entry in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, group = entry.split(":", 2)
            matches = "memory" in controllers.split(",") if legacy else not controllers
            if matches and ".." not in Path(group).parts:
                directory = root / group.lstrip("/")
                break
    except (OSError, ValueError):
        pass
    while True:
        yield directory
        if directory == root:
            break
        directory = directory.parent


def cgroup_available():
    """Return the tightest visible memory headroom under Linux cgroups v1 or v2."""
    available = []
    for legacy, limit, usage in ((False, "memory.max", "memory.current"),
                                 (True, "memory.limit_in_bytes", "memory.usage_in_bytes")):
        for directory in cgroup_directories(legacy):
            try:
                limit_bytes = int((directory / limit).read_text())
                if limit_bytes < 1 << 60:
                    available.append(max(0, limit_bytes - int((directory / usage).read_text())))
            except (OSError, ValueError):
                pass
    return min(available, default=None)


def available_memory():
    import psutil

    free = psutil.virtual_memory().available
    limit = cgroup_available()
    return free if limit is None else min(free, limit)


def memory_check(case):
    largest_state = state_bytes(case)
    if case["qubits"] <= 24:
        largest_state = 16 << case["qubits"]
    cap = case.get("max_state_bytes")
    if cap is not None and largest_state > cap:
        return f"largest state needs {largest_state / 1024**3:.2f} GiB, exceeds configured state cap"
    # Run one simulation at a time and keep only probe results at large widths.
    practitioner = case["family"] in PRACTITIONER_CASES
    needed = largest_state + (2048 if case["qubits"] == 30 else 512) * MIB
    available = available_memory()
    if practitioner:
        needed = 2 * largest_state + 512 * MIB
    if available < needed:
        return f"requires {needed / 1024**3:.2f} GiB available, sees {available / 1024**3:.2f} GiB"
    return None


def macos_swap_out_bytes():
    if sys.platform != "darwin":
        return None
    try:
        stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    # psutil 7.x counts file-backed pageouts too on macOS.
    page_size = re.search(r"page size of (\d+) bytes", stats)
    swapouts = re.search(r"^Swapouts:\s*(\d+)", stats, re.MULTILINE)
    if page_size and swapouts:
        return int(page_size[1]) * int(swapouts[1])
    return None


def percentile(samples, fraction):
    ordered = sorted(samples)
    position = fraction * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def timed_samples(samples):
    return dict(summary(samples), p95_seconds=percentile(samples, 0.95),
                variance_seconds_squared=pvariance(samples))


def ratios(samples):
    result = dict(median=median(samples), minimum=min(samples), maximum=max(samples), samples=samples)
    if len(samples) >= 10:
        rng = random.Random(4321)
        # Resample the paired ratios from the same rotated trials.
        medians = [median(rng.choices(samples, k=len(samples))) for _ in range(2000)]
        result["median_ci95"] = [percentile(medians, 0.025), percentile(medians, 0.975)]
    return result


def cpu_model():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=5).strip()
        if sys.platform == "linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, _, model = line.partition(":")
                if key.strip() == "model name" and model.strip():
                    return model.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def generated_circuit(case):
    import numpy as np
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(case["qubits"])
    for gate in case["gates"]:
        if gate["gate"] == "unitary2":
            pairs = np.asarray(gate["matrix"], dtype=np.float64)
            circuit.unitary(pairs[..., 0] + 1j * pairs[..., 1], gate["targets"])
            continue
        if "targets" in gate:
            operands = list(gate["targets"])
        else:
            operands = [gate["target"]]
            if "control" in gate:
                operands.insert(0, gate["control"])
        if "theta" in gate:
            operands.insert(0, gate["theta"])
        getattr(circuit, gate["gate"])(*operands)
    return circuit


def case_result(case):
    row = {key: case[key] for key in ("id", "qubits", "precision", "workers", "family", "depth", "seed")}
    if case["family"] == "qasm3":
        row["source_name"] = case["source_name"]
    return row


def probe_indices(case, circuit, aer, rng, ensure_memory):
    """Select the comparison points before timing, including support of sparse states."""
    width = case["qubits"]
    basis = range(1 << width)
    if width <= 16:
        return basis
    if case["family"] == "qasm3":
        sampled = circuit.copy()
        sampled.measure_all()
        ensure_memory()
        result = aer.run(sampled, shots=16, seed_simulator=case["seed"]).result()
        if not result.success:
            raise RuntimeError(f"Aer could not sample OpenQASM circuit: {result.results[0].status}")
        # measure_all adds the last register, which is printed first in each count key.
        support = {int(bits.split()[0], 2) for bits in result.get_counts()}
        candidates = [index for index in rng.sample(basis, 256) if index not in support]
        return sorted(support.union(candidates[:256 - len(support)]))
    if case["family"] in PRACTITIONER_FAMILIES:
        return validation_probes(width, case["family"], case["seed"], 256)
    return sorted(rng.sample(basis, 256))


def validation_checks(case, validation, gold, indices):
    """Check all engines against the same reference before allowing timed trials."""
    import numpy as np

    checks = {}
    complement = None
    if case["family"] == "maxcut_qaoa":
        # The circuit and its input preserve global-X symmetry.
        mask = (1 << case["qubits"]) - 1
        slots = {index: slot for slot, index in enumerate(indices)}
        complement = [slots[index ^ mask] for index in indices]
    for name, (values, _, _) in validation.items():
        norm = float(np.vdot(values, values).real) if case["qubits"] <= 16 else None
        check = accuracy(values, gold, case["precision"], norm)
        if complement is not None:
            symmetry = accuracy(values, values[complement], case["precision"])
            check["complement_symmetry"] = symmetry
            check["passed"] &= symmetry["passed"]
        checks[name] = check
    return checks


def run_trials(case, backends, execute, query, expected):
    """Validate warmups and timed probes, keeping equally indexed trials paired."""
    samples = {name: [] for name in backends}
    native = [name for name in backends if name != "aer"]
    execution = {name: [] for name in native}
    compilation = {name: [] for name in native}
    metadata, trial_order = {}, []
    for trial in range(case["warmups"] + case["repetitions"]):
        order = engine_order(backends, trial, case["id"])
        measured = trial >= case["warmups"]
        trial_order.append(dict(order=order, measured=measured))
        for name in order:
            actual, seconds, info = execute(backends[name], query)
            if not accuracy(actual, expected, case["precision"])["passed"]:
                raise RuntimeError(f"{name} timed amplitude probes failed validation")
            if not measured:
                continue
            samples[name].append(seconds)
            metadata[name] = info
            if name in execution and "execution_seconds" in info:
                execution[name].append(info["execution_seconds"])
            if name in compilation and "compilation_seconds" in info:
                compilation[name].append(info["compilation_seconds"])

    def summaries(series):
        return {name: timed_samples(values) for name, values in series.items() if values}

    pairs = {name: ratios([a / b for a, b in zip(samples["aer"], samples[name])]) for name in native}
    result = dict(timings=summaries(samples), native_execution_timings=summaries(execution),
                  native_compilation_timings=summaries(compilation), aer_over_kernel=pairs,
                  metadata=metadata, trial_order=trial_order)
    if "rust" in pairs:
        result["aer_over_rust"] = pairs["rust"]
    return result


def worker(job_path, result_path):
    job = json.loads(job_path.read_text())
    case, width = job["case"], job["case"]["qubits"]
    kernel_backends = job.get("kernel_backends", ("native",))
    workers, precision = case["workers"], case["precision"]
    os.environ.update(OMP_NUM_THREADS=str(workers), OMP_THREAD_LIMIT=str(workers),
                      OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    import numpy as np
    import psutil
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    from qiskit_rust_backend import RustBackend

    practitioner = case["family"] in PRACTITIONER_CASES
    from_qasm = case["family"] == "qasm3"
    if practitioner:
        computed_digest = circuit_digest(case)
        if case.get("circuit_sha256", computed_digest) != computed_digest:
            raise ValueError("saved circuit does not match circuit_sha256")

    def aer_backend(mode):
        bytes_per_amplitude = 8 if mode == "f32" else 16
        return AerSimulator(method="statevector", device="CPU", fusion_enable=True,
                            precision="single" if mode == "f32" else "double",
                            max_parallel_threads=workers, max_parallel_experiments=1, max_parallel_shots=1,
                            statevector_parallel_threshold=0, enable_truncation=False,
                            max_memory_mb=max(256, (bytes_per_amplitude << width) // MIB), zero_threshold=0)

    def ensure_memory():
        if (width == 30 or (practitioner and width >= 24)) and (reason := memory_check(case)):
            raise MemoryError(reason)

    def execute(backend, query):
        ensure_memory()
        start = perf_counter()
        result = backend.run(query, shots=1, seed_simulator=case["seed"]).result()
        if not result.success:
            raise RuntimeError(result.results[0].status)
        values = np.asarray(result.data(0)["values"], dtype=np.complex128)
        elapsed = perf_counter() - start
        metadata = result.results[0].metadata
        if isinstance(backend, AerSimulator):
            if (metadata["parallel_state_update"], metadata["num_qubits"], metadata["method"],
                metadata["device"], metadata["fusion"]["enabled"]) != (
                workers, width, "statevector", "CPU", True
            ):
                raise RuntimeError(f"unexpected Aer execution settings {metadata}")
        elif (metadata["threads"], metadata["state_bytes"], metadata["selected_method"],
              metadata["precision"]) != (
            workers, state_bytes(case), "statevector", precision
        ):
            raise RuntimeError(f"unexpected Rust execution settings {metadata}")
        return values, elapsed, metadata

    def query(indices=None):
        qc = circuit.copy()
        if indices is None:
            qc.save_statevector(label="values")
        else:
            qc.save_amplitudes(indices, label="values")
        return qc

    aer = aer_backend(precision)
    if from_qasm:
        original = load_qasm_circuit(case["qasm_source"])
        if original.num_qubits != width:
            raise ValueError("saved OpenQASM circuit does not match the requested qubit count")
        circuit = transpile(original, backend=aer, optimization_level=0, seed_transpiler=0)
    else:
        circuit = original = generated_circuit(case)

    rng = random.Random(431 + width)
    size = 1 << width
    full = width <= 16
    row = case_result(case)
    if practitioner:
        row.update(gate_count=len(circuit.data), circuit_depth=circuit.depth(), state_bytes=state_bytes(case))
        row.update(two_qubit_gate_count=sum(len(item.qubits) == 2 for item in circuit.data),
                   circuit_sha256=computed_digest)
    swap_before = psutil.swap_memory()
    native_swap_before = macos_swap_out_bytes()
    try:
        indices = probe_indices(case, circuit, aer, rng, ensure_memory)
        timed_slots = sorted(rng.sample(range(len(indices)), min(16, len(indices))))
        validation_query = query(None if full else indices)
        if case["family"] == "analytic_ring":
            expected = np.array([(1 - 2 * (sum(
                (i >> q & 1) * (i >> ((q + 1) % width) & 1) for q in range(width)
            ) % 2)) / math.sqrt(size) for i in indices])
            scope = "analytic FP64 probes"
        elif full:
            expected = Statevector.from_instruction(original).data
            scope = "independent FP64 full state"
        elif width <= 24:
            expected, _, _ = execute(aer_backend("f64"), validation_query)
            scope = "Aer FP64 probes"
        else:
            expected = None
            scope = "cross-engine probe agreement"

        with ExitStack() as stack:
            backends = {}
            for kernel in kernel_backends:
                # An older worker supplied with --binary may still default to BLAS.
                options = {"blas_backend": "native"} if kernel == "native" else {"kernel_backend": kernel}
                backends[KERNEL_LABELS[kernel]] = stack.enter_context(RustBackend(
                    binary=job["binary"], method="statevector", precision=precision,
                    threads=workers, fusion=True, memory_limit_bytes=state_bytes(case),
                    zero_threshold=0, **options,
                ))
            backends["aer"] = aer
            validation = {name: execute(backend, validation_query) for name, backend in backends.items()}
            for kernel in kernel_backends:
                if kernel != "native" and "kernel_backend" not in validation[KERNEL_LABELS[kernel]][2]:
                    raise RuntimeError(f"worker did not report the effective {kernel} kernel")
            gold = validation["aer"][0] if expected is None else expected
            checks = validation_checks(case, validation, gold, indices)
            row.update(validation_scope=scope, checks=checks,
                       validation_metadata={name: metadata for name, (_, _, metadata) in validation.items()})
            if practitioner and not np.any(gold):
                row.update(status="accuracy failed", reason="all validation reference amplitudes are zero")
            elif not all(check["passed"] for check in checks.values()):
                row["status"] = "accuracy failed"
            elif not case["repetitions"]:
                row["status"] = "validated"
            else:
                if practitioner:
                    # Anchor small outputs in checked support on sparse quantum states.
                    brightest = int(np.argmax(np.abs(gold)))
                    if brightest not in timed_slots:
                        timed_slots[-1] = brightest
                        timed_slots.sort()
                timed_indices = [indices[i] for i in timed_slots]
                trials = run_trials(case, backends, execute, query(timed_indices), gold[timed_slots])
                row.update(trials, status="passed", timed_indices=timed_indices,
                           validation_indices=None if full else indices)
    except MemoryError as exc:
        row.update(status="skipped", reason=str(exc))

    swap_after = psutil.swap_memory()
    native_swap_after = macos_swap_out_bytes()
    if native_swap_before is not None and native_swap_after is not None:
        row["system_swap_out_bytes"] = max(0, native_swap_after - native_swap_before)
        row["swap_out_counter"] = "vm_stat Swapouts"
    else:
        row["system_swap_out_bytes"] = max(0, swap_after.sout - swap_before.sout)
        row["swap_out_counter"] = "psutil"
    if sys.platform in ("darwin", "linux"):
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        row["process_peak_rss_bytes"] = {
            "python_and_aer": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
            "rust_worker": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
        }
    if (practitioner or width == 30) and row.get("timings") and (
        row["system_swap_out_bytes"] or swap_after.used > swap_before.used
    ):
        row.update(status="swapped", reason="system swap grew during the case")
        row.pop("aer_over_rust", None)
        row.pop("aer_over_kernel", None)
    atomic_json(result_path, row)


def outcome_label(row):
    reason = row.get("reason")
    return f"{row['status']} ({reason})" if reason else row["status"]


def case_label(case):
    qubit_label = "qubit" if case["qubits"] == 1 else "qubits"
    size = f"{case['qubits']} {qubit_label}"
    if case["family"] == "qasm3":
        circuit = f"{case['source_name']} | {size}"
    else:
        layer_label = "layer" if case["depth"] == 1 else "layers"
        circuit = f"{CIRCUIT_TITLES[case['family']]} | {size} | {case['depth']} {layer_label}"
    thread_label = "thread" if case["workers"] == 1 else "threads"
    return (f"{circuit} | {case['precision'].upper()} | seed {case['seed']} | "
            f"{case['workers']} {thread_label} | {case['repetitions']} trials")


def write_report(directory, report):
    atomic_json(directory / "results.json", report)
    backends = report["configuration"].get("kernel_backends", ("native",))
    practitioner = report["configuration"].get("suite") == "practitioner"
    show_wall = report["configuration"].get("preset") == "three-minute"
    titles = [KERNEL_TITLES[kernel] for kernel in backends]
    unit = "s" if practitioner else "ms"
    timings = [f"{title} ({unit})" for title in (*titles, "Aer")]
    case_columns = ["Circuit", "Qubits", "Layers", "Precision", "Seed"] if practitioner else ["Case"]
    detail = ["Circuit depth", "Two-qubit gates", "State MiB"] if practitioner else []
    worker_column = "Threads" if practitioner else "Workers"
    wall_column = ["Wall (s)"] if show_wall else []
    header = [*case_columns, worker_column, *detail, *timings, *(f"Aer/{title}" for title in titles),
              *wall_column, "Outcome"]
    alignment = ["---", *(["---:"] * (len(header) - 2)), "---"]
    lines = ["# RustBackend vs Qiskit Aer CPU", "",
             "Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.",
             "A ratio above 1× favors the listed Rust backend."]
    if show_wall:
        lines.append("Wall time includes circuit setup, validation, warmup, and all timed trials.")
    lines.extend(("", f"| {' | '.join(header)} |", f"| {' | '.join(alignment)} |"))
    names = [KERNEL_LABELS[kernel] for kernel in backends]
    scale, decimals = (1, 6) if practitioner else (1000, 3)
    for row in report["results"]:
        samples = row.get("timings", {})
        if practitioner and row["status"] != "passed":
            samples = {}
        medians = {name: f"{scale * stats['median_seconds']:.{decimals}f}" for name, stats in samples.items()}
        ratios_by_kernel = row.get("aer_over_kernel", {"rust": row.get("aer_over_rust")})
        times = [medians.get(name, "—") for name in (*names, "aer")]
        speedups = []
        for name in names:
            ratio = ratios_by_kernel.get(name)
            speedups.append(f"{ratio['median']:.2f}×" if ratio else "—")
        case_values = [row["id"]]
        counts = []
        if practitioner:
            title = row["source_name"] if row["family"] == "qasm3" else CIRCUIT_TITLES[row["family"]]
            layers = "—" if row["depth"] is None else str(row["depth"])
            case_values = [title.replace("|", "/").replace("\n", " "), str(row["qubits"]), layers,
                           row["precision"].upper(), str(row["seed"])]
            counts = [str(row.get("circuit_depth", "—")),
                      str(row.get("two_qubit_gate_count", "—")), f"{state_bytes(row) / MIB:g}"]
        wall_time = [f"{row['wall_seconds']:.1f}"] if show_wall else []
        cells = [*case_values, str(row["workers"]), *counts, *times, *speedups, *wall_time,
                 outcome_label(row).replace("|", "/")]
        lines.append(f"| {' | '.join(cells)} |")
    markdown = "\n".join(lines) + "\n"
    (directory / "REPORT.md").write_text(markdown)
    return markdown


def benchmark_parser(practitioner_command, default_preset="quick"):
    if practitioner_command:
        command = "three-minute" if default_preset == "three-minute" else "practitioner"
        if command == "three-minute":
            examples = """Run the comparison:
  ./compare three-minute
  ./compare three-minute --dry-run
  ./compare three-minute --qubits 12 --threads 2 --trials 3

Results go to benchmark-results/three-minute-<timestamp>/.
Use --output DIR for a new or empty directory of your choosing."""
        else:
            examples = """Preview a custom run:
  ./compare practitioner --circuits maxcut vqe --qubits 24 26 --layers 2 4 --dry-run
  ./compare practitioner --qasm circuit.qasm --dry-run"""
        parser = argparse.ArgumentParser(
            prog=f"./compare {command}",
            description="Compare Rust, QBLAS SIMD, and Qiskit Aer on built-in or OpenQASM 3 circuits.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=f"""Presets use FP32, seed 101, and all four built-in circuits. Explicit options override them.
  smoke          12 qubits, layers 1 and 3, 2 threads, 3 trials
  quick          24 qubits, 2 layers, 4 threads, 3 trials
  sweep          24, 26, and 28 qubits, layers 4 and 12, 4 threads, 12 trials
  three-minute   26 qubits, layers 4/4/9/7 by circuit, 4 threads, 12 trials

{examples}""",
        )
        parser.set_defaults(practitioner=True, quick=False)
        parser.add_argument("--preset", choices=tuple(PRACTITIONER_PRESETS), default=default_preset,
                            help="Choose a starting matrix (default: %(default)s)")
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.set_defaults(preset=None, qasm=None)
        parser.add_argument("--practitioner", action="store_true", help="Run the four scalable application workloads")
        parser.add_argument("--quick", action="store_true", help="Use one seed, depth four, and three timed trials")

    circuits = parser.add_argument_group("Circuits")
    circuits.add_argument("--qubits", type=int, nargs="+", metavar="N", help="Sweep these register sizes")
    circuits.add_argument("--layers", type=int, nargs="+", metavar="N", help="Sweep these workload layer counts")
    if practitioner_command:
        circuits.add_argument("--qasm", type=Path, nargs="+", metavar="FILE",
                              help="Benchmark OpenQASM 3 files at their declared size")
        circuits.add_argument("--circuits", "--families", dest="families", nargs="+", metavar="NAME",
                              choices=PRACTITIONER_FAMILIES, type=lambda name: CIRCUIT_ALIASES.get(name, name),
                              help="Choose from maxcut, ising, vqe, and su4")
    else:
        circuits.add_argument("--families", choices=FAMILIES + ("dense_local",) + PRACTITIONER_FAMILIES, nargs="+")
    timing = add_run_arguments(parser)
    timing.add_argument("--kernel-backends", choices=KERNEL_BACKENDS, nargs="+", metavar="NAME",
                        help="Compare native, qblas_scalar, or qblas_simd with Aer")
    timing.add_argument("--strict", action="store_true", help="Require every case to pass or validate")
    return parser


def add_run_arguments(parser):
    """Shared command-line options for generated circuits and QASM profiles."""
    parser.add_argument("--dry-run", action="store_true", help="Show the matrix and live memory admission")
    parser.add_argument("--output", type=Path, metavar="DIR", help="New or empty results directory")
    parser.add_argument("--precisions", choices=("f32", "f64"), nargs="+", help="Statevector precision")
    parser.add_argument("--seeds", type=int, nargs="+", metavar="N", help="Deterministic circuit seeds")

    timing = parser.add_argument_group("Timing")
    timing.add_argument("--threads", "--workers", dest="workers", type=int, nargs="+", metavar="N",
                        help="Run each backend at these CPU thread counts")
    timing.add_argument("--trials", "--repetitions", dest="repetitions", type=int, metavar="N",
                        help="Timed trials per case, rounded up to balance three or more backends")
    timing.add_argument("--timeout", type=float, default=600, metavar="SECONDS",
                        help="Maximum time per case (default: %(default)s)")
    timing.add_argument("--max-state-gib", type=float, metavar="GIB",
                        help="Skip cases whose largest state exceeds this cap")
    timing.add_argument("--binary", type=Path, metavar="PATH", help="Use an existing release statevector binary")
    return timing


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else None
    practitioner_command = command in ("practitioner", "three-minute")
    default_preset = "three-minute" if command == "three-minute" else "quick"
    parser = benchmark_parser(practitioner_command, default_preset)
    args = parser.parse_args(argv[1:] if practitioner_command else argv)
    if args.qasm and any(value is not None for value in (args.qubits, args.layers, args.families)):
        parser.error("--qasm takes the circuit shape from the file; remove --qubits, --layers, and --circuits")
    if args.preset:
        for key, value in PRACTITIONER_PRESETS[args.preset].items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    allowed_families = PRACTITIONER_FAMILIES if args.practitioner else FAMILIES + ("dense_local",)
    args.families = args.families or (PRACTITIONER_FAMILIES if args.practitioner else FAMILIES)
    if set(args.families) - set(allowed_families):
        parser.error("select practitioner families with --practitioner and the other families without it")
    args.qubits = args.qubits or (PRACTITIONER_WIDTHS if args.practitioner else WIDTHS)
    if args.practitioner and any(n < 4 or n > 32 for n in args.qubits):
        parser.error("practitioner qubit counts must be 4 through 32")
    if not args.practitioner and set(args.qubits) - set(WIDTHS + (22,)):
        parser.error("statevector qubit counts must be 4, 8, 16, 22, 24, or 30")
    if args.layers is not None and min(args.layers) < 1:
        parser.error("layer counts must be positive")
    return run_comparison(parser, args)


def run_case(case, case_dir, binary, kernel_backends, args, monitor):
    """Check resources, isolate a single request and persist its result or failure."""
    started = perf_counter()
    job = case_dir / f"{case['id']}.json"
    outcome = job.with_suffix(".result.json")
    row = case_result(case)
    reason = memory_check(case)
    if monitor is not None and not reason:
        reason = monitor.before(case, row) or memory_check(case)
    if reason:
        row.update(status="skipped", reason=reason)
    else:
        try:
            materialize(case)
            atomic_json(job, dict(case=case, binary=str(binary), kernel_backends=kernel_backends))
            with job.with_suffix(".log").open("w") as log:
                status = run_worker([sys.executable, __file__, "--worker", str(job), str(outcome)],
                                    log, args.timeout)
            if status == 0 and outcome.is_file():
                row = json.loads(outcome.read_text())
            else:
                row.update(status="error", reason=f"worker exited {status}, see {job.with_suffix('.log').name}")
        except subprocess.TimeoutExpired:
            row.update(status="timeout", reason=f"exceeded {args.timeout:g} seconds")
        if monitor is not None:
            monitor.after(row)
    if args.preset == "three-minute":
        row["wall_seconds"] = perf_counter() - started
    atomic_json(outcome, row)
    return row


def run_comparison(parser, args, monitor=None):
    """Run each case in a fresh worker and checkpoint all completed cases."""
    practitioner_command = bool(args.preset) or bool(args.qasm)
    three_minute = args.preset == "three-minute"
    # Presets supply a single int. Explicit thread lists apply to all families.
    counts = ()
    if isinstance(args.workers, list):
        counts = sorted(set(args.workers))
        if counts[0] < 1:
            parser.error("workers must be positive")
        args.workers = counts[0]
    if args.seeds is not None and any(seed < 0 or seed >= 1 << 32 for seed in args.seeds):
        parser.error("seeds must fit in an unsigned 32-bit integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be a positive finite duration")
    if args.repetitions is not None and args.repetitions < 1:
        parser.error("repetitions must be positive")
    if args.max_state_gib is not None and (not math.isfinite(args.max_state_gib) or args.max_state_gib <= 0):
        parser.error("maximum state size must be finite and positive")
    args.kernel_backends = args.kernel_backends or (("native", "qblas_simd") if args.practitioner else ("native",))
    kernel_backends = tuple(dict.fromkeys(args.kernel_backends))
    if args.qasm:
        from qiskit.exceptions import QiskitError

        sources = []
        for path in dict.fromkeys(args.qasm):
            try:
                source = path.read_bytes().decode("utf-8")
                width = load_qasm_circuit(source).num_qubits
            except (OSError, ValueError, QiskitError) as exc:
                parser.error(f"{path}: {exc}")
            sources.append((path.name, source, width))
        planned = qasm_cases(args, sources)
    else:
        planned = cases(args)

    if len(counts) > 1 or (counts and monitor is not None):
        planned = thread_sweep(planned, counts)

    if practitioner_command:
        engines = [(KERNEL_LABELS[kernel], KERNEL_TITLES[kernel]) for kernel in kernel_backends]
        engines.append(("aer", "Aer"))
        engine_list = ", ".join(title for _, title in engines)
        title = "OpenQASM 3 profile" if monitor else f"Practitioner benchmark ({args.preset} preset)"
        print(f"{title} | {engine_list}", flush=True)
    if args.dry_run:
        for case in planned:
            reason = memory_check(case)
            if practitioner_command:
                print(case_label(case), f"| skipped ({reason})" if reason else "| ready")
            else:
                print(case["id"], f"{case['workers']} workers", f"skip: {reason}" if reason else "admitted")
        return 0

    date = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    suite = "practitioner" if args.practitioner else "statevector"
    prefix = "qasm" if monitor else "three-minute" if three_minute else suite
    directory = (args.output or ROOT / "benchmark-results" / f"{prefix}-{date}").resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        parser.error("--output requires a new or empty directory")
    if args.binary is None:
        from compare_qiskit import binary as build_binary
        binary = build_binary().resolve()
    else:
        binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"release worker does not exist: {binary}")
    case_dir = directory / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    if practitioner_command:
        print(f"Results directory  {directory}", flush=True)
    config = dict(platform=platform.platform(), machine=platform.machine(), cpu=platform.processor(),
                  python=sys.version,
                  qiskit=version("qiskit"), aer=version("qiskit-aer"),
                  kernel_backends=kernel_backends,
                  binary_sha256=sha256(binary.read_bytes()).hexdigest(), binary=str(binary),
                  harness_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if args.practitioner:
        config.update(suite=suite, cpu=cpu_model(), logical_cpus=os.cpu_count(), workload_sha256=sha256(
            Path(__file__).with_name("practitioner_workloads.py").read_bytes(),
        ).hexdigest())
    if args.preset:
        config["preset"] = args.preset
    if args.qasm:
        config["qasm_importer"] = version("qiskit-qasm3-import")
    report = dict(configuration=config, complete=False, results=[])
    write_report(directory, report)
    for number, case in enumerate(planned, 1):
        if practitioner_command:
            print(f"[{number}] {case_label(case)}", flush=True)
        row = run_case(case, case_dir, binary, kernel_backends, args, monitor)
        report["results"].append(row)
        write_report(directory, report)
        if monitor is not None:
            monitor.checkpoint(directory, report)
        if practitioner_command:
            status_text = outcome_label(row)
            if row["status"] == "passed":
                times = [f"{title} {row['timings'][name]['median_seconds']:.6f} s" for name, title in engines]
                status_text = " | ".join([status_text, *times])
            print(f"    {status_text}", flush=True)
        else:
            print(case["id"], row["status"], row.get("reason", ""), flush=True)
    report["complete"] = True
    markdown = write_report(directory, report)
    statuses = Counter(row["status"] for row in report["results"])
    if three_minute:
        print(f"\n{markdown}")
    if practitioner_command:
        print(", ".join(f"{count} {status}" for status, count in statuses.items()))
        print(f"Report  {directory / 'REPORT.md'}")
    else:
        print(directory / "REPORT.md")
    failed = any(status in ("error", "timeout", "accuracy failed") for status in statuses)
    if args.strict or three_minute:
        failed |= any(status not in ("passed", "validated") for status in statuses)
    if args.practitioner:
        failed |= "passed" not in statuses
    return int(failed)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        try:
            sys.exit(main())
        except KeyboardInterrupt:
            print("\nBenchmark stopped.", file=sys.stderr)
            sys.exit(130)
