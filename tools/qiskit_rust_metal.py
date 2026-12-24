"""Explicit FP32 Metal execution for bound gate circuits with amplitude outputs."""

import cmath
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .rust_jsonl import RustRequestError, RustSession
else:
    from rust_jsonl import RustRequestError, RustSession

SOURCE = Path(__file__).with_name("metal_statevector.mm")
SHADER = Path(__file__).with_name("metal_statevector.metal")
GATES = frozenset(("h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "unitary2"))


def build_worker():
    if sys.platform != "darwin":
        raise RustRequestError("Metal execution requires macOS")
    code = sha256(SOURCE.read_bytes() + platform.machine().encode()).hexdigest()[:20]
    cache = Path.home() / "Library" / "Caches" / "qiskit-rust" / "metal"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"statevector-{code}"
    if not binary.is_file():
        with TemporaryDirectory(prefix="build-", dir=cache) as directory:
            staging = Path(directory) / "statevector"
            try:
                subprocess.run([
                    "xcrun", "clang++", "-O3", "-std=c++17", "-fobjc-arc",
                    "-framework", "Foundation", "-framework", "Metal", str(SOURCE), "-o", str(staging),
                ], capture_output=True, text=True, check=True)
            except FileNotFoundError as exc:
                raise RustRequestError("Metal requires the Apple Command Line Tools") from exc
            except subprocess.CalledProcessError as exc:
                raise RustRequestError(f"Metal worker build failed. {exc.stderr.strip()}") from exc
            staging.replace(binary)
    return binary


def _fuse_rzz(gates):
    """Preserve the diagonal intent of the adapter's CX–Rz–CX lowering."""
    result = []
    i = 0
    while i < len(gates):
        gate = gates[i]
        if gate["gate"] == "cx" and i + 2 < len(gates):
            rotation = gates[i + 1]
            if (rotation["gate"] == "rz" and rotation["target"] == gate["target"]
                    and gate == gates[i + 2]):
                result.append(dict(gate="rzz", targets=[gate["control"], gate["target"]],
                                   theta=rotation["theta"]))
                i += 3
                continue
        result.append(gate)
        i += 1
    return result


def prepare(program):
    if program["precision"] != "f32":
        raise RustRequestError("Metal requires FP32 precision")
    if any(program.get(key) for key in ("shots", "memory", "initial_state", "estimates", "readout_errors",
                                        "correlated_readout", "num_scratch_bits")):
        raise RustRequestError("Metal supports bound unitary circuits starting in the zero state")
    if program.get("kernel_backend", "native") != "native" or program.get("optimize") is True:
        raise RustRequestError("Metal uses its own kernels and requires CX compression off")
    width = program["num_qubits"]
    if not 0 <= width <= 29:
        raise RustRequestError("Metal accepts up to 29 qubits")
    state_bytes = 8 << width
    state_limit = program.get("memory_limit_bytes", 256 << 20)
    if state_bytes > state_limit:
        raise RustRequestError(f"Metal state needs {state_bytes} bytes. Increase memory_limit_bytes")
    gates, snapshots = [], []
    for instruction in program["instructions"]:
        op = instruction["op"]
        if op == "save" or (op == "save_sampled" and instruction.get("average")
                            and not instruction.get("conditional") and not instruction.get("per_shot")):
            snapshots.append(instruction)
        elif op == "gate" and not snapshots and instruction["gate"]["gate"] in GATES:
            gates.append(instruction["gate"])
        else:
            raise RustRequestError("Metal requires supported gates followed by terminal amplitude saves")
    results = program.get("results", [])
    indices = {}
    labels = set()
    budget = program.get("result_limit_bytes", 64 << 20)
    for item in [*results, *snapshots]:
        query = item["query"]
        label = item["label"]
        if not label or label in labels:
            raise RustRequestError("Metal result and snapshot labels must be nonempty and unique")
        labels.add(label)
        if query["kind"] not in ("amplitudes", "amplitudes_squared"):
            raise RustRequestError("Metal supports amplitude and squared-amplitude queries")
        budget -= 96 * len(query["indices"]) + 64 + len(label)
        if budget < 0:
            raise RustRequestError("Metal probes exceed result_limit_bytes")
        for index in query["indices"]:
            if not 0 <= index < 1 << width:
                raise RustRequestError("amplitude index outside state")
            indices.setdefault(index, len(indices))
    request = dict(
        precision="f32", num_qubits=width, gates=_fuse_rzz(gates), include_state=False,
        include_norm=False, optimize=False, fusion=program.get("fusion", True),
        memory_limit_bytes=state_limit, probe_indices=list(indices),
    )
    phase = cmath.exp(1j * program.get("global_phase", 0))

    def outputs(items, probes):
        values = {}
        for item in items:
            query = item["query"]
            amplitudes = [complex(*probes[indices[index]]) * phase for index in query["indices"]]
            values[item["label"]] = (
                [abs(z) ** 2 for z in amplitudes] if query["kind"] == "amplitudes_squared"
                else [[z.real, z.imag] for z in amplitudes]
            )
        return values

    def restore(response, elapsed):
        return dict(schema_version=1, num_qubits=width, num_clbits=program["num_clbits"],
                    state_bytes=response["state_bytes"], precision="f32", device="Metal",
                    kernel_backend="metal", execution_mode="ideal", execution_seconds=elapsed,
                    gpu_seconds=response["gpu_seconds"], results=outputs(results, response["probes"]),
                    snapshots=outputs(snapshots, response["probes"]))

    return request, restore


class MetalRunner:
    def __init__(self):
        self._session = None
        self._interrupted = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._session is not None:
            self._session.__exit__(*exc)

    def interrupt(self):
        self._interrupted = True
        if self._session is not None:
            self._session.interrupt()

    def run_programs(self, programs):
        results = []
        for program in programs:
            try:
                request, restore = prepare(program)
                if self._session is None and not self._interrupted:
                    self._session = RustSession(build_worker(), SHADER)
                if self._interrupted:
                    raise RustRequestError("Metal execution was cancelled")
                results.append(restore(*self._session.run(request)))
            except RustRequestError as exc:
                results.append(exc)
        return results
