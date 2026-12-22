"""Run Qiskit circuits on the Rust simulator through BackendV2."""

from math import isfinite
from operator import index
from pathlib import Path
from secrets import randbits
from threading import Lock
from time import perf_counter
from uuid import uuid4

from qiskit import QuantumCircuit
from qiskit.circuit import Delay, ForLoopOp, Gate, IfElseOp, Measure, Parameter, Reset, SwitchCaseOp, WhileLoopOp
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.providers import BackendV2, JobStatus, Options
from qiskit.providers.basic_provider import BasicProviderJob
from qiskit.result import Result
from qiskit.transpiler import Target

if __package__:
    from .qiskit_rust_adapter import BASIS, CLIFFORD_BASIS, encode_unitary_pairs, to_program
    from .qiskit_rust_runner import DEFAULT_BINARY, RustRequestError, RustRunner
    from .qiskit_rust_saves import add_save_instructions, pack_statevector_saves, saved_data
    from .qiskit_rust_options import DEFAULT_SHOTS, normalize_options, statevector_capacity, target_width
    from .qiskit_rust_parameters import binding_rows, omit_unused_shots, prepared_request
else:
    from qiskit_rust_adapter import BASIS, CLIFFORD_BASIS, encode_unitary_pairs, to_program
    from qiskit_rust_runner import DEFAULT_BINARY, RustRequestError, RustRunner
    from qiskit_rust_saves import add_save_instructions, pack_statevector_saves, saved_data
    from qiskit_rust_options import DEFAULT_SHOTS, normalize_options, statevector_capacity, target_width
    from qiskit_rust_parameters import binding_rows, omit_unused_shots, prepared_request

__all__ = ["RustBackend"]

_CLIFFORD_DECOMPOSITIONS = {"cy", "dcx", "ecr", "iswap", "sdg", "swap", "sx", "sxdg"}


class _RustJob(BasicProviderJob):
    """The completed outcome of one synchronous backend submission."""

    def result(self, timeout=None):
        """Return the completed result immediately, regardless of timeout."""
        return self._result

    def status(self):
        return JobStatus.DONE if self._result.success else JobStatus.ERROR

    def cancel(self):
        """Return False because execution already finished in run()."""
        return False


class RustBackend(BackendV2):
    """Synchronous local backend using the Rust statevector worker.

    Use the backend as a context manager to reuse one worker across jobs.
    A single job can submit a batch of circuits through one worker.

    Pass num_qubits to set a physical layout width. By default the target
    derives its width from the simulation method and state memory budget.
    Automatic and MPS targets leave the width open because their space
    requirements depend on the circuit.
    """

    def __init__(self, num_qubits=None, *, binary=DEFAULT_BINARY, **options):
        if num_qubits is not None and (isinstance(num_qubits, bool) or index(num_qubits) < 1):
            raise ValueError("num_qubits must be a positive integer")
        super().__init__(
            name="rust_simulator", description="Local Rust circuit simulator",
            backend_version="0.1.0", **normalize_options(options),
        )
        self._width = None if num_qubits is None else index(num_qubits)
        self._binary = Path(binary).resolve()
        self._targets = {}
        self._runner = None
        self._runner_lock = None

    @classmethod
    def _default_options(cls):
        return Options(
            shots=DEFAULT_SHOTS, memory=False, seed_simulator=None, precision="f64", threads=1,
            method="automatic", noise_model=None, backend_options=None,
            runtime_parameter_bind_enable=True, zero_threshold=1e-10,
        )

    def set_options(self, **fields):
        options = normalize_options(fields)
        if "backend_options" in options and "backend_options" not in fields:
            options["backend_options"] = {
                **(self.options.backend_options or {}), **options["backend_options"],
            }
        return super().set_options(**options)

    def sampler(self, *, default_shots=None, seed=None):
        """Create a V2 sampler using this backend and its default shot count."""
        if __package__:
            from .qiskit_rust_primitives import RustSamplerV2
        else:
            from qiskit_rust_primitives import RustSamplerV2

        shots = self.options.shots if default_shots is None else default_shots
        return RustSamplerV2(backend=self, default_shots=shots, seed=seed)

    def estimator(self, *, default_precision=0.0, seed=None):
        """Create a V2 estimator using this backend for ideal circuits."""
        if __package__:
            from .qiskit_rust_primitives import RustEstimatorV2
        else:
            from qiskit_rust_primitives import RustEstimatorV2

        return RustEstimatorV2(backend=self, default_precision=default_precision, seed=seed)

    @property
    def max_circuits(self):
        return None

    @property
    def max_statevector_qubits(self):
        """Maximum fully active width for one dense state at the configured precision."""
        return statevector_capacity(self.options.precision, self.options.backend_options)

    @property
    def target(self):
        method = self.options.method
        width = self._width
        if width is None:
            width = target_width(method, self.options.precision, self.options.backend_options)
        clifford = method == "stabilizer"
        names = {*CLIFFORD_BASIS, "id"} if clifford else {*BASIS, "id", "unitary"}
        noise_model = self.options.noise_model
        if noise_model is not None:
            from qiskit_aer.noise import NoiseModel

            if not isinstance(noise_model, NoiseModel):
                raise TypeError("noise_model must be a Qiskit Aer NoiseModel")
            configured = set(noise_model.basis_gates)
            if clifford:
                names.update(configured & _CLIFFORD_DECOMPOSITIONS)
            else:
                # Extra native gates can give Qiskit's optimizers ways to
                # replace operations whose names carry noise rules.
                names = configured
        basis = tuple(sorted(names))
        key = method, width, basis
        if key not in self._targets:
            target = Target(num_qubits=width)
            standard = get_standard_gate_name_mapping()
            for name in basis:
                gate = standard.get(name)
                if isinstance(gate, Gate) and 1 <= gate.num_qubits <= 2:
                    target.add_instruction(gate)
                elif name == "unitary" and not clifford:
                    target.add_instruction(UnitaryGate, name=name)
            target.add_instruction(Measure())
            target.add_instruction(Reset())
            target.add_instruction(Delay(Parameter("duration")))
            target.add_instruction(ForLoopOp, name="for_loop")
            if method != "density_matrix":
                target.add_instruction(IfElseOp, name="if_else")
                target.add_instruction(SwitchCaseOp, name="switch_case")
                target.add_instruction(WhileLoopOp, name="while_loop")
            add_save_instructions(target, method)
            self._targets[key] = target
        return self._targets[key]

    def __enter__(self):
        if self._runner is not None:
            raise RuntimeError("RustBackend is already active")
        self._runner = RustRunner(binary=self._binary, hex_counts=True).__enter__()
        self._runner_lock = Lock()
        return self

    def __exit__(self, *exc):
        with self._runner_lock:
            runner, self._runner = self._runner, None
            self._runner_lock = None
            return runner.__exit__(*exc)

    def _execute(self, programs, extra_responses=0, packed_saves=(), unitary_pairs=()):
        response_count = {"response_count": len(programs) + extra_responses} if extra_responses else {}

        def execute(runner):
            if unitary_pairs:
                encode_unitary_pairs(unitary_pairs, runner.supports_packed_unitary2())
            if packed_saves and runner.supports_binary_statevectors():
                for query in packed_saves:
                    query["kind"] = "binary_statevector"
            return runner.run_programs(programs, **response_count)

        lock = self._runner_lock
        if lock is not None:
            # Primitives may run jobs on different Python threads. Each batch
            # must receive its complete response before the next is submitted.
            with lock:
                if lock is self._runner_lock:
                    return execute(self._runner)
        with RustRunner(binary=self._binary, hex_counts=True) as runner:
            return execute(runner)

    def run(self, run_input, parameter_binds=None, **run_options):
        """Run a circuit or a batch of circuits and return a completed Qiskit job."""
        started = perf_counter()
        circuits = [run_input] if isinstance(run_input, QuantumCircuit) else list(run_input)
        if not circuits or any(not isinstance(circuit, QuantumCircuit) for circuit in circuits):
            raise ValueError("run requires one or more QuantumCircuit instances")
        if self._width is not None and any(circuit.num_qubits > self._width for circuit in circuits):
            raise ValueError(f"circuit exceeds the backend width of {self._width} qubits")

        options = dict(self.options)
        run_options = normalize_options(run_options)
        unknown = run_options.keys() - options.keys()
        if unknown:
            raise ValueError(f"unsupported Rust backend options: {', '.join(sorted(unknown))}")
        if run_options.get("backend_options") is not None:
            run_options["backend_options"] = {
                **(options["backend_options"] or {}), **run_options["backend_options"],
            }
        options.update(run_options)
        zero_threshold = float(options.pop("zero_threshold"))
        if not isfinite(zero_threshold) or zero_threshold < 0:
            raise ValueError("zero_threshold must be finite and nonnegative")
        runtime_parameter_bind = options.pop("runtime_parameter_bind_enable")
        if not isinstance(runtime_parameter_bind, bool):
            raise ValueError("runtime_parameter_bind_enable must be a Boolean")
        for name in ("shots", "threads"):
            if isinstance(options[name], bool) or index(options[name]) < 1:
                raise ValueError(f"{name} must be a positive integer")
            options[name] = index(options[name])
        if not isinstance(options["memory"], bool):
            raise ValueError("memory must be a Boolean")
        configured_seed = options.pop("seed_simulator")
        try:
            seed = randbits(64) if configured_seed is None else index(configured_seed)
        except TypeError as exc:
            raise ValueError("seed_simulator must be an unsigned 64-bit integer") from exc
        if not 0 <= seed < 1 << 64:
            raise ValueError("seed_simulator must be an unsigned 64-bit integer")

        programs, experiments, unitary_pairs = [], [], []
        for circuit, rows in zip(circuits, binding_rows(circuits, parameter_binds)):
            num_rows = len(rows) if rows is not None else 1
            # Aer advances the seed for each experiment, including ordinary circuit batches.
            seeds = [
                (seed + 2113 * (len(experiments) + i)) % (1 << 64)
                for i in range(num_rows)
            ]
            if rows is not None and runtime_parameter_bind and (
                prepared := prepared_request(circuit, rows, seeds, options)
            ) is not None:
                programs.append(prepared)
                experiments.extend((circuit, job_seed) for job_seed in seeds)
                continue
            bound = (circuit,) if rows is None else (circuit.assign_parameters(row) for row in rows)
            for operation_circuit, job_seed in zip(bound, seeds):
                program = to_program(operation_circuit, seed=job_seed, _deferred_pairs=unitary_pairs, **options)
                omit_unused_shots(program)
                programs.append(program)
                experiments.append((operation_circuit, job_seed))
        packed_saves = [query for program in programs for query in pack_statevector_saves(program)]
        outputs = self._execute(programs, len(experiments) - len(programs), packed_saves, unitary_pairs)

        results = [
            _experiment(circuit, output, options, job_seed, zero_threshold)
            for (circuit, job_seed), output in zip(experiments, outputs)
        ]
        success = all(result["success"] for result in results)
        job_id = str(uuid4())
        result = Result.from_dict({
            "backend_name": self.name, "backend_version": self.backend_version,
            "job_id": job_id, "success": success, "results": results,
            "status": "COMPLETED" if success else "ERROR", "time_taken": perf_counter() - started,
        })
        return _RustJob(self, job_id, result)


def _experiment(circuit, output, options, seed, zero_threshold):
    registers = {
        register.name: [circuit.find_bit(bit).index for bit in register]
        for register in circuit.cregs
    }
    header = {
        "name": circuit.name, "n_qubits": circuit.num_qubits,
        "memory_slots": circuit.num_clbits, "metadata": circuit.metadata,
        "qreg_sizes": [[register.name, register.size] for register in circuit.qregs],
        "creg_memory_slots": registers,
    }
    # Qiskit's result formatter splits the classical word into contiguous
    # register slices. Keep the word in canonical bit order for aliases or gaps.
    bits = [slot for slots in registers.values() for slot in slots]
    if bits == list(range(circuit.num_clbits)):
        header["creg_sizes"] = [[register.name, register.size] for register in circuit.cregs]
    experiment = {"shots": options["shots"], "seed_simulator": seed, "header": header}
    requested_method = options["method"]
    metadata = {"requested_method": requested_method}
    if isinstance(output, RustRequestError):
        message = str(output)
        metadata["error"] = {"stage": "execution", "message": message}
        return dict(experiment, success=False, status=message, data={}, metadata=metadata)

    estimates = output.get("estimates", {})
    data, save_types, save_subtypes = saved_data(circuit, output, zero_threshold)
    data.update((name, estimate["mean"]) for name, estimate in estimates.items())
    if "counts" in output:
        counts = output["counts"]
        data["counts"] = counts if next(iter(counts), "").startswith("0x") else {
            hex(int(word, 2)): count for word, count in counts.items()
        }
    if "memory" in output:
        data["memory"] = [hex(int(word, 2)) for word in output["memory"]]
    metadata.update({
        key: output[key] for key in (
            "execution_mode", "selected_method", "state_bytes", "compilation_seconds",
            "execution_seconds", "precision", "threads", "trajectory", "max_bond_dimension",
            "mps_discarded_weight", "prepared_parameter_bind", "blas_backend", "blas_blocks",
        ) if key in output
    })
    if requested_method != "automatic":
        metadata.setdefault("selected_method", requested_method)
    if save_types:
        metadata["result_types"] = save_types
        metadata["result_subtypes"] = save_subtypes
    if estimates:
        metadata["estimates"] = estimates
    return dict(experiment, success=True, status="DONE", data=data, metadata=metadata)
