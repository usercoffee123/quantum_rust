#!/usr/bin/env python3
"""Translate bound Qiskit circuits into the Rust statevector program API."""

import argparse
import json
from itertools import islice
from operator import index as integer_index
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASIS = ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz"]
CLIFFORD_BASIS = ["h", "x", "y", "z", "s", "cx", "cz"]


class UnsupportedInstruction(ValueError):
    """An input circuit could not be lowered without changing its meaning."""


class _Lower:
    def __init__(self, noise=None, *, basis=BASIS):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import Barrier, ClassicalRegister, Clbit, Gate, IfElseOp, Measure, Reset
        from qiskit.circuit import library

        self.circuit_type = QuantumCircuit
        self.transpile = transpile
        self.gate_type = Gate
        self.measure_type = Measure
        self.reset_type = Reset
        self.if_type = IfElseOp
        self.clbit_type = Clbit
        self.creg_type = ClassicalRegister
        self.unitary_type = library.UnitaryGate
        self.initialize_type = library.Initialize
        self.noops = (Barrier, library.IGate)
        self.basis = basis
        self.native = {getattr(library, name.upper() + "Gate"): name for name in basis}
        self.noise = noise

    @staticmethod
    def noise_key(op):
        # Aer matches a labeled gate by its label instead of its operation name.
        return getattr(op, "label", None) or op.name

    def gate(self, op, wires):
        name = self.native.get(op.base_class)
        if name in ("cx", "cz"):
            return {"gate": name, "control": wires[0], "target": wires[1]}
        if name:
            result = {"gate": name, "target": wires[0]}
            if name in ("rx", "ry", "rz"):
                result["theta"] = float(op.params[0])
            return result
        if isinstance(op, self.unitary_type) and len(wires) == 1:
            matrix = [[[float(z.real), float(z.imag)] for z in row] for row in op.to_matrix()]
            return {"gate": "u", "target": wires[0], "matrix": matrix}
        return None

    def condition(self, circuit, bits, condition):
        if not isinstance(condition, tuple):
            raise UnsupportedInstruction("if_else needs a classical bit or register equality")
        operand, value = condition
        if isinstance(operand, self.clbit_type):
            operand = (operand,)
        elif not isinstance(operand, self.creg_type):
            raise UnsupportedInstruction("if_else needs a classical bit or register equality")
        value = integer_index(value)
        if len(operand) == 0 or not 0 <= value < (1 << len(operand)):
            raise UnsupportedInstruction("if_else value must fit the classical bit or register")
        mask = positioned_value = 0
        for index, bit in enumerate(operand):
            flag = 1 << bits[circuit.find_bit(bit).index]
            mask |= flag
            if (value >> index) & 1:
                positioned_value |= flag
        return mask, positioned_value

    def leading_initialize(self, circuit, initial_state):
        """Extract a leading initialize without synthesizing its reset or isometry."""
        for index, item in enumerate(circuit.data):
            op = item.operation
            noop = isinstance(op, self.noops)
            initialize = isinstance(op, self.initialize_type) and op.base_class is self.initialize_type
            if self.noise is not None and (noop or initialize):
                wires = tuple(circuit.find_bit(q).index for q in item.qubits)
                self.noise.channel(self.noise_key(op), wires, native=False)
            if noop:
                continue
            if not initialize:
                break
            prefix = f"instruction {index} (initialize): "
            wires = tuple(circuit.find_bit(q).index for q in item.qubits)
            if not wires or sorted(wires) != list(range(circuit.num_qubits)):
                return initial_state, 0
            if initial_state is not None:
                raise UnsupportedInstruction(prefix + "conflicts with explicit initial_state")
            try:
                return self.initialize_state(op.params, wires), index + 1
            except (TypeError, ValueError) as exc:
                raise UnsupportedInstruction(prefix + str(exc)) from exc
        return initial_state, 0

    @staticmethod
    def initialize_state(params, wires):
        width = len(wires)
        if params and isinstance(params[0], str):
            label = "".join(params)
            if len(label) != width or any(bit not in "01" for bit in label):
                raise UnsupportedInstruction("only binary initialize labels are supported")
            basis = int(label, 2)
        elif len(params) == 1:
            raw = params[0]
            if isinstance(raw, int):
                basis = raw
            else:
                # Qiskit stores the integer bitmap as a complex parameter.
                value = complex(raw)
                if value.imag or not value.real.is_integer():
                    raise UnsupportedInstruction("initialize needs an integer basis index")
                basis = int(value.real)
        else:
            import numpy as np

            values = np.asarray(params, dtype=np.complex128)
            if values.shape != (1 << width,) or not np.isfinite(values).all():
                raise UnsupportedInstruction("initialize needs a finite full-register statevector")
            if wires != tuple(range(width)):
                # Qiskit argument k is the local index bit k. NumPy tensor axes run MSB first.
                axes = [0] * width
                for local, physical in enumerate(wires):
                    axes[width - 1 - physical] = width - 1 - local
                values = values.reshape((2,) * width).transpose(axes).reshape(-1)
            pairs = np.ascontiguousarray(values).view(np.float64).reshape(-1, 2)
            return {"kind": "amplitudes", "values": pairs.tolist()}

        if not 0 <= basis < 1 << width:
            raise UnsupportedInstruction("initialize basis index must fit the quantum register")
        physical_index = sum(((basis >> local) & 1) << wire for local, wire in enumerate(wires))
        return {"kind": "basis", "index": physical_index}

    def lower(self, circuit, wires, bits, *, gates_only=False, basis_only=False, start=0,
              allow_saves=False):
        from qiskit.exceptions import QiskitError

        phase = float(circuit.global_phase)
        result = []
        for index, item in enumerate(islice(circuit.data, start, None), start):
            op = item.operation
            qargs = [wires[circuit.find_bit(q).index] for q in item.qubits]
            cargs = [bits[circuit.find_bit(c).index] for c in item.clbits]
            try:
                noop = isinstance(op, self.noops)
                gate = None if noop else self.gate(op, qargs)
                channel = None
                if self.noise is not None and not basis_only:
                    native_name = None if gate is None else gate["gate"]
                    if native_name == "u":
                        native_name = "unitary"
                    channel = self.noise.channel(
                        self.noise_key(op), qargs, native=op.name == native_name,
                    )
                if noop:
                    continue
                if isinstance(op, self.initialize_type) and op.base_class is self.initialize_type:
                    local = self.initialize_state(op.params, tuple(range(len(qargs))))
                    result.append({"op": "initialize", "targets": qargs, "state": local})
                elif gate is not None:
                    result.append({"op": "gate", "gate": gate})
                    if channel is not None:
                        result.append({"op": "channel", "channel": channel})
                elif not gates_only and isinstance(op, self.measure_type):
                    result.append({"op": "measure", "qubit": qargs[0], "bit": cargs[0]})
                elif not gates_only and isinstance(op, self.reset_type):
                    result.append({"op": "reset", "qubit": qargs[0]})
                elif allow_saves and op.name == "save_expval":
                    from qiskit_aer.library import SaveExpectationValue

                    if not isinstance(op, SaveExpectationValue) or op._subtype != "average":
                        raise UnsupportedInstruction("expected an unconditional average Pauli save")
                    terms = []
                    for local, (real, imag) in op.params:
                        if imag != 0:
                            raise UnsupportedInstruction("Pauli save weights must be real")
                        label = ["I"] * len(wires)
                        for wire, factor in zip(qargs, reversed(local)):
                            label[len(wires) - 1 - wire] = factor
                        terms.append({"pauli": "".join(label), "weight": float(real)})
                    result.append({"op": "save_estimate", "label": op.label, "terms": terms})
                elif not gates_only and isinstance(op, self.if_type):
                    mask, value = self.condition(circuit, bits, op.condition)
                    candidate = {"op": "if_else", "mask": mask, "value": value}
                    for branch, block in zip(("then", "else"), op.blocks):
                        instructions, branch_phase = self.lower(block, qargs, cargs)
                        candidate[f"{branch}_instructions"] = instructions
                        candidate[f"{branch}_phase"] = branch_phase
                    result.append(candidate)
                elif isinstance(op, self.gate_type) and not basis_only and not cargs:
                    # Lower this gate in isolation and retain the decomposition phase.
                    local = self.circuit_type(len(qargs))
                    local.append(op, range(len(qargs)))
                    lowered = self.transpile(local, basis_gates=self.basis, optimization_level=0)
                    gates, extra_phase = self.lower(
                        lowered, qargs, (), gates_only=True, basis_only=True
                    )
                    result.extend(gates)
                    phase += extra_phase
                else:
                    raise UnsupportedInstruction(f"unsupported operation {op.name!r}")
            except (ValueError, TypeError, IndexError, QiskitError) as exc:
                raise UnsupportedInstruction(f"instruction {index} ({op.name}): {exc}") from exc
        return result, phase


def to_program(circuit, *, shots=None, memory=False, seed=0, precision="f64", threads=1,
               method="statevector",
               results=(), estimates=(), initial_state=None, readout_errors=(),
               correlated_readout=(), noise_model=None,
               backend_options=None):
    """Lower a bound QuantumCircuit with optional native results and Pauli estimates."""
    if circuit.parameters:
        raise ValueError("bind all circuit parameters before sending the circuit to Rust")
    if method not in ("statevector", "stabilizer", "matrix_product_state"):
        raise ValueError("unknown Rust simulation method")
    basis = CLIFFORD_BASIS if method == "stabilizer" else BASIS
    readout_errors = list(readout_errors)
    noise = None
    if noise_model is not None:
        if __package__:
            from .qiskit_rust_noise import AerPauliNoise
        else:
            from qiskit_rust_noise import AerPauliNoise

        noise = AerPauliNoise(noise_model, circuit.num_qubits, {*basis, "unitary"})
        if {rule["qubit"] for rule in readout_errors} & {rule["qubit"] for rule in noise.readout_errors}:
            raise ValueError("explicit readout_errors overlap the Aer noise model")
        readout_errors.extend(noise.readout_errors)
    lower = _Lower(noise, basis=basis)
    initial_state, start = lower.leading_initialize(circuit, initial_state)
    instructions, phase = lower.lower(
        circuit, range(circuit.num_qubits), range(circuit.num_clbits), start=start,
        allow_saves=True,
    )
    program = {
        "schema_version": 1, "num_qubits": circuit.num_qubits, "num_clbits": circuit.num_clbits,
        "instructions": instructions, "global_phase": phase, "precision": precision,
        "threads": threads, "seed": seed, "results": list(results),
        "readout_errors": readout_errors,
    }
    if method != "statevector":
        program["method"] = method
    if groups := list(correlated_readout):
        program["correlated_readout"] = groups
    if shots is not None:
        program["shots"] = shots
    if memory:
        program["memory"] = memory
    if estimate_requests := list(estimates):
        program["estimates"] = estimate_requests
    if initial_state is not None:
        program["initial_state"] = initial_state
    if backend_options:
        allowed = {"parallel_threshold", "memory_limit_bytes", "workspace_limit_bytes",
                   "result_limit_bytes", "optimize", "fusion", "trajectory_checkpoint",
                   "trajectory_parallelism", "terminal_pauli_sampling", "shot_branching"}
        if set(backend_options) - allowed:
            raise ValueError("unknown Rust backend option")
        program.update(backend_options)
    return program


def attach_gate_noise(program, gate_errors):
    """Add local channels after named lowered gates, never after fused gates.

    Each rule is a channel dictionary with an operand instead of a target.
    Operand zero is the control of a two-wire gate and the target of a one-wire gate.
    """
    if set(gate_errors) - (set(BASIS) | {"u"}):
        raise ValueError("gate noise rules must name lowered Rust gates")

    def with_noise(instructions):
        for item in instructions:
            if item["op"] == "if_else":
                item = dict(item)
                for branch in ("then_instructions", "else_instructions"):
                    if branch in item:
                        item[branch] = list(with_noise(item[branch]))
            elif item["op"] == "if" and any(
                gate["gate"] in gate_errors
                for key in ("then_gates", "else_gates") for gate in item.get(key, ())
            ):
                # Upgrade a legacy gate-only conditional only when its body needs channels.
                flag = 1 << item["bit"]
                item = {
                    "op": "if_else", "mask": flag, "value": flag if item["value"] else 0,
                    **{key: item[key] for key in ("then_phase", "else_phase") if key in item},
                    **{f"{branch}_instructions": list(with_noise(
                        {"op": "gate", "gate": gate} for gate in item.get(f"{branch}_gates", ())
                    )) for branch in ("then", "else")},
                }
            yield item
            if item["op"] != "gate":
                continue
            gate = item["gate"]
            wires = (gate["control"], gate["target"]) if "control" in gate else (gate["target"],)
            for rule in gate_errors.get(gate["gate"], ()):
                if "target" in rule:
                    raise ValueError("use an operand rather than a target in gate noise rules")
                channel = dict(rule)
                operand = channel.pop("operand")
                if type(operand) is not int or not 0 <= operand < len(wires):
                    raise ValueError("gate noise operand outside gate")
                channel["target"] = wires[operand]
                yield {"op": "channel", "channel": channel}
    return dict(program, instructions=list(with_noise(program["instructions"])))


def _outcome_labels(circuit, outcomes):
    groups = [[circuit.find_bit(bit).index for bit in reversed(reg)]
              for reg in reversed(circuit.cregs)]
    canonical = list(range(circuit.num_clbits))
    if groups == [canonical[::-1]] or sorted(index for group in groups for index in group) != canonical:
        return None
    return {bits: " ".join("".join(bits[-1 - index] for index in group) for group in groups)
            for bits in outcomes}


def format_counts(circuit, counts):
    """Group canonical Rust bitstrings by classical register when unambiguous."""
    labels = _outcome_labels(circuit, counts)
    return counts if labels is None else {labels[bits]: count for bits, count in counts.items()}


def run_program(program, *, binary=ROOT / "target/release/statevector"):
    """Run one versioned request with the existing JSON-lines executable."""
    done = subprocess.run(
        [str(binary)], input=json.dumps(program, allow_nan=False) + "\n",
        capture_output=True, text=True, check=False,
    )
    if not done.stdout.strip():
        raise RuntimeError(done.stderr.strip() or "Rust simulator returned no result")
    result = json.loads(done.stdout)
    if done.returncode or "error" in result:
        raise RuntimeError(result.get("error", done.stderr.strip() or "Rust simulator failed"))
    return result


def simulate(circuit, *, binary=ROOT / "target/release/statevector", gate_errors=None, **options):
    """Run a Qiskit circuit and return Rust results with Qiskit-style count groups."""
    return _simulate(circuit, lambda program: run_program(program, binary=binary),
                     gate_errors=gate_errors, **options)


def _simulate(circuit, execute, *, gate_errors=None, **options):
    if gate_errors and options.get("noise_model") is not None:
        raise ValueError("use either gate_errors or an Aer noise_model")
    program = to_program(circuit, **options)
    if gate_errors:
        program = attach_gate_noise(program, gate_errors)
    result = execute(program)
    if "counts" in result:
        labels = _outcome_labels(circuit, result["counts"])
        if labels is not None:
            result["counts"] = {labels[bits]: count for bits, count in result["counts"].items()}
            if "memory" in result:
                result["memory"] = [labels[bits] for bits in result["memory"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, help="OpenQASM circuit")
    parser.add_argument("--qasm-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--shots", type=int)
    parser.add_argument("--memory", action="store_true", help="return the final classical bits per shot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=("f64", "f32", "f16"), default="f64")
    parser.add_argument("--method", choices=("statevector", "stabilizer", "matrix_product_state"),
                        default="statevector")
    parser.add_argument("--statevector", action="store_true")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    args = parser.parse_args()
    if args.qasm_version == 3:
        from qiskit import qasm3 as qasm
    else:
        from qiskit import qasm2 as qasm

    results = [{"label": "final", "query": {"kind": "statevector"}}] if args.statevector else []
    print(json.dumps(simulate(
        qasm.load(str(args.circuit)), binary=args.binary, shots=args.shots, memory=args.memory,
        seed=args.seed, threads=args.threads, precision=args.precision, method=args.method,
        results=results,
    ), indent=2))


if __name__ == "__main__":
    main()
